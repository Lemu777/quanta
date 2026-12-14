#!/usr/bin/env python3
# B2 批：广播反向竞争重写 + 视图 stride 修正 + flash_attn 契约/栈  + 回退降并行 + dim 上界族
import io, sys
BASE = "/workspace/3ae6a6a6d1-104a-4823-a4be-2b1f812b9633/work/quanta/"
BASE = "/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/"
F = BASE + "src/q_ops.c"; G = BASE + "src/q_optim.c"
s = io.open(F, encoding="utf-8").read()
g = io.open(G, encoding="utf-8").read()
bad = 0
def rep(old, new, tag, cnt=1, txt=None):
    global s, bad
    t = s if txt is None else txt
    got = t.count(old)
    if got != cnt:
        print("MISS %-30s got=%d want=%d" % (tag, got, cnt)); bad += 1; return None
    r = t.replace(old, new)
    if txt is None: s = r
    return r
def repg(old, new, tag):
    global g, bad
    if g.count(old) != 1:
        print("MISS %-30s got=%d" % (tag, g.count(old))); bad += 1; return
    g = g.replace(old, new); print("ok   " + tag)

# ---------- B73 13 处 dim 上界（横截面族，锚点带换行避免匹配反向里的 12 空格版） ----------
new_dim = ("""
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) {                 /* B73（qgate6:cross-dim8）：归一后无上界时，"""
"""                                       *   ndim=8 的合法张量会读 shape[8]（那是 stride[0]），
                                       *   把合法大数当 D 用 → 堆越界读写。 */
        fprintf(stderr, "quanta[ERROR]: %s dim 越界（nd=%d）\\n", __func__, nd); return NULL; }""")
r = rep("""    if (dim < 0) dim += nd;\n""", new_dim + "\n", "cross-section dim upper bound")
tmp = s
n = tmp.count("\n    if (dim < 0) dim += nd;\n")
print("   (dim<0) 4-space 站点数 =", n)

# ---------- B74 OP_WHERE 反向：广播 scatter 竞争 → 独占填充 + 定序归约 ----------
rep("""        case OP_WHERE: {
            /* cond>0 选 A，否则 B；反向：对应分支累加梯度 */
            Var *cond = v->prev[0], *A = v->prev[1], *B = v->prev[2];
            ensure_grad(A); ensure_grad(B);
            int idx[Q_MAX_DIM];
            long total = (long)g->size;
            const float *cd = cond->data->data;
            #pragma omp parallel for schedule(static, 4096) private(idx)
            for (long lin = 0; lin < total; lin++) {
                tensor_decomp(g, lin, idx);
                int ic[Q_MAX_DIM], ia[Q_MAX_DIM], ib[Q_MAX_DIM];
                map_bcast(idx, g->ndim, cond->data->shape, cond->data->ndim, ic);
                map_bcast(idx, g->ndim, A->data->shape, A->data->ndim, ia);
                map_bcast(idx, g->ndim, B->data->shape, B->data->ndim, ib);
                int oc = 0, oa = 0, ob = 0;
                for (int d = 0; d < cond->data->ndim; d++) oc += ic[d] * cond->data->stride[d];
                for (int d = 0; d < A->data->ndim; d++) oa += ia[d] * A->data->stride[d];
                for (int d = 0; d < B->data->ndim; d++) ob += ib[d] * B->data->stride[d];
                if (cd[oc] > 0) A->grad->data[oa] += g->data[lin];
                else B->grad->data[ob] += g->data[lin];
            }
            break;
        }""",
"""        case OP_WHERE: {
            /* cond>0 选 A，否则 B。
             * B74（qgate6:where-bcast）：旧写法把梯度直接 scatter 进 A/B->grad，
             *   写入下标 oa/ob 经 map_bcast 把广播维强制取 0 —— 一旦 A 或 B 是被广播方
             *   （如 A=[1,128] 对 B=[64,128]），多个 lin 落到同一地址，
             *   多线程非原子 float += ⇒ 数据竞争（丢更新 + 顺序随调度变）。
             * 现按本文件 OP_MUL 既有范式重写：先按**输出形**独占填充（每 lin 唯一），
             *   再走 tensor_reduce_to_shape 串行定序归约到输入形状（广播维求和即正确偏导）。
             *   cond 是数据依赖，不参与反向（与旧行为一致）。 */
            Var *cond = v->prev[0], *A = v->prev[1], *B = v->prev[2];
            ensure_grad(A); ensure_grad(B);
            WhereCtx *wc = (WhereCtx *)v->ctx;
            Tensor *tmpA = tensor_zeros_like(v->data);
            Tensor *tmpB = tensor_zeros_like(v->data);
            long total = (long)g->size;
            const float *cd = cond->data->data;
            #pragma omp parallel for schedule(static, 4096)
            for (long lin = 0; lin < total; lin++) {
                int idx[Q_MAX_DIM], ic[Q_MAX_DIM], ia[Q_MAX_DIM], ib[Q_MAX_DIM];  /* 循环体内私有 */
                tensor_decomp(g, lin, idx);
                map_bcast(idx, g->ndim, wc ? wc->sc : cond->data->shape, wc ? wc->nc : cond->data->ndim, ic);
                map_bcast(idx, g->ndim, wc ? wc->sa : A->data->shape, wc ? wc->na : A->data->ndim, ia);
                map_bcast(idx, g->ndim, wc ? wc->sb : B->data->shape, wc ? wc->nb : B->data->ndim, ib);
                int oc = 0, oa = 0, ob = 0;
                int ncd = wc ? wc->nc : cond->data->ndim, nad = wc ? wc->na : A->data->ndim;
                int nbd = wc ? wc->nb : B->data->ndim;
                for (int d = 0; d < ncd; d++) oc += ic[d] * cond->data->stride[d];
                for (int d = 0; d < nad; d++) oa += ia[d] * A->data->stride[d];
                for (int d = 0; d < nbd; d++) ob += ib[d] * B->data->stride[d];
                if (cd[oc] > 0) { tmpA->data[lin] = g->data[lin]; tmpB->data[lin] = 0.0f; }
                else            { tmpB->data[lin] = g->data[lin]; tmpA->data[lin] = 0.0f; }
                (void)ob;
            }
            Tensor *da = tensor_reduce_to_shape(tmpA, wc ? wc->sa : A->data->shape, wc ? wc->na : A->data->ndim);
            Tensor *db = tensor_reduce_to_shape(tmpB, wc ? wc->sb : B->data->shape, wc ? wc->nb : B->data->ndim);
            if (da) { tensor_add_inplace(A->grad, da); tensor_free(da); }
            if (db) { tensor_add_inplace(B->grad, db); tensor_free(db); }
            tensor_free(tmpA); tensor_free(tmpB);
            break;
        }""", "OP_WHERE bwd race-free")

# 前向挂 WhereCtx
rep("""    Var *prev[3] = {(Var *)cond, (Var *)A, (Var *)B};
    return var_node(C, OP_WHERE, NULL, prev, 3);""",
"""    WhereCtx *wc = (WhereCtx *)calloc(1, sizeof(WhereCtx));        /* B74：反向需要三方的广播形状 */
    memcpy(wc->sc, cond->data->shape, sizeof(int) * cond->data->ndim); wc->nc = cond->data->ndim;
    memcpy(wc->sa, A->data->shape, sizeof(int) * A->data->ndim);       wc->na = A->data->ndim;
    memcpy(wc->sb, B->data->shape, sizeof(int) * B->data->ndim);       wc->nb = B->data->ndim;
    memcpy(wc->so, so, sizeof(int) * no);                              wc->no = no;
    Var *prev[3] = {(Var *)cond, (Var *)A, (Var *)B};
    return var_node(C, OP_WHERE, wc, prev, 3);""", "q_where attach ctx")

# ---------- B75 OP_SQUARE_DIFF 反向：同款竞争，同法重写 ----------
rep("""                float d = A->data->data[oa] - B->data->data[ob];
                A->grad->data[oa] += g->data[lin] * 2.0f * d;
                B->grad->data[ob] -= g->data[lin] * 2.0f * d;
            }
            break;
        }""",
"""                float dd = A->data->data[oa] - B->data->data[ob];   /* B75：同 OP_WHERE，旧写法在广播下
                                                       *   多线程 scatter 同一地址 → 竞争。 */
                tmpA->data[lin] = g->data[lin] * 2.0f * dd;
                tmpB->data[lin] = -g->data[lin] * 2.0f * dd;
            }
            {
                ElemCtx *c = (ElemCtx *)v->ctx;
                Tensor *da = tensor_reduce_to_shape(tmpA, c ? c->sa : A->data->shape, c ? c->na : A->data->ndim);
                Tensor *db = tensor_reduce_to_shape(tmpB, c ? c->sb : B->data->shape, c ? c->nb : B->data->ndim);
                if (da) { tensor_add_inplace(A->grad, da); tensor_free(da); }
                if (db) { tensor_add_inplace(B->grad, db); tensor_free(db); }
                tensor_free(tmpA); tensor_free(tmpB);
            }
            break;
        }""", "OP_SQUARE_DIFF bwd race-free (tail)")
rep("""        case OP_SQUARE_DIFF: {
            /* y=(A-B)^2; dA=2(A-B), dB=-2(A-B) */
            Var *A = v->prev[0], *B = v->prev[1];
            ensure_grad(A); ensure_grad(B);
            int idx[Q_MAX_DIM];
            long total = (long)g->size;
            #pragma omp parallel for schedule(static, 4096) private(idx)""",
"""        case OP_SQUARE_DIFF: {
            /* y=(A-B)^2; dA=2(A-B), dB=-2(A-B) —— B75：独占填充 + 定序归约（见 OP_WHERE 同因） */
            Var *A = v->prev[0], *B = v->prev[1];
            ensure_grad(A); ensure_grad(B);
            Tensor *tmpA = tensor_zeros_like(v->data);
            Tensor *tmpB = tensor_zeros_like(v->data);
            long total = (long)g->size;
            #pragma omp parallel for schedule(static, 4096)""", "OP_SQUARE_DIFF bwd head")
rep("""            for (long lin = 0; lin < total; lin++) {
                tensor_decomp(g, lin, idx);
                int ia[Q_MAX_DIM], ib[Q_MAX_DIM];""",
"""            for (long lin = 0; lin < total; lin++) {
                int idx[Q_MAX_DIM], ia[Q_MAX_DIM], ib[Q_MAX_DIM];   /* 循环体内私有（v7 线程纪律） */
                tensor_decomp(g, lin, idx);""", "sqdiff body privates")
rep("""    Var *prev[2] = {(Var *)A, (Var *)B};
    return var_node(C, OP_SQUARE_DIFF, NULL, prev, 2);""",
"""    ElemCtx *ec = (ElemCtx *)calloc(1, sizeof(ElemCtx));       /* B75：广播形状入 ctx */
    memcpy(ec->sa, A->data->shape, sizeof(int) * A->data->ndim); ec->na = A->data->ndim;
    memcpy(ec->sb, B->data->shape, sizeof(int) * B->data->ndim); ec->nb = B->data->ndim;
    memcpy(ec->so, so, sizeof(int) * no); ec->no = no;
    Var *prev[2] = {(Var *)A, (Var *)B};
    return var_node(C, OP_SQUARE_DIFF, ec, prev, 2);""", "q_squared_difference attach ctx")

# ---------- B76 q_random_crop / quantile lo ----------
rep("""            int lo = (int)(q * D), hi = (int)((1 - q) * D);
            if (lo < 0) lo = 0;
            if (hi >= D) hi = D - 1;""",
"""            int lo = (int)(q * D), hi = (int)((1 - q) * D);
            if (lo < 0) lo = 0;
            if (lo >= D) lo = D - 1;      /* B76（B 审计 P1 项）：只夹了 hi，q>1 时 buf[lo] 越界读 */
            if (hi < 0) hi = 0;
            if (hi >= D) hi = D - 1;""", "quantile lo clamp")

# ---------- B77 flash_attn：N 一致性 + VLA 改堆 ----------
rep("""    int B = Q->data->shape[0], H = Q->data->shape[1], N = Q->data->shape[2], D = Q->data->shape[3];
    if (B < 1 || H < 1 || N < 1 || D < 1) { fprintf(stderr, "quanta[ERROR]: flash_attn 含非正维度\\n"); return NULL; }""",
"""    int B = Q->data->shape[0], H = Q->data->shape[1], N = Q->data->shape[2], D = Q->data->shape[3];
    if (B < 1 || H < 1 || N < 1 || D < 1) { fprintf(stderr, "quanta[ERROR]: flash_attn 含非正维度\\n"); return NULL; }
    /* B78（qgate6:fa-kvn，ASan 堆越界读）：H8 注释宣称允许 K/V 的 N 与 Q 不同（cross-attn），
     *   但实现全程用 Q 的 N 索引 K/V ⇒ Tk != Tq 时是越界读而不是「支持 cross-attn」。
     *   诚实做法：先按实现真实能力拒绝（cross-attn 需另行实现，见残缺清单 D7）。 */
    if (K->data->shape[2] != N || V->data->shape[2] != N) {
        fprintf(stderr, "quanta[ERROR]: flash_attn 目前要求 Q/K/V 序列长一致（N=%d, K=%d, V=%d；"
                        "cross-attn 尚未实现）\\n", N, K->data->shape[2], V->data->shape[2]);
        return NULL;
    }""", "fa N gate")
rep("""    if (K->data->shape[2] != N || V->data->shape[2] != N) {""",
"""    if (N > (1 << 20)) {   /* B79（A 审计 P2-6）：反向里 float Pj[N]/dPj[N] 是 VLA，
                            *   N 无上限 ⇒ 每个 OMP worker 各自 8N 字节栈，N>=2^21 直接
                            *   栈溢出（崩在 worker 里最难诊断）。heap 化要同时补所有出口的
                            *   free，属结构性改造（记入残缺清单 D8）；这里先给硬上限并明确报错。 */
        fprintf(stderr, "quanta[ERROR]: flash_attn 序列长 N=%d 超上限 %d（反向用栈上 VLA，需 heap/分块改造）\\n",
                N, 1 << 20);
        return NULL;
    }
    if (K->data->shape[2] != N || V->data->shape[2] != N) {""", "fa VLA upper bound guard")

# ---------- B80 OOM 回退必须降并行（H20/H21/H22 三处的漏抄） ----------
rep("""            float *part = (float *)calloc((size_t)nthr * (size_t)slotstride, sizeof(float));
            const float *gd = g->data;""",
"""            float *part = (float *)calloc((size_t)nthr * (size_t)slotstride, sizeof(float));
            if (!part) nthr = 1;   /* B80：分配失败时必须把**并行域**也收缩到 1，否则「回退为
                                    *   串行直写」只是注释——多个块仍会并发 += 同一 dW/db 缓冲。
                                    *   （对照 Conv1D 的既有正确写法：失败即 nthr=1） */
            const float *gd = g->data;""", "conv2d fallback nthr=1")
rep("""            float *gn_part = (float *)calloc((size_t)gn_thr * (size_t)C * 2, sizeof(float));""",
"""            float *gn_part = (float *)calloc((size_t)gn_thr * (size_t)C * 2, sizeof(float));
            if (!gn_part) gn_thr = 1;                       /* B80：同 conv2d */""",
    "groupnorm fallback nthr=1")
rep("""            float *kan_part = (float *)calloc((size_t)kan_thr * (size_t)kan_wsz, sizeof(float));""",
"""            float *kan_part = (float *)calloc((size_t)kan_thr * (size_t)kan_wsz, sizeof(float));
            if (!kan_part) kan_thr = 1;                     /* B80：同 conv2d */""",
    "kan fallback nthr=1")

# ---------- B81 Muon 共享 scratch 的 realloc 判空 ----------
repg("""            if (sz > o->tmpcap) { o->tmp = (float*)realloc(o->tmp, (size_t)sz*sizeof(float)); o->tmpcap = sz; }""",
"""            if (sz > o->tmpcap) {                            /* B81：realloc 失败此前既泄漏旧块、
                 *   又把 tmpcap 抬到 sz（此后更小参数不再重试），最终把 NULL 交给正交化函数。 */
                float *nt = (float *)realloc(o->tmp, (size_t)sz * sizeof(float));
                if (!nt) { fprintf(stderr, "quanta[ERROR]: Muon scratch 分配失败（sz=%d），跳过该参数的正交化\\n", sz); continue; }
                o->tmp = nt; o->tmpcap = sz;
            }""", "muon realloc guard")

io.open(F, "w", encoding="utf-8").write(s)
io.open(G, "w", encoding="utf-8").write(g)
print("B2 写入完成；MISS=%d" % bad)
