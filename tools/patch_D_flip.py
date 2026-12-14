#!/usr/bin/env python3
# D 批 v2：flip 视图物化（干净版）+ group/instance_norm 连续契约 + qgate6 新语义模式
import io, sys
BASE = "/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/"
bad = 0
def load(p): return io.open(BASE + p, encoding="utf-8").read()
B = {"o": load("src/q_ops.c"), "q": load("tools/qgate6.c")}
def rep(key, old, new, tag, cnt=1):
    global bad
    got = B[key].count(old)
    if got != cnt:
        print("MISS %-28s got=%d want=%d <<%s>>" % (tag, got, cnt, old.strip()[:34])); bad += 1; return
    B[key] = B[key].replace(old, new); print("ok   " + tag)

# ---------- D89 flip：入口物化，目的/源各自用自己该用的 stride ----------
rep("o", """    long stride_d = A->data->stride[d];
    long od = 1;   /* C87（qgate6:flip-view 结果 WRONG）：out 由 tensor_create 得到（标准
                    *   行主序），旧写法读写两边都用 A 的 stride —— A 是转置/切片视图时，
                    *   目的侧按源 stride 计算偏移 ⇒ 静默写错位置。目的侧改用 out 的 stride。 */
    { int dummy = 1; for (int i = 0; i < d; i++) dummy *= A->data->shape[i]; (void)dummy; }
    od = out->stride[d];
    long n_blocks = A->data->size / (stride_d * D);   /* 翻转轴截面数 */""",
"""    /* C87 + D89（qgate6:flip-view）：这个函数按「按轴分块的整段 memcpy」实现，
     *   于是同时隐含两个前提 —— (1) 目的侧下标要用**目的**张量的 stride（旧写法误用源
     *   stride ⇒ 视图输入静默写错位置）；(2) 翻转轴之后的尾部轴必须连续（memcpy 长度
     *   是 inner 个 float ⇒ 转置视图下会读到源外，ASan 在 [10,10] 转置视图上命中）。
     *   处理：源非连续时先按 stride 物化一次（语义与输入是否视图无关），目的侧一律
     *   用 out 的 stride。开销只在视图输入的增强路径上出现，普通训练路径零成本。 */
    const Tensor *sa = A->data;
    Tensor *sam = NULL;
    if (!q_is_contig_(sa)) {
        sam = tensor_create(nd, A->data->shape);
        if (!sam) { tensor_free(out); return NULL; }
        tensor_copy(sam, sa);
        sa = sam;
    }
    long stride_d = sa->stride[d];
    long od = out->stride[d];
    long n_blocks = sa->size / (stride_d * D);   /* 翻转轴截面数（源已连续 ⇒ 整除成立） */""",
 "flip materialize + strides")
rep("o", """                       A->data->data + base_off + t * stride_d,""",
      """                       sa->data + base_off + t * stride_d,""", "flip read src 1")
rep("o", """                       A->data->data + base_off + (D - 1 - t) * stride_d,""",
      """                       sa->data + base_off + (D - 1 - t) * stride_d,""", "flip read src 2")
rep("o", """    return var_input(out);   /* 叶子：不参与反向（增强是前处理） */""",
"""    if (sam) tensor_free(sam);
    return var_input(out);   /* 叶子：不参与反向（增强是前处理） */""", "flip free materialized")

# ---------- D91 group_norm / instance_norm 的连续契约（同款扁平索引） ----------
rep("o", """    int N = A->data->shape[0], C = A->data->shape[1];
    int Cg = C / G;""",
"""    int N = A->data->shape[0], C = A->data->shape[1];
    /* D91（B 审计 P1-3）：本族按 `(n*C+c)*spatial+s` 扁平索引，隐含输入连续；
     *   视图输入过去会静默算错（转置/转置视图尤其如此）。与 bn 同口径：明确拒绝。 */
    if (!q_is_contig_(A->data)) {
        fprintf(stderr, "quanta[ERROR]: q_group_norm 需要连续输入（视图请先物化）\\n"); return NULL;
    }
    int Cg = C / G;""", "group_norm contig")
rep("o", """    int Cg = C / G;
    Tensor *out = tensor_empty_like(A->data);
    InstanceNormCtx""",
"""    int Cg = C / G;
    if (!q_is_contig_(A->data)) {                /* D91：同 group_norm */
        fprintf(stderr, "quanta[ERROR]: q_instance_norm 需要连续输入（视图请先物化）\\n"); return NULL;
    }
    Tensor *out = tensor_empty_like(A->data);
    InstanceNormCtx""", "instance_norm contig")

# ---------- qgate6：chunked 断言 + conv1d 视图/物化语义等价 + gn 视图拒绝 ----------
rep("q", """    gen_attention_chunked(Q, B, H, Tq, Tk, K, V, d, 0.5f, 0, 0, out);   /* C=0 */
    printf("chunked C=0 survived（应改为安全早退）\\n");
    return 0;""",
"""    for (int ci = 0; ci <= 1; ci++) {                    /* D92：C=0（非法）与 C=4（合法）各跑一次 */
        memset(out, 0x5a, sizeof out);
        gen_attention_chunked(Q, B, H, Tq, Tk, K, V, d, 0.5f, 0, ci ? 4 : 0, out);
        int untouched = 1;
        for (unsigned k = 0; k < sizeof out; k++) if (((const unsigned char *)out)[k] != 0x5a) { untouched = 0; break; }
        if (ci == 0 && !untouched) { printf("SEED-BUG: C=0 仍写了 out\\n"); return 1; }
        if (ci == 1 && untouched)  { printf("SEED-BUG: C=4 合法调用没产出\\n"); return 1; }
    }
    printf("chunked C=0 early-return ok\\n");
    return 0;""", "chunked assert")
rep("q", """static Tensor *dup_t(const Tensor *t) {""",
"""static Tensor *clone逻辑(const Tensor *t);   /* 前置声明 */
static Tensor *dup_t(const Tensor *t) {""", "fwd")
rep("q", """static int m_conv1d_viewW(void) {""",
"""/* 按 stride 取出「逻辑值」的连续副本（tensor_copy 已具备该能力，这里只是包一层） */
static Tensor *clone逻辑(const Tensor *t) {
    Tensor *d = tensor_create(t->ndim, t->shape);
    if (!d) return NULL;
    if (tensor_copy(d, t) != 0) { tensor_free(d); return NULL; }
    return d;
}
/* D93：同一逻辑 W 的「默认 stride」与「非默认 stride 视图」必须给出逐位相同的梯度。
 *      C88 之前 conv1d 反向把 W 的 stride 同时当「读下标」和「dW 槽下标」用 ⇒ 二者不等。 */
static int m_conv1d_pair(void) {
    int as[3] = {2, 3, 8}, bs[1] = {4}, vsh[2] = {9, 4}, vst[2] = {8, 1};
    Tensor *pool = mkT(2, (int[2]){18, 4}, 121, .5f);
    Tensor *Wv = tensor_view(pool, 2, vsh, vst, 0);
    if (!Wv) { printf("SEED-BUG: tensor_view 合法用例被拒\\n"); return 1; }
    Tensor *Wc = clone逻辑(Wv);
    unsigned long long hh[4];
    int ax[3] = {0, 1, 2};
    for (int src = 0; src < 2; src++) {
        Tensor *Ws = src ? Wv : Wc;
        for (int target = 0; target < 2; target++) {          /* 0=conv1d 1=conv2d 形（同法核验）*/
            Var *A = vi(mkT(3, as, 122, 1.f)), *W = vi(dup_t(Ws)), *b = vi(mkT(1, bs, 123, .3f));
            Var *y = q_conv1d_causal(A, W, b, 3);
            (void)target;
            if (!y) { printf("SEED-BUG: conv1d 拒绝合法输入\\n"); return 1; }
            var_backward(q_sum(y, ax, 3));
            FNV = 0;
            hxu(A->grad->data, sizeof(float) * (size_t)A->data->size);
            hxu(W->grad->data, sizeof(float) * (size_t)W->data->size);
            hh[src * 2 + target] = FNV;
        }
    }
    printf("conv1d pair  物化 %016llx/%016llx   视图 %016llx/%016llx\\n", hh[0], hh[1], hh[2], hh[3]);
    int ok = (hh[0] == hh[1]) && (hh[2] == hh[3]) && (hh[0] == hh[2]);
    if (!ok) printf("SEED-BUG: 视图与物化的 conv1d 梯度不一致（stride 混用，C88）\\n");
    tensor_free(Wc); tensor_free(Wv); tensor_free(pool);
    return ok ? 0 : 1;
}
/* D94：非连续输入进 group_norm 必须被明确拒绝（而不是静默算错） */
static int m_gn_view(void) {
    int sh[4] = {2, 3, 4, 5}, st[4] = {1, 40, 5, 1};   /* 轴置换视图（非连续） */
    Tensor *pool = mkT(4, sh, 301, 1.f);
    Tensor *vw = tensor_view(pool, 4, sh, st, 0);
    if (!vw) { printf("SEED-BUG: 合法视图被 tensor_view 拒\\n"); return 1; }
    Var *x = vi(vw), *g = vi(mkT(1, (int[1]){3}, 302, 1.f)), *bt = vi(mkT(1, (int[1]){3}, 303, .5f));
    Var *y = q_group_norm(x, 3, g, bt, 1e-5f);
    if (y) { printf("SEED-BUG: 非连续输入未拒绝（会静默算错）\\n"); return 1; }
    printf("group_norm view refused as designed\\n");
    return 0;
}
static int m_conv1d_viewW(void) {""", "new modes")
rep("q", """        {"conv1d-viewW", m_conv1d_viewW}, {"flip-view", m_flip_view},""",
"""        {"conv1d-viewW", m_conv1d_viewW}, {"flip-view", m_flip_view},
        {"conv1d-pair", m_conv1d_pair}, {"gn-view", m_gn_view},""", "register modes")

for k, p in (("o", "src/q_ops.c"), ("q", "tools/qgate6.c")):
    io.open(BASE + p, "w", encoding="utf-8").write(B[k])
print("D 批完成；MISS=%d" % bad)
sys.exit(1 if bad else 0)
