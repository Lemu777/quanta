#!/usr/bin/env python3
# B 批：q_ops.c 公开算子闸门 + OP_WHERE/OP_SQUARE_DIFF 广播反向竞争重写
# 证据：tools/qgate6.c 的 concat-bad-dim / mean-axes / onehot-overflow / where-bcast /
#       sqdiff-bcast / fa-kvn / cross-dim8 / cumsum-neg（ASan 实证）
import io, sys
F = "/workspace/3ae6a6d1-104a-4823-a4be-2b1f812b9633/work/quanta/src/q_ops.c"
F = "/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/src/q_ops.c"
H = "/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/include/q_autograd.h"
s = io.open(F, encoding="utf-8").read(); orig = s
n_fail = 0
def rep(old, new, tag, cnt=1):
    global s, n_fail
    got = s.count(old)
    if got != cnt:
        print("MISS %-28s count=%d (expect %d)" % (tag, got, cnt)); n_fail += 1; return
    s = s.replace(old, new); print("ok   " + tag)

# ---------- B1 归约族 axes 校验（q_sum / q_mean） ----------
rep('''    Tensor *C = tensor_sum_axes(A->data, axes, naxes);
    SumCtx *c = (SumCtx *)calloc(1, sizeof(SumCtx));''',
'''    if (q_axes_bad_(A->data, axes, naxes, __func__)) return NULL;      /* B64 */
    Tensor *C = tensor_sum_axes(A->data, axes, naxes);
    if (!C) return NULL;                                               /* B64：此前 NULL 直接进 var_node */
    SumCtx *c = (SumCtx *)calloc(1, sizeof(SumCtx));''', "q_sum axes/null")
rep('''    Tensor *C = tensor_sum_axes(A->data, axes, naxes);
    long rn = 1; for (int i = 0; i < naxes; i++) rn *= A->data->shape[axes[i]];
    float inv = 1.0f / (float)rn;''',
'''    if (q_axes_bad_(A->data, axes, naxes, __func__)) return NULL;      /* B64（qgate6:mean-axes ASan 读越界） */
    Tensor *C = tensor_sum_axes(A->data, axes, naxes);
    if (!C) return NULL;
    long rn = 1; for (int i = 0; i < naxes; i++) rn *= A->data->shape[axes[i]];
    if (rn <= 0) rn = 1;
    float inv = 1.0f / (float)rn;''', "q_mean axes/null")

# 新增闸门 helper（放在 check_dim_ 之后）
rep('''/* 通用：NULL/零 size/非法 ndim；返回 0 表示调用方应安全退出 */
static int gate_tensor_(const char *fn, const Var *A) {''',
'''/* B64：归约轴数组的合法域谓词（axes 非空 + naxes 在 [0,Q_MAX_DIM] + 每轴在 [0,ndim)） */
static int q_axes_bad_(const Tensor *A, const int *axes, int naxes, const char *fn) {
    if (!A || naxes < 0 || naxes > Q_MAX_DIM || (naxes > 0 && !axes)) {
        fprintf(stderr, "quanta[ERROR]: %s axes 非法（naxes=%d）\\n", fn, naxes); return 1;
    }
    for (int i = 0; i < naxes; i++)
        if (axes[i] < 0 || axes[i] >= A->ndim) {
            fprintf(stderr, "quanta[ERROR]: %s axes[%d]=%d 越界（ndim=%d）\\n", fn, i, axes[i], A->ndim);
            return 1;
        }
    return 0;
}
/* 通用：NULL/零 size/非法 ndim；返回 0 表示调用方应安全退出 */
static int gate_tensor_(const char *fn, const Var *A) {''', "q_axes_bad_ helper")

# ---------- B2 q_reshape NULL ----------
rep('''Var *q_reshape(const Var *A, int ndim, const int *shape) {
    Tensor *C = tensor_reshape(A->data, ndim, shape);
    ReshapeCtx *c = (ReshapeCtx *)calloc(1, sizeof(ReshapeCtx));''',
'''Var *q_reshape(const Var *A, int ndim, const int *shape) {
    if (!A || !A->data) return NULL;
    Tensor *C = tensor_reshape(A->data, ndim, shape);
    if (!C) return NULL;                                    /* B62：reshape 拒绝后曾把 NULL 塞进图 */
    ReshapeCtx *c = (ReshapeCtx *)calloc(1, sizeof(ReshapeCtx));''', "q_reshape null")

# ---------- B3 q_concat 闸门 ----------
rep('''Var *q_concat(Var **list, int n, int dim) {
    int nd = list[0]->data->ndim;
    int sh[Q_MAX_DIM];
    for (int i = 0; i < nd; i++) sh[i] = list[0]->data->shape[i];
    int *lens = (int *)calloc(1, sizeof(int) * n);''',
'''Var *q_concat(Var **list, int n, int dim) {
    /* B65（qgate6:concat-bad-dim，ASan 栈越界写）：v8 F11 的「一处覆盖全族」闸门漏了
     * concat —— 未校验 dim 就 `sh[dim]=total` 写栈数组，n<=0 时 calloc 造非法对象。 */
    if (!list || n < 1) { fprintf(stderr, "quanta[ERROR]: q_concat n=%d 非法\\n", n); return NULL; }
    if (!gate_tensor_("q_concat", list[0])) return NULL;
    int nd = list[0]->data->ndim;
    int d0 = check_dim_("q_concat", list[0]->data, dim, 0);
    if (d0 < 0) return NULL;
    dim = d0;
    for (int k = 0; k < n; k++)
        if (!list[k] || !list[k]->data || list[k]->data->ndim != nd) {
            fprintf(stderr, "quanta[ERROR]: q_concat 第 %d 项为空或 ndim 不一致\\n", k); return NULL;
        }
    int sh[Q_MAX_DIM];
    for (int i = 0; i < nd; i++) sh[i] = list[0]->data->shape[i];
    int *lens = (int *)calloc((size_t)n, sizeof(int));
    if (!lens) return NULL;''', "q_concat gates")

# ---------- B4 cumsum/cumprod：ctx 存归一化后的 dim ----------
rep('''    CumsumCtx *c = (CumsumCtx *)calloc(1, sizeof(CumsumCtx));
    c->dim = dim;
    int nd = A->data->ndim;
    dim = d0;''',
'''    CumsumCtx *c = (CumsumCtx *)calloc(1, sizeof(CumsumCtx));
    c->dim = d0;                    /* B66（qgate6:cumsum-neg ASan 堆越界写）：曾存**未归一化**的
                                     *   dim，正向用完 d0 就丢，反向拿 shape[-1]（=ndim 字段）
                                     *   当 D → 前向全对、只有 var_backward 越界。 */
    int nd = A->data->ndim;
    dim = d0;''', "cumsum ctx dim")

# ---------- B5 one_hot / tile / gather：乘积溢出 + NULL ----------
rep('''    if (n <= 0 || depth <= 0 || !indices) return NULL;   /* v8：负维曾造 size 负数 → arena 巨计 */
    int sh[2] = {n, depth};
    Tensor *out = tensor_zeros(2, sh);''',
'''    if (n <= 0 || depth <= 0 || !indices) return NULL;   /* v8：负维曾造 size 负数 → arena 巨计 */
    if ((long long)n * depth > INT_MAX) {                 /* B67（qgate6:onehot-overflow：ASan 巨量分配） */
        fprintf(stderr, "quanta[ERROR]: q_one_hot n*depth=%lld 超 int 元素上限\\n", (long long)n * depth);
        return NULL;
    }
    int sh[2] = {n, depth};
    Tensor *out = tensor_zeros(2, sh);
    if (!out) return NULL;''', "one_hot overflow")
rep('''    out_shape[dim] *= reps;
    Tensor *out = tensor_create(nd, out_shape);''',
'''    if ((long long)out_shape[dim] * reps > INT_MAX) {     /* B67：tile 后元素数溢出 */
        fprintf(stderr, "quanta[ERROR]: q_tile 结果元素数 %d*%d 超 int 上限\\n", out_shape[dim], reps);
        return NULL;
    }
    out_shape[dim] *= reps;
    Tensor *out = tensor_create(nd, out_shape);
    if (!out) return NULL;''', "tile overflow/null")

# ---------- B6 batchnorm / fused_bn：裸指针长度契约 ----------
rep('''Var *q_batchnorm1d(const Var *A, Var *gamma, Var *beta,
                   Tensor *running_mean, Tensor *running_var,
                   int training, float momentum, float eps) {''',
'''int q_is_contig_(const Tensor *t) {                       /* B68：扁平索引前的连续性判据 */
    if (!t) return 0;
    int std = 1;
    for (int d = t->ndim - 1; d >= 0; d--)
        if (t->stride[d] != std) return 0; else std *= t->shape[d];
    return 1;
}
Var *q_batchnorm1d(const Var *A, Var *gamma, Var *beta,
                   Tensor *running_mean, Tensor *running_var,
                   int training, float momentum, float eps) {''', "q_is_contig_ helper")
rep('''    for (int ch = 0; ch < C; ch++) {''',
'''    /* B69（qgate6:bn-runstats 逻辑 FAIL）：running_mean/var/gamma/beta 是裸 Tensor*/指针，
     *   长度契约此前只在头文件对「标准化」族写了（H6），本函数长度不足会**越界写调用方张量**。 */
    if ((!training && (!running_mean || !running_var)) ||
        (running_mean && running_mean->size < C) || (running_var && running_var->size < C) ||
        (gamma && gamma->data->size < C) || (beta && beta->data->size < C)) {
        fprintf(stderr, "quanta[ERROR]: q_batchnorm1d 仿射/统计量长度须 >= C=%d\\n", C);
        return NULL;
    }
    for (int ch = 0; ch < C; ch++) {''', "bn length contract")

# ---------- B6b q_cumprod：完全缺闸门 + 同款 ctx dim 未归一化 ----------
rep("""Var *q_cumprod(const Var *A, int dim) {
    Tensor *out = tensor_empty_like(A->data);
    CumsumCtx *c = (CumsumCtx *)calloc(1, sizeof(CumsumCtx));
    c->dim = dim;
    int nd = A->data->ndim;
    if (dim < 0) dim += nd;""",
"""Var *q_cumprod(const Var *A, int dim) {
    if (!gate_tensor_("q_cumprod", A)) return NULL;                /* B72：与 q_cumsum 同族的闸门此前整个缺失 */
    int d0 = check_dim_("q_cumprod", A->data, dim, 0);
    if (d0 < 0) return NULL;
    Tensor *out = tensor_empty_like(A->data);
    CumsumCtx *c = (CumsumCtx *)calloc(1, sizeof(CumsumCtx));
    c->dim = d0;                                                   /* B66 同款：存归一化后的轴 */
    int nd = A->data->ndim;
    dim = d0;""", "q_cumprod gates+ctx dim")

# ---------- B7 cross-section 族 13 处 dim 上界 ----------
rep('''    if (dim < 0) dim += nd;''',
'''    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) {                 /* B70（qgate6:cross-dim8 ASan 堆越界写）：
                                                 *   归一化后无上界 → ndim=8 时读 shape[8]，
                                                 *   那里是 stride[0]，D 变成合法大数。 */
        fprintf(stderr, "quanta[ERROR]: %s dim 越界（nd=%d）\\n", __func__, nd); return NULL; }''',
    "cross-section dim upper bound", 13)

io.open(F, "w", encoding="utf-8").write(s)
# WhereCtx 定义
hs = io.open(H, encoding="utf-8").read()
if "WhereCtx" not in hs:
    hs = hs.replace("typedef struct { int perm[Q_MAX_DIM], inv[Q_MAX_DIM], ndim; } TransposeCtx;",
"""typedef struct { int perm[Q_MAX_DIM], inv[Q_MAX_DIM], ndim; } TransposeCtx;
/* B71：q_where 的三输入广播形状（反向需要它才能走「独占填充 + 定序归约」范式） */
typedef struct { int sc[Q_MAX_DIM], nc, sa[Q_MAX_DIM], na, sb[Q_MAX_DIM], nb, so[Q_MAX_DIM], no; } WhereCtx;""")
    io.open(H, "w", encoding="utf-8").write(hs); print("ok   WhereCtx typedef")
print("B批写入完成；MISS=%d" % n_fail)
if n_fail: sys.exit(1)
