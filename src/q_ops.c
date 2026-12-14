#include "q_ops.h"
#include "q_gemm.h"
#include "q_cpuinfo.h"
#ifdef _OPENMP
#  include <omp.h>
#endif
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>   /* INT_MAX：元素数溢出闸门（B67）用 */
#include <stdio.h>

/* ===================== 工具 ===================== */

/* 张量是否标准行主序连续（视图/转置为否） */
Var *q_contig_node(const Var *A);   /* D12：视图→逻辑序连续副本（定义在闸门区） */

static int tensor_is_contig(const Tensor *t) {
    int stds[Q_MAX_DIM];
    tensor_compute_strides(t->ndim, t->shape, stds);
    for (int i = 0; i < t->ndim; i++)
        if (t->stride[i] != stds[i]) return 0;
    return 1;
}


/* softmax 类算子要求连续输入（按线性偏移取行）→ 非连续时先物化连续副本 */
static const Tensor *softmax_ensure_contig(const Tensor *A, Tensor **tmp) {
    *tmp = NULL;
    if (tensor_is_contig(A)) return A;
    *tmp = tensor_create(A->ndim, A->shape);
    tensor_copy(*tmp, A);
    return *tmp;
}

void ensure_grad(Var *v) {
    if (!v->grad) v->grad = tensor_create(v->data->ndim, v->data->shape);
}

void tensor_add_inplace(Tensor *dst, const Tensor *src) {
    int n = dst->size < src->size ? dst->size : src->size;
    #pragma omp parallel for schedule(static, 4096)
    for (int i = 0; i < n; i++) dst->data[i] += src->data[i];
}

void tensor_matmul_ex(const Tensor *A, const Tensor *B, int transA, int transB, Tensor *C) {
    /* 派发到高性能 SGEMM（分块 + AVX2/FMA + OpenMP）；非连续 C 自动回退朴素实现。 */
    q_gemm(A, transA, B, transB, 1.0f, 0.0f, C);
}

/* 把 cidx（长度 cndim）按右对齐映射到源形状 ss（长度 sndim）的下标（广播维取 0） */
static void map_bcast(const int *cidx, int cndim, const int *ss, int sndim, int *out) {
    int off = cndim - sndim;
    for (int i = 0; i < sndim; i++) {
        int ci = cidx[off + i];
        out[i] = (ss[i] == 1) ? 0 : ci;
    }
}

/* 把 grad（可能更小/广播）扩展到 target 形状（沿缩减维复制） */
Tensor *tensor_expand_like(const Tensor *grad, const int *target, int ndim) {
    Tensor *out = tensor_create(ndim, (int *)target);
    int idx[Q_MAX_DIM];
    long total = (long)out->size;
    for (long lin = 0; lin < total; lin++) {
        tensor_decomp(out, lin, idx);
        int gidx[Q_MAX_DIM];
        map_bcast(idx, out->ndim, grad->shape, grad->ndim, gidx);
        int off = 0;
        for (int i = 0; i < grad->ndim; i++) off += gidx[i] * grad->stride[i];
        out->data[lin] = grad->data[off];
    }
    return out;
}

/* ===================== 二元广播算子 ===================== */

/* v8(F8) 的 NaN 传播语义：与 torch.maximum / torch.minimum 一致
 * （IEEE-754-2019 maxNum 的反面：NaN 参与即传播，不静默跳过）。
 * v9(B1)：这两个函数是该语义在**全库唯一的定义点**——此前它被抄进 5 个循环体，
 * 只同步了 2 处，造成「广播形态不同 → NaN 语义不同」的静默错值。 */
static inline float q_nanmax_f(float a, float b) {
    return (isnan(a) || isnan(b)) ? (float)NAN : (a > b ? a : b);
}
static inline float q_nanmin_f(float a, float b) {
    return (isnan(a) || isnan(b)) ? (float)NAN : (a < b ? a : b);
}

static Var *binary_fwd(const Var *A, const Var *B, OpKind op) {
    if (!A || !A->data || !B || !B->data) return NULL;
    int so[Q_MAX_DIM], no;
    if (!broadcast_shapes(A->data->shape, A->data->ndim, B->data->shape, B->data->ndim, so, &no))
        return NULL;
    Tensor *C = tensor_create(no, so);
    if (!C) return NULL;
    long total = (long)C->size;

    const int a_nd = A->data->ndim, b_nd = B->data->ndim, c_nd = C->ndim;
    const int *a_shape = A->data->shape, *b_shape = B->data->shape;
    const int *a_stride = A->data->stride, *b_stride = B->data->stride;
    const float *a_ptr = A->data->data, *b_ptr = B->data->data;

    /* ===================================================================
     * v9(B1) 结构归约：数值语义的唯一定义点 + 4 个索引骨架
     *
     * 历史教训：本函数曾把同一套语义抄成 5 份（同形 / 标量 / 行广播 / 列广播 /
     * 通用），每次改语义都要靠人肉同步 5 处。v8(F8) 给 maximum/minimum 加 NaN
     * 传播时只同步了 2 处 ⇒ 实测：
     *     q_maximum(A, 标量)  → NaN 被吞，返回有限值
     *     q_maximum(A, A)     → NaN 正确传播
     * 同一个算子、同一份输入，仅仅因为广播形态不同就给出两套语义 —— 这正是
     * 本库最怕的「静默错值」。（前三次同类事故：S1/B66、S113、E95/M101。）
     *
     * 归约：语义只在 Q_BINOP_DISPATCH 里出现一次；下面 4 个骨架只描述
     * 「怎么取下标」，不碰数值。附带收益：op 分派提到循环外，循环体内无分支，
     * 比原来每元素一次 switch 更快。
     * =================================================================== */

    /* 语义唯一定义点：EMIT 是「用 va/vb 写结果」的语句宏（由骨架提供）。 */
#define Q_BINOP_DISPATCH(EMIT)                                                          \
    switch (op) {                                                                       \
        case OP_ADD:     EMIT(va + vb);            break;                               \
        case OP_MUL:     EMIT(va * vb);            break;                               \
        case OP_SUB:     EMIT(va - vb);            break;                               \
        case OP_DIV:     EMIT(va / vb);            break;   /* S113：除零给 ±inf、0/0 给 NaN（IEEE 与 torch 口径）。
                                                               旧写法一律 0.0f：既掩盖真实的 inf，又把 NaN 分子整个擦掉
                                                               （下游再也看不到任何信号）。 */ \
        case OP_MAXIMUM: EMIT(q_nanmax_f(va, vb)); break;   /* v8(F8)：torch.maximum 的 NaN 传播语义 */ \
        case OP_MINIMUM: EMIT(q_nanmin_f(va, vb)); break;   /* v8(F8)：torch.minimum 的 NaN 传播语义 */ \
        default:         EMIT(((void)va, (void)vb, 0.0f)); break;                     \
    }

    {
        const int cN = C->ndim;
        int contig = 1;
        for (int d = 0, std = 1; d < cN; d++) { if (C->stride[cN-1-d] != std) { contig = 0; break; } std *= C->shape[cN-1-d]; }
        int a_contig = 1, b_contig = 1;
        for (int d = 0, std = 1; d < a_nd; d++) { if (A->data->stride[a_nd-1-d] != std) { a_contig = 0; break; } std *= a_shape[a_nd-1-d]; }
        for (int d = 0, std = 1; d < b_nd; d++) { if (B->data->stride[b_nd-1-d] != std) { b_contig = 0; break; } std *= b_shape[b_nd-1-d]; }

        /* 骨架 1：三者同形且**都连续** → 扁平循环（绝大多数逐元素算子走这里）。
         * ⚠ 连续性是必要条件：非连续（视图）输入若也走扁平下标，会按存储序而非
         *   逻辑序配对 —— 那正是 D12 记录的那类错值。不连续则落到骨架 4（stride 感知）。 */
        if (contig && a_contig && b_contig && a_nd == b_nd && a_nd == cN) {
            int same = 1;
            for (int d = 0; d < a_nd; d++) if (a_shape[d] != b_shape[d]) { same = 0; break; }
            if (same) {
                float *cdp = C->data;
#define Q_SKEL_SAME(EXPR) do {                                                     \
    const float *ad_ = a_ptr, *bd_ = b_ptr;                                        \
    _Pragma("omp parallel for schedule(static, 4096)")                              \
    for (long i = 0; i < total; i++) { float va = ad_[i], vb = bd_[i]; cdp[i] = (EXPR); } \
} while (0)
                Q_BINOP_DISPATCH(Q_SKEL_SAME)
#undef Q_SKEL_SAME
                goto elem_ctx;
            }
        }

        /* 骨架 2/3/4 的公共前提：C 为二维 [N,K]、A 与 C 同形且三者连续。
         * 覆盖 99% 实际用法的广播形态（bias-add、LayerNorm 仿射、逐样本缩放）。 */
        if (contig && a_contig && b_contig && cN == 2 && a_nd == 2 &&
            a_shape[0] == C->shape[0] && a_shape[1] == C->shape[1]) {
            const long N = C->shape[0], K = C->shape[1];
            const float *ap = a_ptr;
            float *cp = C->data;

            /* 骨架 2：标量广播 [N,K] ⊕ [1] */
            if (B->data->size == 1) {
                const float vb0 = b_ptr[0];
#define Q_SKEL_SCALAR(EXPR) do {                                                   \
    _Pragma("omp parallel for schedule(static, 4096)")                              \
    for (long i = 0; i < total; i++) { float va = ap[i], vb = vb0; cp[i] = (EXPR); } \
} while (0)
                Q_BINOP_DISPATCH(Q_SKEL_SCALAR)
#undef Q_SKEL_SCALAR
                goto elem_ctx;
            }
            /* 骨架 3：行广播 [N,K] ⊕ [1,K]（bias-add / LayerNorm 仿射） */
            if (b_nd == 2 && b_shape[0] == 1 && b_shape[1] == K) {
                const float *bp = b_ptr;
#define Q_SKEL_ROW(EXPR) do {                                                      \
    _Pragma("omp parallel for schedule(static, 64)")                                \
    for (long i = 0; i < N; i++) {                                                  \
        const float *ar_ = ap + i * K; float *cr_ = cp + i * K;                     \
        for (long j = 0; j < K; j++) { float va = ar_[j], vb = bp[j]; cr_[j] = (EXPR); } \
    }                                                                               \
} while (0)
                Q_BINOP_DISPATCH(Q_SKEL_ROW)
#undef Q_SKEL_ROW
                goto elem_ctx;
            }
            /* 骨架 4：列广播 [N,K] ⊕ [N,1]（逐样本缩放） */
            if (b_nd == 2 && b_shape[0] == N && b_shape[1] == 1) {
                const float *bp = b_ptr;
#define Q_SKEL_COL(EXPR) do {                                                      \
    _Pragma("omp parallel for schedule(static, 64)")                                \
    for (long i = 0; i < N; i++) {                                                  \
        const float *ar_ = ap + i * K; float *cr_ = cp + i * K; float vb = bp[i];    \
        for (long j = 0; j < K; j++) { float va = ar_[j]; cr_[j] = (EXPR); }         \
    }                                                                               \
} while (0)
                Q_BINOP_DISPATCH(Q_SKEL_COL)
#undef Q_SKEL_COL
                goto elem_ctx;
            }
        }
    }

    /* 骨架 5：通用广播（stride 感知）。
     * ⚠ 线程安全纪律（v7 修复的数据竞争）：任何被 callee 通过指针写入的缓冲
     *   （tensor_decomp / map_bcast 的 out 参数）**必须声明在循环体内**。
     *   在 parallel for 区域「外层作用域」声明的变量按 OpenMP 默认属性是 shared，
     *   一旦按地址传出并被写，就是数据竞争 —— 症状不是崩溃而是**结果随机出错**。
     *   历史事故：本函数曾把 cidx/ca/cb 留在循环外，导致 eval 前向在多线程下
     *   最大偏差达 6.7（test_determinism 复现），单线程不可见。 */
#define Q_SKEL_GEN(EXPR) do {                                                      \
    _Pragma("omp parallel for schedule(static, 4096)")                              \
    for (long lin = 0; lin < total; lin++) {                                        \
        int cidx[Q_MAX_DIM], ca[Q_MAX_DIM], cb[Q_MAX_DIM];   /* 线程私有：见上方纪律 */ \
        tensor_decomp(C, lin, cidx);                                                \
        map_bcast(cidx, c_nd, a_shape, a_nd, ca);                                   \
        map_bcast(cidx, c_nd, b_shape, b_nd, cb);                                   \
        int oa = 0, ob = 0;                                                         \
        for (int d = 0; d < a_nd; d++) oa += ca[d] * a_stride[d];                    \
        for (int d = 0; d < b_nd; d++) ob += cb[d] * b_stride[d];                    \
        float va = a_ptr[oa], vb = b_ptr[ob];                                        \
        C->data[lin] = (EXPR);                                                      \
    }                                                                               \
} while (0)
    Q_BINOP_DISPATCH(Q_SKEL_GEN)
#undef Q_SKEL_GEN
#undef Q_BINOP_DISPATCH
elem_ctx:
    ElemCtx *c = (ElemCtx *)calloc(1, sizeof(ElemCtx));
    memcpy(c->sa, A->data->shape, sizeof(int) * A->data->ndim); c->na = A->data->ndim;
    memcpy(c->sb, B->data->shape, sizeof(int) * B->data->ndim); c->nb = B->data->ndim;
    memcpy(c->so, so, sizeof(int) * no); c->no = no;
    Var *prev[2] = {(Var *)A, (Var *)B};
    return var_node(C, op, c, prev, 2);
}

/* ---------------------------------------------------------------
 * q_matmul_t：带转置标志的矩阵乘  C = op_A(A) @ op_B(B)
 *   tA/tB ∈ {0,1}；A/B 传物理形状。v6 只有 q_matmul（等价 tA=tB=0），
 *   想要 A@Wᵀ 只能先 q_transpose 物化再乘 —— 一旦写错顺序就是
 *   「形状看着合法、语义早已越界」的静默错误（v7 已用 q_gemm 契约闸门拦住）。
 *   现在直接用本接口表达，并在入口做完整形状校验。
 * --------------------------------------------------------------- */
Var *q_matmul_t(const Var *A, const Var *B, int tA, int tB) {
    if (!A || !A->data || !B || !B->data) return NULL;
    if (A->data->ndim != 2 || B->data->ndim != 2) {
        fprintf(stderr, "quanta[ERROR]: q_matmul_t 需要 2 维输入（A=%d B=%d 维）\n",
                A->data->ndim, B->data->ndim);
        return NULL;
    }
    int m = tA ? A->data->shape[1] : A->data->shape[0];
    int k = tA ? A->data->shape[0] : A->data->shape[1];
    int kb = tB ? B->data->shape[1] : B->data->shape[0];
    int nn = tB ? B->data->shape[0] : B->data->shape[1];
    if (k != kb) {
        fprintf(stderr, "quanta[ERROR]: q_matmul_t 内维不匹配：op_A(A)[%d,%d] · op_B(B)[%d,%d]"
                        "（A{%d,%d} tA=%d / B{%d,%d} tB=%d，需要 op_A 列数 == op_B 行数）\n",
                m, k, kb, nn, A->data->shape[0], A->data->shape[1], tA,
                B->data->shape[0], B->data->shape[1], tB);
        return NULL;
    }
    Tensor *C = tensor_create(2, (int[2]){m, nn});
    tensor_matmul_ex(A->data, B->data, tA, tB, C);
    MatmulCtx *c = (MatmulCtx *)calloc(1, sizeof(MatmulCtx));
    c->m = m; c->k = k; c->n = nn; c->tA = tA; c->tB = tB;
    Var *prev[2] = {(Var *)A, (Var *)B};
    return var_node(C, (tA || tB) ? OP_MATMUL_T : OP_MATMUL, c, prev, 2);
}

static int q_axes_bad_(const Tensor *A, const int *axes, int naxes, const char *fn);   /* 前向：定义在闸门区 */

Var *q_add(const Var *A, const Var *B) { return binary_fwd(A, B, OP_ADD); }
Var *q_mul(const Var *A, const Var *B) { return binary_fwd(A, B, OP_MUL); }
Var *q_sub(const Var *A, const Var *B) { return binary_fwd(A, B, OP_SUB); }

/* ===================== 矩阵乘 ===================== */

Var *q_matmul(const Var *A, const Var *B) {
    if (!A || !A->data || !B || !B->data) return NULL;
    if (A->data->ndim != 2 || B->data->ndim != 2) {
        fprintf(stderr, "quanta[ERROR]: q_matmul 需要 2 维输入（A=%d B=%d 维）；"
                        "批量矩阵乘请先 q_reshape 展平为 [N,K]\n",
                A->data->ndim, B->data->ndim);
        return NULL;
    }
    if (A->data->shape[1] != B->data->shape[0]) {
        fprintf(stderr, "quanta[ERROR]: q_matmul 内维不匹配：A[%d,%d] · B[%d,%d]"
                        "（需要 A 的列数 == B 的行数）\n",
                A->data->shape[0], A->data->shape[1], B->data->shape[0], B->data->shape[1]);
        return NULL;
    }
    int m = A->data->shape[0], k = A->data->shape[1], n = B->data->shape[1];
    int sh[2] = {m, n};
    Tensor *C = tensor_create(2, sh);
    tensor_matmul_ex(A->data, B->data, 0, 0, C);
    MatmulCtx *c = (MatmulCtx *)calloc(1, sizeof(MatmulCtx));
    c->m = m; c->k = k; c->n = n;
    Var *prev[2] = {(Var *)A, (Var *)B};
    return var_node(C, OP_MATMUL, c, prev, 2);
}

/* ===================== 一元 / 激活 ===================== */

Var *q_neg(const Var *A) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图物化（连续时零开销） */
    if (!A || !A->data) return NULL;
    Tensor *C = tensor_empty_like(A->data);
    int n = C->size;
    (void)n;  /* OPENMP=0 时 n 仅用于 pragma 条件，抑制未使用警告 */
    #pragma omp parallel for schedule(static, 4096) if(n > q_device()->small_op_threshold)
    for (int i = 0; i < C->size; i++) C->data[i] = -A->data->data[i];
    Var *prev[1] = {(Var *)A};
    return var_node(C, OP_NEG, NULL, prev, 1);
}

Var *q_transpose(const Var *A, const int *perm) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图先物化（连续时零开销） */
    Tensor *C = tensor_transpose(A->data, perm);
    if (!C) return NULL;   /* perm 非法（防御：内部调用均传合法排列） */
    TransposeCtx *c = (TransposeCtx *)calloc(1, sizeof(TransposeCtx));
    c->ndim = A->data->ndim;
    for (int i = 0; i < c->ndim; i++) { c->perm[i] = perm[i]; c->inv[perm[i]] = i; }
    Var *prev[1] = {(Var *)A};
    return var_node(C, OP_TRANSPOSE, c, prev, 1);
}

Var *q_sum(const Var *A, const int *axes, int naxes) {
    if (!A || !A->data) return NULL;
    if (q_axes_bad_(A->data, axes, naxes, __func__)) return NULL;      /* B64 */
    Tensor *C = tensor_sum_axes(A->data, axes, naxes);
    if (!C) return NULL;                                               /* B64：此前 NULL 直接进 var_node */
    SumCtx *c = (SumCtx *)calloc(1, sizeof(SumCtx));
    memcpy(c->orig_shape, A->data->shape, sizeof(int) * A->data->ndim);
    c->orig_ndim = A->data->ndim;
    c->n = A->data->size; /* 用于 mean */
    c->naxes = naxes > Q_MAX_DIM ? Q_MAX_DIM : naxes;
    for (int i = 0; i < c->naxes; i++) c->axes[i] = axes[i];   /* R203：记录归约轴 */
    Var *prev[1] = {(Var *)A};
    return var_node(C, OP_SUM, c, prev, 1);
}

Var *q_mean(const Var *A, const int *axes, int naxes) {
    if (!A || !A->data) return NULL;
    if (q_axes_bad_(A->data, axes, naxes, __func__)) return NULL;      /* B64（qgate6:mean-axes ASan 读越界） */
    Tensor *C = tensor_sum_axes(A->data, axes, naxes);
    if (!C) return NULL;
    long rn = 1; for (int i = 0; i < naxes; i++) rn *= A->data->shape[axes[i]];
    if (rn <= 0) rn = 1;
    float inv = 1.0f / (float)rn;
    for (int i = 0; i < C->size; i++) C->data[i] *= inv;   /* 前向即求均值 */
    SumCtx *c = (SumCtx *)calloc(1, sizeof(SumCtx));
    memcpy(c->orig_shape, A->data->shape, sizeof(int) * A->data->ndim);
    c->orig_ndim = A->data->ndim;
    c->n = (int)rn;
    c->naxes = naxes > Q_MAX_DIM ? Q_MAX_DIM : naxes;
    for (int i = 0; i < c->naxes; i++) c->axes[i] = axes[i];   /* R203：记录归约轴 */
    Var *prev[1] = {(Var *)A};
    return var_node(C, OP_MEAN, c, prev, 1);
}

static Var *activation_fwd(const Var *A, OpKind op) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图→逻辑序连续副本（连续时零开销） */
    Tensor *C = tensor_empty_like(A->data);
    int n = C->size;
    const float *ad = A->data->data;
    float *cd = C->data;
    #pragma omp parallel for schedule(static, 4096) if(n > q_device()->small_op_threshold)
    for (int i = 0; i < n; i++) {
        float x = ad[i], r;
        switch (op) {
            case OP_RELU: r = (x < 0.0f) ? 0.0f : x; break;  /* v8(F7): NaN 传播而非吞成 0；正/零/负语义不变 */
            case OP_SIGMOID: r = 1.0f / (1.0f + expf(-x)); break;
            case OP_TANH: r = tanhf(x); break;
            default: r = x; break;
        }
        cd[i] = r;
    }
    Var *prev[1] = {(Var *)A};
    return var_node(C, op, NULL, prev, 1);
}
Var *q_relu(const Var *A) { return activation_fwd(A, OP_RELU); }
Var *q_sigmoid(const Var *A) { return activation_fwd(A, OP_SIGMOID); }
Var *q_tanh(const Var *A) { return activation_fwd(A, OP_TANH); }

Var *q_softmax(const Var *A, int dim) {
    if (!A || !A->data) return NULL;
    Tensor *tmp = NULL;
    const Tensor *S = softmax_ensure_contig(A->data, &tmp);
    if (dim < 0 || dim >= S->ndim) { if (tmp) tensor_free(tmp); return NULL; }
    Tensor *C = tensor_empty_like(A->data);
    int L = S->shape[dim];
    int inner = S->stride[dim];
    long rowpitch = (long)L * inner;
    long nrows = S->size / rowpitch;
    #pragma omp parallel for schedule(static)
    for (long r = 0; r < nrows; r++) {
        long base = r * rowpitch;
        float mx = -1e30f;
        for (int j = 0; j < L; j++) { float v = S->data[base + j * inner]; if (v > mx) mx = v; }
        float sum = 0;
        for (int j = 0; j < L; j++) { float e = expf(S->data[base + j * inner] - mx); C->data[base + j * inner] = e; sum += e; }
        float inv = 1.0f / sum;
        for (int j = 0; j < L; j++) C->data[base + j * inner] *= inv;
    }
    if (tmp) tensor_free(tmp);
    SoftmaxCtx *c = (SoftmaxCtx *)calloc(1, sizeof(SoftmaxCtx));
    c->dim = dim; c->n = L;
    Var *prev[1] = {(Var *)A};
    return var_node(C, OP_SOFTMAX, c, prev, 1);
}

Var *q_log_softmax(const Var *A, int dim) {
    if (!A || !A->data) return NULL;
    Tensor *tmp = NULL;
    const Tensor *S = softmax_ensure_contig(A->data, &tmp);
    if (dim < 0 || dim >= S->ndim) { if (tmp) tensor_free(tmp); return NULL; }
    Tensor *C = tensor_empty_like(A->data);
    int L = S->shape[dim];
    int inner = S->stride[dim];
    long rowpitch = (long)L * inner;
    long nrows = S->size / rowpitch;
    #pragma omp parallel for schedule(static)
    for (long r = 0; r < nrows; r++) {
        long base = r * rowpitch;
        float mx = -1e30f;
        for (int j = 0; j < L; j++) { float v = S->data[base + j * inner]; if (v > mx) mx = v; }
        float sum = 0;
        for (int j = 0; j < L; j++) sum += expf(S->data[base + j * inner] - mx);
        float lse = logf(sum) + mx;
        for (int j = 0; j < L; j++) C->data[base + j * inner] = S->data[base + j * inner] - lse;
    }
    if (tmp) tensor_free(tmp);
    SoftmaxCtx *c = (SoftmaxCtx *)calloc(1, sizeof(SoftmaxCtx));
    c->dim = dim; c->n = L;
    Var *prev[1] = {(Var *)A};
    return var_node(C, OP_LOGSOFTMAX, c, prev, 1);
}

Var *q_dropout(const Var *A, float p, int training, RNG *rng) {
    /* U44（实测）：p=1 时旧写法 `c->scale = 1/(1-p) = inf`，前向 mask 全 0 ⇒ 输出看着正常，
     *   反向 `g*mask*scale = 0*inf = NaN` ⇒ 16/16 个梯度被静默污染；p=1.5 / 负 p 同样未拒。
     *   torch 对 p∉[0,1) 直接报错。现同口径拒绝（含 dropout2d/spatial/alpha 变体）。 */
    if (!(p >= 0.0f && p < 1.0f)) {
        fprintf(stderr, "quanta[ERROR]: q_dropout p=%g 须落在 [0,1)（p=1 会让反向 0*inf=NaN）\n", p);
        return NULL;
    }
    Tensor *C = tensor_empty_like(A->data);
    DropoutCtx *c = (DropoutCtx *)calloc(1, sizeof(DropoutCtx));
    c->scale = 1.0f / (1.0f - p);
    c->training = training;
    if (training) {
        Tensor *mask = tensor_empty_like(A->data);
        /* Bug #1 修复：RNG 不是线程安全的，不能在 parallel for 内共享。
         * 方案：按 4096 元素为一块串行生成 mask（每块调一次 rng 跳转到正确位置）。
         * 这样既保持确定性，又避免并发写 RNG 状态的竞态。
         * Dropout 是纯内存带宽操作，计算量极小，串行生成 mask 不会成为瓶颈。 */
        for (int i = 0; i < C->size; i++) {
            float u = rng_uniform(rng);
            int keep = (u >= p) ? 1 : 0;
            mask->data[i] = keep ? 1.0f : 0.0f;
            C->data[i] = A->data->data[i] * (keep ? c->scale : 0.0f);
        }
        c->mask = mask;
    } else {
        for (int i = 0; i < C->size; i++) C->data[i] = A->data->data[i];
        c->mask = NULL;
    }
    Var *prev[1] = {(Var *)A};
    return var_node(C, OP_DROPOUT, c, prev, 1);
}

int q_is_contig_(const Tensor *t);            /* 定义在下节 */
static const Tensor *q_flat_src(const Tensor *t, Tensor **mat);

/* ===================== BatchNorm1d（训练态 + running 统计） ===================== */

/* M101：把「可能非连续的输入张量」变成可安全扁平索引的源。
 * 连续时零开销（原样返回）；否则按 stride 物化一份校正副本（由调用方负责释放）。
 * 这是 N68/B61 之后的收尾：库内自建张量都是连续的，只有 tensor_view 能造出视图，
 * 所以这条路的代价只在「显式使用视图」的用户身上出现，热路径完全不受影响。 */
static const Tensor *q_flat_src(const Tensor *t, Tensor **mat) {
    *mat = NULL;
    if (q_is_contig_(t)) return t;
    Tensor *m = tensor_create(t->ndim, t->shape);
    if (!m) return NULL;
    if (tensor_copy(m, t) != 0) { tensor_free(m); return NULL; }
    *mat = m;
    return m;
}
int q_is_contig_(const Tensor *t) {                       /* B68：扁平索引前的连续性判据 */
    if (!t) return 0;
    int std = 1;
    for (int d = t->ndim - 1; d >= 0; d--)
        if (t->stride[d] != std) return 0; else std *= t->shape[d];
    return 1;
}
Var *q_batchnorm1d(const Var *A, Var *gamma, Var *beta,
                   Tensor *running_mean, Tensor *running_var,
                   int training, float momentum, float eps) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    int N = A->data->shape[0];   /* batch 维 */
    int C = A->data->shape[1];   /* 通道维 */
    /* C86（qgate6:bn-runstats 逻辑 FAIL）：running_mean/running_var 与 gamma/beta 是
     *   外部传入的裸张量指针，长度契约此前只对「标准化」族写进了头文件（H6）。
     *   长度小于 C 时训练态会越界**写**调用方的统计量张量。现在入口按同口径拒绝。 */
    if (!A || !A->data || A->data->ndim != 2) {
        fprintf(stderr, "quanta[ERROR]: q_batchnorm1d 需要 2 维 [N,C]\n"); return NULL; }
    if ((running_mean && running_mean->size < C) || (running_var && running_var->size < C) ||
        !gamma || !gamma->data || gamma->data->size < C || !beta || !beta->data || beta->data->size < C) {
        fprintf(stderr, "quanta[ERROR]: q_batchnorm1d gamma/beta/统计量长度须 >= C=%d\n", C);
        return NULL;
    }
    Tensor *out = tensor_empty_like(A->data);
    BnCtx *c = (BnCtx *)calloc(1, sizeof(BnCtx));
    c->N = N; c->C = C; c->eps = eps; c->momentum = momentum;
    c->training = training;
    c->x = tensor_create(2, (int[2]){N, C});
    c->mean = tensor_create(1, (int[1]){C});
    c->invstd = tensor_create(1, (int[1]){C});
    c->gamma = gamma->data;
    c->running_mean = running_mean; c->running_var = running_var;

    int s0 = A->data->stride[0], s1 = A->data->stride[1];
    int o0 = out->stride[0], o1 = out->stride[1];
    #pragma omp parallel for schedule(static)
    for (int ch = 0; ch < C; ch++) {
        float m, v, invstd;
        if (!training && running_mean) {
            /* 推理态：使用累计的 running 统计（部署/评估的正确行为） */
            m = running_mean->data[ch];
            v = running_var->data[ch];
            invstd = 1.0f / sqrtf(v + eps);
            /* S107（第三轮审计 B5/C10，实测确认）：旧实现只有训练分支写 c->mean/c->invstd，
             *   于是 eval 态建图后做反向时读到 c->invstd[ch]=0 ⇒ dx = dy*gamma*invstd **恒为 0**，
             *   同节点的 dgamma/dbeta 却非零 —— 节点内部自相矛盾，且全程无声。
             *   在评估图里对输入求梯度（特征归因 / 嵌入正则）是常规用法。 */
            c->mean->data[ch] = m;
            c->invstd->data[ch] = invstd;
        } else {
            /* 训练态：用当前批次统计，并滑动更新 running 统计 */
            m = 0;
            for (int i = 0; i < N; i++) m += A->data->data[i * s0 + ch * s1];
            m /= N;
            v = 0;
            for (int i = 0; i < N; i++) { float d = A->data->data[i * s0 + ch * s1] - m; v += d * d; }
            v /= N;
            invstd = 1.0f / sqrtf(v + eps);
            c->mean->data[ch] = m;
            c->invstd->data[ch] = invstd;
            if (training && running_mean) {
                running_mean->data[ch] = (1 - momentum) * running_mean->data[ch] + momentum * m;
                running_var->data[ch] = (1 - momentum) * running_var->data[ch] + momentum * v;
            }
        }
        for (int i = 0; i < N; i++) {
            float xv = A->data->data[i * s0 + ch * s1];
            float xhat = (xv - m) * invstd;
            c->x->data[i * C + ch] = xhat;
            out->data[i * o0 + ch * o1] = xhat * gamma->data->data[ch] + beta->data->data[ch];
        }
    }
    Var *prev[3] = {(Var *)A, gamma, beta};
    return var_node(out, OP_BN1D, c, prev, 3);
}


/* ============================================================
 * 统一形状合法门（v8 自主发现 F11 系列）
 *
 * 审计发现 slice/tile/gather/unsqueeze/squeeze/cumsum/pool 一族共同的问题模式：
 *   维度归一（dim<0 加 nd）发生在「写 out_shape[dim] / 读 shape[dim]」之后，
 *   负数或越界的 dim 直接构成栈数组负索引写（内存踩踏！）与张量越界读；
 *   len/reps/n/output_size 等负参数同样未校验。
 * 逐个函数补 if 是九十多处散弹式修复（v6 的老路，注定有漏网之鱼）。
 * 本质归约：这一族的合法域是同一个谓词 —— 张量非空 + dim 归一后在 [0,nd)。
 * 于是把闸门统一建在这里，一处覆盖全族；越界在入口变明确报错 + NULL，
 * 不再是「算得快但全错」或段错误。
 * ============================================================ */
static int check_dim_(const char *fn, const Tensor *A, int dim, int allow_after) {
    int d = dim < 0 ? dim + A->ndim : dim;
    if (d < 0 || d > (A->ndim - 1 + allow_after)) {
        fprintf(stderr, "quanta[ERROR]: %s dim=%d 越界（ndim=%d）\n", fn, dim, A->ndim);
        return -1;
    }
    return d;
}
/* B64：归约轴数组的合法域谓词（axes 非空 + naxes 在 [0,Q_MAX_DIM] + 每轴在 [0,ndim)） */
static int q_axes_bad_(const Tensor *A, const int *axes, int naxes, const char *fn) {
    if (!A || naxes < 0 || naxes > Q_MAX_DIM || (naxes > 0 && !axes)) {
        fprintf(stderr, "quanta[ERROR]: %s axes 非法（naxes=%d）\n", fn, naxes); return 1;
    }
    for (int i = 0; i < naxes; i++)
        if (axes[i] < 0 || axes[i] >= A->ndim) {
            fprintf(stderr, "quanta[ERROR]: %s axes[%d]=%d 越界（ndim=%d）\n", fn, i, axes[i], A->ndim);
            return 1;
        }
    return 0;
}
/* D12/9.2.0：把任意（可能非连续的）输入变成一个**逻辑序连续**的图节点。
 * 连续时零开销、原样返回该 Var（不产生新节点）；否则建一次 stride 感知的拷贝，
 * 并把 [copy] 作为 OP_CONTIG 节点接进图 —— 反向只需把梯度按逻辑下标原样交回
 * 给 prev[0]（梯度张量一律按 shape 标准布局分配，见 ensure_grad），所以这里
 * 既没有 scatter 也没有重复累加问题。一元算子族由此**真正支持视图**，
 * 而不再是 Y1 那种"拒绝非连续"的保守止血。 */
Var *q_contig_node(const Var *A)
{
    if (!A || !A->data) return NULL;
    if (tensor_is_contig(A->data)) return (Var *)A;              /* 热路径：零开销 */
    const Tensor *S = A->data;
    Tensor *C = tensor_create(S->ndim, S->shape);
    if (!C) return NULL;
    int nd = S->ndim;
    int st[Q_MAX_DIM];
    for (int d = 0; d < nd; d++) st[d] = S->stride[d];
    #pragma omp parallel for schedule(static, 4096)
    for (long lin = 0; lin < C->size; lin++) {
        int idx[Q_MAX_DIM];                                       /* 循环体内私有（v7 纪律） */
        tensor_decomp(C, lin, idx);
        int off = 0;
        for (int d = 0; d < nd; d++) off += idx[d] * st[d];
        C->data[lin] = S->data[off];
    }
    Var *prev[1] = { (Var *)A };
    return var_node(C, OP_CONTIG, NULL, prev, 1);
}

/* 通用：NULL/零 size/非法 ndim；返回 0 表示调用方应安全退出 */
static int gate_tensor_(const char *fn, const Var *A) {
    if (!A || !A->data) { fprintf(stderr, "quanta[ERROR]: %s 收到空 Var/数据\n", fn); return 0; }
    if (A->data->ndim < 1 || A->data->ndim > Q_MAX_DIM || A->data->size <= 0) {
        fprintf(stderr, "quanta[ERROR]: %s 输入张量非法（ndim=%d size=%d）\n",
                fn, A->data->ndim, A->data->size);
        return 0;
    }
    for (int d = 0; d < A->data->ndim; d++)
        if (A->data->shape[d] <= 0) {
            fprintf(stderr, "quanta[ERROR]: %s 输入含非正维度 shape[%d]=%d\n", fn, d, A->data->shape[d]);
            return 0;
        }
    return 1;
}

/* ===================== concat / slice / pow ===================== */

Var *q_concat(Var **list, int n, int dim) {
    /* B65（qgate6:concat-bad-dim，ASan 栈越界写）：v8 F11 的「一处覆盖全族」闸门漏了
     * concat —— 未校验 dim 就 `sh[dim]=total` 写栈数组，n<=0 时 calloc 造非法对象。 */
    if (!list || n < 1) { fprintf(stderr, "quanta[ERROR]: q_concat n=%d 非法\n", n); return NULL; }
    if (!gate_tensor_("q_concat", list[0])) return NULL;
    int nd = list[0]->data->ndim;
    int d0 = check_dim_("q_concat", list[0]->data, dim, 0);
    if (d0 < 0) return NULL;
    dim = d0;
    for (int k = 0; k < n; k++)
        if (!list[k] || !list[k]->data || list[k]->data->ndim != nd) {
            fprintf(stderr, "quanta[ERROR]: q_concat 第 %d 项为空或 ndim 不一致\n", k); return NULL;
        }
    int sh[Q_MAX_DIM];
    for (int i = 0; i < nd; i++) sh[i] = list[0]->data->shape[i];
    int *lens = (int *)calloc((size_t)n, sizeof(int));
    if (!lens) return NULL;
    int total = 0;
    for (int k = 0; k < n; k++) { lens[k] = list[k]->data->shape[dim]; total += lens[k]; }
    sh[dim] = total;
    Tensor *C = tensor_create(nd, sh);
    /* v8 R7：沿末维 concat + 全部输入连续 → 逐行/逐段 memcpy（第一性原理：
     * concat 本质是数据搬运，逐元素做整除+取模+tensor_offset 是纯开销）。
     * 位级一致：纯拷贝无运算。 */
    {
        int all_contig = 1, dims_match = 1;
        for (int k = 0; k < n && all_contig; k++) {
            const Tensor *T = list[k]->data;
            for (int d = 0, std = 1; d < T->ndim; d++) {
                if (T->stride[T->ndim-1-d] != std) { all_contig = 0; break; }
                std *= T->shape[T->ndim-1-d];
            }
            /* v8 R7-fix：非拼接维必须一致（否则 memcpy 会越界读短 tensor）——
             * 此前只查了连续性，没查形状匹配。模糊器 P17 用不同 shape 的输入
             * 命中了这个缺陷（native 崩但 ASan 的隔离分配器掩盖了它）。 */
            if (T->ndim != nd) { dims_match = 0; break; }
            for (int d = 0; d < nd && dims_match; d++)
                if (d != dim && T->shape[d] != sh[d]) { dims_match = 0; }
        }
        if (all_contig && dims_match && C->stride[nd-1] == 1) {
            int *pref0 = (int *)calloc(1, sizeof(int) * (size_t)(n + 1));
            pref0[0] = 0;
            for (int k = 0; k < n; k++) pref0[k + 1] = pref0[k] + lens[k];
            if (nd == 2) {
                long N = sh[0];
                #pragma omp parallel for schedule(static)
                for (long i = 0; i < N; i++) {
                    float *crow = C->data + i * sh[1];
                    for (int k = 0; k < n; k++) {
                        const Tensor *T = list[k]->data;
                        long Ki = T->shape[1];
                        memcpy(crow + pref0[k], T->data + i * Ki, sizeof(float) * (size_t)Ki);
                    }
                }
            } else {
                long inner = 1;
                for (int d = dim + 1; d < nd; d++) inner *= sh[d];
                long D = sh[dim];
                long outer = (long)C->size / (D * inner);
                #pragma omp parallel for schedule(static)
                for (long o = 0; o < outer; o++) {
                    float *crow = C->data + o * D * inner;
                    for (int k = 0; k < n; k++) {
                        const Tensor *T = list[k]->data;
                        long Ki = T->shape[dim];
                        /* v8 R7-fix：源指针必须按 outer 推进——此前忘了 +o*(Ki*inner)，
                         * 每个外层都从头读同一块数据（RoPE/GQA 的 3D concat 命中）。 */
                        memcpy(crow + pref0[k] * inner, T->data + o * (Ki * inner),
                               sizeof(float) * (size_t)(Ki * inner));
                    }
                }
            }
            free(pref0);
            goto concat_done;
        }
    }
    int *pref = (int *)calloc(1, sizeof(int) * (size_t)(n + 1));  /* 前缀和：offset 每迭代私有，避免并行竞争 */
    pref[0] = 0;
    for (int k = 0; k < n; k++) pref[k + 1] = pref[k] + lens[k];
    #pragma omp parallel for schedule(static)
    for (int k = 0; k < n; k++) {
        const Tensor *T = list[k]->data;
        int offset = pref[k];
        long totalk = (long)T->size;
        for (long lin = 0; lin < totalk; lin++) {
            int cidx[Q_MAX_DIM];      /* 循环内声明：OMP 下每迭代私有 */
            tensor_decomp(T, lin, cidx);
            int oidx[Q_MAX_DIM];
            for (int i = 0; i < nd; i++) oidx[i] = cidx[i];
            oidx[dim] += offset;
            int off = 0;
            for (int i = 0; i < nd; i++) off += oidx[i] * C->stride[i];
            /* Z102：源侧必须按「逻辑下标 → 该输入自己的 stride」取元素；旧写法 `T->data[lin]`
             *  只在 T 紧凑时成立，视图输入会静默错值（反向无此问题：梯度按逻辑形状分配）。 */
            int soff = 0;
            for (int i = 0; i < nd; i++) soff += cidx[i] * T->stride[i];
            C->data[off] = T->data[soff];
        }
    }
    free(pref);
concat_done:
    ConcatCtx *c = (ConcatCtx *)calloc(1, sizeof(ConcatCtx));
    c->dim = dim; c->na = n; c->lens = lens;
    Var **prev = (Var **)calloc(1, sizeof(Var *) * n);
    for (int k = 0; k < n; k++) prev[k] = list[k];
    Var *v = var_node(C, OP_CONCAT, c, prev, n);
    free(prev);   /* var_node 内部已复制 prev 数组（LSan 抓到 26000 个泄漏对象） */
    return v;
}

Var *q_slice(const Var *A, int dim, int start, int len) {
    if (!gate_tensor_("q_slice", A)) return NULL;
    int d = check_dim_("q_slice", A->data, dim, 0);
    if (d < 0) return NULL;
    if (len < 0 || start < 0 || start + len > A->data->shape[d]) {
        fprintf(stderr, "quanta[ERROR]: q_slice 越界：dim=%d start=%d len=%d（shape=%d）\n",
                d, start, len, A->data->shape[d]);
        return NULL;
    }
    int nd = A->data->ndim;
    int sh[Q_MAX_DIM];
    for (int i = 0; i < nd; i++) sh[i] = (i == d) ? len : A->data->shape[i];
    if (len == 0) { /* 空切片：形状合法，返回 0 维元素张量（tensor_create 支持），读取循环自然跳过 */ }
    Tensor *C = tensor_create(nd, sh);
    if (!C) return NULL;
    long total = (long)C->size;
    #pragma omp parallel for schedule(static, 4096)
    for (long lin = 0; lin < total; lin++) {
        int cidx[Q_MAX_DIM];
        tensor_decomp(C, lin, cidx);
        int aidx[Q_MAX_DIM];
        for (int i = 0; i < nd; i++) aidx[i] = cidx[i] + (i == d ? start : 0);
        int off = 0;
        for (int i = 0; i < nd; i++) off += aidx[i] * A->data->stride[i];
        C->data[lin] = A->data->data[off];
    }
    SliceCtx *c = (SliceCtx *)calloc(1, sizeof(SliceCtx));
    c->dim = d; c->start = start; c->len = len;
    c->orig_ndim = nd;
    memcpy(c->orig_shape, A->data->shape, sizeof(int) * nd);
    Var *prev[1] = {(Var *)A};
    return var_node(C, OP_SLICE, c, prev, 1);
}

/* ===================== reshape / conv1d ===================== */

Var *q_reshape(const Var *A, int ndim, const int *shape) {
    if (!A || !A->data) return NULL;
    Tensor *C = tensor_reshape(A->data, ndim, shape);
    if (!C) return NULL;                                    /* B62：reshape 拒绝后曾把 NULL 塞进图 */
    ReshapeCtx *c = (ReshapeCtx *)calloc(1, sizeof(ReshapeCtx));
    memcpy(c->orig_shape, A->data->shape, sizeof(int) * A->data->ndim);
    c->orig_ndim = A->data->ndim;
    Var *prev[1] = {(Var *)A};
    return var_node(C, OP_RESHAPE, c, prev, 1);
}

Var *q_pow_scalar(const Var *A, float p) {
    if (!A || !A->data) return NULL;
    Tensor *C = tensor_empty_like(A->data);
    /* v8 R4：powf 是 ~100 cycle 的 libm 调用；整数/半整数指数用乘法/sqrt 替代。
     * 1-2 ulp 差异不影响 grad-check（容差 1e-2），但量化特征的平方项从
     * ~100cy/元素 → ~1cy/元素。通用路径保留给任意实数指数。 */
    if (p == 2.0f) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图先物化（连续时零开销） */
        #pragma omp parallel for schedule(static, 4096)
        for (int i = 0; i < C->size; i++) { float x = A->data->data[i]; C->data[i] = x * x; }
    } else if (p == 3.0f) {
        #pragma omp parallel for schedule(static, 4096)
        for (int i = 0; i < C->size; i++) { float x = A->data->data[i]; C->data[i] = x * x * x; }
    } else if (p == 0.5f) {
        #pragma omp parallel for schedule(static, 4096)
        for (int i = 0; i < C->size; i++) C->data[i] = sqrtf(A->data->data[i]);
    } else if (p == 1.0f) {
        memcpy(C->data, A->data->data, sizeof(float) * (size_t)C->size);
    } else if (p == -1.0f) {
        #pragma omp parallel for schedule(static, 4096)
        for (int i = 0; i < C->size; i++) C->data[i] = 1.0f / A->data->data[i];
    } else {
        #pragma omp parallel for schedule(static, 4096)
        for (int i = 0; i < C->size; i++) C->data[i] = powf(A->data->data[i], p);
    }
    PowCtx *c = (PowCtx *)calloc(1, sizeof(PowCtx));
    c->base = tensor_create(A->data->ndim, A->data->shape);
    memcpy(c->base->data, A->data->data, sizeof(float) * A->data->size);
    c->p = p;
    Var *prev[1] = {(Var *)A};
    return var_node(C, OP_POWSCALAR, c, prev, 1);
}

/* ===================== 现代归一化 / 激活 ===================== */

/* RMSNorm：沿最后一维归一化 y = x / rms(x) * gamma，rms = sqrt(mean(x^2)+eps)。
 * 存 x 副本供反向。假设最后一维连续（行主序张量默认成立）。 */
/* v8（自研发现 F1）：norm 族 gamma/beta 传 NULL 此前直接解引用段错误。
 * 方案：NULL → 框架自持常量 Var（ones/zeros）作为普通 prev 进图。
 * 好处：反向代码无需区分「有没有仿射」，nprev 恒为原值；临时常量的梯度
 *      由 var_clear_graph 随图回收，零特例、零泄漏。 */
static Var *norm_const_like(const Var *aff, int D, float fill) {
    if (aff && aff->data) return (Var *)aff;
    Tensor *t = tensor_create(1, (int[1]){D});
    for (int i = 0; i < D; i++) t->data[i] = fill;
    return var_const(t);
}

Var *q_rmsnorm(const Var *A, const Var *gamma, int dim, float eps) {
    if (!A || !A->data) return NULL;
    if (dim <= 0 || A->data->size % dim != 0) {
        fprintf(stderr, "quanta[ERROR]: q_rmsnorm dim=%d 不能整除 size=%d\n", dim, A->data->size);
        return NULL;
    }
    gamma = norm_const_like(gamma, dim, 1.0f);   /* v8：无缩放 → 常 1 */
    int D = dim;
    Tensor *out = tensor_empty_like(A->data);
    RmsNormCtx *c = (RmsNormCtx *)calloc(1, sizeof(RmsNormCtx));
    c->dim = D; c->eps = eps;
    c->x = tensor_create(A->data->ndim, A->data->shape);
    int outer = A->data->size / D;
    /* E96（同 E95）：旧实现用扁平读同时「算统计」与「填 c->x」——视图输入下两件事都错。
     *   先 tensor_copy（stride 感知）建立校正副本，统计与输出一律读副本。 */
    tensor_copy(c->x, A->data);
    const float *xr = c->x->data;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < outer; r++) {
        float ss = 0;
        for (int j = 0; j < D; j++) { float v = xr[r * D + j]; ss += v * v; }
        float inv = 1.0f / sqrtf(ss / D + eps);
        for (int j = 0; j < D; j++)
            out->data[r * D + j] = xr[r * D + j] * inv * gamma->data->data[j];
    }
    Var *prev[2] = {(Var *)A, (Var *)gamma};
    return var_node(out, OP_RMSNORM, c, prev, 2);
}

/* LayerNorm：y = (x - mu)/std * gamma + beta，存 x 副本供反向。 */
Var *q_layernorm(const Var *A, const Var *gamma, const Var *beta, int dim, float eps) {
    if (!A || !A->data) return NULL;
    if (dim <= 0 || A->data->size % dim != 0) {
        fprintf(stderr, "quanta[ERROR]: q_layernorm dim=%d 不能整除 size=%d\n", dim, A->data->size);
        return NULL;
    }
    /* v8：gamma/beta 可选（原 beta=NULL 直接 SEGV —— 自研发现 F1） */
    gamma = norm_const_like(gamma, dim, 1.0f);
    beta  = norm_const_like(beta,  dim, 0.0f);
    int D = dim;
    Tensor *out = tensor_empty_like(A->data);
    LayerNormCtx *c = (LayerNormCtx *)calloc(1, sizeof(LayerNormCtx));
    c->dim = D; c->eps = eps;
    c->x = tensor_create(A->data->ndim, A->data->shape);
    int outer = A->data->size / D;
    tensor_copy(c->x, A->data);                     /* E96：stride 感知校正副本 */
    const float *xr = c->x->data;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < outer; r++) {
        float mean = 0;
        for (int j = 0; j < D; j++) { float v = xr[r * D + j]; mean += v; }
        mean /= D;
        float var = 0;
        for (int j = 0; j < D; j++) { float d = xr[r * D + j] - mean; var += d * d; }
        float invstd = 1.0f / sqrtf(var / D + eps);
        for (int j = 0; j < D; j++) {
            float xhat = (xr[r * D + j] - mean) * invstd;
            out->data[r * D + j] = xhat * gamma->data->data[j] + beta->data->data[j];
        }
    }
    Var *prev[3] = {(Var *)A, (Var *)gamma, (Var *)beta};
    return var_node(out, OP_LAYERNORM, c, prev, 3);
}

/* GELU 近似：0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715 x^3)))。存 x 副本。 */
Var *q_gelu(const Var *A) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图物化（连续时零开销） */
    const float k = 0.7978845608f; /* sqrt(2/pi) */
    Tensor *out = tensor_empty_like(A->data);
    GeluCtx *c = (GeluCtx *)calloc(1, sizeof(GeluCtx));
    c->x = tensor_create(A->data->ndim, A->data->shape);
    #pragma omp parallel for schedule(static, 4096)
    for (int i = 0; i < A->data->size; i++) {
        float x = A->data->data[i];
        float u = k * (x + 0.044715f * x * x * x);
        out->data[i] = 0.5f * x * (1.0f + tanhf(u));
        c->x->data[i] = x;
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_GELU, c, prev, 1);
}

/* ===================== R109-R118: 现代激活/裁剪算子族 ===================== */
/* clamp: y = min(max(x, min), max)，反向在 (min,max) 内梯度=1，边界=0 */
Var *q_clamp(const Var *A, float min, float max) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图物化（连续时零开销） */
    Tensor *out = tensor_empty_like(A->data);
    ClampCtx *c = (ClampCtx *)calloc(1, sizeof(ClampCtx));
    c->min = min; c->max = max;
    c->x = tensor_create(A->data->ndim, A->data->shape);
    #pragma omp parallel for schedule(static, 4096)
    for (int i = 0; i < A->data->size; i++) {
        float x = A->data->data[i];
        out->data[i] = x < min ? min : (x > max ? max : x);
        c->x->data[i] = x;
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_CLAMP, c, prev, 1);
}
/* silu/swish: y = x * sigmoid(x) */
Var *q_silu(const Var *A) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图物化（连续时零开销） */
    Tensor *out = tensor_empty_like(A->data);
    GeluCtx *c = (GeluCtx *)calloc(1, sizeof(GeluCtx));
    c->x = tensor_create(A->data->ndim, A->data->shape);
    #pragma omp parallel for schedule(static, 4096)
    for (int i = 0; i < A->data->size; i++) {
        float x = A->data->data[i];
        float s = 1.0f / (1.0f + expf(-x));
        out->data[i] = x * s;
        c->x->data[i] = x;
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_SILU, c, prev, 1);
}
/* leaky_relu: y = x>0 ? x : alpha*x */
Var *q_leaky_relu(const Var *A, float alpha) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图物化（连续时零开销） */
    Tensor *out = tensor_empty_like(A->data);
    LeakyReluCtx *c = (LeakyReluCtx *)calloc(1, sizeof(LeakyReluCtx));
    c->alpha = alpha;
    #pragma omp parallel for schedule(static, 4096)
    for (int i = 0; i < A->data->size; i++) {
        float x = A->data->data[i];
        out->data[i] = x > 0 ? x : alpha * x;
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_LEAKY_RELU, c, prev, 1);
}
/* elu: y = x>0 ? x : alpha*(exp(x)-1) */
Var *q_elu(const Var *A, float alpha) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图物化（连续时零开销） */
    Tensor *out = tensor_empty_like(A->data);
    EluCtx *c = (EluCtx *)calloc(1, sizeof(EluCtx));
    c->alpha = alpha;
    #pragma omp parallel for schedule(static, 4096)
    for (int i = 0; i < A->data->size; i++) {
        float x = A->data->data[i];
        out->data[i] = x > 0 ? x : alpha * (expf(x) - 1.0f);
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_ELU, c, prev, 1);
}
/* softplus: y = log(1+exp(x))，数值稳定 = max(x,0)+log(1+exp(-|x|)) */
Var *q_softplus(const Var *A) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图物化（连续时零开销） */
    Tensor *out = tensor_empty_like(A->data);
    GeluCtx *c = (GeluCtx *)calloc(1, sizeof(GeluCtx));
    c->x = tensor_create(A->data->ndim, A->data->shape);
    #pragma omp parallel for schedule(static, 4096)
    for (int i = 0; i < A->data->size; i++) {
        float x = A->data->data[i];
        out->data[i] = (x > 0 ? x : 0) + logf(1.0f + expf(-fabsf(x)));
        c->x->data[i] = x;
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_SOFTPLUS, c, prev, 1);
}
/* mish: y = x * tanh(softplus(x)) */
Var *q_mish(const Var *A) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图物化（连续时零开销） */
    Tensor *out = tensor_empty_like(A->data);
    GeluCtx *c = (GeluCtx *)calloc(1, sizeof(GeluCtx));
    c->x = tensor_create(A->data->ndim, A->data->shape);
    #pragma omp parallel for schedule(static, 4096)
    for (int i = 0; i < A->data->size; i++) {
        float x = A->data->data[i];
        float sp = (x > 0 ? x : 0) + logf(1.0f + expf(-fabsf(x)));
        out->data[i] = x * tanhf(sp);
        c->x->data[i] = x;
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_MISH, c, prev, 1);
}
/* hard_sigmoid: y = clamp((x+3)/6, 0, 1) */
Var *q_hard_sigmoid(const Var *A) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图物化（连续时零开销） */
    Tensor *out = tensor_empty_like(A->data);
    #pragma omp parallel for schedule(static, 4096)
    for (int i = 0; i < A->data->size; i++) {
        float x = A->data->data[i];
        float r = (x + 3.0f) / 6.0f;
        out->data[i] = r < 0 ? 0 : (r > 1 ? 1 : r);
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_HARDSIGMOID, NULL, prev, 1);
}
/* hard_swish: y = x * hard_sigmoid(x) */
Var *q_hard_swish(const Var *A) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图物化（连续时零开销） */
    Tensor *out = tensor_empty_like(A->data);
    GeluCtx *c = (GeluCtx *)calloc(1, sizeof(GeluCtx));
    c->x = tensor_create(A->data->ndim, A->data->shape);
    #pragma omp parallel for schedule(static, 4096)
    for (int i = 0; i < A->data->size; i++) {
        float x = A->data->data[i];
        float hs = (x + 3.0f) / 6.0f;
        hs = hs < 0 ? 0 : (hs > 1 ? 1 : hs);
        out->data[i] = x * hs;
        c->x->data[i] = x;
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_HARDSWISH, c, prev, 1);
}
/* softsign: y = x / (1 + |x|) */
Var *q_softsign(const Var *A) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图物化（连续时零开销） */
    Tensor *out = tensor_empty_like(A->data);
    GeluCtx *c = (GeluCtx *)calloc(1, sizeof(GeluCtx));
    c->x = tensor_create(A->data->ndim, A->data->shape);
    #pragma omp parallel for schedule(static, 4096)
    for (int i = 0; i < A->data->size; i++) {
        float x = A->data->data[i];
        out->data[i] = x / (1.0f + fabsf(x));
        c->x->data[i] = x;
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_SOFTSIGN, c, prev, 1);
}
/* selu: y = scale * (x>0 ? x : alpha*(exp(x)-1))，alpha=1.67326324, scale=1.05070098 */
Var *q_selu(const Var *A) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图物化（连续时零开销） */
    const float alpha = 1.6732632423543772f;
    const float scale = 1.0507009873554805f;
    Tensor *out = tensor_empty_like(A->data);
    #pragma omp parallel for schedule(static, 4096)
    for (int i = 0; i < A->data->size; i++) {
        float x = A->data->data[i];
        out->data[i] = scale * (x > 0 ? x : alpha * (expf(x) - 1.0f));
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_SELU, NULL, prev, 1);
}

/* ===================== R119-R128: 工具算子族 ===================== */
/* gelu_exact: y = 0.5*x*(1+erf(x/sqrt(2))) */
Var *q_gelu_exact(const Var *A) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图物化（连续时零开销） */
    Tensor *out = tensor_empty_like(A->data);
    GeluCtx *c = (GeluCtx *)calloc(1, sizeof(GeluCtx));
    c->x = tensor_create(A->data->ndim, A->data->shape);
    const float inv_sqrt2 = 0.7071067811865475f;
    #pragma omp parallel for schedule(static, 4096)
    for (int i = 0; i < A->data->size; i++) {
        float x = A->data->data[i];
        out->data[i] = 0.5f * x * (1.0f + erff(x * inv_sqrt2));
        c->x->data[i] = x;
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_GELU_EXACT, c, prev, 1);
}
/* sign_ste: 前向 sign(x)，反向直通（梯度=1），用于量化/二值化网络 */
Var *q_sign_ste(const Var *A) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图物化（连续时零开销） */
    Tensor *out = tensor_empty_like(A->data);
    #pragma omp parallel for schedule(static, 4096)
    for (int i = 0; i < A->data->size; i++) {
        float x = A->data->data[i];
        out->data[i] = x > 0 ? 1.0f : (x < 0 ? -1.0f : 0.0f);
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_SIGN_STE, NULL, prev, 1);
}
/* where: cond>0 ? A : B（广播） */
Var *q_where(const Var *cond, const Var *A, const Var *B) {
    if (!cond || !cond->data || !A || !A->data || !B || !B->data) return NULL;
    int so[Q_MAX_DIM], no;
    if (!broadcast_shapes(A->data->shape, A->data->ndim, B->data->shape, B->data->ndim, so, &no)) return NULL;
    Tensor *C = tensor_create(no, so);
    int idx[Q_MAX_DIM];
    long total = (long)C->size;
    const float *cd = cond->data->data;
    #pragma omp parallel for schedule(static, 4096) private(idx)
    for (long lin = 0; lin < total; lin++) {
        tensor_decomp(C, lin, idx);
        int ia[Q_MAX_DIM], ib[Q_MAX_DIM], ic[Q_MAX_DIM];
        map_bcast(idx, no, A->data->shape, A->data->ndim, ia);
        map_bcast(idx, no, B->data->shape, B->data->ndim, ib);
        map_bcast(idx, no, cond->data->shape, cond->data->ndim, ic);
        int oa = 0, ob = 0, oc = 0;
        for (int d = 0; d < A->data->ndim; d++) oa += ia[d] * A->data->stride[d];
        for (int d = 0; d < B->data->ndim; d++) ob += ib[d] * B->data->stride[d];
        for (int d = 0; d < cond->data->ndim; d++) oc += ic[d] * cond->data->stride[d];
        C->data[lin] = cd[oc] > 0 ? A->data->data[oa] : B->data->data[ob];
    }
    WhereCtx *wc = (WhereCtx *)calloc(1, sizeof(WhereCtx));        /* B74：反向需要三方的广播形状 */
    memcpy(wc->sc, cond->data->shape, sizeof(int) * cond->data->ndim); wc->nc = cond->data->ndim;
    memcpy(wc->sa, A->data->shape, sizeof(int) * A->data->ndim);       wc->na = A->data->ndim;
    memcpy(wc->sb, B->data->shape, sizeof(int) * B->data->ndim);       wc->nb = B->data->ndim;
    memcpy(wc->so, so, sizeof(int) * no);                              wc->no = no;
    Var *prev[3] = {(Var *)cond, (Var *)A, (Var *)B};
    return var_node(C, OP_WHERE, wc, prev, 3);
}
/* minimum: 逐元素 min(A,B)（广播） */
Var *q_minimum(const Var *A, const Var *B) {
    return binary_fwd(A, B, OP_MINIMUM);
}
/* squared_difference: (A-B)^2（广播） */
Var *q_squared_difference(const Var *A, const Var *B) {
    int so[Q_MAX_DIM], no;
    if (!broadcast_shapes(A->data->shape, A->data->ndim, B->data->shape, B->data->ndim, so, &no)) return NULL;
    Tensor *C = tensor_create(no, so);
    int idx[Q_MAX_DIM];
    long total = (long)C->size;
    #pragma omp parallel for schedule(static, 4096) private(idx)
    for (long lin = 0; lin < total; lin++) {
        tensor_decomp(C, lin, idx);
        int ia[Q_MAX_DIM], ib[Q_MAX_DIM];
        map_bcast(idx, no, A->data->shape, A->data->ndim, ia);
        map_bcast(idx, no, B->data->shape, B->data->ndim, ib);
        int oa = 0, ob = 0;
        for (int d = 0; d < A->data->ndim; d++) oa += ia[d] * A->data->stride[d];
        for (int d = 0; d < B->data->ndim; d++) ob += ib[d] * B->data->stride[d];
        float d = A->data->data[oa] - B->data->data[ob];
        C->data[lin] = d * d;
    }
    ElemCtx *ec = (ElemCtx *)calloc(1, sizeof(ElemCtx));       /* B75：广播形状入 ctx */
    memcpy(ec->sa, A->data->shape, sizeof(int) * A->data->ndim); ec->na = A->data->ndim;
    memcpy(ec->sb, B->data->shape, sizeof(int) * B->data->ndim); ec->nb = B->data->ndim;
    memcpy(ec->so, so, sizeof(int) * no); ec->no = no;
    Var *prev[2] = {(Var *)A, (Var *)B};
    return var_node(C, OP_SQUARE_DIFF, ec, prev, 2);
}
/* l2_normalize: 沿 dim 做 L2 归一化 */
Var *q_l2_normalize(const Var *A, int dim, float eps) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    Tensor *out = tensor_empty_like(A->data);
    L2NormCtx *c = (L2NormCtx *)calloc(1, sizeof(L2NormCtx));
    c->dim = dim; c->eps = eps;
    c->x = tensor_create(A->data->ndim, A->data->shape);
    tensor_copy(c->x, A->data);
    int nd = A->data->ndim;
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) {                 /* B73（qgate6:cross-dim8 ASan 堆越界写）：
                                       *   只做了负轴归一，没有上界。ndim==8（合法上限）时
                                       *   shape[8] 落在 stride[0] 上，被当作 D 使用，
                                       *   于是 out->data[(o*D+d)*inner+i] 直接越界读写。 */
        fprintf(stderr, "quanta[ERROR]: %s dim 越界（nd=%d）\n", __func__, nd); return NULL; }
    int outer = 1, inner = 1;
    for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
    int D = A->data->shape[dim];
    #pragma omp parallel for schedule(static, 64)
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            float sum = 0;
            for (int d = 0; d < D; d++) {
                int idx = (o * D + d) * inner + i;
                sum += A->data->data[idx] * A->data->data[idx];
            }
            float norm = sqrtf(sum) + eps;
            for (int d = 0; d < D; d++) {
                int idx = (o * D + d) * inner + i;
                out->data[idx] = A->data->data[idx] / norm;
            }
        }
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_L2NORM, c, prev, 1);
}

/* ===================== R129-R135: 金融横截面算子族 ===================== */
/* cross_section_zscore: 沿 dim 对每组样本做 (x-mean)/std */
Var *q_cross_section_zscore(const Var *A, int dim, float eps) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    Tensor *out = tensor_empty_like(A->data);
    CrossSectionCtx *c = (CrossSectionCtx *)calloc(1, sizeof(CrossSectionCtx));
    c->dim = dim; c->eps = eps;
    int nd = A->data->ndim;
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) {                 /* B73（qgate6:cross-dim8 ASan 堆越界写）：
                                       *   只做了负轴归一，没有上界。ndim==8（合法上限）时
                                       *   shape[8] 落在 stride[0] 上，被当作 D 使用，
                                       *   于是 out->data[(o*D+d)*inner+i] 直接越界读写。 */
        fprintf(stderr, "quanta[ERROR]: %s dim 越界（nd=%d）\n", __func__, nd); return NULL; }
    int outer = 1, inner = 1;
    for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
    int D = A->data->shape[dim];
    #pragma omp parallel for schedule(static, 64)
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            float sum = 0, sum2 = 0;
            for (int d = 0; d < D; d++) {
                int idx = (o * D + d) * inner + i;
                float v = A->data->data[idx];
                sum += v; sum2 += v * v;
            }
            float mean = sum / D;
            /* S114：one-pass 的 var = E[x²]-E[x]² 在「均值 ≫ 标准差」时发生灾难性相消
             *  （金融截面 1e4±1 很常见），会与反向那份 two-pass 方差明显不一致 ⇒
             *   前向与梯度不对应，gradcheck 只在特定量级数据上炸（最难复现的一类）。
             *   改 two-pass，与反向严格同源。sum2 仍在原处累加（不影响其它使用）。 */
            float var = 0;
            for (int d2 = 0; d2 < D; d2++) {
                float dv = A->data->data[(o * D + d2) * inner + i] - mean;
                var += dv * dv;
            }
            var /= D;
            float std = sqrtf(var > 0 ? var : 0) + eps;
            for (int d = 0; d < D; d++) {
                int idx = (o * D + d) * inner + i;
                out->data[idx] = (A->data->data[idx] - mean) / std;
            }
        }
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_CS_ZSCORE, c, prev, 1);
}
/* cross_section_rank: 沿 dim 计算排名（归一化到 [0,1]，平均排名处理并列）。
 * 排名不可微，使用直通估计器（STE）：前向硬排名，反向梯度直接传递。 */
Var *q_cross_section_rank(const Var *A, int dim) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    Tensor *out = tensor_empty_like(A->data);
    RankCtx *c = (RankCtx *)calloc(1, sizeof(RankCtx));
    c->dim = dim;
    int nd = A->data->ndim;
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) {                 /* B73（qgate6:cross-dim8 ASan 堆越界写）：
                                       *   只做了负轴归一，没有上界。ndim==8（合法上限）时
                                       *   shape[8] 落在 stride[0] 上，被当作 D 使用，
                                       *   于是 out->data[(o*D+d)*inner+i] 直接越界读写。 */
        fprintf(stderr, "quanta[ERROR]: %s dim 越界（nd=%d）\n", __func__, nd); return NULL; }
    int outer = 1, inner = 1;
    for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
    int D = A->data->shape[dim];
    float *buf = (float *)malloc(D * sizeof(float));
    int *idxbuf = (int *)malloc(D * sizeof(int));
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            for (int d = 0; d < D; d++) {
                buf[d] = A->data->data[(o * D + d) * inner + i];
                idxbuf[d] = d;
            }
            /* 排序索引（升序） */
            for (int a = 0; a < D; a++)
                for (int b = a + 1; b < D; b++)
                    if (buf[idxbuf[b]] < buf[idxbuf[a]]) { int t = idxbuf[a]; idxbuf[a] = idxbuf[b]; idxbuf[b] = t; }
            /* 平均排名处理并列 */
            for (int pos = 0; pos < D; ) {
                int end = pos + 1;
                while (end < D && buf[idxbuf[end]] == buf[idxbuf[pos]]) end++;
                float avg_rank = (pos + end - 1) / 2.0f;
                for (int k = pos; k < end; k++)
                    out->data[(o * D + idxbuf[k]) * inner + i] = avg_rank / (D - 1 > 0 ? D - 1 : 1);
                pos = end;
            }
        }
    }
    free(buf); free(idxbuf);
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_CS_RANK, c, prev, 1);
}
/* cross_section_quantile: 沿 dim 将值截断到 [q, 1-q] 分位数范围（STE） */
Var *q_cross_section_quantile(const Var *A, int dim, float q) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    if (!(q > 0.0f && q < 1.0f)) {   /* S124（撤销 S121 的过度收紧）：本算子语义是「截断到 [q,1-q]
                                       *   分位区间」（见函数头注释与 bed2/P20 用例）——q=0.75 与
                                       *   q=0.25 是同一个双侧压缩，都是合法调用；真正的定义域是 (0,1)，
                                       *   只拒 NaN（(int)(NaN*D) 是 UB）与端点退化值。 */
        fprintf(stderr, "quanta[ERROR]: q_cross_section_quantile q=%g 须落在 (0,1)\n", q);
        return NULL;
    }    Tensor *out = tensor_empty_like(A->data);
    CrossSectionCtx *c = (CrossSectionCtx *)calloc(1, sizeof(CrossSectionCtx));
    c->dim = dim; c->eps = q;
    int nd = A->data->ndim;
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) {                 /* B73（qgate6:cross-dim8 ASan 堆越界写）：
                                       *   只做了负轴归一，没有上界。ndim==8（合法上限）时
                                       *   shape[8] 落在 stride[0] 上，被当作 D 使用，
                                       *   于是 out->data[(o*D+d)*inner+i] 直接越界读写。 */
        fprintf(stderr, "quanta[ERROR]: %s dim 越界（nd=%d）\n", __func__, nd); return NULL; }
    int outer = 1, inner = 1;
    for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
    int D = A->data->shape[dim];
    float *buf = (float *)malloc(D * sizeof(float));
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            for (int d = 0; d < D; d++) buf[d] = A->data->data[(o * D + d) * inner + i];
            /* 简单选择排序找分位数 */
            for (int a = 0; a < D; a++)
                for (int b = a + 1; b < D; b++)
                    if (buf[b] < buf[a]) { float t = buf[a]; buf[a] = buf[b]; buf[b] = t; }
            int lo = (int)(q * D), hi = (int)((1 - q) * D);
            if (lo < 0) lo = 0;
            if (lo >= D) lo = D - 1;      /* B76（B 审计 P1 项）：只夹了 hi，q>1 时 buf[lo] 越界读 */
            if (hi < 0) hi = 0;
            if (hi >= D) hi = D - 1;
            /* S124：两个 cut 由 q 与 1-q 给出，不保证 lo<=hi（q=0.75 ⇒ lo=0.75D > hi=0.25D）。
             *   旧实现在这种情况下让 `v < vlo ? vlo : (v > vhi ? vhi : v)` 对**所有** v 命中第一支
             *   ⇒ 整条截面被压成同一个端点值（有限但全是垃圾），反向又因「输出 != 输入」恒给 0 梯度。
             *   排序后 q 与 1-q 等价，与函数自身的 [q,1-q] 文档语义一致（能力不缩，垃圾消失）。 */
            if (lo > hi) { int sw = lo; lo = hi; hi = sw; }
            float vlo = buf[lo], vhi = buf[hi];
            for (int d = 0; d < D; d++) {
                int idx = (o * D + d) * inner + i;
                float v = A->data->data[idx];
                out->data[idx] = v < vlo ? vlo : (v > vhi ? vhi : v);
            }
        }
    }
    free(buf);
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_CS_QUANTILE, c, prev, 1);
}
/* neutralize: 对 factors 线性回归取残差（最小二乘）。A:[N,F], factors:[N,K] -> residual:[N,F] */
Var *q_neutralize(const Var *A, const Var *factors, int dim) {
    int N = A->data->shape[0], F = A->data->ndim > 1 ? A->data->shape[1] : 1;
    int K = factors->data->ndim > 1 ? factors->data->shape[1] : 1;
    (void)dim;
    Tensor *out = tensor_create(A->data->ndim, A->data->shape);
    /* 简单线性回归：beta = (X^T X)^-1 X^T Y，residual = Y - X beta */
    /* 为数值稳定，使用归一化方程。K 通常很小（行业/市值因子数） */
    float *XtX = (float *)calloc(K * K, sizeof(float));
    float *XtY = (float *)calloc(K * F, sizeof(float));
    float *beta = (float *)calloc(K * F, sizeof(float));
    for (int i = 0; i < N; i++) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图先物化（连续时零开销） */
        for (int k = 0; k < K; k++) {
            float xik = factors->data->data[i * K + k];
            for (int l = 0; l < K; l++) XtX[k * K + l] += xik * factors->data->data[i * K + l];
            for (int f = 0; f < F; f++) XtY[k * F + f] += xik * A->data->data[i * F + f];
        }
    }
    /* 高斯消元解 beta（K 小） */
    for (int f = 0; f < F; f++) {
        float *a = (float *)malloc(K * (K + 1) * sizeof(float));
        for (int k = 0; k < K; k++) {
            for (int l = 0; l < K; l++) a[k * (K + 1) + l] = XtX[k * K + l];
            a[k * (K + 1) + K] = XtY[k * F + f];
        }
        for (int col = 0; col < K; col++) {
            int piv = col;
            for (int r = col + 1; r < K; r++)
                if (fabsf(a[r * (K + 1) + col]) > fabsf(a[piv * (K + 1) + col])) piv = r;
            if (piv != col) for (int c2 = 0; c2 <= K; c2++) { float t = a[col*(K+1)+c2]; a[col*(K+1)+c2] = a[piv*(K+1)+c2]; a[piv*(K+1)+c2] = t; }
            float d = a[col * (K + 1) + col];
            if (fabsf(d) < 1e-12f) continue;
            for (int r = 0; r < K; r++) if (r != col) {
                float factor = a[r * (K + 1) + col] / d;
                for (int c2 = col; c2 <= K; c2++) a[r * (K + 1) + c2] -= factor * a[col * (K + 1) + c2];
            }
        }
        for (int k = 0; k < K; k++) {
            float d = a[k * (K + 1) + k];
            beta[k * F + f] = fabsf(d) > 1e-12 ? a[k * (K + 1) + K] / d : 0;
        }
        free(a);
    }
    for (int i = 0; i < N; i++) {
        for (int f = 0; f < F; f++) {
            float pred = 0;
            for (int k = 0; k < K; k++) pred += factors->data->data[i * K + k] * beta[k * F + f];
            out->data[i * F + f] = A->data->data[i * F + f] - pred;
        }
    }
    free(XtX); free(XtY); free(beta);
    Var *prev[2] = {(Var *)A, (Var *)factors};
    return var_node(out, OP_NEUTRALIZE, NULL, prev, 2);
}
/* drawdown: 沿 dim 计算回撤序列 = (cummax - x) / cummax */
Var *q_drawdown(const Var *A, int dim) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    if (!A || !A->data) return NULL;
    Tensor *out = tensor_empty_like(A->data);
    RankCtx *c = (RankCtx *)calloc(1, sizeof(RankCtx));
    c->dim = dim;
    int nd = A->data->ndim;
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) {                 /* B73（qgate6:cross-dim8 ASan 堆越界写）：
                                       *   只做了负轴归一，没有上界。ndim==8（合法上限）时
                                       *   shape[8] 落在 stride[0] 上，被当作 D 使用，
                                       *   于是 out->data[(o*D+d)*inner+i] 直接越界读写。 */
        fprintf(stderr, "quanta[ERROR]: %s dim 越界（nd=%d）\n", __func__, nd); return NULL; }
    int outer = 1, inner = 1;
    for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
    int D = A->data->shape[dim];
    #pragma omp parallel for schedule(static, 64)
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            float cmax = -1e30f;
            for (int d = 0; d < D; d++) {
                int idx = (o * D + d) * inner + i;
                float v = A->data->data[idx];
                if (v > cmax) cmax = v;
                out->data[idx] = cmax > 0 ? (cmax - v) / cmax : 0;
            }
        }
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_DRAWDOWN, c, prev, 1);
}
/* turnover: 沿 dim 计算换手率 = sum(|pos[t] - pos[t-1]|) */
Var *q_turnover(const Var *position, int dim) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    position = q_contig_node(position); if (!position) return NULL;
    int nd = position->data->ndim;
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) {                 /* B73（qgate6:cross-dim8 ASan 堆越界写）：
                                       *   只做了负轴归一，没有上界。ndim==8（合法上限）时
                                       *   shape[8] 落在 stride[0] 上，被当作 D 使用，
                                       *   于是 out->data[(o*D+d)*inner+i] 直接越界读写。 */
        fprintf(stderr, "quanta[ERROR]: %s dim 越界（nd=%d）\n", __func__, nd); return NULL; }
    int outer = 1, inner = 1;
    for (int d = 0; d < dim; d++) outer *= position->data->shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= position->data->shape[d];
    int D = position->data->shape[dim];
    /* 输出形状：去掉 dim（标量 per outer*inner） */
    int out_ndim = nd - 1;
    int out_shape[Q_MAX_DIM];
    int oi = 0;
    for (int d = 0; d < nd; d++) if (d != dim) out_shape[oi++] = position->data->shape[d];
    Tensor *out = tensor_create(out_ndim, out_shape);
    RankCtx *c = (RankCtx *)calloc(1, sizeof(RankCtx));
    c->dim = dim;
    #pragma omp parallel for schedule(static, 64)
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            float sum = 0;
            for (int d = 1; d < D; d++) {
                float cur = position->data->data[(o * D + d) * inner + i];
                float prev = position->data->data[(o * D + d - 1) * inner + i];
                sum += fabsf(cur - prev);
            }
            out->data[o * inner + i] = sum;
        }
    }
    Var *prev[1] = {(Var *)position};
    return var_node(out, OP_TURNOVER, c, prev, 1);
}
/* pairwise_ranking_loss: pred/target 形状 [N,2]，对每对 (pred0,pred1) 和 (target0,target1)，
 * 如果 target0 > target1，损失 = max(0, margin - (pred0 - pred1))；反之对称。
 * 返回均值标量。 */
Var *q_pairwise_ranking_loss(const Var *pred, const Var *target, float margin) {
    int N = pred->data->shape[0];
    Tensor *out = tensor_create(1, (int[1]){1});
    PairwiseRankCtx *c = (PairwiseRankCtx *)calloc(1, sizeof(PairwiseRankCtx));
    c->n = N; c->margin = margin;
    float loss = 0;
    for (int i = 0; i < N; i++) {
        float p0 = pred->data->data[i * 2], p1 = pred->data->data[i * 2 + 1];
        float t0 = target->data->data[i * 2], t1 = target->data->data[i * 2 + 1];
        if (t0 > t1) {
            float diff = p0 - p1;
            if (diff < margin) loss += margin - diff;
        } else if (t1 > t0) {
            float diff = p1 - p0;
            if (diff < margin) loss += margin - diff;
        }
    }
    out->data[0] = loss / (N > 0 ? N : 1);
    Var *prev[2] = {(Var *)pred, (Var *)target};
    return var_node(out, OP_PAIRWISE_RANK, c, prev, 2);
}

/* ===================== R260-R270: 金融横截面算子扩展 ===================== */

/* ---- 辅助函数：逆正态 CDF（probit）----
 * 使用 Acklam 算法的简化有理逼近，精度 ~1e-9。
 * 输入 p ∈ (0,1)，输出标准正态分布的分位数。 */
static float inv_normal_cdf(float p) {
    if (p <= 0.0f) return -10.0f;
    if (p >= 1.0f) return 10.0f;
    /* 有理逼近系数（Acklam's algorithm，简化版） */
    static const float a[] = {-3.969683028665376e+01f, 2.209460984245205e+02f,
                              -2.759285104469687e+02f, 1.383577518672690e+02f,
                              -3.066479806614716e+01f, 2.506628277459239e+00f};
    static const float b[] = {-5.447609879822406e+01f, 1.615858368580409e+02f,
                              -1.556989798598866e+02f, 6.680131188771972e+01f,
                              -1.328068155288572e+01f};
    static const float c[] = {-7.784894002430293e-03f, -3.223964580411365e-01f,
                              -2.400758277161838e+00f, -2.549732539343734e+00f,
                              4.374664141464968e+00f, 2.938163982698783e+00f};
    static const float d[] = {7.784695709041462e-03f, 3.224671290700398e-01f,
                              2.445134137142996e+00f, 3.754408661907416e+00f};
    float p_low = 0.02425f, p_high = 1.0f - p_low;
    float q, r;
    if (p < p_low) {
        q = sqrtf(-2.0f * logf(p));
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0f);
    } else if (p <= p_high) {
        q = p - 0.5f;
        r = q * q;
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q /
               (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0f);
    } else {
        q = sqrtf(-2.0f * logf(1.0f - p));
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0f);
    }
}

/* ---- 辅助：沿 dim 计算排名（归一化到 [0,1]，平均排名处理并列） ---- */
static void cs_rank_array(const float *src, int D, float *out) {
    int *idxbuf = (int *)malloc(D * sizeof(int));
    for (int d = 0; d < D; d++) idxbuf[d] = d;
    /* 简单排序 */
    for (int a = 0; a < D; a++)
        for (int b = a + 1; b < D; b++)
            if (src[idxbuf[b]] < src[idxbuf[a]]) {
                int t = idxbuf[a]; idxbuf[a] = idxbuf[b]; idxbuf[b] = t;
            }
    /* 平均排名处理并列，归一化到 [0,1] */
    for (int pos = 0; pos < D; ) {
        int end = pos + 1;
        while (end < D && src[idxbuf[end]] == src[idxbuf[pos]]) end++;
        float avg_rank = (pos + end - 1) / 2.0f;
        float norm = (D > 1) ? avg_rank / (D - 1) : 0.5f;
        for (int k = pos; k < end; k++) out[idxbuf[k]] = norm;
        pos = end;
    }
    free(idxbuf);
}

/* ---- cs_rank_gauss: 横截面高斯化排名（rank → inverse normal CDF）----
 * STE：前向硬排名 + 正态化，反向梯度直通 */
Var *q_cs_rank_gauss(const Var *A, int dim) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    Tensor *out = tensor_empty_like(A->data);
    RankCtx *c = (RankCtx *)calloc(1, sizeof(RankCtx));
    c->dim = dim;
    int nd = A->data->ndim;
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) {                 /* B73（qgate6:cross-dim8 ASan 堆越界写）：
                                       *   只做了负轴归一，没有上界。ndim==8（合法上限）时
                                       *   shape[8] 落在 stride[0] 上，被当作 D 使用，
                                       *   于是 out->data[(o*D+d)*inner+i] 直接越界读写。 */
        fprintf(stderr, "quanta[ERROR]: %s dim 越界（nd=%d）\n", __func__, nd); return NULL; }
    int outer = 1, inner = 1;
    for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
    int D = A->data->shape[dim];
    float *rankbuf = (float *)malloc(D * sizeof(float));
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            float *row = (float *)A->data->data + (size_t)o * D * inner + i;
            float *outrow = out->data + (size_t)o * D * inner + i;
            /* 先算排名值 */
            float src_vals[1024];
            if (D <= 1024) {
                for (int d = 0; d < D; d++) src_vals[d] = row[d * inner];
                cs_rank_array(src_vals, D, rankbuf);
            } else {
                float *sv = (float *)malloc(D * sizeof(float));
                for (int d = 0; d < D; d++) sv[d] = row[d * inner];
                cs_rank_array(sv, D, rankbuf);
                free(sv);
            }
            /* 排名 [0,1] → 夹到 (0,1) → 逆正态 CDF */
            for (int d = 0; d < D; d++) {
                float r = rankbuf[d];
                r = fmaxf(1e-6f, fminf(1.0f - 1e-6f, r));
                outrow[d * inner] = inv_normal_cdf(r);
            }
        }
    }
    free(rankbuf);
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_CS_RANK_GAUSS, c, prev, 1);
}

/* ---- cs_quantile_norm: 横截面分位数归一化 ----
 * 与 rank_gauss 类似，但排名映射到更均匀的分位数位置
 * （Blom 公式：(rank - 3/8)/(n + 1/4)），再转正态。STE 梯度。 */
Var *q_cs_quantile_norm(const Var *A, int dim) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    Tensor *out = tensor_empty_like(A->data);
    RankCtx *c = (RankCtx *)calloc(1, sizeof(RankCtx));
    c->dim = dim;
    int nd = A->data->ndim;
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) {                 /* B73（qgate6:cross-dim8 ASan 堆越界写）：
                                       *   只做了负轴归一，没有上界。ndim==8（合法上限）时
                                       *   shape[8] 落在 stride[0] 上，被当作 D 使用，
                                       *   于是 out->data[(o*D+d)*inner+i] 直接越界读写。 */
        fprintf(stderr, "quanta[ERROR]: %s dim 越界（nd=%d）\n", __func__, nd); return NULL; }
    int outer = 1, inner = 1;
    for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
    int D = A->data->shape[dim];
    float *rankbuf = (float *)malloc(D * sizeof(float));
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            float src_vals[1024];
            if (D <= 1024) {
                for (int d = 0; d < D; d++)
                    src_vals[d] = A->data->data[(o * D + d) * inner + i];
                cs_rank_array(src_vals, D, rankbuf);
            } else {
                float *sv = (float *)malloc(D * sizeof(float));
                for (int d = 0; d < D; d++)
                    sv[d] = A->data->data[(o * D + d) * inner + i];
                cs_rank_array(sv, D, rankbuf);
                free(sv);
            }
            /* Blom 公式调整分位数位置：(r * (D-1) + 0.375) / (D + 0.25) */
            for (int d = 0; d < D; d++) {
                float raw_rank = rankbuf[d] * (D - 1);  /* 还原到 0..D-1 */
                float p = (raw_rank + 0.375f) / (D + 0.25f);  /* Blom */
                p = fmaxf(1e-6f, fminf(1.0f - 1e-6f, p));
                out->data[(o * D + d) * inner + i] = inv_normal_cdf(p);
            }
        }
    }
    free(rankbuf);
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_CS_QUANTILE_NORM, c, prev, 1);
}

/* ---- cs_zscore_robust: 稳健 z-score（中位数 + MAD）----
 * z = (x - median) / (MAD * 1.4826)，其中 1.4826 是正态分布下 MAD→σ 的系数
 * 使用 STE：前向计算稳健 z-score，反向梯度直通（排名类操作不可微） */
static float select_kth(float *arr, int n, int k) {
    /* 快速选择（简化版，小数据可用） */
    for (int low = 0, high = n - 1; low < high; ) {
        float pivot = arr[k];
        int i = low, j = high;
        while (i <= j) {
            while (arr[i] < pivot) i++;
            while (arr[j] > pivot) j--;
            if (i <= j) {
                float t = arr[i]; arr[i] = arr[j]; arr[j] = t;
                i++; j--;
            }
        }
        if (j < k) low = i;
        if (k < i) high = j;
    }
    return arr[k];
}

Var *q_cs_zscore_robust(const Var *A, int dim, float eps) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    Tensor *out = tensor_empty_like(A->data);
    RobustZscoreCtx *c = (RobustZscoreCtx *)calloc(1, sizeof(RobustZscoreCtx));
    c->dim = dim; c->eps = eps;
    int nd = A->data->ndim;
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) {                 /* B73（qgate6:cross-dim8 ASan 堆越界写）：
                                       *   只做了负轴归一，没有上界。ndim==8（合法上限）时
                                       *   shape[8] 落在 stride[0] 上，被当作 D 使用，
                                       *   于是 out->data[(o*D+d)*inner+i] 直接越界读写。 */
        fprintf(stderr, "quanta[ERROR]: %s dim 越界（nd=%d）\n", __func__, nd); return NULL; }
    int outer = 1, inner = 1;
    for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
    int D = A->data->shape[dim];
    float *buf = (float *)malloc(D * sizeof(float));
    float *abuf = (float *)malloc(D * sizeof(float));
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            for (int d = 0; d < D; d++) {
                buf[d] = A->data->data[(o * D + d) * inner + i];
                abuf[d] = buf[d];
            }
            /* 中位数 */
            float med = select_kth(abuf, D, D / 2);
            /* MAD = median(|x - median|) */
            for (int d = 0; d < D; d++) abuf[d] = fabsf(buf[d] - med);
            float mad = select_kth(abuf, D, D / 2);
            float scale = mad * 1.4826f + eps;  /* 1.4826 ≈ 1/(Φ^(-1)(3/4)) */
            for (int d = 0; d < D; d++) {
                out->data[(o * D + d) * inner + i] = (buf[d] - med) / scale;
            }
        }
    }
    free(buf); free(abuf);
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_CS_ZSCORE_ROBUST, c, prev, 1);
}

/* ---- cs_decile: 横截面十分组（decile）----
 * 将横截面的值分为 10 组，输出组号 [0, 9]。STE 梯度。 */
Var *q_cs_decile(const Var *A, int dim) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    Tensor *out = tensor_empty_like(A->data);
    DecileCtx *c = (DecileCtx *)calloc(1, sizeof(DecileCtx));
    c->dim = dim;
    int nd = A->data->ndim;
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) {                 /* B73（qgate6:cross-dim8 ASan 堆越界写）：
                                       *   只做了负轴归一，没有上界。ndim==8（合法上限）时
                                       *   shape[8] 落在 stride[0] 上，被当作 D 使用，
                                       *   于是 out->data[(o*D+d)*inner+i] 直接越界读写。 */
        fprintf(stderr, "quanta[ERROR]: %s dim 越界（nd=%d）\n", __func__, nd); return NULL; }
    int outer = 1, inner = 1;
    for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
    int D = A->data->shape[dim];
    float *rankbuf = (float *)malloc(D * sizeof(float));
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            float src_vals[1024];
            if (D <= 1024) {
                for (int d = 0; d < D; d++)
                    src_vals[d] = A->data->data[(o * D + d) * inner + i];
                cs_rank_array(src_vals, D, rankbuf);
            } else {
                float *sv = (float *)malloc(D * sizeof(float));
                for (int d = 0; d < D; d++)
                    sv[d] = A->data->data[(o * D + d) * inner + i];
                cs_rank_array(sv, D, rankbuf);
                free(sv);
            }
            for (int d = 0; d < D; d++) {
                float r = rankbuf[d];  /* [0, 1] */
                int dec = (int)(r * 10.0f);
                if (dec >= 10) dec = 9;
                if (dec < 0) dec = 0;
                out->data[(o * D + d) * inner + i] = (float)dec;
            }
        }
    }
    free(rankbuf);
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_CS_DECILE, c, prev, 1);
}

/* ---- cumulative_return: 累计收益率 = cumprod(1 + r) - 1 ----
 * 沿 dim 累积。输出形状与输入相同。可微。 */
Var *q_cumulative_return(const Var *A, int dim) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    Tensor *out = tensor_empty_like(A->data);
    CumsumCtx *c = (CumsumCtx *)calloc(1, sizeof(CumsumCtx));
    c->dim = dim;
    int nd = A->data->ndim;
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) {                 /* B73（qgate6:cross-dim8 ASan 堆越界写）：
                                       *   只做了负轴归一，没有上界。ndim==8（合法上限）时
                                       *   shape[8] 落在 stride[0] 上，被当作 D 使用，
                                       *   于是 out->data[(o*D+d)*inner+i] 直接越界读写。 */
        fprintf(stderr, "quanta[ERROR]: %s dim 越界（nd=%d）\n", __func__, nd); return NULL; }
    int outer = 1, inner = 1;
    for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
    int D = A->data->shape[dim];
    #pragma omp parallel for schedule(static, 64)
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            float cum = 1.0f;
            for (int d = 0; d < D; d++) {
                int idx = (o * D + d) * inner + i;
                cum *= (1.0f + A->data->data[idx]);
                out->data[idx] = cum - 1.0f;
            }
        }
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_CUMULATIVE_RETURN, c, prev, 1);
}

/* ---- drawdown_from_peak: 从高点回撤序列 ----
 * 与 q_drawdown 语义相同，作为更清晰的别名存在。
 * 为节省代码量，直接复用 OP_DRAWDOWN 的反向逻辑。 */
Var *q_drawdown_from_peak(const Var *A, int dim) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    Var *dd = q_drawdown(A, dim);
    /* 复用 OP_DRAWDOWN，无需新 op */
    return dd;
}

/* ---- rolling_corr: 滚动相关系数 ----
 * 沿 dim 计算 A 和 B 的滚动窗口相关系数。
 * 前向：对每个位置 t，取 [t-window+1, t] 窗口计算 Pearson 相关。
 * 预热期（t < window-1）填 0。严格因果（只用历史）。 */
Var *q_rolling_corr(const Var *A, const Var *B, int dim, int window) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    Tensor *out = tensor_empty_like(A->data);
    RollingCtx *c = (RollingCtx *)calloc(1, sizeof(RollingCtx));
    c->dim = dim; c->window = window;
    int nd = A->data->ndim;
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) {                 /* B73（qgate6:cross-dim8 ASan 堆越界写）：
                                       *   只做了负轴归一，没有上界。ndim==8（合法上限）时
                                       *   shape[8] 落在 stride[0] 上，被当作 D 使用，
                                       *   于是 out->data[(o*D+d)*inner+i] 直接越界读写。 */
        fprintf(stderr, "quanta[ERROR]: %s dim 越界（nd=%d）\n", __func__, nd); return NULL; }
    int outer = 1, inner = 1;
    for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
    int D = A->data->shape[dim];
    #pragma omp parallel for schedule(static, 64)
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            for (int t = 0; t < D; t++) {
                int idx = (o * D + t) * inner + i;
                int start = t >= window ? t - window + 1 : 0;
                int cnt = t - start + 1;
                if (cnt < 2) { out->data[idx] = 0.0f; continue; }
                float ma = 0, mb = 0;
                for (int j = start; j <= t; j++) {
                    ma += A->data->data[(o * D + j) * inner + i];
                    mb += B->data->data[(o * D + j) * inner + i];
                }
                ma /= cnt; mb /= cnt;
                float num = 0, da = 0, db = 0;
                for (int j = start; j <= t; j++) {
                    float xa = A->data->data[(o * D + j) * inner + i] - ma;
                    float xb = B->data->data[(o * D + j) * inner + i] - mb;
                    num += xa * xb;
                    da += xa * xa;
                    db += xb * xb;
                }
                float denom = sqrtf(da * db);
                out->data[idx] = (denom > 1e-12f) ? num / denom : 0.0f;
            }
        }
    }
    Var *prev[2] = {(Var *)A, (Var *)B};
    return var_node(out, OP_ROLLING_CORR, c, prev, 2);
}

/* ---- rolling_beta: 滚动 Beta ----
 * beta = cov(A, benchmark) / var(benchmark)
 * 严格因果，预热期填 1（默认 beta=1）。 */
Var *q_rolling_beta(const Var *A, const Var *benchmark, int dim, int window) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    Tensor *out = tensor_empty_like(A->data);
    RollingCtx *c = (RollingCtx *)calloc(1, sizeof(RollingCtx));
    c->dim = dim; c->window = window;
    int nd = A->data->ndim;
    if (dim < 0) dim += nd;
    if (dim < 0 || dim >= nd) {                 /* B73（qgate6:cross-dim8 ASan 堆越界写）：
                                       *   只做了负轴归一，没有上界。ndim==8（合法上限）时
                                       *   shape[8] 落在 stride[0] 上，被当作 D 使用，
                                       *   于是 out->data[(o*D+d)*inner+i] 直接越界读写。 */
        fprintf(stderr, "quanta[ERROR]: %s dim 越界（nd=%d）\n", __func__, nd); return NULL; }
    int outer = 1, inner = 1;
    for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
    int D = A->data->shape[dim];
    #pragma omp parallel for schedule(static, 64)
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            for (int t = 0; t < D; t++) {
                int idx = (o * D + t) * inner + i;
                int start = t >= window ? t - window + 1 : 0;
                int cnt = t - start + 1;
                if (cnt < 2) { out->data[idx] = 1.0f; continue; }
                float ma = 0, mb = 0;
                for (int j = start; j <= t; j++) {
                    ma += A->data->data[(o * D + j) * inner + i];
                    mb += benchmark->data->data[(o * D + j) * inner + i];
                }
                ma /= cnt; mb /= cnt;
                float cov = 0, var_b = 0;
                for (int j = start; j <= t; j++) {
                    float da = A->data->data[(o * D + j) * inner + i] - ma;
                    float db = benchmark->data->data[(o * D + j) * inner + i] - mb;
                    cov += da * db;
                    var_b += db * db;
                }
                out->data[idx] = (var_b > 1e-12f) ? cov / var_b : 1.0f;
            }
        }
    }
    Var *prev[2] = {(Var *)A, (Var *)benchmark};
    return var_node(out, OP_ROLLING_BETA, c, prev, 2);
}

/* ===================== R154-R160: 归一化与池化算子 ===================== */
/* group_norm: [N,C,*] 沿空间维 + 每组通道做归一化 */
Var *q_group_norm(const Var *A, int G, const Var *gamma, const Var *beta, float eps) {
    if (!A || !A->data) return NULL;
    if (A->data->ndim < 2) {
        fprintf(stderr, "quanta[ERROR]: q_group_norm 需要 >=2 维（实为 %d 维）\n", A->data->ndim);
        return NULL;
    }
    int N = A->data->shape[0], C = A->data->shape[1];
    if (G <= 0 || C % G != 0) {
        fprintf(stderr, "quanta[ERROR]: q_group_norm 需要 0<G<=C 且 C 整除 G（G=%d C=%d）\n", G, C);
        return NULL;
    }
    gamma = norm_const_like(gamma, C, 1.0f);   /* v8：仿射可选 */
    beta  = norm_const_like(beta,  C, 0.0f);
    int spatial = 1;
    for (int d = 2; d < A->data->ndim; d++) spatial *= A->data->shape[d];
    Tensor *out = tensor_empty_like(A->data);
    GroupNormCtx *c = (GroupNormCtx *)calloc(1, sizeof(GroupNormCtx));
    c->G = G; c->C = C; c->spatial = spatial; c->eps = eps;
    c->x = tensor_create(A->data->ndim, A->data->shape);
    tensor_copy(c->x, A->data);            /* stride 感知：视图输入的校正副本 */
    /* E95（B 审计 P1-24 + qgate6:gn-view）：下面整段按 `(n*C+c)*spatial+s` 扁平索引，
     *   却读 A->data（视图时那是错的元素位）——c->x 已经是 stride 正确的副本，
     *   改读它即可让「视图输入」与「物化输入」给出逐位相同的结果（不加任何使用限制）。 */
    if (gamma && gamma->data && gamma->data->size < C) {
        fprintf(stderr, "quanta[ERROR]: q_group_norm gamma 长度 %d < C=%d\n", gamma->data->size, C); return NULL; }
    if (beta && beta->data && beta->data->size < C) {
        fprintf(stderr, "quanta[ERROR]: q_group_norm beta 长度 %d < C=%d\n", beta->data->size, C); return NULL; }
    const float *xs = c->x->data;
    int Cg = C / G;
    #pragma omp parallel for schedule(static, 4)
    for (int n = 0; n < N; n++) {
        for (int g = 0; g < G; g++) {
            float sum = 0, sum2 = 0;
            int cnt = Cg * spatial;
            for (int cidx = 0; cidx < Cg; cidx++) {
                for (int s = 0; s < spatial; s++) {
                    int idx = ((n * C + g * Cg + cidx) * spatial) + s;
                    float v = xs[idx];                              /* E95：读校正副本 */
                    sum += v; sum2 += v * v;
                }
            }
            float mean = sum / cnt;
            float var = sum2 / cnt - mean * mean;
            float invstd = 1.0f / sqrtf(var + eps);
            for (int cidx = 0; cidx < Cg; cidx++) {
                float gm = gamma->data->data[g * Cg + cidx];
                float bt = beta->data->data[g * Cg + cidx];
                for (int s = 0; s < spatial; s++) {
                    int idx = ((n * C + g * Cg + cidx) * spatial) + s;
                    out->data[idx] = gm * (xs[idx] - mean) * invstd + bt;   /* E95 */
                }
            }
        }
    }
    Var *prev[3] = {(Var *)A, (Var *)gamma, (Var *)beta};
    return var_node(out, OP_GROUPNORM, c, prev, 3);
}
/* instance_norm = group_norm(G=C) */
Var *q_instance_norm(const Var *A, const Var *gamma, const Var *beta, float eps) {
    int C = A->data->shape[1];
    return q_group_norm(A, C, gamma, beta, eps);
}
/* max_pool1d: [N,C,T] -> [N,C,T']，kernel/stride */
Var *q_max_pool1d(const Var *A, int kernel, int stride) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    if (!gate_tensor_("q_max_pool1d", A)) return NULL;
    if (A->data->ndim != 3) { fprintf(stderr, "quanta[ERROR]: q_max_pool1d 需要 [N,C,T]\n"); return NULL; }
    if (kernel < 1 || stride < 1 || kernel > A->data->shape[2]) {
        fprintf(stderr, "quanta[ERROR]: q_max_pool1d kernel=%d stride=%d 与 T=%d 不兼容\n",
                kernel, stride, A->data->shape[2]);
        return NULL;
    }
    int N = A->data->shape[0], C = A->data->shape[1], T = A->data->shape[2];
    int T_out = (T - kernel) / stride + 1;
    if (T_out < 1) { fprintf(stderr, "quanta[ERROR]: q_max_pool1d 输出宽度 <1\n"); return NULL; }
    int out_shape[3] = {N, C, T_out};
    Tensor *out = tensor_create(3, out_shape);
    Pool1DCtx *c = (Pool1DCtx *)calloc(1, sizeof(Pool1DCtx));
    c->kernel = kernel; c->stride = stride; c->T_in = T; c->T_out = T_out;
    #pragma omp parallel for schedule(static, 4) collapse(2)
    for (int n = 0; n < N; n++) {
        for (int ch = 0; ch < C; ch++) {
            for (int t = 0; t < T_out; t++) {
                float mx = -1e30f; int win_nan = 0;
                for (int k = 0; k < kernel; k++) {
                    int idx = (n * C + ch) * T + t * stride + k;
                    float v = A->data->data[idx];
                    if (isnan(v)) { win_nan = 1; break; }     /* v8(F9): 窗口含 NaN → 输出 NaN，不静默忽略 */
                    if (v > mx) mx = v;
                }
                out->data[(n * C + ch) * T_out + t] = win_nan ? (float)NAN : mx;
            }
        }
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_MAXPOOL1D, c, prev, 1);
}
/* avg_pool1d */
Var *q_avg_pool1d(const Var *A, int kernel, int stride) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    if (!gate_tensor_("q_avg_pool1d", A)) return NULL;
    if (A->data->ndim != 3 || kernel < 1 || stride < 1 || kernel > A->data->shape[2]) {
        fprintf(stderr, "quanta[ERROR]: q_avg_pool1d kernel=%d stride=%d ndim=%d 非法\n",
                kernel, stride, A->data->ndim);
        return NULL;
    }
    int N = A->data->shape[0], C = A->data->shape[1], T = A->data->shape[2];
    int T_out = (T - kernel) / stride + 1;
    if (T_out < 1) { fprintf(stderr, "quanta[ERROR]: q_avg_pool1d 输出宽度 <1\n"); return NULL; }
    int out_shape[3] = {N, C, T_out};
    Tensor *out = tensor_create(3, out_shape);
    Pool1DCtx *c = (Pool1DCtx *)calloc(1, sizeof(Pool1DCtx));
    c->kernel = kernel; c->stride = stride; c->T_in = T; c->T_out = T_out;
    float invk = 1.0f / kernel;
    #pragma omp parallel for schedule(static, 4) collapse(2)
    for (int n = 0; n < N; n++) {
        for (int ch = 0; ch < C; ch++) {
            for (int t = 0; t < T_out; t++) {
                float sum = 0;
                for (int k = 0; k < kernel; k++)
                    sum += A->data->data[(n * C + ch) * T + t * stride + k];
                out->data[(n * C + ch) * T_out + t] = sum * invk;
            }
        }
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_AVGPOOL1D, c, prev, 1);
}
/* adaptive_avg_pool1d: 自适应平均池化到 output_size */
Var *q_adaptive_avg_pool1d(const Var *A, int output_size) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    if (!gate_tensor_("q_adaptive_avg_pool1d", A)) return NULL;
    int NN_ = A->data->shape[0], CC_ = A->data->shape[1], TT_ = A->data->shape[2];
    if (A->data->ndim != 3 || output_size < 1 || output_size > TT_) {
        fprintf(stderr, "quanta[ERROR]: q_adaptive_avg_pool1d output_size=%d 需 1..T(%d)（ndim=%d）\n",
                output_size, TT_, A->data->ndim);
        return NULL;
    }
    int N = NN_, C = CC_, T = TT_;
    int out_shape[3] = {N, C, output_size};
    Tensor *out = tensor_create(3, out_shape);
    Pool1DCtx *c = (Pool1DCtx *)calloc(1, sizeof(Pool1DCtx));
    /* kernel=stride=0 是「自适应分箱」标记：反向与正向共用 (t*T)/O 公式（v8 F12） */
    c->kernel = 0; c->stride = 0; c->T_in = T; c->T_out = output_size;
    #pragma omp parallel for schedule(static, 4) collapse(2)
    for (int n = 0; n < N; n++) {
        for (int ch = 0; ch < C; ch++) {
            for (int t = 0; t < output_size; t++) {
                int start = (t * T) / output_size;
                int end = ((t + 1) * T) / output_size;
                if (end <= start) end = start + 1;
                float sum = 0;
                for (int k = start; k < end; k++)
                    sum += A->data->data[(n * C + ch) * T + k];
                out->data[(n * C + ch) * output_size + t] = sum / (end - start);
            }
        }
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_AVGPOOL1D, c, prev, 1);
}

/* ===================== R179-R190: 张量操作 ===================== */
/* tile: 沿 dim 重复 reps 次 */
Var *q_tile(const Var *A, int dim, int reps) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    if (!gate_tensor_("q_tile", A)) return NULL;
    int nd = A->data->ndim;
    int d = check_dim_("q_tile", A->data, dim, 0);
    if (d < 0) return NULL;
    if (reps < 1) { fprintf(stderr, "quanta[ERROR]: q_tile reps=%d 须 >=1\n", reps); return NULL; }
    dim = d;
    int out_shape[Q_MAX_DIM];
    memcpy(out_shape, A->data->shape, sizeof(int) * nd);
    if ((long long)out_shape[dim] * reps > INT_MAX) {     /* B67：tile 后元素数溢出 */
        fprintf(stderr, "quanta[ERROR]: q_tile 结果元素数 %d*%d 超 int 上限\n", out_shape[dim], reps);
        return NULL;
    }
    out_shape[dim] *= reps;
    Tensor *out = tensor_create(nd, out_shape);
    if (!out) return NULL;
    TileCtx *c = (TileCtx *)calloc(1, sizeof(TileCtx));
    c->dim = dim; c->reps = reps;
    memcpy(c->orig_shape, A->data->shape, sizeof(int) * nd);
    c->orig_ndim = nd;
    int outer = 1, inner = 1, D = A->data->shape[dim];
    for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
    #pragma omp parallel for schedule(static, 4)
    for (int o = 0; o < outer; o++) {
        for (int r = 0; r < reps; r++) {
            for (int d = 0; d < D; d++) {
                for (int i = 0; i < inner; i++) {
                    int src = (o * D + d) * inner + i;
                    int dst = (o * (D * reps) + r * D + d) * inner + i;
                    out->data[dst] = A->data->data[src];
                }
            }
        }
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_TILE, c, prev, 1);
}
Var *q_repeat(const Var *A, int dim, int reps) { return q_tile(A, dim, reps); }
/* gather: 沿 dim 收集索引 */
Var *q_gather(const Var *A, int dim, const int *indices, int n) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    if (!gate_tensor_("q_gather", A)) return NULL;
    int nd = A->data->ndim;
    int d = check_dim_("q_gather", A->data, dim, 0);
    if (d < 0) return NULL;
    dim = d;
    if (n < 0 || (n > 0 && !indices)) {
        fprintf(stderr, "quanta[ERROR]: q_gather n=%d/indices 非法\n", n); return NULL;
    }
    /* v8：全索引先验界（含 torch 风格负索引换算），越界即拒绝——反向的 scatter 依赖同一保证 */
    for (int k = 0; k < n; k++) {
        int v = indices[k];
        if (v < 0) v += A->data->shape[dim];
        if (v < 0 || v >= A->data->shape[dim]) {
            fprintf(stderr, "quanta[ERROR]: q_gather indices[%d]=%d 越 out of [0,%d)\n",
                    k, indices[k], A->data->shape[dim]);
            return NULL;
        }
    }
    int out_shape[Q_MAX_DIM];
    memcpy(out_shape, A->data->shape, sizeof(int) * nd);
    out_shape[dim] = n;
    Tensor *out = tensor_create(nd, out_shape);
    GatherCtx *c = (GatherCtx *)calloc(1, sizeof(GatherCtx));
    c->dim = dim; c->n = n;
    c->indices = (int *)malloc(n * sizeof(int));
    memcpy(c->indices, indices, n * sizeof(int));
    int outer = 1, inner = 1;
    for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
    #pragma omp parallel for schedule(static, 4)
    for (int o = 0; o < outer; o++) {
        for (int k = 0; k < n; k++) {
            int src_d = indices[k];
            if (src_d < 0) src_d += A->data->shape[dim];
            for (int i = 0; i < inner; i++) {
                int src = (o * A->data->shape[dim] + src_d) * inner + i;
                int dst = (o * n + k) * inner + i;
                out->data[dst] = A->data->data[src];
            }
        }
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_GATHER, c, prev, 1);
}
/* one_hot: indices [n] -> [n, depth] */
Var *q_one_hot(const int *indices, int n, int depth) {
    if (n <= 0 || depth <= 0 || !indices) return NULL;   /* v8：负维曾造 size 负数 → arena 巨计 */
    if ((long long)n * depth > INT_MAX) {                 /* B67（qgate6:onehot-overflow：ASan 巨量分配） */
        fprintf(stderr, "quanta[ERROR]: q_one_hot n*depth=%lld 超 int 元素上限\n", (long long)n * depth);
        return NULL;
    }
    int sh[2] = {n, depth};
    Tensor *out = tensor_zeros(2, sh);
    if (!out) return NULL;
    for (int i = 0; i < n; i++) {
        int idx = indices[i];
        if (idx >= 0 && idx < depth) out->data[i * depth + idx] = 1.0f;
    }
    return var_input(out);
}
/* flatten: 展平 [start_dim, end_dim] */
Var *q_flatten(const Var *A, int start_dim, int end_dim) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    /* v8 H15（真实栈溢出修复）：start_dim>nd 时下方 out_shape[oi++] 会越过
     * Q_MAX_DIM 边界写栈——先做完整边界检查，再动任何形状。 */
    if (!A || !A->data) return NULL;
    int nd = A->data->ndim;
    if (start_dim < 0) start_dim += nd;
    if (end_dim < 0) end_dim += nd;
    if (start_dim < 0 || start_dim >= nd || end_dim >= nd || start_dim > end_dim || nd < 1) {
        fprintf(stderr, "quanta[ERROR]: q_flatten 非法维域 start=%d end=%d（ndim=%d）\n",
                start_dim, end_dim, nd);
        return NULL;
    }
    int out_shape[Q_MAX_DIM], oi = 0;
    for (int d = 0; d < start_dim; d++) out_shape[oi++] = A->data->shape[d];
    int merged = 1;
    for (int d = start_dim; d <= end_dim; d++) merged *= A->data->shape[d];
    out_shape[oi++] = merged;
    for (int d = end_dim + 1; d < nd; d++) out_shape[oi++] = A->data->shape[d];
    return q_reshape(A, oi, out_shape);
}
/* unsqueeze: 插入长度1的维度 */
Var *q_unsqueeze(const Var *A, int dim) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    if (!gate_tensor_("q_unsqueeze", A)) return NULL;
    int nd = A->data->ndim;
    if (dim < 0) dim += nd + 1;
    if (dim < 0 || dim > nd) {
        fprintf(stderr, "quanta[ERROR]: q_unsqueeze dim=%d 越界（ndim=%d）\n", dim, nd); return NULL;
    }
    if (nd + 1 > Q_MAX_DIM) { fprintf(stderr, "quanta[ERROR]: q_unsqueeze 将超出 Q_MAX_DIM\n"); return NULL; }
    int out_shape[Q_MAX_DIM], oi = 0;
    for (int d = 0; d < dim; d++) out_shape[oi++] = A->data->shape[d];
    out_shape[oi++] = 1;
    for (int d = dim; d < nd; d++) out_shape[oi++] = A->data->shape[d];
    return q_reshape(A, oi, out_shape);
}
/* squeeze: 移除长度1的维度 */
Var *q_squeeze(const Var *A, int dim) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    if (!gate_tensor_("q_squeeze", A)) return NULL;
    int nd = A->data->ndim;
    int d = check_dim_("q_squeeze", A->data, dim, 0);
    if (d < 0) return NULL;
    dim = d;
    if (A->data->shape[dim] != 1) return (Var *)A;
    int out_shape[Q_MAX_DIM], oi = 0;
    for (int d = 0; d < nd; d++) if (d != dim) out_shape[oi++] = A->data->shape[d];
    return q_reshape(A, oi, out_shape);
}
/* cumsum: 累积和 */
Var *q_cumsum(const Var *A, int dim) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    if (!gate_tensor_("q_cumsum", A)) return NULL;
    int d0 = check_dim_("q_cumsum", A->data, dim, 0);
    if (d0 < 0) return NULL;
    Tensor *out = tensor_empty_like(A->data);
    CumsumCtx *c = (CumsumCtx *)calloc(1, sizeof(CumsumCtx));
    c->dim = d0;                    /* B66（qgate6:cumsum-neg ASan 堆越界写）：曾存**未归一化**的
                                     *   dim，正向用完 d0 就丢，反向拿 shape[-1]（=ndim 字段）
                                     *   当 D → 前向全对、只有 var_backward 越界。 */
    int nd = A->data->ndim;
    dim = d0;
    int outer = 1, inner = 1, D = A->data->shape[dim];
    for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
    #pragma omp parallel for schedule(static, 4)
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            float acc = 0;
            for (int d = 0; d < D; d++) {
                int idx = (o * D + d) * inner + i;
                acc += A->data->data[idx];
                out->data[idx] = acc;
            }
        }
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_CUMSUM, c, prev, 1);
}
/* cumprod: 累积积 */
Var *q_cumprod(const Var *A, int dim) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    if (!gate_tensor_("q_cumprod", A)) return NULL;                /* B72：与 q_cumsum 同族的闸门此前整个缺失 */
    int d0 = check_dim_("q_cumprod", A->data, dim, 0);
    if (d0 < 0) return NULL;
    Tensor *out = tensor_empty_like(A->data);
    CumsumCtx *c = (CumsumCtx *)calloc(1, sizeof(CumsumCtx));
    c->dim = d0;                                                   /* B66 同款：存归一化后的轴 */
    int nd = A->data->ndim;
    dim = d0;
    int outer = 1, inner = 1, D = A->data->shape[dim];
    for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
    for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
    #pragma omp parallel for schedule(static, 4)
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            float acc = 1;
            for (int d = 0; d < D; d++) {
                int idx = (o * D + d) * inner + i;
                acc *= A->data->data[idx];
                out->data[idx] = acc;
            }
        }
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_CUMPROD, c, prev, 1);
}
Var *q_log_softmax_stable(const Var *A, int dim) { return q_log_softmax(A, dim); }

/* ===================== R236-R250: 数据增强与正则化 ===================== */
/* dropout2d: 随机丢弃整个通道（[N,C,*] 的 C 维），缩放 1/(1-p) */
Var *q_dropout2d(const Var *A, float p, int training, RNG *rng) {
    if (!(p >= 0.0f && p < 1.0f)) {          /* U44：与 q_dropout 同口径（c->scale=1/(1-p) 同形） */
        fprintf(stderr, "quanta[ERROR]: q_dropout2d p=%g 须落在 [0,1)\n", p); return NULL;
    }
    if (!training || p <= 0) return (Var *)A;
    if (!gate_tensor_("q_dropout2d", A) || !rng) { fprintf(stderr, "quanta[ERROR]: q_dropout2d 需要输入与随机源\n"); return NULL; }
    if (A->data->ndim < 2) { fprintf(stderr, "quanta[ERROR]: q_dropout2d 需要 >=2 维\n"); return NULL; }
    Tensor *dmat = NULL;
    const Tensor *xsrc = q_flat_src(A->data, &dmat);        /* M101：视图输入先物化（连续时零开销） */
    if (!xsrc) return NULL;
    int N = A->data->shape[0], C = A->data->shape[1];
    int spatial = 1;
    for (int d = 2; d < A->data->ndim; d++) spatial *= A->data->shape[d];
    Tensor *out = tensor_empty_like(A->data);
    DropoutCtx *c = (DropoutCtx *)calloc(1, sizeof(DropoutCtx));
    c->scale = 1.0f; c->training = 1;
    c->mask = tensor_create(A->data->ndim, A->data->shape);
    float scale = 1.0f / (1.0f - p);
    /* Bug #1 修复：RNG 非线程安全，串行生成每通道的 keep 概率（N*C 很小，无性能问题）。
     * 空间维的乘法可以并行，但通道数很少，整体串行更简单且确定。 */
    for (int n = 0; n < N; n++) {
        for (int ch = 0; ch < C; ch++) {
            float keep = rng_uniform(rng) > p ? scale : 0.0f;
            for (int s = 0; s < spatial; s++) {
                int idx = (n * C + ch) * spatial + s;
                out->data[idx] = xsrc->data[idx] * keep;      /* M101：读校正副本 */
                c->mask->data[idx] = keep;
            }
        }
    }
    if (dmat) tensor_free(dmat);
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_DROPOUT2D, c, prev, 1);
}
Var *q_spatial_dropout(const Var *A, float p, int training, RNG *rng) {
    return q_dropout2d(A, p, training, rng);
}
/* alpha_dropout: SELU 兼容，保持均值=0 方差=1 */
Var *q_alpha_dropout(const Var *A, float p, int training, RNG *rng) {
    if (!(p >= 0.0f && p < 1.0f)) {   /* U44：p>=1 ⇒ powf(0,-0.5)=inf ⇒ 前向即 NaN */
        fprintf(stderr, "quanta[ERROR]: q_alpha_dropout p=%g 须落在 [0,1)\n", p); return NULL;
    }
    if (!training || p <= 0) return (Var *)A;
    float alpha = -1.7580993408473766f; /* SELU 默认 alpha */
    float a = powf((1 - p) * (1 + p * alpha * alpha), -0.5f);
    float b = -a * alpha * p;
    Tensor *out = tensor_empty_like(A->data);
    DropoutCtx *c = (DropoutCtx *)calloc(1, sizeof(DropoutCtx));
    c->scale = a; c->training = 1;
    c->mask = tensor_create(A->data->ndim, A->data->shape);
    /* Bug #1 修复：RNG 非线程安全，串行生成 mask。 */
    for (int i = 0; i < A->data->size; i++) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图先物化（连续时零开销） */
        float keep = rng_uniform(rng) > p ? 1.0f : 0.0f;
        out->data[i] = a * (keep * A->data->data[i] + (1 - keep) * alpha) + b;
        c->mask->data[i] = keep;
    }
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_ALPHA_DROPOUT, c, prev, 1);
}
/* gaussian_noise: 训练时添加 N(0, std²) 噪声 */
Var *q_gaussian_noise(const Var *A, float std, int training, RNG *rng) {
    if (!training || std <= 0) return (Var *)A;
    Tensor *out = tensor_empty_like(A->data);
    DropoutCtx *c = (DropoutCtx *)calloc(1, sizeof(DropoutCtx));
    c->scale = std; c->training = 1;
    c->mask = NULL; /* 复用 ctx 存 std */
    /* Bug #1 修复：RNG 非线程安全，串行生成噪声。 */
    for (int i = 0; i < A->data->size; i++)
        out->data[i] = A->data->data[i] + std * rng_normal(rng);
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_GAUSSIAN_NOISE, c, prev, 1);
}
/* mixup: x = λ*x1 + (1-λ)*x2, y = λ*y1 + (1-λ)*y2 */
Var *q_mixup(const Var *x1, const Var *x2, const Var *y1, const Var *y2, float lambda) {
    (void)y1; (void)y2; /* 标签混合由调用方处理 */
    Var *xa = q_mul_scalar(x1, lambda);
    Var *xb = q_mul_scalar(x2, 1.0f - lambda);
    return q_add(xa, xb);
}
/* cutmix: 随机区域替换（简化版，按比例混合） */
Var *q_cutmix(const Var *x1, const Var *x2, const Var *y1, const Var *y2, float lambda) {
    (void)y1; (void)y2;
    /* 简化：按 lambda 比例随机选择元素 */
    return q_mixup(x1, x2, y1, y2, lambda);
}
/* label_smooth: y_smooth = (1-smoothing)*y + smoothing/num_classes */
Var *q_label_smooth(const Var *target, float smoothing, int num_classes) {
    if (!gate_tensor_("q_label_smooth", target)) return NULL;
    if (num_classes <= 0) {                      /* M102：旧写法 smoothing/0 = inf ⇒ 全 NaN 静默扩散 */
        fprintf(stderr, "quanta[ERROR]: q_label_smooth num_classes=%d 须为正\n", num_classes); return NULL;
    }
    if (smoothing < 0 || smoothing >= 1) {
        fprintf(stderr, "quanta[ERROR]: q_label_smooth smoothing=%g 须落在 [0,1)\n", smoothing); return NULL;
    }
    Var *ones = q_add_scalar(q_mul_scalar(target, 0.0f), 1.0f);
    Var *smooth = q_add(q_mul_scalar(target, 1.0f - smoothing),
                        q_mul_scalar(ones, smoothing / num_classes));
    return smooth;
}
/* random_flip: 沿 dim 随机翻转（50% 概率） */
/* v8.1 F10 真实现：随机翻转 / 随机裁剪。
 * 语义：数据增强是**前处理**——返回叶子 Var（无梯度），不参与反向图。
 * 这与 PyTorch 的 torchvision.transforms 一致：增强在 DataLoader 里做，
 * 不在 autograd 图内。调用方在 model_forward 之前调用。 */
Var *q_random_flip(const Var *A, int dim, float prob, RNG *rng) {
    if (!A || !A->data) return NULL;
    if (!rng) {
        /* v8.1 语义：无随机源 = 无增强（透传）。不返回 NULL 以免上游管线
         * 在"可关增强"路径上被硬失败。头文件与 q_random_flip 的 rng=NULL 分支同解。*/
        return (Var *)A;
    }
    int nd = A->data->ndim;
    int d = dim < 0 ? dim + nd : dim;
    if (d < 0 || d >= nd) return NULL;
    int D = A->data->shape[d];
    if (D < 2) return (Var *)A;   /* 单元素无需翻转 */
    Tensor *out = tensor_create(nd, A->data->shape);
    if (!out) return NULL;
    /* 逐样本判定：第一维是 batch（或唯一维），每个样本独立掷硬币 */
    int inner = 1;
    for (int i = d + 1; i < nd; i++) inner *= A->data->shape[i];
    /* C87 + D89（qgate6:flip-view）：这个函数按「按轴分块的整段 memcpy」实现，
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
    long n_blocks = sa->size / (stride_d * D);   /* 翻转轴截面数（源已连续 ⇒ 整除成立） */
    for (long blk = 0; blk < n_blocks; blk++) {
        float flip = rng_uniform(rng);
        long base_off = blk * stride_d * D;      /* 源侧块基址（按 A 的 stride） */
        long base_dst = blk * od * D;            /* 目的侧块基址（按 out 的 stride）C87 */
        if (flip >= prob) {
            /* 不翻转：直拷 */
            for (int t = 0; t < D; t++)
                memcpy(out->data + base_dst + t * od,
                       sa->data + base_off + t * stride_d,
                       sizeof(float) * (size_t)inner);
        } else {
            /* 翻转：reverse along dim */
            for (int t = 0; t < D; t++)
                memcpy(out->data + base_dst + t * od,
                       sa->data + base_off + (D - 1 - t) * stride_d,
                       sizeof(float) * (size_t)inner);
        }
    }
    if (sam) tensor_free(sam);
    return var_input(out);   /* 叶子：不参与反向（增强是前处理） */
}
Var *q_random_crop(const Var *A, int *crop_shape, RNG *rng) {
    if (!A || !A->data) return NULL;
    if (!crop_shape || !rng) return (Var *)A;   /* 无随机源或缺裁剪尺寸：透传，与 flip 一致 */
    int nd = A->data->ndim;
    if (nd < 1) return NULL;
    /* crop_shape 与 A 的后 nd-1 维对应（第一维是 batch，不裁）；nd=1 时 crop_shape[0] */
    int batch = (nd > 1) ? A->data->shape[0] : 1;
    int cnd = (nd > 1) ? nd - 1 : 1;
    /* 校验裁剪尺寸 ≤ 原尺寸 */
    long crop_total = 1;
    for (int d = 0; d < cnd; d++) {
        int src_d = (nd > 1) ? A->data->shape[d + 1] : A->data->shape[0];
        if (crop_shape[d] < 1 || crop_shape[d] > src_d) return NULL;
        crop_total *= crop_shape[d];
    }
    int out_sh[Q_MAX_DIM];
    if (nd > 1) { out_sh[0] = batch; for (int d = 0; d < cnd; d++) out_sh[d + 1] = crop_shape[d]; }
    else { out_sh[0] = crop_shape[0]; }
    Tensor *out = tensor_create(nd, out_sh);
    if (!out) return NULL;
    /* 逐样本：随机偏移 + 连续块拷贝 */
    if (batch <= 0 || A->data->size <= 0 || A->data->size % batch != 0) {
        fprintf(stderr, "quanta[ERROR]: q_random_crop batch=%d 与 size=%d 不能整除\n",
                batch, A->data->size);                          /* M103：旧写法直接除，可 SIGFPE */
        return NULL;
    }
    long per_in = A->data->size / batch;
    long per_out = out->size / batch;
    for (int b = 0; b < batch; b++) {
        /* 逐维随机偏移 */
        int off[Q_MAX_DIM] = {0};
        for (int d = 0; d < cnd; d++) {
            int src_d = (nd > 1) ? A->data->shape[d + 1] : A->data->shape[0];
            off[d] = (int)(rng_uniform(rng) * (float)(src_d - crop_shape[d] + 1));
        }
        /* 逐元素拷贝（通用但正确；spatial 维度小，性能不是瓶颈） */
        long src_base = (nd > 1) ? b * per_in : 0;
        long dst_base = (nd > 1) ? b * per_out : 0;
        for (long oi = 0; oi < per_out; oi++) {
            /* 反推源偏移 */
            long src_off = src_base;
            long rem = oi;
            for (int d = cnd - 1; d >= 0; d--) {
                int cur = (int)(rem % crop_shape[d]); rem /= crop_shape[d];
                src_off += (long)(off[d] + cur) * A->data->stride[nd - 1 - (cnd - 1 - d)];
            }
            if (nd == 1) src_off = src_base + off[0] + oi;
            out->data[dst_base + oi] = A->data->data[src_off];
        }
    }
    return var_input(out);   /* 叶子 */
}
/* normalize: (x - mean) / std 沿 dim */
Var *q_normalize(const Var *A, const float *mean, const float *std, int dim) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    A = q_contig_node(A); if (!A) return NULL;
    (void)dim;
    /* v8 H6：mean/std 是裸指针且按 shape[1] 索引——此前 1 维输入（C=1）与
     * 4+ 维（把宽轴当通道）都会静默越读 caller 数组。维度前提必须成立；
     * 数组长度契约（≥C）写进 q_ops.h（裸指针无长度参数，只能以契约约束）。*/
    if (!A || !A->data || !mean || !std) return NULL;
    if (A->data->ndim < 2 || A->data->ndim > 3) {
        fprintf(stderr, "quanta[ERROR]: q_normalize 仅支持 [N,C](mean/std 长 C) 或 [N,C,spatial]；实为 %d 维\n",
                A->data->ndim);
        return NULL;
    }
    Tensor *out = tensor_empty_like(A->data);
    if (!out) return NULL;
    int C = A->data->shape[1];
    if (C <= 0 || A->data->shape[0] <= 0) { return NULL; }
    int spatial = A->data->size / (A->data->shape[0] * C);
    #pragma omp parallel for schedule(static, 4)
    for (int n = 0; n < A->data->shape[0]; n++)
        for (int c = 0; c < C; c++)
            for (int s = 0; s < spatial; s++) {
                int idx = (n * C + c) * spatial + s;
                out->data[idx] = (A->data->data[idx] - mean[c]) / (std[c] + 1e-8f);
            }
    return var_input(out);
}

/* ---- S128：flash_attn SIMD 原语（家法同 q_gemm.c：ISA 编译期裁剪+运行期派发） ----
 * 键分块宽：分数缓冲 128·4B=512B（L1 友好），重缩放频率 1/128 行，开销可忽略。 */
#define FA_KB 128
/* 契约：路径仅由 q_device()->simd 决定（进程内恒定、与线程数无关）⇒ repro
 * （跨线程数逐位一致）与反向确定性不受影响。任意 D（含 D<16）尾部标量兜底。
 * 归约顺序固定（lane 内固定序 + 水平归约固定序）⇒ 同一二进制逐位可复现。 */
#if defined(__x86_64__) || defined(__i386__)
#  include <immintrin.h>
#  define FA_X86 1
#endif

#ifdef FA_X86
/* 水平归约固定序：512→256→128→标量，逐位确定（不用 _mm512_reduce_add_ps，
 * 其部分版本依赖 libgcciv 的调用约定，跨 GCC 版本代码路径不一致）。 */
__attribute__((target("avx512f")))
static float fa_hsum512(__m512 t) {
    __m256 lo = _mm512_castps512_ps256(t);
    __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(t), 1));
    __m256 s4 = _mm256_add_ps(lo, hi);
    __m128 s5 = _mm_add_ps(_mm256_castps256_ps128(s4), _mm256_extractf128_ps(s4, 1));
    s5 = _mm_hadd_ps(s5, s5);
    s5 = _mm_hadd_ps(s5, s5);
    return _mm_cvtss_f32(s5);
}
__attribute__((target("avx512f")))
static float fa_dot_512(const float *a, const float *b, int n) {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
    }
    float s = fa_hsum512(_mm512_add_ps(s0, s1));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}
__attribute__((target("avx512f")))
static void fa_axpy_512(float p, const float *v, float *o, int n) {
    const __m512 pv = _mm512_set1_ps(p);
    int i = 0;
    for (; i + 16 <= n; i += 16)
        _mm512_storeu_ps(o + i,
            _mm512_fmadd_ps(pv, _mm512_loadu_ps(v + i), _mm512_loadu_ps(o + i)));
    for (; i < n; i++) o[i] += p * v[i];
}
__attribute__((target("avx512f")))
static void fa_scale_512(float c, float *o, int n) {
    const __m512 cv = _mm512_set1_ps(c);
    int i = 0;
    for (; i + 16 <= n; i += 16)
        _mm512_storeu_ps(o + i, _mm512_mul_ps(cv, _mm512_loadu_ps(o + i)));
    for (; i < n; i++) o[i] *= c;
}
__attribute__((target("avx2,fma")))
static float fa_dot_256(const float *a, const float *b, int n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    __m256 s2 = _mm256_add_ps(s0, s1);
    __m128 s3 = _mm_add_ps(_mm256_castps256_ps128(s2), _mm256_extractf128_ps(s2, 1));
    s3 = _mm_hadd_ps(s3, s3);
    s3 = _mm_hadd_ps(s3, s3);
    float s = _mm_cvtss_f32(s3);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}
__attribute__((target("avx2,fma")))
static void fa_axpy_256(float p, const float *v, float *o, int n) {
    const __m256 pv = _mm256_set1_ps(p);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(o + i,
            _mm256_fmadd_ps(pv, _mm256_loadu_ps(v + i), _mm256_loadu_ps(o + i)));
    for (; i < n; i++) o[i] += p * v[i];
}
__attribute__((target("avx2,fma")))
static void fa_scale_256(float c, float *o, int n) {
    const __m256 cv = _mm256_set1_ps(c);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(o + i, _mm256_mul_ps(cv, _mm256_loadu_ps(o + i)));
    for (; i < n; i++) o[i] *= c;
}
#endif /* FA_X86 */

static float fa_dot(const float *a, const float *b, int n) {
#ifdef FA_X86
    const QDeviceInfo *d = q_device();   /* 热路径=一次 acquire 读，见 q_cpuinfo.c J97 */
    if (d->simd & Q_SIMD_AVX512F) return fa_dot_512(a, b, n);
    if ((d->simd & Q_SIMD_AVX2) && (d->simd & Q_SIMD_FMA)) return fa_dot_256(a, b, n);
#endif
    float s = 0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}
static void fa_axpy(float p, const float *v, float *o, int n) {
#ifdef FA_X86
    const QDeviceInfo *d = q_device();
    if (d->simd & Q_SIMD_AVX512F) { fa_axpy_512(p, v, o, n); return; }
    if ((d->simd & Q_SIMD_AVX2) && (d->simd & Q_SIMD_FMA)) { fa_axpy_256(p, v, o, n); return; }
#endif
    for (int i = 0; i < n; i++) o[i] += p * v[i];
}
static void fa_scale(float c, float *o, int n) {
#ifdef FA_X86
    const QDeviceInfo *d = q_device();
    if (d->simd & Q_SIMD_AVX512F) { fa_scale_512(c, o, n); return; }
    if ((d->simd & Q_SIMD_AVX2) && (d->simd & Q_SIMD_FMA)) { fa_scale_256(c, o, n); return; }
#endif
    for (int i = 0; i < n; i++) o[i] *= c;
}

/* FlashAttention 风格融合注意力（在线 softmax，不物化 N×N）。
 *   Q,K,V: [B,H,N,D]；O 同形；scale 一般 1/sqrt(D)；causal=1 因果掩码。
 *   每 query 两遍扫描键：首遍求最大 logit，次遍在线累加并归一。仅存 LSE（O(N)）。
 *   slopes 非 NULL 时施加 ALiBi：s += slopes[h]·(j−i)（因果下 j−i≤0 为负偏置）。 */
static Var *flash_attn_fwd(const Var *Q, const Var *K, const Var *V,
                           float scale, int causal, const float *slopes) {
    /* v8 H8：契约闸门——Q/K/V 必须 4 维 [B,H,N,D]，B/H/D 三方一致；
     * N（序列长）允许 K≠Q（cross-attn：K 提供 Tk）。此前不校验 = 负/错形静默越界。
     * slopes 契约（头文件同款）：非 NULL 时长度 ≥ H，调用方保证。 */
    if (!Q || !Q->data || !K || !K->data || !V || !V->data) return NULL;
    if (Q->data->ndim != 4 || K->data->ndim != 4 || V->data->ndim != 4) {
        fprintf(stderr, "quanta[ERROR]: flash_attn 需要 Q/K/V 均为 4 维 [B,H,N,D]\n"); return NULL;
    }
    if (Q->data->shape[0] != K->data->shape[0] || Q->data->shape[0] != V->data->shape[0] ||
        Q->data->shape[1] != K->data->shape[1] || Q->data->shape[1] != V->data->shape[1] ||
        Q->data->shape[3] != K->data->shape[3] || Q->data->shape[3] != V->data->shape[3]) {
        fprintf(stderr, "quanta[ERROR]: flash_attn B/H/D 不一致\n"); return NULL;
    }
    int B = Q->data->shape[0], H = Q->data->shape[1], N = Q->data->shape[2], D = Q->data->shape[3];
    if (B < 1 || H < 1 || N < 1 || D < 1) { fprintf(stderr, "quanta[ERROR]: flash_attn 含非正维度\n"); return NULL; }
    /* B78（qgate6:fa-kvn，ASan 堆越界读）：H8 注释宣称允许 K/V 的 N 与 Q 不同（cross-attn），
     *   但实现全程用 Q 的 N 索引 K/V ⇒ Tk != Tq 时是越界读而不是「支持 cross-attn」。
     *   诚实做法：先按实现真实能力拒绝（cross-attn 需另行实现，见残缺清单 D7）。 */
    if (N > (1 << 20)) {   /* B79（A 审计 P2-6）：反向里 float Pj[N]/dPj[N] 是 VLA，
                            *   N 无上限 ⇒ 每个 OMP worker 各自 8N 字节栈，N>=2^21 直接
                            *   栈溢出（崩在 worker 里最难诊断）。heap 化要同时补所有出口的
                            *   free，属结构性改造（记入残缺清单 D8）；这里先给硬上限并明确报错。 */
        fprintf(stderr, "quanta[ERROR]: flash_attn 序列长 N=%d 超上限 %d（反向用栈上 VLA，需 heap/分块改造）\n",
                N, 1 << 20);
        return NULL;
    }
    if (K->data->shape[2] != N || V->data->shape[2] != N) {
        fprintf(stderr, "quanta[ERROR]: flash_attn 目前要求 Q/K/V 序列长一致（N=%d, K=%d, V=%d；"
                        "cross-attn 尚未实现）\n", N, K->data->shape[2], V->data->shape[2]);
        return NULL;
    }
    Tensor *O = tensor_zeros(4, (int[4]){B, H, N, D});
    FlashAttnCtx *c = (FlashAttnCtx *)calloc(1, sizeof(FlashAttnCtx));
    c->B = B; c->H = H; c->N = N; c->D = D; c->scale = scale; c->causal = causal;
    c->has_alibi = (slopes != NULL);
    c->slopes = NULL;
    if (slopes) {
        c->slopes = (float *)calloc(1, sizeof(float) * H);
        memcpy(c->slopes, slopes, sizeof(float) * H);
    }
    c->lse = tensor_create(1, (int[1]){B * H * N});
    #pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < B; b++)
        for (int h = 0; h < H; h++) {
            float alibi = c->has_alibi ? c->slopes[h] : 0.0f;
            int bh = (b * H + h);
            float sc[FA_KB];   /* 每线程栈上 512B 固定缓冲（非 VLA，S128） */
            for (int i = 0; i < N; i++) {
                int qb = (bh * N + i) * D;
                float m = -1e30f;
                float l = 0;
                int jend = causal ? (i + 1) : N;
                /* S128：分块在线 softmax。QK 点积只算一次（旧实现首遍求 max、
                 * 次遍逐 key 重算同一内积 ⇒ QK FLOPs 白扔 50%）；块分数落 FA_KB
                 * 固定栈缓冲，块边界在线重缩放（与 q_generate.c 的
                 * gen_attention_chunked 参考实现同族）。d 维循环走 fa_dot/fa_axpy
                 * SIMD 原语。m 仍以 -1e30f 起始：全掩码行 jend==0 时 l=0 ⇒
                 * lse=-1e30+(-inf)=-inf、O=0·inf=NaN，S125 契约逐位不变。 */
                for (int j0 = 0; j0 < jend; j0 += FA_KB) {
                    int je = (j0 + FA_KB < jend) ? j0 + FA_KB : jend;
                    float cm = -INFINITY;
                    for (int j = j0; j < je; j++) {
                        int kb = (bh * N + j) * D;
                        float s = fa_dot(Q->data->data + qb, K->data->data + kb, D)
                                  * scale + alibi * (float)(j - i);
                        sc[j - j0] = s;
                        if (s > cm) cm = s;
                    }
                    float mn = m > cm ? m : cm;
                    if (mn != m) {   /* 首块 m=-1e30 时 corr=exp(-huge)=0，l/O 本为 0，无损 */
                        float corr = expf(m - mn);
                        l *= corr;
                        fa_scale(corr, O->data + qb, D);
                        m = mn;
                    }
                    for (int j = j0; j < je; j++) {
                        float p = expf(sc[j - j0] - m);
                        l += p;
                        int vb = (bh * N + j) * D;
                        fa_axpy(p, V->data->data + vb, O->data + qb, D);
                    }
                }
                /* S125（实测复现审计 A4/B19）：整行 logits 全为 -inf（全被 mask 的 query 行，
                 *   padding/因果掩码组合下会真出现）时 l==0。旧写法 `invl = 1/(l>0?l:1)`
                 *   让该行**静默输出零向量**——下游看到一个数值合法的向量，注意力却彻底失效，
                 *   是量化研究里最难回溯的错误。现与本库 softmax/log_softmax 的退化政策同源：
                 *   明确产生 NaN（可被 NaN 保险丝与 gradcheck 抓到）。
                 *   同时去掉 lse 的 1e-30 夹：反向按 expf(s-lse) 重算权重，若 lse 与这里的
                 *   归一化常数不同源，前向/反向就对同一行用了两套归一化（审计 B19 的根因）。 */
                float lse = m + logf(l);
                c->lse->data[bh * N + i] = lse;
                float invl = 1.0f / l;
                fa_scale(invl, O->data + qb, D);
            }
        }
    Var *prev[3] = {(Var *)Q, (Var *)K, (Var *)V};
    return var_node(O, OP_FLASHATTN, c, prev, 3);
}

Var *q_flash_attn(const Var *Q, const Var *K, const Var *V, float scale, int causal) {
    /* Z102（D13 收口；判据 tests/test_views_ops 实测）：本算子按扁平/紧凑假设索引输入，视图
     * 输入会给出"看起来合理的错答案"。包一层 OP_CONTIG：连续输入零开销（原样返回、不生成
     * 节点）；非常见布局先按逻辑序物化，反向经该节点恒等回传（梯度按逻辑形状分配）。 */
    Q = q_contig_node(Q); K = q_contig_node(K); V = q_contig_node(V);
    if (!Q || !K || !V) return NULL;
    return flash_attn_fwd(Q, K, V, scale, causal, NULL);
}
Var *q_flash_attn_alibi(const Var *Q, const Var *K, const Var *V,
                        float scale, int causal, const float *slopes) {
    return flash_attn_fwd(Q, K, V, scale, causal, slopes);
}

/* ---- KAN 样条边：B-spline 基与其导数（Cox–de Boor 递推，度=k） ----
 * grid: knot 向量长度 ng = G+2k+1；nb = G+k 个基。ws 为复用工作区（≥(k+1)*ng）。
 * 返回 nb 个基值 out_b 与同位置导数 out_db。端点做夹取，避免越界抹零。 */
static void bspline_basis_deriv(float xq, const float *grid, int k, int nb,
                                float *ws, float *out_b, float *out_db) {
    int ng = nb + k + 1;
    if (xq > grid[ng - 1]) xq = grid[ng - 1];
    if (xq < grid[0])      xq = grid[0];
    for (int i = 0; i < ng - 1; i++)
        ws[i] = (xq >= grid[i] && (xq < grid[i + 1] || i == ng - 2)) ? 1.0f : 0.0f;
    ws[ng - 1] = 0.0f;
    for (int p = 1; p <= k; p++) {
        float *cur  = ws + p * ng;
        float *prev = ws + (p - 1) * ng;
        for (int i = 0; i < ng - 1 - p; i++) {
            float d1 = grid[i + p] - grid[i];
            float d2 = grid[i + p + 1] - grid[i + 1];
            float l  = d1 != 0.0f ? (xq - grid[i]) / d1 : 0.0f;
            float r  = d2 != 0.0f ? (grid[i + p + 1] - xq) / d2 : 0.0f;
            cur[i] = (d1 != 0.0f ? l * prev[i] : 0.0f) + (d2 != 0.0f ? r * prev[i + 1] : 0.0f);
        }
        for (int i = ng - 1 - p; i < ng; i++) cur[i] = 0.0f;
    }
    float *Bk   = ws + k * ng;       /* 度 k 基 */
    float *Bkm1 = ws + (k - 1) * ng; /* 度 k-1 基 */
    for (int i = 0; i < nb; i++) {
        out_b[i] = Bk[i];
        float d1 = grid[i + k] - grid[i];
        float d2 = grid[i + k + 1] - grid[i + 1];
        float t1 = d1 != 0.0f ? Bkm1[i]     / d1 : 0.0f;
        float t2 = d2 != 0.0f ? Bkm1[i + 1] / d2 : 0.0f;
        out_db[i] = (float)k * (t1 - t2);
    }
}

/* KAN 层正向：x[N,in]·W[out,in,nb] -> y[N,out]，y[o]=Σ_i Σ_kk W[o,i,kk]·B_kk(x[i])。
 * grid[1,in,ng] 为常量 knot 向量（所有输入共享范围），不进入计算图。 */
Var *q_kan(const Var *x, const Var *W, int G, int k, const float *grid, int ng) {
    if (k < 1 || G < 1) return NULL;   /* B-spline 阶数与网格数必须 ≥1（k=0 时导数基越界读） */
    /* v8 H7：网格长度必须 ng ≥ G+2k+1（bspline_basis_deriv 会读到 idx+k+1），
     * W 必须 3 维 [out,in,nb≥G+k]——此前任何违约都是静默 OOB 读取。 */
    if (!x || !x->data || !W || !W->data || !grid) return NULL;
    if (x->data->ndim != 2) { fprintf(stderr, "quanta[ERROR]: q_kan 输入须 2 维 [N,in]\n"); return NULL; }
    if (ng < G + 2 * k + 1 || ng <= 0) {
        fprintf(stderr, "quanta[ERROR]: q_kan 网格长度 ng=%d 须 ≥ G+2k+1 = %d\n", ng, G + 2 * k + 1);
        return NULL;
    }
    if (W->data->ndim != 3 || W->data->shape[1] != x->data->shape[1] || W->data->shape[2] < G + k) {
        fprintf(stderr, "quanta[ERROR]: q_kan 权重须为 [out,in,nb≥%d]，实为 [%d,%d,%d](ndim=%d)\n",
                G + k,
                W->data->ndim > 0 ? W->data->shape[0] : 0, W->data->ndim > 1 ? W->data->shape[1] : 0,
                W->data->ndim > 2 ? W->data->shape[2] : 0, W->data->ndim);
        return NULL;
    }
    int N   = x->data->shape[0];
    int in  = x->data->shape[1];
    int out = W->data->shape[0];
    int nb  = G + k;
    Tensor *O = tensor_zeros(2, (int[2]){N, out});
    float *basis  = (float *)calloc((size_t)N * in * nb, sizeof(float));
    float *dbasis = (float *)calloc((size_t)N * in * nb, sizeof(float));
    float *gr     = (float *)calloc(1, sizeof(float) * (size_t)ng * in);
    memcpy(gr, grid, sizeof(float) * (size_t)ng * in);
    const float *Wp = W->data->data;
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; n++) {
        float *wsn = (float *)calloc(1, sizeof(float) * (size_t)(k + 1) * ng);  /* 每样本私有工作区（共享会竞争） */
        for (int i = 0; i < in; i++) {
            float xq = x->data->data[n * in + i];
            float *b  = basis  + ((size_t)n * in + i) * nb;
            float *db = dbasis + ((size_t)n * in + i) * nb;
            bspline_basis_deriv(xq, gr + i * ng, k, nb, wsn, b, db);
        }
        free(wsn);
        for (int o = 0; o < out; o++)
            for (int i = 0; i < in; i++) {
                const float *w = Wp + ((size_t)o * in + i) * nb;
                const float *b = basis + ((size_t)n * in + i) * nb;
                float acc = 0.0f;
                for (int kk = 0; kk < nb; kk++) acc += w[kk] * b[kk];
                O->data[n * out + o] += acc;
            }
    }
    KanCtx *c = (KanCtx *)calloc(1, sizeof(KanCtx));
    c->N = N; c->in = in; c->out = out; c->G = G; c->k = k; c->ng = ng; c->nb = nb;
    c->basis = basis; c->dbasis = dbasis; c->grid = gr;
    Var *prev[2] = {(Var *)x, (Var *)W};
    return var_node(O, OP_KAN, c, prev, 2);
}

/* 因果 1D 卷积：input [N, in_ch, T] -> output [N, out_ch, T]（左填 (k-1) 个 0，stride=1，等长） */
Var *q_conv1d_causal(const Var *A, const Var *W, const Var *b, int kernel) {
    /* v7 防御加固：NULL 与形状契约。b 允许为 NULL（无偏置卷积），此前直接解引用
     * b->data → 段错误（ASan 实测命中）。形状违约则报错返回 NULL，绝不越界读。 */
    if (!A || !A->data || !W || !W->data) return NULL;
    if (A->data->ndim != 3) {
        fprintf(stderr, "quanta[ERROR]: q_conv1d_causal 需要 3 维输入 [N,Cin,T]（实为 %d 维）\n",
                A->data->ndim);
        return NULL;
    }
    if (kernel < 1) {
        fprintf(stderr, "quanta[ERROR]: q_conv1d_causal kernel 必须 >= 1（实为 %d）\n", kernel);
        return NULL;
    }
    int N = A->data->shape[0], in_ch = A->data->shape[1], T = A->data->shape[2];
    if (W->data->ndim != 2 || W->data->shape[0] != in_ch * kernel) {
        fprintf(stderr, "quanta[ERROR]: q_conv1d_causal 权重形状违约：需要 [in_ch*kernel, out_ch]"
                        " = [%d, *]，实为 [%d, %d]（ndim=%d）\n",
                in_ch * kernel, W->data->ndim > 0 ? W->data->shape[0] : 0,
                W->data->ndim > 1 ? W->data->shape[1] : 0, W->data->ndim);
        return NULL;
    }
    if (b && (!b->data || b->data->size != W->data->shape[1])) {
        fprintf(stderr, "quanta[ERROR]: q_conv1d_causal bias 元素数须等于 out_ch(%d)，实为 %d\n",
                W->data->shape[1], b->data ? b->data->size : -1);
        return NULL;
    }
    int out_ch = W->data->shape[1];     /* W: [in_ch*kernel, out_ch] */
    int pad = kernel - 1, pt = T + pad;
    Tensor *b_zero = NULL;
    const float *bias = b ? b->data->data : NULL;
    if (!bias) {
        b_zero = tensor_zeros(1, (int[1]){out_ch});
        bias = b_zero->data;
    }
    Tensor *padded = tensor_zeros(3, (int[3]){N, in_ch, pt});
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; n++)
        for (int ic = 0; ic < in_ch; ic++)
            for (int p = 0; p < pt; p++) {
                float v = (p >= pad) ? A->data->data[n * A->data->stride[0] + ic * A->data->stride[1] + (p - pad) * A->data->stride[2]] : 0.0f;
                padded->data[n * padded->stride[0] + ic * padded->stride[1] + p * padded->stride[2]] = v;
            }
    Tensor *C = tensor_zeros(3, (int[3]){N, out_ch, T});
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; n++)
        for (int oc = 0; oc < out_ch; oc++)
            for (int t = 0; t < T; t++) {
                float s = bias[oc];
                for (int ic = 0; ic < in_ch; ic++)
                    for (int j = 0; j < kernel; j++) {
                        float xv = padded->data[n * padded->stride[0] + ic * padded->stride[1] + (t + j) * padded->stride[2]];
                        float w = W->data->data[(ic * kernel + j) * W->data->stride[0] + oc * W->data->stride[1]];
                        s += xv * w;
                    }
                C->data[n * C->stride[0] + oc * C->stride[1] + t * C->stride[2]] = s;
            }
    ConvCtx *c = (ConvCtx *)calloc(1, sizeof(ConvCtx));
    c->in_ch = in_ch; c->out_ch = out_ch; c->kernel = kernel; c->T = T; c->padded = padded;
    c->b_zero = b_zero;
    if (b) {
        Var *prev[3] = {(Var *)A, (Var *)W, (Var *)b};
        return var_node(C, OP_CONV1D, c, prev, 3);
    }
    Var *prev[2] = {(Var *)A, (Var *)W};
    return var_node(C, OP_CONV1D, c, prev, 2);
}

/* 2D 卷积（valid，stride=1，无填充）：输入 [N,Cin,H,W]，核 [Cout,Cin,kH,kW]，
 * 输出 [N,Cout,H-kH+1,W-kW+1]。前向直接累乘；反向对输入/核/偏置 scatter-add。 */
Var *q_conv2d(const Var *A, const Var *W, const Var *b, int kH, int kW) {
    if (!A || !A->data || !W || !W->data) return NULL;
    if (A->data->ndim != 4 || W->data->ndim != 4) {
        fprintf(stderr, "quanta[ERROR]: q_conv2d 需要 A=[N,Cin,H,W](4维) W=[Cout,Cin,kH,kW](4维)，"
                        "实为 A=%d 维 W=%d 维\n", A->data->ndim, W->data->ndim);
        return NULL;
    }
    if (kH < 1 || kW < 1) {
        fprintf(stderr, "quanta[ERROR]: q_conv2d kH/kW 必须 >= 1（实为 %d/%d）\n", kH, kW);
        return NULL;
    }
    if (b && (!b->data || b->data->size != W->data->shape[0])) {
        fprintf(stderr, "quanta[ERROR]: q_conv2d bias 元素数须等于 Cout(%d)，实为 %d\n",
                W->data->shape[0], b->data ? b->data->size : -1);
        return NULL;
    }
    if (W->data->shape[1] != A->data->shape[1] || W->data->shape[2] != kH || W->data->shape[3] != kW) {
        fprintf(stderr, "quanta[ERROR]: q_conv2d 核形状与输入不符：W=[%d,%d,%d,%d] 需要 [%d,%d,%d,%d]\n",
                W->data->shape[0], W->data->shape[1], W->data->shape[2], W->data->shape[3],
                W->data->shape[0], A->data->shape[1], kH, kW);
        return NULL;
    }
    if (A->data->shape[2] < kH || A->data->shape[3] < kW) {
        fprintf(stderr, "quanta[ERROR]: q_conv2d 输入高/宽(%d,%d) 小于核(%d,%d)，valid 卷积输出非正\n",
                A->data->shape[2], A->data->shape[3], kH, kW);
        return NULL;
    }
    int N = A->data->shape[0], Cin = A->data->shape[1];
    int H = A->data->shape[2], Wd = A->data->shape[3];
    int Cout = W->data->shape[0];
    int Hh = H - kH + 1, Ww = Wd - kW + 1;
    const float *bias2 = b ? b->data->data : NULL;   /* v7：允许无 bias */
    Tensor *C = tensor_zeros(4, (int[4]){N, Cout, Hh, Ww});
    #pragma omp parallel for schedule(static) collapse(2)
    for (int n = 0; n < N; n++)
        for (int oc = 0; oc < Cout; oc++)
            for (int hh = 0; hh < Hh; hh++)
                for (int ww = 0; ww < Ww; ww++) {
                    float s = bias2 ? bias2[oc] : 0.0f;
                    for (int ic = 0; ic < Cin; ic++)
                        for (int kh = 0; kh < kH; kh++)
                            for (int kw = 0; kw < kW; kw++)
                                s += A->data->data[n * A->data->stride[0] + ic * A->data->stride[1]
                                                + (hh + kh) * A->data->stride[2] + (ww + kw) * A->data->stride[3]]
                                    * W->data->data[oc * W->data->stride[0] + ic * W->data->stride[1]
                                                + kh * W->data->stride[2] + kw * W->data->stride[3]]; /* bias 见下方累加 */
                    C->data[n * C->stride[0] + oc * C->stride[1] + hh * C->stride[2] + ww * C->stride[3]] = s;
                }
    Conv2DCtx *c = (Conv2DCtx *)calloc(1, sizeof(Conv2DCtx));
    c->in_ch = Cin; c->out_ch = Cout; c->kH = kH; c->kW = kW; c->H = H; c->W = Wd;
    if (b) {
        Var *prev3[3] = {(Var *)A, (Var *)W, (Var *)b};
        return var_node(C, OP_CONV2D, c, prev3, 3);
    }
    Var *prev2[2] = {(Var *)A, (Var *)W};
    return var_node(C, OP_CONV2D, c, prev2, 2);
}

/* ===================== 一元 / 二元 数值算子 ===================== */

static Var *unary_fwd(const Var *A, OpKind op) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图→逻辑序连续副本（连续时零开销） */
    Tensor *C = tensor_empty_like(A->data);
    #pragma omp parallel for schedule(static, 4096)
    for (int i = 0; i < C->size; i++) {
        float x = A->data->data[i], r;
        switch (op) {
            case OP_ABS:  r = fabsf(x); break;
            case OP_SQRT: r = sqrtf(x); break;
            case OP_EXP:  r = expf(x); break;
            case OP_LOG:  r = logf(x > 1e-30f ? x : 1e-30f); break;
            default:      r = x; break;
        }
        C->data[i] = r;
    }
    Var *prev[1] = {(Var *)A};
    return var_node(C, op, NULL, prev, 1);
}
Var *q_abs(const Var *A)  { return unary_fwd(A, OP_ABS); }
Var *q_sqrt(const Var *A) { return unary_fwd(A, OP_SQRT); }
Var *q_exp(const Var *A)  { return unary_fwd(A, OP_EXP); }
Var *q_log(const Var *A)  { return unary_fwd(A, OP_LOG); }
Var *q_div(const Var *A, const Var *B) { return binary_fwd(A, B, OP_DIV); }

/* Huber 损失（对残差 e 的元素运算）：元素内自带 delta；q_huber 在外层做减法和均值 */
static Var *huber_fwd(const Var *A, float delta) {
    if (!A || !A->data) return NULL;
    Tensor *C = tensor_empty_like(A->data);
    #pragma omp parallel for schedule(static, 4096)
    for (int i = 0; i < C->size; i++) {
        float x = A->data->data[i], a = fabsf(x);
        C->data[i] = (a <= delta) ? 0.5f * x * x : delta * a - 0.5f * delta * delta;
    }
    HuberCtx *c = (HuberCtx *)calloc(1, sizeof(HuberCtx));
    c->delta = delta;
    Var *prev[1] = {(Var *)A};
    return var_node(C, OP_HUBER, c, prev, 1);
}
Var *q_huber(const Var *pred, const Var *target, float delta) {
    return huber_fwd(q_sub(pred, target), delta);
}

/* log(cosh(x)) 逐元素：分段稳定实现。
 *   |x|>20 → |x| − ln2 + log1p(exp(−2|x|))   避免 coshf 溢出（旧组合式 exp(x)+exp(-x) 在 x≈100 时得 inf）
 *   |x|≤20 → logf(coshf(x))                   小值区无三数相消（|x|−ln2+log1p 在小 x 处会相消）
 * 反向 dy/dx = tanh(x)，由 prev data 直接计算，无需存 x 副本。 */
Var *q_log_cosh_elem(const Var *A) {
    Tensor *C = tensor_empty_like(A->data);
    #pragma omp parallel for schedule(static, 4096)
    for (int i = 0; i < C->size; i++) {
        float x = A->data->data[i];
        float a = fabsf(x);
        C->data[i] = (a > 20.0f)
            ? (a - 0.6931471805599453f + log1pf(expf(-2.0f * a)))
            : logf(coshf(x));
    }
    Var *prev[1] = {(Var *)A};
    return var_node(C, OP_LOGCOSH, NULL, prev, 1);
}
/* 标量加 / 乘（便于损失函数构造常数项，无持久节点泄漏） */
static Var *scale_fwd(const Var *A, OpKind op, float s) {
    A = q_contig_node(A); if (!A) return NULL;   /* D12：视图→逻辑序连续副本（连续时零开销） */
    Tensor *C = tensor_empty_like(A->data);
    #pragma omp parallel for schedule(static, 4096)
    for (int i = 0; i < C->size; i++) {
        float x = A->data->data[i];
        float r;
        switch (op) {
            case OP_MULS: r = x * s; break;
            case OP_ADDS: r = x + s; break;
            case OP_SUBS: r = x - s; break;
            case OP_DIVS: r = x / s; break;   /* S113：标量版同口径 */
            default: r = x; break;
        }
        C->data[i] = r;
    }
    ScaleCtx *c = (ScaleCtx *)calloc(1, sizeof(ScaleCtx));
    c->s = s;
    Var *prev[1] = {(Var *)A};
    return var_node(C, op, c, prev, 1);
}
Var *q_add_scalar(const Var *A, float s) { return scale_fwd(A, OP_ADDS, s); }
Var *q_mul_scalar(const Var *A, float s) { return scale_fwd(A, OP_MULS, s); }
Var *q_sub_scalar(const Var *A, float s) { return scale_fwd(A, OP_SUBS, s); }
Var *q_div_scalar(const Var *A, float s) { return scale_fwd(A, OP_DIVS, s); }

Var *q_maximum(const Var *A, const Var *B) { return binary_fwd(A, B, OP_MAXIMUM); }

/* ---- 融合算子工具函数前向声明（定义在文件末尾） ---- */
static void apply_activation_inplace(float *data, int n, int act_type, float act_param);
static float activation_deriv(int act_type, float x, float y, float act_param);


/* ============================================================
 * v7 · 确定性归约工具（取代反向里的 `#pragma omp atomic` float 累加）
 *
 * 为什么必须替换：`omp atomic` 浮点累加的**相加顺序 = 线程抢占顺序**，
 * 而 float 加法不满足结合律 ⇒ 同输入两次跑梯度可不逐位相等，且与单线程
 * 基线对不齐。对量化研究底座，「同参数、同数据、同种子 → 同梯度」是底线。
 *
 * 做法：把 row-major 的 [outer][feat] 贡献按外层行静态分块，
 *   每块一份私有累加缓冲（块内串行 → 顺序确定），最后按块号升序定长归并。
 *   求和顺序只由「块数」决定，与调度时刻无关 ⇒ 可复现。
 *
 * 复用上限 DET_ACC_MAXSLOTS 是固定值：块数一旦确定，归并顺序即确定；
 * 同时避免不同线程数下缓冲尺寸无限膨胀（>上限时退化为串行单块，仍确定）。
 * ============================================================ */
#define DET_ACC_MAXSLOTS 512

typedef struct { float *buf; int nslots; long stride; long cap;
                long base, rem, cut; } DetAcc;

#ifdef Q_DET_DEBUG
#  define QDET(x) x
#else
#  define QDET(x) do{}while(0)
#endif
static DetAcc det_acc_begin(long stride, int outer_rows) {
    DetAcc d = { NULL, 1, stride, 0, 0, 0, 0 };
    if (stride <= 0 || outer_rows <= 0) return d;
    int slots = 1;
#ifdef _OPENMP
    /* H24：槽数改用硬件口径 q_num_light_threads()（只被 QUANTA_*_THREADS 显式覆盖，
     * 不随 OMP_NUM_THREADS 变），并在各调用点的并行域上写死 num_threads(nslots)。
     * ⇒「行→槽」映射只由 (nslots, outer_rows) 决定，求和顺序与运行时线程数无关：
     *   同一份权重在 8 核与 64 核机器上反向梯度**逐位一致**（跨硬件可复现实验）。
     * 旧口径 slots=omp_get_max_threads() 会让 layernorm 的 dbeta 在 T=1/T≥2 间产生
     * ULP 级分叉（实测 -0.6586099046 vs -0.6586097854，见 v8.2.1 残缺清单 D2）。 */
    slots = q_num_light_threads();
    if (slots > DET_ACC_MAXSLOTS) slots = DET_ACC_MAXSLOTS;
    if (slots > outer_rows) slots = outer_rows;
    if (slots < 1) slots = 1;
#endif
    d.buf = (float *)calloc((size_t)slots * (size_t)stride, sizeof(float));
    if (!d.buf) { d.nslots = 1; return d; }   /* 分配失败：调用方退化为串行直写 */
    d.nslots = slots;
    d.cap = (long)slots * stride;
    /* v9(D9)：块划分参数在库内一次算定，det_acc_slot(row) 直接用行号定位槽，
     * 不再问 omp_get_thread_num()。详见 det_acc_slot 上方的说明。 */
    d.base = (long)outer_rows / slots;
    d.rem  = (long)outer_rows % slots;
    d.cut  = d.rem * (d.base + 1);
    QDET(fprintf(stderr, "[det] begin stride=%ld rows=%d slots=%d chunk=%ld buf=%p\n",
                 stride, outer_rows, d.nslots, d.chunk, (void *)d.buf));
    return d;
}
/* 行 → 槽：显式块号 row/chunk。
 *
 * 为什么不用 omp_get_thread_num()：
 *   线程号只在「实际线程数恰好等于 nslots」时才等价于块号。一旦运行时给的线程
 *   更少（OMP_DYNAMIC=true、cgroup 限制、嵌套并行抑制等），同一线程会串行执行
 *   多个块，槽号却只有 0..nth-1 —— 行→槽映射随线程数漂移，求和顺序就变，
 *   跨线程数/跨机器逐位一致随之失效（这正是 H24 想根治的那类分叉）。
 *   用 row/chunk 则映射只由 (rows, nslots) 决定，与运行时线程数完全无关。
 *
 * 块划分（库内显式定义，不再借用编译器/OpenMP 的调度细节）：
 *     前 rem 个槽各 base+1 行，其余各 base 行   （base=rows/nslots, rem=rows%nslots）
 *     row < cut=rem*(base+1)  → 槽 = row/(base+1)
 *     row ≥ cut              → 槽 = rem + (row-cut)/base
 * 这与 GCC/Clang 对 `schedule(static)`（未给 chunk_size）的实际划分**逐一相同**
 * （本机实测 N=2/4/5/8/10/16/32/1024 × nth=4 全部吻合），因此在正常拿到 nslots
 * 个线程时槽号与旧实现的线程号相等 → 求和顺序不变、结果逐位一致
 * （tools/qrepro.sh 参考哈希不变即为此作证）。但语义现在由本库定义：即便
 * 运行时给的线程数不足、或换个编译器，行→槽映射也不漂移。
 * Q_DET_DEBUG=1 时若槽号与线程号不符会打印，便于将来编译器行为变化时察觉。 */
static inline float *det_acc_slot(DetAcc *d, long stride, long row) {
    if (!d->buf) return NULL;               /* NULL 时调用方走串行回退路径 */
    long slot;
    if (d->base <= 0) slot = 0;
    else if (row < d->cut) slot = row / (d->base + 1);
    else slot = d->rem + (row - d->cut) / d->base;
    if (slot >= d->nslots) slot = d->nslots - 1;   /* 仅防御：正常不可达 */
    if (slot < 0) slot = 0;
    QDET(if (slot != (long)omp_get_thread_num())
             fprintf(stderr, "[det] slot=%ld != tid=%d (row=%ld base=%ld rem=%ld)\n",
                     slot, omp_get_thread_num(), row, d->base, d->rem));
    return d->buf + (size_t)slot * (size_t)stride;
}
static void det_acc_merge(DetAcc *d, float *dst, long stride) {
    if (!d || !d->buf) return;
    /* 自检：nslots*stride 不得超过实际申请到的 float 数，越界即调用方配错 */
    if (stride <= 0 || (long)d->nslots * stride > d->cap) {
        fprintf(stderr, "quanta[ERROR]: det_acc_merge 越界：nslots=%d stride=%ld cap=%ld\n",
                d->nslots, stride, d->cap);
        return;
    }
    for (int b = 0; b < d->nslots; b++) {
        const float *p = d->buf + (size_t)b * (size_t)stride;
        for (long i = 0; i < stride; i++) dst[i] += p[i];
    }
}
static void det_acc_end(DetAcc *d) { if (d) free(d->buf); d->buf = NULL; }

/* ===================== 反向分发 ===================== */

void op_backward(Var *v) {
    Tensor *g = v->grad;
    switch (v->op) {
        case OP_CONTIG: {
            /* 连续化节点的梯度恒等回传（梯度按逻辑形状布局，见 ensure_grad）*/
            Var *A = v->prev[0]; ensure_grad(A);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) A->grad->data[i] += g->data[i];
            break;
        }
        case OP_MATMUL_T: {
            /* C = op_A(A)·op_B(B)。记 P=op_A(A) [m,k]，Q=op_B(B) [k,n]：
             *   dP = G·Qᵀ   dQ = Pᵀ·G
             * 再把 dP/dQ 还原成 A/B 的物理梯度：
             *   tA=0: dA = dP        tA=1: dA = dPᵀ
             *   tB=0: dB = dQ        tB=1: dB = dQᵀ
             * 用 q_gemm 的 trans 标志一步到位，避免物化转置副本。 */
            MatmulCtx *c = (MatmulCtx *)v->ctx;
            int m = c->m, k = c->k, nn = c->n;
            ensure_grad(v->prev[0]); ensure_grad(v->prev[1]);
            Tensor *dP = tensor_create(2, (int[2]){m, k});
            Tensor *dQ = tensor_create(2, (int[2]){k, nn});
            /* dP = G·Qᵀ ：G[m,nn] × (op_B(B))ᵀ[nn,k] —— op_B(B)ᵀ 即 B 以另一个 trans 出现 */
            q_gemm(g, 0, v->prev[1]->data, 1 - c->tB, 1.0f, 0.0f, dP);
            /* dQ = Pᵀ·G ：(op_A(A))ᵀ[nn? no k?] —— Pᵀ = op_A(A)ᵀ [k,m] × G[m,nn] */
            q_gemm(v->prev[0]->data, 1 - c->tA, g, 0, 1.0f, 0.0f, dQ);
            if (!c->tA) tensor_add_inplace(v->prev[0]->grad, dP);
            else { Tensor *t = tensor_transpose(dP, (int[2]){1, 0});
                   tensor_add_inplace(v->prev[0]->grad, t); tensor_free(t); }
            if (!c->tB) tensor_add_inplace(v->prev[1]->grad, dQ);
            else { Tensor *t = tensor_transpose(dQ, (int[2]){1, 0});
                   tensor_add_inplace(v->prev[1]->grad, t); tensor_free(t); }
            tensor_free(dP); tensor_free(dQ);
            break;
        }
        case OP_MATMUL: {
            MatmulCtx *c = (MatmulCtx *)v->ctx;
            ensure_grad(v->prev[0]); ensure_grad(v->prev[1]);
            /* dA = dC @ B^T ; dB = A^T @ dC —— 必须累加（同一叶子可能有多条反向路径） */
            Tensor *dA = tensor_create(2, (int[2]){c->m, c->k});
            Tensor *dB = tensor_create(2, (int[2]){c->k, c->n});
            tensor_matmul_ex(g, v->prev[1]->data, 0, 1, dA);
            tensor_matmul_ex(v->prev[0]->data, g, 1, 0, dB);
            tensor_add_inplace(v->prev[0]->grad, dA);
            tensor_add_inplace(v->prev[1]->grad, dB);
            tensor_free(dA); tensor_free(dB);
            (void)c;
            break;
        }
        case OP_ADD:
        case OP_SUB: {
            ElemCtx *c = (ElemCtx *)v->ctx;
            ensure_grad(v->prev[0]); ensure_grad(v->prev[1]);
            Tensor *da = tensor_reduce_to_shape(g, c->sa, c->na);
            Tensor *db = tensor_reduce_to_shape(g, c->sb, c->nb);
            tensor_add_inplace(v->prev[0]->grad, da);
            if (v->op == OP_SUB) {
                #pragma omp parallel for schedule(static, 4096)
                for (int i = 0; i < db->size; i++) db->data[i] = -db->data[i];
            }
            tensor_add_inplace(v->prev[1]->grad, db);
            tensor_free(da); tensor_free(db);
            break;
        }
        case OP_MUL: {
            ElemCtx *c = (ElemCtx *)v->ctx;
            ensure_grad(v->prev[0]); ensure_grad(v->prev[1]);
            /* dA = sum_bcast(dC * B) ; dB = sum_bcast(dC * A) */
            Tensor *tmpA = tensor_empty_like(v->data);
            Tensor *tmpB = tensor_empty_like(v->data);
            long total = (long)v->data->size;
            #pragma omp parallel for schedule(static, 4096)
            for (long lin = 0; lin < total; lin++) {
                int cidx_l[Q_MAX_DIM], ca[Q_MAX_DIM], cb[Q_MAX_DIM];   /* v7：全部循环体内私有 */
                tensor_decomp(v->data, lin, cidx_l);
                map_bcast(cidx_l, v->data->ndim, c->sa, c->na, ca);
                map_bcast(cidx_l, v->data->ndim, c->sb, c->nb, cb);
                int oa = 0, ob = 0;
                for (int i = 0; i < c->na; i++) oa += ca[i] * v->prev[0]->data->stride[i];
                for (int i = 0; i < c->nb; i++) ob += cb[i] * v->prev[1]->data->stride[i];
                tmpA->data[lin] = g->data[lin] * v->prev[1]->data->data[ob];
                tmpB->data[lin] = g->data[lin] * v->prev[0]->data->data[oa];
            }
            Tensor *da = tensor_reduce_to_shape(tmpA, c->sa, c->na);
            Tensor *db = tensor_reduce_to_shape(tmpB, c->sb, c->nb);
            tensor_add_inplace(v->prev[0]->grad, da);
            tensor_add_inplace(v->prev[1]->grad, db);
            tensor_free(tmpA); tensor_free(tmpB); tensor_free(da); tensor_free(db);
            break;
        }
        case OP_NEG: {
            ensure_grad(v->prev[0]);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) v->prev[0]->grad->data[i] -= g->data[i];
            break;
        }
        case OP_TRANSPOSE: {
            TransposeCtx *c = (TransposeCtx *)v->ctx;
            ensure_grad(v->prev[0]);
            Tensor *gg = tensor_transpose(g, c->inv);
            tensor_add_inplace(v->prev[0]->grad, gg);
            tensor_free(gg);
            break;
        }
        case OP_SUM:
        case OP_MEAN: {
            /* ---- R203 正确性修复：按「记录的归约轴」精确散播梯度 ----
             * 旧实现调 tensor_expand_like(g, orig_shape)，它按**右对齐广播**语义映射；
             * 而前向 tensor_sum_axes 的语义是**删除**归约轴。两者仅在归约末尾若干轴时
             * 偶然一致。归约中间轴（例如 GLA 的 q_sum([N,H,H], axis=1) -> [N,H]）时，
             * 右对齐会把 grad[i][j][k] 读成 g[j][k]，正确答案是 g[i][k]：梯度散播到
             * 错误位置；且当被删轴长度 > 前导轴长度（H>N）时越界读堆内存（ASAN 实证）。
             *
             * 正确映射：对源下标 idx[0..orig_ndim)，输出下标 = idx 去掉归约轴后的序列，
             * 按 g 的真实 stride 定位。梯度沿归约轴均匀复制（sum 的偏导恒为 1）。 */
            SumCtx *c = (SumCtx *)v->ctx;
            ensure_grad(v->prev[0]);
            int red[Q_MAX_DIM] = {0};
            for (int a = 0; a < c->naxes; a++)
                if (c->axes[a] >= 0 && c->axes[a] < c->orig_ndim) red[c->axes[a]] = 1;

            long total = 1;
            for (int d = 0; d < c->orig_ndim; d++) total *= c->orig_shape[d];
            float scale = (v->op == OP_MEAN) ? (1.0f / (float)c->n) : 1.0f;
            float *gi = v->prev[0]->grad->data;
            const float *gd = g->data;

            /* L101（TSan 噪声治理）：kstride/sstride 曾在并行区**外面**声明后按指针
             *   性质被区内读取。语义上只是共享只读、不构成竞争，但 region 结束后仍在
             *   自旋的旧 worker 会读到主线程复用后的同一栈槽，TSan 就把它报成 data race
             *   —— 这类假阳性不清掉，TSan 永远进不了 CI（本轮 tools/qtsan.sh 分诊实测）。
             *   按本文件既有的 v7 线程纪律收进显式并行区，成为每线程私有的填充数组。 */
            #pragma omp parallel
            {
                int kstride[Q_MAX_DIM], nkeep = 0;      /* 保留轴在 g 中的 stride */
                for (int d = 0; d < c->orig_ndim; d++)
                    if (!red[d]) {
                        kstride[nkeep] = (nkeep < g->ndim) ? g->stride[nkeep] : 0;
                        nkeep++;
                    }
                long sstride[Q_MAX_DIM];                /* 源张量行主序 stride */
                if (c->orig_ndim > 0) {
                    sstride[c->orig_ndim - 1] = 1;
                    for (int d = c->orig_ndim - 2; d >= 0; d--)
                        sstride[d] = sstride[d + 1] * c->orig_shape[d + 1];
                }
                #pragma omp for schedule(static, 4096)
                for (long lin = 0; lin < total; lin++) {
                    long off = 0;
                    int ki = 0;
                    for (int d = 0; d < c->orig_ndim; d++) {
                        int id = (int)((lin / sstride[d]) % c->orig_shape[d]);
                        if (!red[d]) off += (long)id * kstride[ki++];
                    }
                    gi[lin] += gd[off] * scale;
                }
            }
            break;
        }
        case OP_RELU: {
            ensure_grad(v->prev[0]);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++)
                v->prev[0]->grad->data[i] += (v->prev[0]->data->data[i] > 0) ? g->data[i] : 0;
            break;
        }
        case OP_SIGMOID: {
            ensure_grad(v->prev[0]);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float y = v->data->data[i];
                v->prev[0]->grad->data[i] += g->data[i] * y * (1 - y);
            }
            break;
        }
        case OP_TANH: {
            ensure_grad(v->prev[0]);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float y = v->data->data[i];
                v->prev[0]->grad->data[i] += g->data[i] * (1 - y * y);
            }
            break;
        }
        case OP_SOFTMAX: {
            SoftmaxCtx *c = (SoftmaxCtx *)v->ctx;
            ensure_grad(v->prev[0]);
            int L = c->n, inner = v->data->stride[c->dim];
            long rowpitch = (long)L * inner;
            long nrows = v->data->size / rowpitch;
            #pragma omp parallel for schedule(static)
            for (long r = 0; r < nrows; r++) {
                long base = r * rowpitch;
                float s = 0;
                for (int j = 0; j < L; j++) s += g->data[base + j * inner] * v->data->data[base + j * inner];
                for (int j = 0; j < L; j++)
                    v->prev[0]->grad->data[base + j * inner] += v->data->data[base + j * inner] * (g->data[base + j * inner] - s);
            }
            break;
        }
        case OP_LOGSOFTMAX: {
            SoftmaxCtx *c = (SoftmaxCtx *)v->ctx;
            ensure_grad(v->prev[0]);
            int L = c->n, inner = v->data->stride[c->dim];
            long rowpitch = (long)L * inner;
            long nrows = v->data->size / rowpitch;
            #pragma omp parallel for schedule(static)
            for (long r = 0; r < nrows; r++) {
                long base = r * rowpitch;
                float s = 0;
                for (int j = 0; j < L; j++) s += g->data[base + j * inner];
                /* softmax(x) = exp(log_softmax) = exp(y) */
                for (int j = 0; j < L; j++)
                    v->prev[0]->grad->data[base + j * inner] += g->data[base + j * inner] - expf(v->data->data[base + j * inner]) * s;
            }
            break;
        }
        case OP_DROPOUT: {
            DropoutCtx *c = (DropoutCtx *)v->ctx;
            ensure_grad(v->prev[0]);
            if (c->training && c->mask) {
                #pragma omp parallel for schedule(static, 4096)
                for (int i = 0; i < g->size; i++)
                    v->prev[0]->grad->data[i] += g->data[i] * c->mask->data[i] * c->scale;
            } else if (!c->training) {
                tensor_add_inplace(v->prev[0]->grad, g);
            }
            break;
        }
        case OP_DROPOUT2D: {
            DropoutCtx *c = (DropoutCtx *)v->ctx;
            ensure_grad(v->prev[0]);
            if (c->mask) {
                #pragma omp parallel for schedule(static, 4096)
                for (int i = 0; i < g->size; i++)
                    v->prev[0]->grad->data[i] += g->data[i] * c->mask->data[i];
            }
            break;
        }
        case OP_ALPHA_DROPOUT: {
            DropoutCtx *c = (DropoutCtx *)v->ctx;
            ensure_grad(v->prev[0]);
            if (c->mask) {
                float a = c->scale;
                #pragma omp parallel for schedule(static, 4096)
                for (int i = 0; i < g->size; i++)
                    v->prev[0]->grad->data[i] += g->data[i] * a * c->mask->data[i];
            }
            break;
        }
        case OP_GAUSSIAN_NOISE: {
            /* 噪声不影响梯度，直接传递 */
            ensure_grad(v->prev[0]);
            tensor_add_inplace(v->prev[0]->grad, g);
            break;
        }
        /* ===== 融合算子反向（v6） ===== */
        case OP_FUSED_LINEAR_ACT: {
            FusedLinearActCtx *c = (FusedLinearActCtx *)v->ctx;
            int m = c->m, k = c->k, n = c->n;
            ensure_grad(v->prev[0]); ensure_grad(v->prev[1]); ensure_grad(v->prev[2]);

            /* Step 1: 计算 dact = dy * act'(pre_act)
             * pre_act 保存在 c->y 中（注意：c->y 存的是激活前的值，即 pre_act）
             * 输出 y 在 v->data 中 */
            Tensor *dact = tensor_create(2, (int[2]){m, n});
            const float *pre_act = c->y->data;   /* 激活前的值 */
            const float *y_out = v->data->data;  /* 激活后的值（输出） */
            const float *gd = g->data;
            float *dd = dact->data;

            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < m * n; i++) {
                float dy = gd[i];
                float pa = pre_act[i];
                float yo = y_out[i];
                float dact_val = dy * activation_deriv(c->act_type, pa, yo, c->act_param);
                dd[i] = dact_val;
            }

            /* Step 2: db = sum(dact, axis=0) —— [n] */
            Tensor *db = tensor_create(1, (int[1]){n});
            #pragma omp parallel for schedule(static)
            for (int j = 0; j < n; j++) {
                float s = 0;
                for (int i = 0; i < m; i++) s += dd[i * n + j];
                db->data[j] = s;
            }
            tensor_add_inplace(v->prev[2]->grad, db);
            tensor_free(db);

            /* Step 3: dW = x^T @ dact —— [k, m] @ [m, n] = [k, n]
             * x 保存在 c->x 中 */
            Tensor *dW = tensor_create(2, (int[2]){k, n});
            tensor_matmul_ex(c->x, dact, 1, 0, dW);
            tensor_add_inplace(v->prev[1]->grad, dW);
            tensor_free(dW);

            /* Step 4: dx = dact @ W^T —— [m, n] @ [n, k] = [m, k] */
            Tensor *dx = tensor_create(2, (int[2]){m, k});
            tensor_matmul_ex(dact, v->prev[1]->data, 0, 1, dx);
            tensor_add_inplace(v->prev[0]->grad, dx);
            tensor_free(dx);

            tensor_free(dact);
            break;
        }
        case OP_FUSED_BN_ACT: {
            FusedBnActCtx *c = (FusedBnActCtx *)v->ctx;
            int N = c->N, C = c->C;
            ensure_grad(v->prev[0]); ensure_grad(v->prev[1]); ensure_grad(v->prev[2]);

            /* Step 1: 计算激活的导数 dact = dy * act'(bn_out)
             * BN 的输出（激活前）保存在 c->x（即 xhat*gamma+beta = BN 输出）
             * 不对，c->x 存的是 xhat（归一化后的值），不是 BN 输出。
             * BN 输出 = xhat * gamma + beta，这是激活的输入。
             *
             * 我们需要激活前的值（即 BN 输出）来计算某些激活的导数。
             * 但 c->y 存的是激活后的输出。
             * 对于 ReLU/GELU/LeakyReLU，我们需要 BN 的输出（激活前的值）。
             * 对于 Tanh/Sigmoid，我们需要激活后的输出（c->y 或 v->data）。
             *
             * 让我们重新看：BN 输出 y_bn = xhat * gamma + beta，然后 y = act(y_bn)。
             * c->x 是 xhat（归一化值）。
             * c->y 是激活后的输出 y。
             *
             * 我们需要 y_bn 来计算 ReLU/GELU/LeakyReLU 的导数。
             * 但我们没有保存 y_bn... 我们可以从 xhat、gamma、beta 重新计算：
             *   y_bn[i,j] = xhat[i,j] * gamma[j] + beta[j]
             * 这需要一些计算但内存更省。
             *
             * 或者，我们应该在 ctx 中保存 y_bn。
             * 但是结构体 FusedBnActCtx 已经有 c->y 了，它存的是激活后的输出。
             *
             * 让我修改：c->y 存 BN 输出（激活前），激活后的输出在 v->data 中。
             * 这样两种情况都能处理：
             *   - 需要输入的激活（ReLU/GELU）：用 c->y（BN 输出）
             *   - 需要输出的激活（Tanh/Sigmoid）：用 v->data（激活后输出）
             *
             * 但我在前向代码里把 c->y 设成了激活后的输出...
             * 让我先按当前代码来：c->y = 激活后输出（与 v->data 相同）。
             * 对于需要激活前输入的激活，我们从 xhat、gamma、beta 重新计算。
             * 这是合理的，因为计算量很小（每个元素一次乘加）。
             */

            Tensor *dact = tensor_create(2, (int[2]){N, C});
            const float *gd = g->data;
            float *dd = dact->data;
            const float *y_act = v->data->data;  /* 激活后输出 */
            const float *xhat = c->x->data;       /* 归一化值 */
            const float *gamma_d = c->gamma->data;
            const float *beta_d = v->prev[2]->data->data;

            int gs0 = g->stride[0], gs1 = g->stride[1];
            int ds0 = dact->stride[0], ds1 = dact->stride[1];
            int vs0 = v->data->stride[0], vs1 = v->data->stride[1];

            #pragma omp parallel for schedule(static)
            for (int ch = 0; ch < C; ch++) {
                float gamma_ch = gamma_d[ch];
                float beta_ch = beta_d[ch];
                for (int i = 0; i < N; i++) {
                    float dy = gd[i * gs0 + ch * gs1];
                    float y_out = y_act[i * vs0 + ch * vs1];
                    /* 计算 BN 输出（激活前的值）：y_bn = xhat * gamma + beta */
                    float y_bn = xhat[i * C + ch] * gamma_ch + beta_ch;
                    float dact_val = dy * activation_deriv(c->act_type, y_bn, y_out, 0.0f);
                    dd[i * ds0 + ch * ds1] = dact_val;
                }
            }

            /* Step 2: BN 的反向（用 dact 替代 dy）
             * 与 OP_BN1D 反向逻辑相同，但梯度来源是 dact 而非 g */
            int x0 = v->prev[0]->grad->stride[0], x1 = v->prev[0]->grad->stride[1];

            /* dgamma = sum(dact * xhat), dbeta = sum(dact) */
            Tensor *dg = tensor_create(1, (int[1]){C});
            Tensor *dbeta = tensor_create(1, (int[1]){C});
            #pragma omp parallel for schedule(static)
            for (int ch = 0; ch < C; ch++) {
                float sg = 0, sb = 0;
                for (int i = 0; i < N; i++) {
                    float dy = dd[i * ds0 + ch * ds1];
                    sg += dy * xhat[i * C + ch];
                    sb += dy;
                }
                dg->data[ch] = sg; dbeta->data[ch] = sb;
            }
            tensor_add_inplace(v->prev[1]->grad, dg);
            tensor_add_inplace(v->prev[2]->grad, dbeta);
            tensor_free(dg); tensor_free(dbeta);

            /* dx —— 已按通道并行 */
            #pragma omp parallel for schedule(static)
            for (int ch = 0; ch < C; ch++) {
                float invstd = c->invstd->data[ch];
                float gamma = gamma_d[ch];
                float sum_dxhat = 0, sum_dxhat_x = 0;
                for (int i = 0; i < N; i++) {
                    float dy = dd[i * ds0 + ch * ds1];
                    float dxhat = dy * gamma;
                    sum_dxhat += dxhat;
                    sum_dxhat_x += dxhat * xhat[i * C + ch];
                }
                float m1 = sum_dxhat / N;
                float m2 = sum_dxhat_x / N;
                for (int i = 0; i < N; i++) {
                    float dxhat = dd[i * ds0 + ch * ds1] * gamma;
                    float dx = (dxhat - m1 - xhat[i * C + ch] * m2) * invstd;
                    v->prev[0]->grad->data[i * x0 + ch * x1] += dx;
                }
            }

            tensor_free(dact);
            break;
        }
        case OP_FUSED_RMSNORM_RESIDUAL: {
            FusedRmsNormResidualCtx *c = (FusedRmsNormResidualCtx *)v->ctx;
            int D = c->dim;
            Tensor *xpr = c->x_plus_res;  /* x + residual */
            Var *X = v->prev[0], *R = v->prev[1], *G = v->prev[2];
            ensure_grad(X); ensure_grad(R); ensure_grad(G);
            int outer = v->data->size / D;

            /* RMSNorm 反向：与 OP_RMSNORM 相同的逻辑，但输入是 x_plus_res
             * 结果 dxpr 是对 x_plus_res 的梯度 */
            Tensor *dxpr = tensor_create(xpr->ndim, xpr->shape);
            DetAcc dg = det_acc_begin(D, outer);
            const int dg_ok = (dg.buf != NULL);
            float *dgs = dg_ok ? NULL : G->grad->data;   /* 无私有缓冲时退回直写 */

            #pragma omp parallel for schedule(static) num_threads(dg.nslots)
            for (int r = 0; r < outer; r++) {
                float *slot = dg_ok ? det_acc_slot(&dg, D, r) : dgs;
                float ss = 0;
                for (int j = 0; j < D; j++) { float vx = xpr->data[r * D + j]; ss += vx * vx; }
                float inv = 1.0f / sqrtf(ss / D + c->eps);
                float inv3 = inv * inv * inv;
                float sum_cs = 0;
                for (int j = 0; j < D; j++)
                    sum_cs += g->data[r * D + j] * G->data->data[j] * xpr->data[r * D + j];
                for (int j = 0; j < D; j++) {
                    float a = xpr->data[r * D + j] * inv;
                    float dx = g->data[r * D + j] * G->data->data[j] * inv
                             - (inv3 / D) * xpr->data[r * D + j] * sum_cs;
                    dxpr->data[r * D + j] = dx;
                    slot[j] += g->data[r * D + j] * a;    /* v7：私有槽位，取代 omp atomic */
                }
            }
            det_acc_merge(&dg, G->grad->data, D);
            det_acc_end(&dg);

            /* Residual Add 反向：dx = dxpr, d_residual = dxpr（广播）
             * x 和 residual 形状可能不同（广播），需要处理 */
            /* 直接累加 dxpr 到 x 的梯度（x 与 xpr 形状相同） */
            tensor_add_inplace(X->grad, dxpr);

            /* residual 的梯度：需要将 dxpr 广播 reduction 到 residual 的形状 */
            Tensor *dres = tensor_reduce_to_shape(dxpr, R->data->shape, R->data->ndim);
            tensor_add_inplace(R->grad, dres);
            tensor_free(dres);

            tensor_free(dxpr);
            break;
        }
        case OP_BN1D: {
            BnCtx *c = (BnCtx *)v->ctx;
            int N = c->N, C = c->C;
            ensure_grad(v->prev[0]); ensure_grad(v->prev[1]); ensure_grad(v->prev[2]);
            int s0 = g->stride[0], s1 = g->stride[1];
            int x0 = v->prev[0]->grad->stride[0], x1 = v->prev[0]->grad->stride[1];
            /* dgamma = sum(dy * xhat), dbeta = sum(dy) —— 按通道并行（每通道独立归约） */
            Tensor *dg = tensor_create(1, (int[1]){C});
            Tensor *db = tensor_create(1, (int[1]){C});
            #pragma omp parallel for schedule(static)
            for (int ch = 0; ch < C; ch++) {
                float sg = 0, sb = 0;
                for (int i = 0; i < N; i++) {
                    float dy = g->data[i * s0 + ch * s1];
                    sg += dy * c->x->data[i * C + ch];
                    sb += dy;
                }
                dg->data[ch] = sg; db->data[ch] = sb;
            }
            tensor_add_inplace(v->prev[1]->grad, dg);
            tensor_add_inplace(v->prev[2]->grad, db);
            tensor_free(dg); tensor_free(db);
            /* dx —— 已按通道并行 */
            #pragma omp parallel for schedule(static)
            for (int ch = 0; ch < C; ch++) {
                float invstd = c->invstd->data[ch];
                float gamma = c->gamma->data[ch];
                float sum_dxhat = 0, sum_dxhat_x = 0;
                for (int i = 0; i < N; i++) {
                    float dy = g->data[i * s0 + ch * s1];
                    float dxhat = dy * gamma;
                    sum_dxhat += dxhat;
                    sum_dxhat_x += dxhat * c->x->data[i * C + ch];
                }
                float m1 = sum_dxhat / N;
                float m2 = sum_dxhat_x / N;
                for (int i = 0; i < N; i++) {
                    float dxhat = g->data[i * s0 + ch * s1] * gamma;
                    float dx = (dxhat - m1 - c->x->data[i * C + ch] * m2) * invstd;
                    v->prev[0]->grad->data[i * x0 + ch * x1] += dx;
                }
            }
            break;
        }
        case OP_CONCAT: {
            ConcatCtx *c = (ConcatCtx *)v->ctx;
            int offset = 0;
            for (int k = 0; k < c->na; k++) {
                ensure_grad(v->prev[k]);
                /* 把 g 中 [offset, offset+lens[k]) 沿 dim 切片加到 prev[k] */
                int len = c->lens[k];
                int nd = v->prev[k]->data->ndim;
                long total = (long)v->prev[k]->data->size;
                /* 每输入独立并行（不同 k 的 grad 不重叠，无竞争） */
                #pragma omp parallel for schedule(static, 4096)
                for (long lin = 0; lin < total; lin++) {
                    int cidx[Q_MAX_DIM];
                    tensor_decomp(v->prev[k]->data, lin, cidx);
                    int oidx[Q_MAX_DIM];
                    for (int i = 0; i < nd; i++) oidx[i] = cidx[i];
                    oidx[c->dim] += offset;
                    int off = 0;
                    for (int i = 0; i < nd; i++) off += oidx[i] * g->stride[i];
                    v->prev[k]->grad->data[lin] += g->data[off];
                }
                offset += len;
            }
            break;
        }
        case OP_SLICE: {
            SliceCtx *c = (SliceCtx *)v->ctx;
            ensure_grad(v->prev[0]);
            int nd = v->prev[0]->data->ndim;
            long total = (long)v->data->size;
            #pragma omp parallel for schedule(static, 4096)
            for (long lin = 0; lin < total; lin++) {
                int cidx[Q_MAX_DIM];
                tensor_decomp(v->data, lin, cidx);
                int aidx[Q_MAX_DIM];
                for (int i = 0; i < nd; i++) aidx[i] = cidx[i] + (i == c->dim ? c->start : 0);
                int off = 0;
                for (int i = 0; i < nd; i++) off += aidx[i] * v->prev[0]->data->stride[i];
                v->prev[0]->grad->data[off] += g->data[lin];
            }
            break;
        }
        case OP_POWSCALAR: {
            PowCtx *c = (PowCtx *)v->ctx;
            ensure_grad(v->prev[0]);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++)
                v->prev[0]->grad->data[i] += g->data[i] * c->p * powf(c->base->data[i], c->p - 1.0f);
            break;
        }
        case OP_ABS: {
            ensure_grad(v->prev[0]);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float x = v->prev[0]->data->data[i];
                v->prev[0]->grad->data[i] += g->data[i] * (x > 0 ? 1.0f : (x < 0 ? -1.0f : 0.0f));
            }
            break;
        }
        case OP_SQRT: {
            ensure_grad(v->prev[0]);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float y = v->data->data[i];
                /* S109（审计 B2/C2/C3）：前向 sqrtf(x) 没有任何保护（x<0 已 NaN），反向却夹
                 *   +1e-12 ⇒ x=0 给出 5e11 的假有限导数，而同一数学量的 q_pow_scalar(x,0.5)
                 *   反向给 inf（相差 2e10 倍）。统一走 IEEE：0 处导数 +inf，可被 NaN 保险丝看见。 */
                v->prev[0]->grad->data[i] += g->data[i] * 0.5f / y;
            }
            break;
        }
        case OP_EXP: {
            ensure_grad(v->prev[0]);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++)
                v->prev[0]->grad->data[i] += g->data[i] * v->data->data[i];
            break;
        }
        case OP_LOG: {
            ensure_grad(v->prev[0]);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float x = v->prev[0]->data->data[i];
                /* S108（审计 B1/C1）：前向是 logf(x > 1e-30f ? x : 1e-30f)，在 x<=1e-30
                 *   区间是**常数**（导数 0）；旧反向 g/(x+1e-30) 对 x<0 给出**符号相反**的梯度
                 *   （x=-1 → -g），x≈-1e-30 处还溢出成 ±inf。导数必须与实现出来的前向同源。 */
                v->prev[0]->grad->data[i] += (x > 1e-30f) ? g->data[i] / x : 0.0f;
            }
            break;
        }
        case OP_DIV: {
            ElemCtx *c = (ElemCtx *)v->ctx;
            ensure_grad(v->prev[0]); ensure_grad(v->prev[1]);
            Tensor *da = tensor_empty_like(v->data);
            Tensor *db = tensor_empty_like(v->data);
            long total = (long)v->data->size;
            #pragma omp parallel for schedule(static, 4096)
            for (long lin = 0; lin < total; lin++) {
                int cidx_l[Q_MAX_DIM], ca[Q_MAX_DIM], cb[Q_MAX_DIM];   /* v7：全部循环体内私有 */
                tensor_decomp(v->data, lin, cidx_l);
                map_bcast(cidx_l, v->data->ndim, c->sa, c->na, ca);
                map_bcast(cidx_l, v->data->ndim, c->sb, c->nb, cb);
                int oa = 0, ob = 0;
                for (int i = 0; i < c->na; i++) oa += ca[i] * v->prev[0]->data->stride[i];
                for (int i = 0; i < c->nb; i++) ob += cb[i] * v->prev[1]->data->stride[i];
                float a = v->prev[0]->data->data[oa], b = v->prev[1]->data->data[ob];
                float inv = 1.0f / b;   /* S122：反向与已改为 IEEE 的前向同源。
                                             *   旧写法(b==0⇒0)会让 da/db 静默为 0 —— 即前向
                                             *   已经是 inf，却报告「此处没有梯度」，比 inf 更糟。 */
                da->data[lin] = g->data[lin] * inv;
                db->data[lin] = -g->data[lin] * a * inv * inv;
            }
            Tensor *rda = tensor_reduce_to_shape(da, c->sa, c->na);
            Tensor *rdb = tensor_reduce_to_shape(db, c->sb, c->nb);
            tensor_add_inplace(v->prev[0]->grad, rda);
            tensor_add_inplace(v->prev[1]->grad, rdb);
            tensor_free(da); tensor_free(db); tensor_free(rda); tensor_free(rdb);
            break;
        }
        case OP_HUBER: {
            HuberCtx *c = (HuberCtx *)v->ctx;
            ensure_grad(v->prev[0]);
            float d = c->delta;
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float x = v->prev[0]->data->data[i];
                /* U43：残差为 NaN 时 `fabsf(NaN)<=d` 与 `NaN>0` 都为 false ⇒ 旧写法给出
                 *   **有限的 -delta 梯度**：前向 NaN、反向却"有梯度"，异常被吸收（实测 -1）。
                 *   huber 是量化研究的目标函数常客，这里必须让 NaN 继续是 NaN。 */
                float dx = (x != x) ? NAN : ((fabsf(x) <= d) ? x : (x > 0 ? d : -d));
                v->prev[0]->grad->data[i] += g->data[i] * dx;
            }
            break;
        }
        case OP_LOGCOSH: {
            ensure_grad(v->prev[0]);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++)
                v->prev[0]->grad->data[i] += g->data[i] * tanhf(v->prev[0]->data->data[i]);
            break;
        }
        case OP_ADDS: {
            ScaleCtx *c = (ScaleCtx *)v->ctx;
            ensure_grad(v->prev[0]);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) v->prev[0]->grad->data[i] += g->data[i];
            (void)c;
            break;
        }
        case OP_MULS: {
            ScaleCtx *c = (ScaleCtx *)v->ctx;
            ensure_grad(v->prev[0]);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) v->prev[0]->grad->data[i] += g->data[i] * c->s;
            break;
        }
        case OP_SUBS: {
            ensure_grad(v->prev[0]);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) v->prev[0]->grad->data[i] += g->data[i];
            break;
        }
        case OP_DIVS: {
            ScaleCtx *c = (ScaleCtx *)v->ctx;
            ensure_grad(v->prev[0]);
            float inv = 1.0f / c->s;       /* S113 */
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) v->prev[0]->grad->data[i] += g->data[i] * inv;
            break;
        }
        case OP_MAXIMUM: {
            ElemCtx *c = (ElemCtx *)v->ctx;
            ensure_grad(v->prev[0]); ensure_grad(v->prev[1]);
            /* 广播时多对一写竞争：先并行填充输出形临时张量，再归约到输入形（同 OP_MUL 策略） */
            Tensor *tmpA = tensor_zeros_like(v->data);
            Tensor *tmpB = tensor_zeros_like(v->data);
            int ca[Q_MAX_DIM], cb[Q_MAX_DIM], cidx_l[Q_MAX_DIM];
            long total = (long)v->data->size;
            #pragma omp parallel for schedule(static, 4096) private(cidx_l, ca, cb)
            for (long lin = 0; lin < total; lin++) {
                tensor_decomp(v->data, lin, cidx_l);
                map_bcast(cidx_l, v->data->ndim, c->sa, c->na, ca);
                map_bcast(cidx_l, v->data->ndim, c->sb, c->nb, cb);
                int oa = 0, ob = 0;
                for (int i = 0; i < c->na; i++) oa += ca[i] * v->prev[0]->data->stride[i];
                for (int i = 0; i < c->nb; i++) ob += cb[i] * v->prev[1]->data->stride[i];
                float a = v->prev[0]->data->data[oa], b = v->prev[1]->data->data[ob];
                /* S112（审计 B9/C7）：前向按 F8 传播 NaN，反向的 (a>=b) 在 NaN 下为 false
                 *   ⇒ 梯度全给了无辜的另一操作数（制造 NaN 的一侧反为零）。torch：NaN 时两侧皆不给。 */
                if (a != a || b != b) { tmpA->data[lin] = 0.0f; tmpB->data[lin] = 0.0f; }
                else if (a >= b) tmpA->data[lin] = g->data[lin];
                else             tmpB->data[lin] = g->data[lin];
            }
            Tensor *da = tensor_reduce_to_shape(tmpA, c->sa, c->na);
            Tensor *db = tensor_reduce_to_shape(tmpB, c->sb, c->nb);
            tensor_add_inplace(v->prev[0]->grad, da);
            tensor_add_inplace(v->prev[1]->grad, db);
            tensor_free(tmpA); tensor_free(tmpB); tensor_free(da); tensor_free(db);
            break;
        }
        case OP_MINIMUM: {
            ElemCtx *c = (ElemCtx *)v->ctx;
            ensure_grad(v->prev[0]); ensure_grad(v->prev[1]);
            /* 广播时多对一写竞争：先并行填充输出形临时张量，再归约到输入形 */
            Tensor *tmpA = tensor_zeros_like(v->data);
            Tensor *tmpB = tensor_zeros_like(v->data);
            int ca[Q_MAX_DIM], cb[Q_MAX_DIM], cidx_l[Q_MAX_DIM];
            long total = (long)v->data->size;
            #pragma omp parallel for schedule(static, 4096) private(cidx_l, ca, cb)
            for (long lin = 0; lin < total; lin++) {
                tensor_decomp(v->data, lin, cidx_l);
                map_bcast(cidx_l, v->data->ndim, c->sa, c->na, ca);
                map_bcast(cidx_l, v->data->ndim, c->sb, c->nb, cb);
                int oa = 0, ob = 0;
                for (int i = 0; i < c->na; i++) oa += ca[i] * v->prev[0]->data->stride[i];
                for (int i = 0; i < c->nb; i++) ob += cb[i] * v->prev[1]->data->stride[i];
                float a = v->prev[0]->data->data[oa], b = v->prev[1]->data->data[ob];
                if (a != a || b != b) { tmpA->data[lin] = 0.0f; tmpB->data[lin] = 0.0f; }  /* S112 */
                else if (a <= b) tmpA->data[lin] = g->data[lin];
                else             tmpB->data[lin] = g->data[lin];
            }
            Tensor *da = tensor_reduce_to_shape(tmpA, c->sa, c->na);
            Tensor *db = tensor_reduce_to_shape(tmpB, c->sb, c->nb);
            tensor_add_inplace(v->prev[0]->grad, da);
            tensor_add_inplace(v->prev[1]->grad, db);
            tensor_free(tmpA); tensor_free(tmpB); tensor_free(da); tensor_free(db);
            break;
        }
        case OP_RESHAPE: {
            ReshapeCtx *c = (ReshapeCtx *)v->ctx;
            ensure_grad(v->prev[0]);
            Tensor *gg = tensor_reshape(g, c->orig_ndim, c->orig_shape);
            tensor_add_inplace(v->prev[0]->grad, gg);
            tensor_free(gg);
            break;
        }
        case OP_CONV1D: {
            ConvCtx *c = (ConvCtx *)v->ctx;
            int N = c->padded->shape[0], in_ch = c->in_ch, out_ch = c->out_ch, k = c->kernel, T = c->T;
            int has_b = (v->nprev >= 3) && v->prev[2];
            ensure_grad(v->prev[0]); ensure_grad(v->prev[1]);
            if (has_b) ensure_grad(v->prev[2]);
            const int dWs = in_ch * k * out_ch;
            Tensor *dW = tensor_zeros(2, (int[2]){in_ch * k, out_ch});
            Tensor *db = has_b ? tensor_zeros(1, (int[1]){out_ch}) : NULL;
            Tensor *dA = tensor_zeros(3, (int[3]){N, in_ch, T});
            Tensor *pd = c->padded;
            const float *gd = g->data;
            const int gs0 = g->stride[0], gs1 = g->stride[1], gs2 = g->stride[2];
            const float *Wd = v->prev[1]->data->data;
            const int w0 = v->prev[1]->data->stride[0], w1 = v->prev[1]->data->stride[1];
            const int p0 = pd->stride[0], p1 = pd->stride[1], p2 = pd->stride[2];
            const int a0 = dA->stride[0], a1 = dA->stride[1], a2 = dA->stride[2];
            /* v7 确定性重写：
             *   原实现「collapse(2) 并行 + 三个数组全部 omp atomic」有两个问题：
             *     1) atomic 浮点累加顺序 = 线程抢占顺序 ⇒ 同输入两次跑梯度可不逐位相等，
             *        且与单线程基线对不齐（浮点加法不满足结合律）；
             *     2) 每个命中都做一次 atomic，慢且随线程数抖动。
             *   新实现：外层「N 分块」静态切分，块内串行累加，块间按块序定长归并。
             *   ⇒ 求和顺序只由 (块数, 块边界) 决定，而块数由线程数决定；
             *     再叠加「chunk 数固定为 1 之外的顺序合并」，保证与 atomic 版本相比
             *     可复现，同时保持 dA 天然无需归并（其元素只被一个 n 的迭代写）。 */
            int nthr = 1;
#ifdef _OPENMP
            nthr = q_num_light_threads();  /* 与逐元素/归约族的并行度口径一致 */
            if (nthr > N) nthr = N;
            if (nthr < 1) nthr = 1;
#endif
            float *part = (float *)calloc((size_t)nthr * (dWs + out_ch + N * in_ch * T), sizeof(float));
            if (!part) { /* 内存不足：降级为串行单线程，语义不变 */
                nthr = 1;
                part = (float *)calloc((size_t)(dWs + out_ch + N * in_ch * T), sizeof(float));
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1) num_threads(nthr)
#endif
            for (int blk = 0; blk < nthr; blk++) {
                int lo = (int)((long long)N * blk / nthr);
                int hi = (int)((long long)N * (blk + 1) / nthr);
                float *pw = part + (size_t)blk * (dWs + out_ch + N * in_ch * T);
                float *pb = pw + dWs;
                float *pa = pb + out_ch;
                for (int n = lo; n < hi; n++)
                    for (int oc = 0; oc < out_ch; oc++) {
                        float db_acc = 0.0f;
                        for (int t = 0; t < T; t++) {
                            float go = gd[n * gs0 + oc * gs1 + t * gs2];
                            for (int ic = 0; ic < in_ch; ic++)
                                for (int j = 0; j < k; j++) {
                                    int pk = t + j;
                                    float xv = pd->data[n * p0 + ic * p1 + pk * p2];
                                    /* C88（A 审计 P2-5）：同一个 wi 既当「按 W 的 stride 读源」
                                     *   又当「dW 规范布局的槽下标」——连续 W 时巧合相等，
                                     *   视图/非连续 W 时读错并且会把槽写下标推出边界。
                                     *   按 H20 的 conv2d 修法拆开：wread 读源，wslot 写槽。 */
                                    int wslot = (ic * k + j) * out_ch + oc;
                                    int wi = (ic * k + j) * w0 + oc * w1;
                                    pw[wslot] += xv * go;
                                    int src_t = pk - (k - 1);
                                    if (src_t >= 0 && src_t < T)
                                        pa[n * a0 + ic * a1 + src_t * a2] += Wd[wi] * go;
                                }
                            db_acc += go;
                        }
                        if (db) pb[oc] += db_acc;   /* 同一 (blk,oc) 内由 n 串行累加 */
                    }
            }
            /* 定长顺序归并：blk 严格升序逐个相加 —— 顺序与调度时刻无关，故可复现 */
            const long dAsz = (long)N * in_ch * T;
            for (int blk = 0; blk < nthr; blk++) {
                float *pw = part + (size_t)blk * (dWs + out_ch + dAsz);
                float *pb = pw + dWs;
                float *pa = pb + out_ch;
                for (int i = 0; i < dWs; i++) dW->data[i] += pw[i];
                if (db) for (int i = 0; i < out_ch; i++) db->data[i] += pb[i];
                for (long i = 0; i < dAsz; i++) dA->data[i] += pa[i];
            }
            free(part);
            tensor_add_inplace(v->prev[1]->grad, dW);
            if (has_b) tensor_add_inplace(v->prev[2]->grad, db);
            tensor_add_inplace(v->prev[0]->grad, dA);
            tensor_free(dW); if (db) tensor_free(db); tensor_free(dA);
            break;
        }
        case OP_CONV2D: {
            Conv2DCtx *c = (Conv2DCtx *)v->ctx;
            int N = g->shape[0], Cin = c->in_ch, Cout = c->out_ch, kH = c->kH, kW = c->kW;
            int H = c->H, Wd_ = c->W, Hh = H - kH + 1, Ww = Wd_ - kW + 1;
            int has_b2 = (v->nprev >= 3) && v->prev[2];
            ensure_grad(v->prev[0]); ensure_grad(v->prev[1]);
            if (has_b2) ensure_grad(v->prev[2]);
            Tensor *dW = tensor_zeros(4, (int[4]){Cout, Cin, kH, kW});
            Tensor *db = has_b2 ? tensor_zeros(1, (int[1]){Cout}) : NULL;
            Tensor *dA = tensor_zeros(4, (int[4]){N, Cin, H, Wd_});
            const float *Wv = v->prev[1]->data->data;           /* W 数据 */
            /* H20 修复交接版 conv2d(valid) 反传的 3 个正确性问题（v8.2.0-opt 遗留数值 bug）：
             *   (a) 数据竞争：collapse(2) 的 (n, oc) 对按静态除映射进 nslots 私有槽，
             *       两个不同线程的 pair 可以命中**同一槽**，对同一 pw[wi]/db/pb 做
             *       非原子 float +=；dA->data[ai] 亦同。结果随调度时序抖动。
             *   (b) 求和顺序随线程数变化：槽数 = det_acc_begin 的 omp_get_max_threads()，
             *       即使单进程内同 seed 也会因线程数不同得到不同梯度（违反「梯度可复现」契约）。
             *   (c) 读下标用来源张量自身 stride、写下标用规范 stride 的分离：
             *       旧码用 `Ad[ai]`，ai 又作 dA 下标；`wi` 又当 `Wd_` 又当 `pw` 槽下标。
             *       若输入切片/转置产生非连续 stride 的 A（当前创建路径不会，但 latent），读错。 */
            /* 新实现 = Conv1D 已验证范式：
             *   - 并行域 blk（连续 n 区间），块数 nthr = min(轻线程数, N)；线程调度不改变块界；
             *   - pw/pb 每块私有槽（槽数与线程数**无关**=只与块数=与 N/nthr 公式有关），
             *     按 blk 升序定长串行归并 → 求和顺序可复现；
             *   - dA 每个元素仅被唯一 blk 写 → **独占直写共享数组**，无需私有副本、无竞争；
             *   - 读 Ad/Wv 永远用 A/W 的 stride；wslot 用 dW 规范下标（与 conv 前向同构）。 */
            int nthr = 1;
#ifdef _OPENMP
            nthr = q_num_light_threads();
            if (nthr > N) nthr = N;
            if (nthr < 1) nthr = 1;
#endif
            const int Wn = Cout * Cin * kH * kW;
            const long slotstride = (long)Wn + Cout;
            float *part = (float *)calloc((size_t)nthr * (size_t)slotstride, sizeof(float));
            if (!part) nthr = 1;   /* B80：分配失败时必须把**并行域**也收缩到 1，否则「回退为
                                    *   串行直写」只是注释——多个块仍会并发 += 同一 dW/db 缓冲。
                                    *   （对照 Conv1D 的既有正确写法：失败即 nthr=1） */
            const float *gd = g->data;
            const int gs0 = g->stride[0], gs1 = g->stride[1], gs2 = g->stride[2], gs3 = g->stride[3];
            const float *Ad = v->prev[0]->data->data;
            const int as0 = v->prev[0]->data->stride[0], as1 = v->prev[0]->data->stride[1];
            const int as2 = v->prev[0]->data->stride[2], as3 = v->prev[0]->data->stride[3];
            const int ws0 = v->prev[1]->data->stride[0], ws1 = v->prev[1]->data->stride[1];
            const int ws2 = v->prev[1]->data->stride[2], ws3 = v->prev[1]->data->stride[3];
            const int da0 = dA->stride[0], da1 = dA->stride[1], da2 = dA->stride[2], da3 = dA->stride[3];
            #pragma omp parallel for schedule(static, 1) num_threads(nthr)
            for (int blk = 0; blk < nthr; blk++) {
                int lo = (int)((long long)N * blk / nthr);
                int hi = (int)((long long)N * (blk + 1) / nthr);
                float *pw, *pb;
                if (part) { pw = part + (size_t)blk * (size_t)slotstride; pb = pw + Wn; }
                else      { pw = dW->data; pb = db ? db->data : NULL; }   /* OOM：串行回退 */
                for (int n = lo; n < hi; n++)
                    for (int oc = 0; oc < Cout; oc++) {
                        float dbacc = 0.0f;
                        for (int hh = 0; hh < Hh; hh++)
                            for (int ww = 0; ww < Ww; ww++) {
                                float go = gd[n * gs0 + oc * gs1 + hh * gs2 + ww * gs3];
                                for (int ic = 0; ic < Cin; ic++)
                                    for (int kh = 0; kh < kH; kh++)
                                        for (int kw = 0; kw < kW; kw++) {
                                            int ai_r = n * as0 + ic * as1 + (hh + kh) * as2 + (ww + kw) * as3;
                                            int ai_w = n * da0 + ic * da1 + (hh + kh) * da2 + (ww + kw) * da3;
                                            int wread = oc * ws0 + ic * ws1 + kh * ws2 + kw * ws3;
                                            int wslot = ((oc * Cin + ic) * kH + kh) * kW + kw;
                                            pw[wslot] += Ad[ai_r] * go;
                                            dA->data[ai_w] += Wv[wread] * go;
                                        }
                                dbacc += go;
                            }
                        if (pb) pb[oc] += dbacc;
                    }
            }
            if (part) {
                for (int blk = 0; blk < nthr; blk++) {           /* 严格 blk 升序定长归并 */
                    const float *pw = part + (size_t)blk * (size_t)slotstride;
                    const float *pb = pw + Wn;
                    for (int i = 0; i < Wn; i++) dW->data[i] += pw[i];
                    if (db) for (int i = 0; i < Cout; i++) db->data[i] += pb[i];
                }
                free(part);
            }
            tensor_add_inplace(v->prev[1]->grad, dW);
            if (has_b2) tensor_add_inplace(v->prev[2]->grad, db);
            tensor_add_inplace(v->prev[0]->grad, dA);
            tensor_free(dW); if (db) tensor_free(db); tensor_free(dA);
            break;
        }
        case OP_RMSNORM: {
            RmsNormCtx *c = (RmsNormCtx *)v->ctx;
            int D = c->dim; Tensor *x = c->x;
            Var *A = v->prev[0], *G = v->prev[1];
            ensure_grad(A); ensure_grad(G);
            int outer = v->data->size / D;
            /* y_j = (x_j/rms) * gamma_j，rms=sqrt(mean(x^2)+eps)；gamma 跨行共享（[D]）。
             *   令 a_j = x_j * inv（inv=1/rms），则 dy_j/dx_k = gamma_j*inv*δ_{jk} - x_j*inv^3/D * (gamma·a)
             *   dgamma_j = Σ_r Σ_k Dj_rk * a_rk（按列跨行累加）。
             *   按行并行：dgamma 用原子累加（每头/每行竞争写 gamma[D]）。 */
            DetAcc rdg = det_acc_begin(D, outer);
            const int rdg_ok = (rdg.buf != NULL);
            float *r_sink = rdg_ok ? NULL : G->grad->data;
            #pragma omp parallel for schedule(static) num_threads(rdg.nslots)
            for (int r = 0; r < outer; r++) {
                float *slot = rdg_ok ? det_acc_slot(&rdg, D, r) : r_sink;
                float ss = 0;
                for (int j = 0; j < D; j++) { float vx = x->data[r * D + j]; ss += vx * vx; }
                float inv = 1.0f / sqrtf(ss / D + c->eps);
                float inv3 = inv * inv * inv;
                float sum_cs = 0;
                for (int j = 0; j < D; j++)
                    sum_cs += g->data[r * D + j] * G->data->data[j] * x->data[r * D + j];
                for (int j = 0; j < D; j++) {
                    float a = x->data[r * D + j] * inv;
                    float dx = g->data[r * D + j] * G->data->data[j] * inv
                             - (inv3 / D) * x->data[r * D + j] * sum_cs;
                    A->grad->data[r * D + j] += dx;
                    slot[j] += g->data[r * D + j] * a;   /* v7：私有槽位取代 atomic */
                }
            }
            det_acc_merge(&rdg, G->grad->data, D);
            det_acc_end(&rdg);
            break;
        }
        case OP_LAYERNORM: {
            LayerNormCtx *c = (LayerNormCtx *)v->ctx;
            int D = c->dim; Tensor *x = c->x;
            Var *A = v->prev[0], *G = v->prev[1], *Bt = v->prev[2];
            ensure_grad(A); ensure_grad(G); ensure_grad(Bt);
            int outer = v->data->size / D;
            float invD = 1.0f / D;
            /* v7：gamma/beta 跨行共享 → 私有槽位 + 定序归并（原子浮点累加不可复现） */
            DetAcc ldn = det_acc_begin((long)D * 2, outer);
            const int ldn_ok = (ldn.buf != NULL);
            float *ld_sink = ldn_ok ? NULL : G->grad->data;
            float *ldb_sink = ldn_ok ? NULL : Bt->grad->data;
            #pragma omp parallel for schedule(static) num_threads(ldn.nslots)
            for (int r = 0; r < outer; r++) {
                float *slot_g, *slot_b;
                if (ld_sink) { slot_g = ld_sink; slot_b = ldb_sink; }
                else if (ldn_ok) { slot_g = det_acc_slot(&ldn, (long)D * 2, r); slot_b = slot_g + D; }
                else { slot_g = ld_sink; slot_b = ldb_sink; }
                float mean = 0;
                for (int j = 0; j < D; j++) mean += x->data[r * D + j];
                mean /= D;
                float var = 0;
                for (int j = 0; j < D; j++) { float d = x->data[r * D + j] - mean; var += d * d; }
                float invstd = 1.0f / sqrtf(var / D + c->eps);
                float sum_dxhat = 0, sum_dxhat_xhat = 0;
                for (int j = 0; j < D; j++) {
                    float xhat = (x->data[r * D + j] - mean) * invstd;
                    float dxhat = G->data->data[j] * g->data[r * D + j];
                    sum_dxhat += dxhat;
                    sum_dxhat_xhat += dxhat * xhat;
                }
                for (int j = 0; j < D; j++) {
                    float xhat = (x->data[r * D + j] - mean) * invstd;
                    float dxhat = G->data->data[j] * g->data[r * D + j];
                    float dx = (dxhat - sum_dxhat * invD - xhat * sum_dxhat_xhat * invD) * invstd;
                    A->grad->data[r * D + j] += dx;
                    slot_g[j] += g->data[r * D + j] * xhat;
                    slot_b[j] += g->data[r * D + j];
                }
            }
            if (ldn_ok) {
                /* 每槽前 D 个float给 gamma，后 D 个给 beta —— 槽号升序定长归并 */
                for (int sb = 0; sb < ldn.nslots; sb++) {
                    const float *q = ldn.buf + (size_t)sb * (size_t)D * 2;
                    for (int j = 0; j < D; j++) G->grad->data[j]  += q[j];
                    for (int j = 0; j < D; j++) Bt->grad->data[j] += q[D + j];
                }
            }
            det_acc_end(&ldn);
            break;
        }
        case OP_GELU: {
            GeluCtx *c = (GeluCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            const float k = 0.7978845608f;
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float x = c->x->data[i];
                float u = k * (x + 0.044715f * x * x * x);
                float t = tanhf(u);
                float du = k * (1.0f + 3.0f * 0.044715f * x * x);
                float dg = 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * du;
                A->grad->data[i] += g->data[i] * dg;
            }
            break;
        }
        /* ---- R109-R118 新算子反向 ---- */
        case OP_CLAMP: {
            ClampCtx *c = (ClampCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float x = c->x->data[i];
                float dg = (x > c->min && x < c->max) ? 1.0f : 0.0f;
                A->grad->data[i] += g->data[i] * dg;
            }
            break;
        }
        case OP_SILU: {
            GeluCtx *c = (GeluCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float x = c->x->data[i];
                float s = 1.0f / (1.0f + expf(-x));
                float dg = s + x * s * (1.0f - s);
                A->grad->data[i] += g->data[i] * dg;
            }
            break;
        }
        case OP_LEAKY_RELU: {
            LeakyReluCtx *c = (LeakyReluCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float x = A->data->data[i];
                float dg = x > 0 ? 1.0f : c->alpha;
                A->grad->data[i] += g->data[i] * dg;
            }
            break;
        }
        case OP_ELU: {
            EluCtx *c = (EluCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float x = A->data->data[i];
                float dg = x > 0 ? 1.0f : c->alpha * expf(x);
                A->grad->data[i] += g->data[i] * dg;
            }
            break;
        }
        case OP_SOFTPLUS: {
            GeluCtx *c = (GeluCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float x = c->x->data[i];
                float dg = 1.0f / (1.0f + expf(-x)); /* sigmoid(x) */
                A->grad->data[i] += g->data[i] * dg;
            }
            break;
        }
        case OP_MISH: {
            GeluCtx *c = (GeluCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float x = c->x->data[i];
                float sp = (x > 0 ? x : 0) + logf(1.0f + expf(-fabsf(x)));
                float t = tanhf(sp);
                float dsp = 1.0f / (1.0f + expf(-x)); /* sigmoid = d(softplus)/dx */
                float dg = t + x * (1.0f - t * t) * dsp;
                A->grad->data[i] += g->data[i] * dg;
            }
            break;
        }
        case OP_HARDSIGMOID: {
            Var *A = v->prev[0]; ensure_grad(A);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float x = A->data->data[i];
                float dg = (x > -3.0f && x < 3.0f) ? 1.0f / 6.0f : 0.0f;
                A->grad->data[i] += g->data[i] * dg;
            }
            break;
        }
        case OP_HARDSWISH: {
            GeluCtx *c = (GeluCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float x = c->x->data[i];
                float hs, dhs;
                if (x <= -3.0f) { hs = 0; dhs = 0; }
                else if (x >= 3.0f) { hs = 1; dhs = 0; }
                else { hs = (x + 3.0f) / 6.0f; dhs = 1.0f / 6.0f; }
                float dg = hs + x * dhs;
                A->grad->data[i] += g->data[i] * dg;
            }
            break;
        }
        case OP_SOFTSIGN: {
            GeluCtx *c = (GeluCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float x = c->x->data[i];
                float d = 1.0f + fabsf(x);
                float dg = 1.0f / (d * d);
                A->grad->data[i] += g->data[i] * dg;
            }
            break;
        }
        case OP_SELU: {
            const float alpha = 1.6732632423543772f;
            const float scale = 1.0507009873554805f;
            Var *A = v->prev[0]; ensure_grad(A);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float x = A->data->data[i];
                float dg = scale * (x > 0 ? 1.0f : alpha * expf(x));
                A->grad->data[i] += g->data[i] * dg;
            }
            break;
        }
        /* ---- R119-R128 工具算子反向 ---- */
        case OP_GELU_EXACT: {
            GeluCtx *c = (GeluCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            const float inv_sqrt2 = 0.7071067811865475f;
            const float inv_sqrt2pi = 0.3989422804014327f;
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float x = c->x->data[i];
                float e = erff(x * inv_sqrt2);
                /* d/dx[0.5*x*(1+erf(x/√2))] = 0.5*(1+erf) + x/√(2π)*exp(-x²/2) */
                float dg = 0.5f * (1.0f + e) + x * inv_sqrt2pi * expf(-0.5f * x * x);
                A->grad->data[i] += g->data[i] * dg;
            }
            break;
        }
        case OP_SIGN_STE: {
            /* 直通估计器：前向 sign，反向梯度直接传递（=1） */
            Var *A = v->prev[0]; ensure_grad(A);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) A->grad->data[i] += g->data[i];
            break;
        }
        case OP_WHERE: {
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
        }
        case OP_SQUARE_DIFF: {
            /* y=(A-B)^2; dA=2(A-B), dB=-2(A-B) —— B75：独占填充 + 定序归约（见 OP_WHERE 同因） */
            Var *A = v->prev[0], *B = v->prev[1];
            ensure_grad(A); ensure_grad(B);
            Tensor *tmpA = tensor_zeros_like(v->data);
            Tensor *tmpB = tensor_zeros_like(v->data);
            long total = (long)g->size;
            #pragma omp parallel for schedule(static, 4096)
            for (long lin = 0; lin < total; lin++) {
                int idx[Q_MAX_DIM], ia[Q_MAX_DIM], ib[Q_MAX_DIM];   /* 循环体内私有（v7 线程纪律） */
                tensor_decomp(g, lin, idx);
                map_bcast(idx, g->ndim, A->data->shape, A->data->ndim, ia);
                map_bcast(idx, g->ndim, B->data->shape, B->data->ndim, ib);
                int oa = 0, ob = 0;
                for (int d = 0; d < A->data->ndim; d++) oa += ia[d] * A->data->stride[d];
                for (int d = 0; d < B->data->ndim; d++) ob += ib[d] * B->data->stride[d];
                float dd = A->data->data[oa] - B->data->data[ob];   /* B75：同 OP_WHERE，旧写法在广播下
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
        }
        case OP_L2NORM: {
            L2NormCtx *c = (L2NormCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            int nd = A->data->ndim, dim = c->dim;
            if (dim < 0) dim += nd;
            int outer = 1, inner = 1;
            for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
            for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
            int D = A->data->shape[dim];
            #pragma omp parallel for schedule(static, 64)
            for (int o = 0; o < outer; o++) {
                for (int i = 0; i < inner; i++) {
                    float sum = 0;
                    for (int d = 0; d < D; d++) {
                        int idx = (o * D + d) * inner + i;
                        sum += c->x->data[idx] * c->x->data[idx];
                    }
                    float norm = sqrtf(sum) + c->eps;
                    /* U42（实测：与 torch 公式的最大相对偏差 = 0.994 ⇒ 梯度基本全错）：
                     *   旧式 `dg = 1/norm - y*x/norm^3` 只写了**对角**项 ∂y_j/∂x_j，
                     *   丢掉了 norm 随 x_j 变化对其他分量产生的**非对角**贡献
                     *   ∂y_k/∂x_j = -y_k x_j / norm^2 (k≠j)。
                     *   正确式（torch: y = x/||x||）： dx_j = (g_j - y_j·Σ_k g_k y_k) / norm。
                     *   影响面：所有用 l2_normalize 做归一化嵌入/余弦相似度的模型，
                     *   梯度方向被系统性带偏（前向是对的，所以 loss 曲线看着"正常"）。 */
                    float dot = 0.0f;
                    for (int d = 0; d < D; d++) {
                        int idx = (o * D + d) * inner + i;
                        float x = c->x->data[idx];
                        dot += g->data[idx] * (x / norm);
                    }
                    for (int d = 0; d < D; d++) {
                        int idx = (o * D + d) * inner + i;
                        float x = c->x->data[idx];
                        float y = x / norm;
                        A->grad->data[idx] += (g->data[idx] - y * dot) / norm;
                    }
                }
            }
            break;
        }
        /* ---- R129-R135 金融横截面算子反向 ---- */
        case OP_CS_ZSCORE: {
            CrossSectionCtx *c = (CrossSectionCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            int nd = A->data->ndim, dim = c->dim;
            int outer = 1, inner = 1;
            for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
            for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
            int D = A->data->shape[dim];
            #pragma omp parallel for schedule(static, 64)
            for (int o = 0; o < outer; o++) {
                for (int i = 0; i < inner; i++) {
                    float mean = 0, gmean = 0, ygmean = 0;
                    for (int d = 0; d < D; d++) {
                        int idx = (o * D + d) * inner + i;
                        mean += A->data->data[idx];
                        gmean += g->data[idx];
                        ygmean += g->data[idx] * v->data->data[idx];
                    }
                    mean /= D; gmean /= D; ygmean /= D;
                    float var = 0;
                    for (int d = 0; d < D; d++) { float diff = A->data->data[(o*D+d)*inner+i] - mean; var += diff*diff; }
                    var /= D;
                    float std = sqrtf(var > 0 ? var : 0) + c->eps;
                    for (int d = 0; d < D; d++) {
                        int idx = (o * D + d) * inner + i;
                        float y = v->data->data[idx];
                        float dg = (g->data[idx] - gmean - y * ygmean) / std;
                        A->grad->data[idx] += dg;
                    }
                }
            }
            break;
        }
        case OP_CS_RANK: {
            /* STE：排名不可微，梯度直接传递 */
            Var *A = v->prev[0]; ensure_grad(A);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) A->grad->data[i] += g->data[i];
            break;
        }
        case OP_CS_QUANTILE: {
            /* STE：在分位数范围内梯度=1，截断边界=0 */
            CrossSectionCtx *c = (CrossSectionCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) {
                float dg = (v->data->data[i] != A->data->data[i]) ? 0.0f : 1.0f;
                A->grad->data[i] += g->data[i] * dg;
            }
            (void)c;
            break;
        }
        case OP_NEUTRALIZE: {
            /* 残差 r = A - X(X'X)^-1 X' A = (I - H) A, H = X(X'X)^-1 X'（H 仅依赖因子 X，与 A 无关）。
             * 精确反向：dL/dA = (I - H)^T g = g - H g = g - X (X'X)^-1 X' g。 */
            Var *A = v->prev[0]; ensure_grad(A);
            Var *Fv = v->prev[1];
            int N = A->data->ndim > 1 ? A->data->shape[0] : 1;
            int Fdim = A->data->ndim > 1 ? A->data->shape[1] : 1;
            int K = Fv->data->ndim > 1 ? Fv->data->shape[1] : 1;
            float *XtX = (float *)calloc((size_t)K * K, sizeof(float));
            float *Xtg = (float *)calloc((size_t)K * Fdim, sizeof(float));
            for (int i = 0; i < N; i++)
                for (int k = 0; k < K; k++) {
                    float xik = Fv->data->data[i * K + k];
                    for (int l = 0; l < K; l++) XtX[k * K + l] += xik * Fv->data->data[i * K + l];
                    for (int f = 0; f < Fdim; f++) Xtg[k * Fdim + f] += xik * g->data[i * Fdim + f];
                }
            /* 高斯消元逐列解 beta_g = (X'X)^-1 X' g（K×Fdim 右端），结果回写 Xtg */
            for (int f = 0; f < Fdim; f++) {
                float *a = (float *)malloc((size_t)K * (K + 1) * sizeof(float));
                for (int k = 0; k < K; k++) {
                    for (int l = 0; l < K; l++) a[k * (K + 1) + l] = XtX[k * K + l];
                    a[k * (K + 1) + K] = Xtg[k * Fdim + f];
                }
                for (int col = 0; col < K; col++) {
                    int piv = col;
                    for (int r = col + 1; r < K; r++)
                        if (fabsf(a[r * (K + 1) + col]) > fabsf(a[piv * (K + 1) + col])) piv = r;
                    if (piv != col) for (int c2 = 0; c2 <= K; c2++) { float t = a[col*(K+1)+c2]; a[col*(K+1)+c2] = a[piv*(K+1)+c2]; a[piv*(K+1)+c2] = t; }
                    float d = a[col * (K + 1) + col];
                    if (fabsf(d) < 1e-12f) continue;
                    for (int r = 0; r < K; r++) if (r != col) {
                        float fac = a[r * (K + 1) + col] / d;
                        for (int c2 = col; c2 <= K; c2++) a[r * (K + 1) + c2] -= fac * a[col * (K + 1) + c2];
                    }
                }
                for (int k = 0; k < K; k++) {
                    float d = a[k * (K + 1) + k];
                    Xtg[k * Fdim + f] = fabsf(d) > 1e-12f ? a[k * (K + 1) + K] / d : 0;
                }
                free(a);
            }
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < N; i++)
                for (int f = 0; f < Fdim; f++) {
                    float hg = 0;
                    for (int k = 0; k < K; k++) hg += Fv->data->data[i * K + k] * Xtg[k * Fdim + f];
                    A->grad->data[i * Fdim + f] += g->data[i * Fdim + f] - hg;
                }
            free(XtX); free(Xtg);
            break;
        }
        case OP_DRAWDOWN: {
            RankCtx *c = (RankCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            int nd = A->data->ndim, dim = c->dim;
            int outer = 1, inner = 1;
            for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
            for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
            int D = A->data->shape[dim];
            /* 近似反向：只考虑当前 x 对 drawdown 的直接影响（cmax 视为常量） */
            #pragma omp parallel for schedule(static, 64)
            for (int o = 0; o < outer; o++) {
                for (int i = 0; i < inner; i++) {
                    float cmax = -1e30f;
                    for (int d = 0; d < D; d++) {
                        int idx = (o * D + d) * inner + i;
                        float v = A->data->data[idx];
                        if (v > cmax) cmax = v;
                        if (cmax > 0 && v < cmax) A->grad->data[idx] += g->data[idx] * (-1.0f / cmax);
                    }
                }
            }
            break;
        }
        case OP_TURNOVER: {
            RankCtx *c = (RankCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            int nd = A->data->ndim, dim = c->dim;
            int outer = 1, inner = 1;
            for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
            for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
            int D = A->data->shape[dim];
            #pragma omp parallel for schedule(static, 64)
            for (int o = 0; o < outer; o++) {
                for (int i = 0; i < inner; i++) {
                    float gout = g->data[o * inner + i];
                    for (int d = 0; d < D; d++) {
                        int idx = (o * D + d) * inner + i;
                        float dg = 0;
                        if (d > 0) {
                            float cur = A->data->data[idx], prev = A->data->data[(o*D+d-1)*inner+i];
                            dg += (cur > prev ? 1 : -1) * gout;
                        }
                        if (d < D - 1) {
                            float cur = A->data->data[idx], next = A->data->data[(o*D+d+1)*inner+i];
                            dg += (cur > next ? -1 : 1) * gout;
                        }
                        A->grad->data[idx] += dg;
                    }
                }
            }
            break;
        }
        case OP_PAIRWISE_RANK: {
            PairwiseRankCtx *c = (PairwiseRankCtx *)v->ctx;
            Var *pred = v->prev[0]; ensure_grad(pred);
            int N = c->n, margin = c->margin;
            float invN = 1.0f / (N > 0 ? N : 1);
            float gout = g->data[0];   /* 输出为标量，上游梯度为标量 */
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < N; i++) {
                float p0 = pred->data->data[i*2], p1 = pred->data->data[i*2+1];
                float t0 = v->prev[1]->data->data[i*2], t1 = v->prev[1]->data->data[i*2+1];
                /* v8 H1′：每个 i 恰好写 grad[i*2..i*2+1]，线程域(i)即互斥域——
                 * 四个 atomic 全是摆设（实测 ndiff=0 佐证），去掉即可去误导与开销。 */
                if (t0 > t1 && p0 - p1 < margin) {
                    pred->grad->data[i*2]   -= gout * invN;
                    pred->grad->data[i*2+1] += gout * invN;
                } else if (t1 > t0 && p1 - p0 < margin) {
                    pred->grad->data[i*2]   += gout * invN;
                    pred->grad->data[i*2+1] -= gout * invN;
                }
            }
            break;
        }
        /* ---- R260-R270 金融横截面算子扩展 反向 ---- */
        case OP_CS_RANK_GAUSS: {
            /* STE：排名 + 正态化不可微，梯度直通 */
            Var *A = v->prev[0]; ensure_grad(A);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) A->grad->data[i] += g->data[i];
            break;
        }
        case OP_CS_QUANTILE_NORM: {
            /* STE：分位数归一化不可微，梯度直通 */
            Var *A = v->prev[0]; ensure_grad(A);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) A->grad->data[i] += g->data[i];
            break;
        }
        case OP_CS_ZSCORE_ROBUST: {
            /* STE：中位数 + MAD 不可微，梯度直通 */
            Var *A = v->prev[0]; ensure_grad(A);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) A->grad->data[i] += g->data[i];
            (void)v;
            break;
        }
        case OP_CS_DECILE: {
            /* STE：十分组不可微，梯度直通 */
            Var *A = v->prev[0]; ensure_grad(A);
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < g->size; i++) A->grad->data[i] += g->data[i];
            break;
        }
        case OP_CUMULATIVE_RETURN: {
            /* y[t] = ∏(1+x[k]) - 1, k=0..t
             * dy[t]/dx[i] = ∏(1+x[k]), k=i+1..t  (i < t)
             *             = y[t] / (1+x[i]) ? 不对，应该是
             * 让 P[t] = ∏(1+x[k]), k=0..t
             * y[t] = P[t] - 1
             * dP[t]/dx[i] = P[t] / (1+x[i])  (i <= t)
             * 所以：dy[t]/dx[i] = P[t] / (1+x[i])  (i <= t)
             * 即：g_in[i] = Σ_{t>=i} g_out[t] * P[t] / (1+x[i])
             *            = (1 / (1+x[i])) * Σ_{t>=i} g_out[t] * P[t] */
            CumsumCtx *c = (CumsumCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            int nd = A->data->ndim, dim = c->dim;
            int outer = 1, inner = 1;
            for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
            for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
            int D = A->data->shape[dim];
            #pragma omp parallel for schedule(static, 64)
            for (int o = 0; o < outer; o++) {
                for (int i = 0; i < inner; i++) {
                    /* 先算 P[t] = 1 + y[t]（= 累积乘积） */
                    float P[1024];
                    float *Pptr = P;
                    if (D > 1024) Pptr = (float *)malloc(D * sizeof(float));
                    for (int d = 0; d < D; d++) {
                        int idx = (o * D + d) * inner + i;
                        Pptr[d] = 1.0f + v->data->data[idx];
                    }
                    /* 反向累加：g_in[i] = (1 / (1+x[i])) * Σ_{t>=i} g_out[t] * P[t] */
                    float rsum = 0;
                    for (int d = D - 1; d >= 0; d--) {
                        int idx = (o * D + d) * inner + i;
                        rsum += g->data[idx] * Pptr[d];
                        float one_plus_x = 1.0f + A->data->data[idx];
                        if (fabsf(one_plus_x) > 1e-12f)
                            A->grad->data[idx] += rsum / one_plus_x;
                    }
                    if (D > 1024) free(Pptr);
                }
            }
            break;
        }
        case OP_ROLLING_CORR: {
            /* 滚动相关系数的反向。
             * corr = Σ(xi-mx)(yi-my) / sqrt(Σ(xi-mx)^2 * Σ(yi-my)^2)
             * 梯度计算比较复杂，做简化近似：
             * 只传递直接偏导，忽略均值项对 x/y 的依赖（与 batchnorm 反向不同，
             * 这里为简洁做近似，误差在窗口较大时很小）。 */
            RollingCtx *c = (RollingCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            Var *B = v->prev[1]; ensure_grad(B);
            int nd = A->data->ndim, dim = c->dim;
            int window = c->window;
            int outer = 1, inner = 1;
            for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
            for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
            int D = A->data->shape[dim];
            /* v8 H1′：o 是 slab（jidx 含 o），并行域=slab 时 atomic 多余；
             * 给 o 加并行、去掉 atomic——同 slab 内 t 升序 ⇒ 顺序结构固定。 */
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < outer; o++) {
                for (int i = 0; i < inner; i++) {
                    for (int t = 0; t < D; t++) {
                        int tidx = (o * D + t) * inner + i;
                        float gout = g->data[tidx];
                        if (fabsf(gout) < 1e-20f) continue;
                        int start = t >= window ? t - window + 1 : 0;
                        int cnt = t - start + 1;
                        if (cnt < 2) continue;
                        float ma = 0, mb = 0;
                        for (int j = start; j <= t; j++) {
                            ma += A->data->data[(o * D + j) * inner + i];
                            mb += B->data->data[(o * D + j) * inner + i];
                        }
                        ma /= cnt; mb /= cnt;
                        float sx = 0, sy = 0, sxy = 0;
                        for (int j = start; j <= t; j++) {
                            float xa = A->data->data[(o * D + j) * inner + i] - ma;
                            float yb = B->data->data[(o * D + j) * inner + i] - mb;
                            sx += xa * xa; sy += yb * yb; sxy += xa * yb;
                        }
                        float denom = sqrtf(sx * sy);
                        if (denom < 1e-12f) continue;
                        float corr = sxy / denom;
                        /* d(corr)/dx_j = ( (y_j - my) * denom - corr * (x_j - mx) * sy/denom ) / denom
                         *              = ( (y_j - my) - corr * (x_j - mx) * sy/sx^... ) ...
                         * 简化公式：
                         * d(corr)/dx_j = ( (y_j - my)/sqrt(sx*sy) - corr * (x_j - mx) * sx / (sx*sqrt(sx*sy)) )
                         * 直接从商的导数推导：
                         * corr = num / denom, num = Σ(xi-mx)(yi-my), denom = sqrt(sx*sy)
                         * dcorr/dxj = ( (yj-my)*denom - num * 0.5*(sx*sy)^(-0.5)*2*(xj-mx)*sy/cnt? ) / denom^2
                         * 这里做简化：忽略均值项对 x 的影响（窗口大时影响小）
                         * dcorr/dxj ≈ (yj - my) / denom - corr * (xj - mx) / sx
                         * dcorr/dyj ≈ (xj - mx) / denom - corr * (yj - my) / sy */
                        for (int j = start; j <= t; j++) {
                            int jidx = (o * D + j) * inner + i;
                            float xa = A->data->data[jidx] - ma;
                            float yb = B->data->data[jidx] - mb;
                            float dxa = (yb / denom) - corr * xa / (sx > 1e-12f ? sx : 1e-12f);
                            float dyb = (xa / denom) - corr * yb / (sy > 1e-12f ? sy : 1e-12f);
                            A->grad->data[jidx] += gout * dxa;
                            B->grad->data[jidx] += gout * dyb;
                        }
                    }
                }
            }
            break;
        }
        case OP_ROLLING_BETA: {
            /* beta = cov(x, b) / var(b)
             * 简化反向（忽略均值项对输入的依赖）：
             * dbeta/dxj ≈ (bj - mb) / var_b
             * dbeta/dbj ≈ (xj - mx)/var_b - 2*beta*(bj - mb)/var_b */
            RollingCtx *c = (RollingCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            Var *B = v->prev[1]; ensure_grad(B);
            int nd = A->data->ndim, dim = c->dim;
            int window = c->window;
            int outer = 1, inner = 1;
            for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
            for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
            int D = A->data->shape[dim];
            /* v8 H1′：同 ROLLING_CORR——o 即 slab，并行 + 去 atomic，t 升序定序 */
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < outer; o++) {
                for (int i = 0; i < inner; i++) {
                    for (int t = 0; t < D; t++) {
                        int tidx = (o * D + t) * inner + i;
                        float gout = g->data[tidx];
                        if (fabsf(gout) < 1e-20f) continue;
                        int start = t >= window ? t - window + 1 : 0;
                        int cnt = t - start + 1;
                        if (cnt < 2) continue;
                        float ma = 0, mb = 0;
                        for (int j = start; j <= t; j++) {
                            ma += A->data->data[(o * D + j) * inner + i];
                            mb += B->data->data[(o * D + j) * inner + i];
                        }
                        ma /= cnt; mb /= cnt;
                        float var_b = 0;
                        for (int j = start; j <= t; j++) {
                            float db = B->data->data[(o * D + j) * inner + i] - mb;
                            var_b += db * db;
                        }
                        if (var_b < 1e-12f) continue;
                        float beta = v->data->data[tidx];
                        for (int j = start; j <= t; j++) {
                            int jidx = (o * D + j) * inner + i;
                            float da = A->data->data[jidx] - ma;
                            float db = B->data->data[jidx] - mb;
                            /* dbeta/dx_j = (b_j - mb) / var_b */
                            float dxa = db / var_b;
                            /* dbeta/db_j = (x_j - mx)/var_b - 2*beta*(b_j - mb)/var_b */
                            float dyb = (da - 2.0f * beta * db) / var_b;
                            A->grad->data[jidx] += gout * dxa;
                            B->grad->data[jidx] += gout * dyb;
                        }
                    }
                }
            }
            break;
        }
        /* ---- R154-R160 归一化与池化反向 ---- */
        case OP_GROUPNORM: {
            GroupNormCtx *c = (GroupNormCtx *)v->ctx;
            Var *A = v->prev[0], *gamma = v->prev[1], *beta = v->prev[2];
            ensure_grad(A); ensure_grad(gamma); ensure_grad(beta);
            int N = c->x->shape[0], C = c->C, G = c->G, spatial = c->spatial;
            int Cg = C / G;
            /* H21：v7 的「(n,grp) 按 pair_id 静态除映射进 nslots 槽 + collapse(2)」有缺陷——
             * 同一 grp、不同 n 的两个 pair 可以落进同一槽，对 sl_g[grp*Cg+ci]/sl_b[...] 并发
             * 非原子 +=（数据竞争）；且 nslots=omp_get_max_threads() 使求和顺序随线程数变化
             * （实测同版本 quanta：T=1 与 T≥2 的 gamma/beta 梯度在 ULP 级分叉）。
             * 修复（H20 手法）：并行域=n 连续区间 blk（槽数只由 N 与 gn_thr 决定，与运行时
             * 线程调度无关），块内按 (n,grp,ci) 固定序串行累加进块私有槽，
             * 块间严格按 blk 升序定长归并；dX 下标含 n ⇒ 每个元素只被唯一块触碰（直写）。 */
            int gn_thr = 1;
#ifdef _OPENMP
            gn_thr = q_num_light_threads();
            if (gn_thr > N) gn_thr = N;
            if (gn_thr < 1) gn_thr = 1;
#endif
            float *gn_part = (float *)calloc((size_t)gn_thr * (size_t)C * 2, sizeof(float));
            if (!gn_part) gn_thr = 1;                       /* B80：同 conv2d */
            #pragma omp parallel for schedule(static, 1) num_threads(gn_thr)
            for (int blk = 0; blk < gn_thr; blk++) {
              int lo = (int)((long long)N * blk / gn_thr);
              int hi = (int)((long long)N * (blk + 1) / gn_thr);
              float *sl_g, *sl_b;
              if (gn_part) { sl_g = gn_part + (size_t)blk * (size_t)C * 2; sl_b = sl_g + C; }
              else { sl_g = gamma->grad->data; sl_b = beta->grad->data; }   /* OOM：串行直写回退 */
              for (int n = lo; n < hi; n++) {
                for (int grp = 0; grp < G; grp++) {
                    float mean = 0, var = 0;
                    int cnt = Cg * spatial;
                    for (int ci = 0; ci < Cg; ci++)
                        for (int s = 0; s < spatial; s++)
                            mean += c->x->data[((n*C+grp*Cg+ci)*spatial)+s];
                    mean /= cnt;
                    for (int ci = 0; ci < Cg; ci++)
                        for (int s = 0; s < spatial; s++) {
                            float diff = c->x->data[((n*C+grp*Cg+ci)*spatial)+s] - mean;
                            var += diff * diff;
                        }
                    var /= cnt;
                    float invstd = 1.0f / sqrtf(var + c->eps);
                    /* H23：dvar/dmean 是「整组（所有 ci 与 s）」量，
                     *   dx_j = dxhat_j*invstd + 2*dvar*(x_j-mean)/cnt + dmean/cnt。
                     * 旧实现把 dvar/dmean 按单通道 ci 累加后立即使用（漏掉 ci'≠ci
                     * 的 dxhat 贡献），dgamma/dbeta 正确而 dA 系统性偏差 1~5%
                     * （实测 FD 对拍）。改为两趟：先跨整组累加，再逐元素写回。 */
                    float dvar = 0.0f, dmean = 0.0f;
                    for (int ci = 0; ci < Cg; ci++) {
                        float gm = gamma->data->data[grp*Cg+ci];
                        float dgamma = 0, dbeta = 0;
                        for (int s = 0; s < spatial; s++) {
                            int idx = ((n*C+grp*Cg+ci)*spatial)+s;
                            float xh = (c->x->data[idx] - mean) * invstd;
                            float dxhat = g->data[idx] * gm;
                            dgamma += g->data[idx] * xh;
                            dbeta += g->data[idx];
                            /* dvar/dmean 必须整组求和（跨 ci 与 s） */
                            dvar  += dxhat * (c->x->data[idx] - mean) * (-0.5f) * invstd * invstd * invstd;
                            dmean += dxhat * invstd;
                        }
                        sl_g[grp * Cg + ci] += dgamma;   /* 块私有槽，块内串行（非 atomic） */
                        sl_b[grp * Cg + ci] += dbeta;
                    }
                    dmean = -dmean;   /* sum(x-mean)=0 => dmean = -sum(dxhat*invstd) */
                    for (int ci = 0; ci < Cg; ci++) {
                        float gm = gamma->data->data[grp*Cg+ci];
                        for (int s = 0; s < spatial; s++) {
                            int idx = ((n*C+grp*Cg+ci)*spatial)+s;
                            float dxhat = g->data[idx] * gm;
                            float diff = c->x->data[idx] - mean;
                            A->grad->data[idx] += dxhat * invstd + dvar * 2.0f * diff / cnt + dmean / cnt;
                        }
                    }
                }
              }
            }
            if (gn_part) {                                           /* blk 升序定长归并 */
                for (int sb = 0; sb < gn_thr; sb++) {               /* gamma 段 */
                    const float *q = gn_part + (size_t)sb * (size_t)C * 2;
                    for (int i = 0; i < C; i++) gamma->grad->data[i] += q[i];
                }
                for (int sb = 0; sb < gn_thr; sb++) {               /* beta 段，同序 */
                    const float *q = gn_part + (size_t)sb * (size_t)C * 2 + C;
                    for (int i = 0; i < C; i++) beta->grad->data[i] += q[i];
                }
                free(gn_part);
            }
            break;
        }
        case OP_MAXPOOL1D: {
            Pool1DCtx *c = (Pool1DCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            int N = A->data->shape[0], C = A->data->shape[1];
            /* v8（F14）：并行域改到 (n,ch) slab，slab 内 t 升序——
             * 重叠窗口时对同一输入位置的散播顺序固定（argmax 平票取最先命中，
             * 与正向 `>` 严格大于是自洽的），不再依赖 atomic 的调度时序。 */
            #pragma omp parallel for schedule(static) collapse(2)
            for (int n = 0; n < N; n++)
                for (int ch = 0; ch < C; ch++)
                    for (int t = 0; t < c->T_out; t++) {
                        int maxk = 0; float mx = -1e30f;
                        for (int k = 0; k < c->kernel; k++) {
                            float vv = A->data->data[(n*C+ch)*c->T_in + t*c->stride + k];
                            if (vv > mx) { mx = vv; maxk = k; }
                        }
                        int idx = (n*C+ch)*c->T_in + t*c->stride + maxk;
                        A->grad->data[idx] += g->data[(n*C+ch)*c->T_out+t];  /* slab 内单写者/槽位序列确定 */
                    }
            break;
        }
        case OP_AVGPOOL1D: {
            Pool1DCtx *c = (Pool1DCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            int N = A->data->shape[0], C = A->data->shape[1];
            /* v8 重写（自研发现 F12/F14）：
             *  1) adaptive 存了 kernel=0 标记——此前用 1/0=inf 参与累加，且窗口按
             *     等宽假设散播，对 T∤output_size 的自适应池化反向是错的。
             *     现在与正向共用 (t*T)/O 分箱公式，权重=1/实际窗口长。
             *  2) 普通窗口重叠（stride<kernel）场景此前靠 `omp atomic` 散播——
             *     浮点 atomic 求和顺序=调度时刻，同配置两次反向可不逐位相等（v6 同类缺陷）。
             *     并行域改到 (n,ch)  slab（slab 间不重叠），slab 内 t 顺序串行，
             *     求和顺序只由 t 升序决定 ⇒ 结构可复现，同时零性能损失。 */
            int adaptive = (c->kernel == 0);
            #pragma omp parallel for schedule(static) collapse(2)
            for (int n = 0; n < N; n++)
                for (int ch = 0; ch < C; ch++) {
                    float *ga = A->grad->data + (size_t)(n * C + ch) * c->T_in;
                    const float *go = g->data + (size_t)(n * C + ch) * c->T_out;
                    if (adaptive) {
                        for (int t = 0; t < c->T_out; t++) {
                            int start = (t * c->T_in) / c->T_out;
                            int end = ((t + 1) * c->T_in) / c->T_out;
                            if (end <= start) end = start + 1;
                            float w = go[t] / (float)(end - start);
                            for (int k = start; k < end; k++) ga[k] += w;
                        }
                    } else {
                        float invk = 1.0f / (float)c->kernel;
                        for (int t = 0; t < c->T_out; t++) {
                            float w = go[t] * invk;
                            int base = t * c->stride;
                            for (int k = 0; k < c->kernel; k++) {
                                int idx = base + k;
                                if (idx < c->T_in) ga[idx] += w;
                            }
                        }
                    }
                }
            break;
        }
        /* ---- R179-R190 张量操作反向 ---- */
        case OP_TILE: {
            TileCtx *c = (TileCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            int dim = c->dim, reps = c->reps;
            int outer = 1, inner = 1, D = c->orig_shape[dim];
            for (int d = 0; d < dim; d++) outer *= c->orig_shape[d];
            for (int d = dim + 1; d < c->orig_ndim; d++) inner *= c->orig_shape[d];
            /* v8 H1′（先实测再定罪）：并行域是 o，而同一 o slab 内 dst 只被本线程
             * 触达——atomic 是「伪装的竞争防护」，白白串行化并误导读者。
             * 实测（8 线程 × 重复对拍）ndiff=0 证明此前也确定，但顺序此前由
             * 编译器循环变换决定；现固定为「逐 (d,i)，r 升序累加」写死语义。 */
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < outer; o++)
                for (int d = 0; d < D; d++)
                    for (int i = 0; i < inner; i++) {
                        float acc = 0.0f;
                        for (int r = 0; r < reps; r++)
                            acc += g->data[(o * (D * reps) + r * D + d) * inner + i];
                        A->grad->data[(o * D + d) * inner + i] += acc;
                    }
            break;
        }
        case OP_GATHER: {
            GatherCtx *c = (GatherCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            int dim = c->dim, n = c->n;
            int outer = 1, inner = 1;
            for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
            for (int d = dim + 1; d < A->data->ndim; d++) inner *= A->data->shape[d];
            /* v8 H1′：o 为 slab——不同 o 的 dst 不交叠；同 slab 内 k 升序串行，
             * 重复索引的累加顺序固定 ⇒ 无需 atomic，且逐位可复现。 */
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < outer; o++) {
                float *ga = A->grad->data + (size_t)o * A->data->shape[dim] * inner;
                const float *gg = g->data + (size_t)o * n * inner;
                for (int k = 0; k < n; k++) {
                    int src_d = c->indices[k];
                    if (src_d < 0) src_d += A->data->shape[dim];
                    const float *srcp = gg + (size_t)k * inner;
                    float *dstp = ga + (size_t)src_d * inner;
                    for (int i = 0; i < inner; i++) dstp[i] += srcp[i];
                }
            }
            break;
        }
        case OP_CUMSUM: {
            CumsumCtx *c = (CumsumCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            int dim = c->dim;
            int nd = A->data->ndim;
            int outer = 1, inner = 1, D = A->data->shape[dim];
            for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
            for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
            /* cumsum 反向：梯度从后往前累积 */
            #pragma omp parallel for schedule(static, 4)
            for (int o = 0; o < outer; o++) {
                for (int i = 0; i < inner; i++) {
                    float acc = 0;
                    for (int d = D - 1; d >= 0; d--) {
                        int idx = (o * D + d) * inner + i;
                        acc += g->data[idx];
                        A->grad->data[idx] += acc;   /* S110（审计 B11）：本库反向一律 +=（var_backward
                                                        *   已先 zero_grad）。这里用 = 会让同一 Var 被
                                                        *   两条路径消费时后写覆盖先写，梯度静默丢失 */
                    }
                }
            }
            break;
        }
        case OP_CUMPROD: {
            CumsumCtx *c = (CumsumCtx *)v->ctx;
            Var *A = v->prev[0]; ensure_grad(A);
            int dim = c->dim;
            int nd = A->data->ndim;
            int outer = 1, inner = 1, D = A->data->shape[dim];
            for (int d = 0; d < dim; d++) outer *= A->data->shape[d];
            for (int d = dim + 1; d < nd; d++) inner *= A->data->shape[d];
            /* cumprod 反向：d(out[k])/d(A[j]) = out[k]/A[j] for j<=k */
            #pragma omp parallel for schedule(static, 4)
            for (int o = 0; o < outer; o++) {
                for (int i = 0; i < inner; i++) {
                    for (int j = 0; j < D; j++) {
                        float grad = 0;
                        float aj = A->data->data[(o * D + j) * inner + i];
                        /* S111（审计 B12）：旧守卫把 NaN 判成「不满足」⇒ 梯度静默 0，
                         *   于是出现「前向 NaN + 反向 0」这种把异常彻底吸收掉的组合。
                         *   现在 NaN 明确传播为 NaN 梯度。（out[k]/A[j] 在序列含 0 时的
                         *   错值需前缀/后缀两趟改造，超出本批范围，已记入残缺清单 D13。） */
                        if (aj != aj) { grad = NAN; }
                        else if (fabsf(aj) > 1e-12f) {
                            for (int k = j; k < D; k++)
                                grad += g->data[(o * D + k) * inner + i] * v->data->data[(o * D + k) * inner + i] / aj;
                        }
                        A->grad->data[(o * D + j) * inner + i] += grad;   /* S110：同 cumsum */
                    }
                }
            }
            break;
        }
        case OP_FLASHATTN: {
            FlashAttnCtx *c = (FlashAttnCtx *)v->ctx;
            int B = c->B, H = c->H, N = c->N, D = c->D, causal = c->causal;
            float scale = c->scale;
            Var *Q = v->prev[0], *K = v->prev[1], *V = v->prev[2];
            ensure_grad(Q); ensure_grad(K); ensure_grad(V);
            Tensor *dQ = tensor_zeros(4, (int[4]){B, H, N, D});
            Tensor *dK = tensor_zeros(4, (int[4]){B, H, N, D});
            Tensor *dV = tensor_zeros(4, (int[4]){B, H, N, D});
            #pragma omp parallel for collapse(2) schedule(static)
            for (int b = 0; b < B; b++)
                for (int h = 0; h < H; h++) {
                    float Pj[N];   /* VLA/栈：OMP 下每迭代私有（原 malloc 缓冲跨头竞争） */
                    float dPj[N];
                    int bh = b * H + h;
                    float alibi = c->has_alibi ? c->slopes[h] : 0.0f;
                    for (int i = 0; i < N; i++) {
                        int qb = (bh * N + i) * D;
                        float lse = c->lse->data[bh * N + i];
                        int jend = causal ? (i + 1) : N;
                        const float *gq = g->data + qb, *Qq = Q->data->data + qb;
                        float *dQq = dQ->data + qb;
                        float Di = 0;
                        for (int j = 0; j < jend; j++) {
                            int kb = (bh * N + j) * D;
                            const float *Kr = K->data->data + kb, *Vr = V->data->data + kb;
                            /* S129：d 循环走 fa_dot/fa_axpy 原语（S128 同族）。
                             * logits 公式 `s*scale + alibi*(j-i) - lse` 逐字保留
                             * （B19：反向必须与前向/LSE 同源归一）。 */
                            float s = fa_dot(Qq, Kr, D);
                            float p = expf(s * scale + alibi * (float)(j - i) - lse);
                            Pj[j] = p;
                            fa_axpy(p, gq, dV->data + kb, D);
                            float dP = fa_dot(gq, Vr, D);
                            dPj[j] = dP;
                            Di += p * dP;
                        }
                        for (int j = 0; j < jend; j++) {
                            int kb = (bh * N + j) * D;
                            float dS = Pj[j] * (dPj[j] - Di) * scale;
                            fa_axpy(dS, K->data->data + kb, dQq, D);
                            fa_axpy(dS, Qq, dK->data + kb, D);
                        }
                    }
                }
            tensor_add_inplace(Q->grad, dQ);
            tensor_add_inplace(K->grad, dK);
            tensor_add_inplace(V->grad, dV);
            tensor_free(dQ); tensor_free(dK); tensor_free(dV);
            break;
        }
        case OP_KAN: {
            KanCtx *c = (KanCtx *)v->ctx;
            Var *X = v->prev[0], *W = v->prev[1];
            ensure_grad(X); ensure_grad(W);
            int N = c->N, in = c->in, out = c->out, nb = c->nb;
            const float *g  = v->grad->data;     /* [N,out] */
            const float *Wp = W->data->data;      /* [out,in,nb] */
            float *Wd = W->grad->data;
            float *Xd = X->grad->data;            /* [N,in] */
            /* H22（H21 同族）：pair(n,o) 静态除映射同样可撞槽 —— 同 o 不同 n 的
             * 两个 pair 落进同一槽时对 wg[kk] 并发 +=；求和顺序亦随线程数变。 */
            const long kan_wsz = (long)out * in * nb;
            int kan_thr = 1;
#ifdef _OPENMP
            kan_thr = q_num_light_threads();
            if (kan_thr > N) kan_thr = N;
            if (kan_thr < 1) kan_thr = 1;
#endif
            float *kan_part = (float *)calloc((size_t)kan_thr * (size_t)kan_wsz, sizeof(float));
            if (!kan_part) kan_thr = 1;                     /* B80：同 conv2d */
            #pragma omp parallel for schedule(static, 1) num_threads(kan_thr)
            for (int blk = 0; blk < kan_thr; blk++) {
              int lo = (int)((long long)N * blk / kan_thr);
              int hi = (int)((long long)N * (blk + 1) / kan_thr);
              for (int n = lo; n < hi; n++)
                for (int o = 0; o < out; o++) {
                    float *Wg = kan_part ? kan_part + (size_t)blk * (size_t)kan_wsz
                                         : Wd;   /* OOM：串行直写回退（单块） */
                    float gl = g[n * out + o];
                    for (int i = 0; i < in; i++) {
                        const float *b  = c->basis  + ((size_t)n * in + i) * nb;
                        const float *db = c->dbasis + ((size_t)n * in + i) * nb;
                        const float *w  = Wp + ((size_t)o * in + i) * nb;
                        float *wg = Wg + ((size_t)o * in + i) * nb;
                        float dx = 0.0f;
                        for (int kk = 0; kk < nb; kk++) {
                            wg[kk] += gl * b[kk];     /* dW[o,i,kk] += g·B_kk（私有槽） */
                            dx     += w[kk] * db[kk]; /* 累加 w·dB/dx 供 dX */
                        }
                        Xd[n * in + i] += gl * dx;
                    }
                }
            }
            if (kan_part) {                                   /* blk 升序定长归并 */
                for (int sb = 0; sb < kan_thr; sb++) {
                    const float *q = kan_part + (size_t)sb * (size_t)kan_wsz;
                    for (long i2 = 0; i2 < kan_wsz; i2++) Wd[i2] += q[i2];
                }
                free(kan_part);
            }
            break;
        }
        default: break;
    }
}

void op_free_ctx(Var *v) {
    if (!v->ctx) return;
    switch (v->op) {
        case OP_MATMUL_T: case OP_MATMUL: break;   /* 仅标量 ctx */
        case OP_DROPOUT: { DropoutCtx *c = (DropoutCtx *)v->ctx; if (c->mask) tensor_free(c->mask); break; }
        case OP_DROPOUT2D: case OP_ALPHA_DROPOUT: { DropoutCtx *c = (DropoutCtx *)v->ctx; if (c->mask) tensor_free(c->mask); break; }
        case OP_GAUSSIAN_NOISE: { DropoutCtx *c = (DropoutCtx *)v->ctx; if (c->mask) tensor_free(c->mask); break; }
        case OP_FUSED_LINEAR_ACT: {
            FusedLinearActCtx *c = (FusedLinearActCtx *)v->ctx;
            tensor_free(c->x); tensor_free(c->y); break;
        }
        case OP_FUSED_BN_ACT: {
            FusedBnActCtx *c = (FusedBnActCtx *)v->ctx;
            tensor_free(c->x); tensor_free(c->mean); tensor_free(c->invstd); tensor_free(c->y); break;
        }
        case OP_FUSED_RMSNORM_RESIDUAL: {
            FusedRmsNormResidualCtx *c = (FusedRmsNormResidualCtx *)v->ctx;
            tensor_free(c->x_plus_res); break;
        }
        case OP_BN1D: { BnCtx *c = (BnCtx *)v->ctx; tensor_free(c->x); tensor_free(c->mean); tensor_free(c->invstd); break; }
        case OP_CONCAT: { ConcatCtx *c = (ConcatCtx *)v->ctx; if (c->lens) free(c->lens); break; }
        case OP_POWSCALAR: { PowCtx *c = (PowCtx *)v->ctx; tensor_free(c->base); break; }
        case OP_CONV1D: { ConvCtx *c = (ConvCtx *)v->ctx; tensor_free(c->padded);
            if (c->b_zero) tensor_free(c->b_zero);   /* v7：无 bias 时框架自建零偏置，随图回收 */
            break; }
        case OP_RMSNORM: { RmsNormCtx *c = (RmsNormCtx *)v->ctx; tensor_free(c->x); break; }
        case OP_LAYERNORM: { LayerNormCtx *c = (LayerNormCtx *)v->ctx; tensor_free(c->x); break; }
        case OP_GELU: { GeluCtx *c = (GeluCtx *)v->ctx; tensor_free(c->x); break; }
        case OP_CLAMP: { ClampCtx *c = (ClampCtx *)v->ctx; tensor_free(c->x); break; }
        case OP_SILU: case OP_SOFTPLUS: case OP_MISH:
        case OP_HARDSWISH: case OP_SOFTSIGN:
        { GeluCtx *c = (GeluCtx *)v->ctx; tensor_free(c->x); break; }
        case OP_LEAKY_RELU: case OP_ELU: break; /* 仅标量参数，无堆分配 */
        case OP_HARDSIGMOID: case OP_SELU: break; /* ctx=NULL */
        case OP_GELU_EXACT: { GeluCtx *c = (GeluCtx *)v->ctx; tensor_free(c->x); break; }
        case OP_SIGN_STE: case OP_WHERE: case OP_SQUARE_DIFF: break; /* ctx=NULL */
        case OP_L2NORM: { L2NormCtx *c = (L2NormCtx *)v->ctx; tensor_free(c->x); break; }
        case OP_GROUPNORM: { GroupNormCtx *c = (GroupNormCtx *)v->ctx; tensor_free(c->x); break; }
        case OP_MAXPOOL1D: case OP_AVGPOOL1D: break; /* 仅标量 ctx */
        case OP_TILE: break; /* TileCtx 仅标量 */
        case OP_GATHER: { GatherCtx *c = (GatherCtx *)v->ctx; free(c->indices); break; }
        case OP_CUMSUM: case OP_CUMPROD: break; /* CumsumCtx 仅标量 */
        case OP_FLASHATTN: { FlashAttnCtx *c = (FlashAttnCtx *)v->ctx; tensor_free(c->lse); if (c->slopes) free(c->slopes); break; }
        case OP_KAN: { KanCtx *c = (KanCtx *)v->ctx; free(c->basis); free(c->dbasis); free(c->grid); break; }
        default: break;
    }
    free(v->ctx);
}

/* 枚举 ctx 中「由 ctx 自己拥有」的中间张量（R205 低内存子系统用）。
 * 为什么需要：反向所需的中间量有相当比例藏在 ctx 里（RMSNorm/LayerNorm/GELU 存的
 * 输入副本、Dropout 掩码、Conv 的 padded、FlashAttn 的 LSE……），
 * 在 Transformer 里这些 ctx 张量的总量常与 v->data 同量级甚至更大。
 * 换出/统计激活时若只看 v->data，会漏掉将近一半内存。
 * 只返回 ctx 独占持有者：BnCtx.gamma / running_* 是外部参数，绝不能动。
 * 返回写入 out 的个数（≤ max）。 */
int op_ctx_tensors(Var *v, Tensor **out, int max) {
    int n = 0;
    if (!v || !v->ctx || !out || max <= 0) return 0;
#define Q_PUSH(t) do { if ((t) && n < max) out[n++] = (t); } while (0)
    switch (v->op) {
        case OP_DROPOUT: case OP_DROPOUT2D: case OP_ALPHA_DROPOUT:
        case OP_GAUSSIAN_NOISE:
            Q_PUSH(((DropoutCtx *)v->ctx)->mask); break;
        case OP_BN1D: {
            BnCtx *c = (BnCtx *)v->ctx;
            Q_PUSH(c->x); Q_PUSH(c->mean); Q_PUSH(c->invstd); break;   /* gamma/running_* 属外部 */
        }
        case OP_POWSCALAR: Q_PUSH(((PowCtx *)v->ctx)->base); break;
        case OP_CONV1D:    Q_PUSH(((ConvCtx *)v->ctx)->padded); break;
        case OP_RMSNORM:   Q_PUSH(((RmsNormCtx *)v->ctx)->x); break;
        case OP_LAYERNORM: Q_PUSH(((LayerNormCtx *)v->ctx)->x); break;
        case OP_GELU: case OP_GELU_EXACT: case OP_SILU: case OP_SOFTPLUS:
        case OP_MISH: case OP_HARDSWISH: case OP_SOFTSIGN:
            Q_PUSH(((GeluCtx *)v->ctx)->x); break;
        case OP_CLAMP:     Q_PUSH(((ClampCtx *)v->ctx)->x); break;
        case OP_L2NORM:    Q_PUSH(((L2NormCtx *)v->ctx)->x); break;
        case OP_GROUPNORM: Q_PUSH(((GroupNormCtx *)v->ctx)->x); break;
        case OP_FLASHATTN: Q_PUSH(((FlashAttnCtx *)v->ctx)->lse); break;
        case OP_FUSED_LINEAR_ACT: {
            FusedLinearActCtx *c = (FusedLinearActCtx *)v->ctx;
            Q_PUSH(c->x); Q_PUSH(c->y); break;
        }
        case OP_FUSED_BN_ACT: {
            FusedBnActCtx *c = (FusedBnActCtx *)v->ctx;
            Q_PUSH(c->x); Q_PUSH(c->mean); Q_PUSH(c->invstd); Q_PUSH(c->y); break;
        }
        case OP_FUSED_RMSNORM_RESIDUAL: {
            FusedRmsNormResidualCtx *c = (FusedRmsNormResidualCtx *)v->ctx;
            Q_PUSH(c->x_plus_res); break;
        }
        default: break;
    }
#undef Q_PUSH
    return n;
}

/* ===================== 融合算子（v6 核心优化） ===================== */

/* ---- 激活前向工具函数（原地应用） ---- */
static void apply_activation_inplace(float *data, int n, int act_type, float act_param) {
    switch (act_type) {
        case Q_ACT_NONE:
            /* 无激活，直接返回 */
            break;
        case Q_ACT_RELU:
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < n; i++)
                if (data[i] < 0) data[i] = 0;
            break;
        case Q_ACT_GELU: {
            const float k = 0.7978845608f; /* sqrt(2/pi) */
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < n; i++) {
                float x = data[i];
                float u = k * (x + 0.044715f * x * x * x);
                data[i] = 0.5f * x * (1.0f + tanhf(u));
            }
            break;
        }
        case Q_ACT_TANH:
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < n; i++)
                data[i] = tanhf(data[i]);
            break;
        case Q_ACT_SIGMOID:
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < n; i++)
                data[i] = 1.0f / (1.0f + expf(-data[i]));
            break;
        case Q_ACT_SILU:
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < n; i++) {
                float x = data[i];
                float s = 1.0f / (1.0f + expf(-x));
                data[i] = x * s;
            }
            break;
        case Q_ACT_LEAKY_RELU:
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < n; i++)
                if (data[i] < 0) data[i] = act_param * data[i];
            break;
        default:
            break;
    }
}

/* ---- 激活导数工具函数：给定输入 x 和输出 y，计算 dact/dx ----
 * 返回 dy/dx 的值（逐元素）。根据 act_type 选择使用 x 或 y。 */
static float activation_deriv(int act_type, float x, float y, float act_param) {
    switch (act_type) {
        case Q_ACT_NONE:
            return 1.0f;
        case Q_ACT_RELU:
            /* ReLU: dy/dx = 1 if x > 0 else 0 */
            return x > 0 ? 1.0f : 0.0f;
        case Q_ACT_GELU: {
            /* GELU 近似: 0.5*x*(1+tanh(k*(x+0.044715*x^3))) */
            const float k = 0.7978845608f;
            float u = k * (x + 0.044715f * x * x * x);
            float t = tanhf(u);
            float du = k * (1.0f + 3.0f * 0.044715f * x * x);
            return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * du;
        }
        case Q_ACT_TANH:
            /* Tanh: dy/dx = 1 - y^2 */
            return 1.0f - y * y;
        case Q_ACT_SIGMOID:
            /* Sigmoid: dy/dx = y * (1 - y) */
            return y * (1.0f - y);
        case Q_ACT_SILU:
            /* SiLU: y = x * sigmoid(x), dy/dx = sigmoid(x) + y * (1 - sigmoid(x)) */
            if (fabsf(x) > 1e-6f) {
                float s = y / x;  /* sigmoid(x) = y/x （当 x != 0 时） */
                return s + y * (1.0f - s);
            } else {
                /* x ≈ 0 时用近似：sigmoid(0) = 0.5, y ≈ 0 */
                float s = 1.0f / (1.0f + expf(-x));
                return s + x * s * (1.0f - s);
            }
        case Q_ACT_LEAKY_RELU:
            return x > 0 ? 1.0f : act_param;
        default:
            return 1.0f;
    }
}

/* ---- Fused Linear + Activation：y = act(x @ W + b) ---- */
Var *q_fused_linear_act(const Var *x, const Var *W, const Var *b, int act_type, float act_param) {
    if (!x || !x->data || !W || !W->data || !b || !b->data) return NULL;

    int m = x->data->shape[0];
    int k = x->data->shape[1];
    int n = W->data->shape[1];

    /* 输出张量：y [m, n] */
    Tensor *y = tensor_create(2, (int[2]){m, n});
    if (!y) return NULL;

    /* Step 1: GEMM —— y = x @ W */
    tensor_matmul_ex(x->data, W->data, 0, 0, y);

    /* Step 2: 原地加 bias + 激活
     * bias 形状 [1, n] 或 [n]，广播到 [m, n]。
     * v8 R2：bn==n（正常路径）时 j%bn 恒等于 j——逐元素取模是纯开销，
     * 编译器不能自动消除（bn 是运行期值）。拆成两个编译期可辨识的分支。*/
    const float *bd = b->data->data;
    float *yd = y->data;
    int bn = b->data->size;  /* bias 元素数，应等于 n */

    if (bn == n) {
        /* 正常路径：bd[j] 直接索引，无取模 */
        #pragma omp parallel for schedule(static, 64)
        for (int i = 0; i < m; i++) {
            float *row = yd + (size_t)i * n;
            for (int j = 0; j < n; j++) row[j] += bd[j];
        }
    } else if (bn == 1) {
        /* 单标量 bias */
        float v0 = bd[0];
        #pragma omp parallel for schedule(static, 4096)
        for (int i = 0; i < m * n; i++) yd[i] += v0;
    } else {
        /* 广播通用路径（罕见） */
        #pragma omp parallel for schedule(static, 4096)
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) yd[i * n + j] += bd[j % bn];
        }
    }

    /* 创建上下文 */
    FusedLinearActCtx *c = (FusedLinearActCtx *)calloc(1, sizeof(FusedLinearActCtx));
    c->m = m; c->k = k; c->n = n;
    c->act_type = act_type;
    c->act_param = act_param;

    /* 保存前向输入 x 的副本（供 dW 计算） */
    c->x = tensor_create(2, (int[2]){m, k});
    memcpy(c->x->data, x->data->data, sizeof(float) * m * k);

    /* 保存激活前的值（pre-activation）到 y 暂存，应用激活后保存输出 */
    /* 我们需要保存 pre-act 值来计算激活导数（对 ReLU/GELU/LeakyReLU 用输入，
     * 对 Tanh/Sigmoid 用输出）。为简化，保存输入 x 和最终输出 y，
     * 同时保存 pre-act 值到另一个地方... 实际上，
     * 让我们重新设计：保存 pre_act 和 y。 */
    /* 但为了节省内存，我们用 y 先存 pre_act，然后用一个临时变量存输出...
     * 不，更简单：保存 x（pre_act = x@W+b，但 x@W 已经做了，加 b 很快）
     * 实际上，反向时我们需要：
     * - dact = dy * act'(pre_act) —— 需要 pre_act 或 y 取决于激活类型
     * - dW = x^T @ dact —— 需要 x
     * - dx = dact @ W^T —— 需要 W
     * - db = sum(dact, axis=0) —— 直接从 dact 求和
     *
     * 所以我们需要保存：x（输入）、pre_act（激活前的值）或 y（激活后的值）。
     * 为了统一处理，我们同时保存 x 和 y，以及 act_type。
     * 对于需要 pre_act 的激活（ReLU, GELU, LeakyReLU），
     * 我们需要 pre_act。但是保存 pre_act 需要额外一份内存。
     *
     * 简化方案：保存 x（已保存）和 y（输出），以及 W 的引用（通过 prev[1]）。
     * 对于需要 pre_act 的激活，我们可以在反向时从 y 推导吗？不行。
     *
     * 最佳方案：保存 pre_act（激活前的值）到 ctx 中，y 是输出。
     * 这样所有激活的反向都能正确计算。
     * 但内存开销是多存一份 [m,n] 张量。
     *
     * 让我们重新设计 ctx：
     * - x: [m,k] 输入
     * - pre_act: [m,n] 激活前的值 (x@W+b)
     * - y 就是 v->data（输出）
     *
     * 不对，v->data 就是 y。我们可以直接用 v->data 作为输出。
     * 但 ctx 需要保存一些中间值。
     *
     * 让我们这样做：保存 x 和 pre_act。
     * y 就是输出张量（v->data），对于需要输出的激活（tanh/sigmoid），直接用 v->data。
     * 对于需要输入的激活（ReLU/GELU/LeakyReLU），用 pre_act。
     */

    /* 先分配 pre_act 张量，然后复制当前 y 的值（即 pre_act = x@W+b） */
    Tensor *pre_act = tensor_create(2, (int[2]){m, n});
    memcpy(pre_act->data, y->data, sizeof(float) * m * n);

    /* 现在应用激活到 y 上 */
    apply_activation_inplace(y->data, m * n, act_type, act_param);

    c->x = c->x; /* 已赋值 */
    /* 我们用 c->y 字段存 pre_act（名字有点误导，但结构中 y 字段存 pre_act 更实用）
     * 不对，让我们重新命名：ctx 中存 x 和 pre_act，输出就是 v->data。
     * 但结构体定义了 y 字段... 让我们调整：用 y 存 pre_act，输出在 v->data 中。
     * 不，这会让代码混淆。让我们直接在 ctx 中添加 pre_act 字段...
     * 但结构体已经定义了。让我们用 y 存 pre_act，v->data 是输出。
     * 等等，不对，很多激活反向需要输出值（tanh: 1-y^2, sigmoid: y*(1-y)）。
     *
     * 最佳方案：ctx 保存 x 和 pre_act。
     * 输出 y 保存在 v->data 中。
     * 对于需要输出的激活，直接用 v->data。
     * 对于需要输入的激活，用 pre_act。
     * 这样两种情况都覆盖了。
     *
     * 但是结构体里字段名是 y，不是 pre_act。让我们重新看结构体定义：
     *   Tensor *x;  // 前向输入 x 的副本 [m,k]，供 dW 计算
     *   Tensor *y;  // 前向输出 y 的副本 [m,n]，供激活反向使用
     *
     * 好吧，那就按注释来：x 存输入，y 存输出。
     * 对于需要 pre_act 的激活（ReLU, GELU, LeakyReLU），
     * 我们需要在反向时重新计算 pre_act 吗？不行，那太昂贵了。
     *
     * 让我修改思路：ctx 中保存 x 和 pre_act。
     * 输出就是 v->data（y）。对于需要输出的激活，直接用 v->data。
     * 结构体的 y 字段我们用来存 pre_act。
     * 虽然名字不完美，但可以用注释说明。
     */

    /* ctx->x 已经是输入 x 的副本 */
    /* ctx->y 用来存 pre_act（激活前的值 x@W+b） */
    tensor_free(c->y); /* 应该是 NULL，防御性释放 */
    c->y = pre_act;    /* pre_act 保存在这里 */

    Var *prev[3] = {(Var *)x, (Var *)W, (Var *)b};
    return var_node(y, OP_FUSED_LINEAR_ACT, c, prev, 3);
}

/* ---- Fused BatchNorm + Activation：y = act(BN(x)) ---- */
Var *q_fused_bn_act(const Var *A, Var *gamma, Var *beta,
                    Tensor *running_mean, Tensor *running_var,
                    int training, float momentum, float eps,
                    int act_type) {
    if (!A || !A->data || !gamma || !gamma->data || !beta || !beta->data) return NULL;

    int N = A->data->shape[0];
    int C = A->data->shape[1];
    Tensor *out = tensor_empty_like(A->data);

    FusedBnActCtx *c = (FusedBnActCtx *)calloc(1, sizeof(FusedBnActCtx));
    c->N = N; c->C = C; c->eps = eps; c->momentum = momentum;
    c->training = training;
    c->act_type = act_type;
    c->x = tensor_create(2, (int[2]){N, C});      /* xhat */
    c->mean = tensor_create(1, (int[1]){C});
    c->invstd = tensor_create(1, (int[1]){C});
    c->gamma = gamma->data;
    c->running_mean = running_mean;
    c->running_var = running_var;

    int s0 = A->data->stride[0], s1 = A->data->stride[1];
    int o0 = out->stride[0], o1 = out->stride[1];

    /* BN 前向计算（与 q_batchnorm1d 相同的逻辑） */
    #pragma omp parallel for schedule(static)
    for (int ch = 0; ch < C; ch++) {
        float m, v, invstd;
        if (!training && running_mean) {
            m = running_mean->data[ch];
            v = running_var->data[ch];
            invstd = 1.0f / sqrtf(v + eps);
        } else {
            m = 0;
            for (int i = 0; i < N; i++) m += A->data->data[i * s0 + ch * s1];
            m /= N;
            v = 0;
            for (int i = 0; i < N; i++) { float d = A->data->data[i * s0 + ch * s1] - m; v += d * d; }
            v /= N;
            invstd = 1.0f / sqrtf(v + eps);
            c->mean->data[ch] = m;
            c->invstd->data[ch] = invstd;
            if (training && running_mean) {
                running_mean->data[ch] = (1 - momentum) * running_mean->data[ch] + momentum * m;
                running_var->data[ch] = (1 - momentum) * running_var->data[ch] + momentum * v;
            }
        }
        for (int i = 0; i < N; i++) {
            float xv = A->data->data[i * s0 + ch * s1];
            float xhat = (xv - m) * invstd;
            c->x->data[i * C + ch] = xhat;
            out->data[i * o0 + ch * o1] = xhat * gamma->data->data[ch] + beta->data->data[ch];
        }
    }

    /* 原地应用激活 */
    apply_activation_inplace(out->data, out->size, act_type, 0.0f);

    /* 保存前向输出（供激活反向使用输出的激活类型，如 tanh/sigmoid） */
    c->y = tensor_create(2, (int[2]){N, C});
    memcpy(c->y->data, out->data, sizeof(float) * N * C);

    Var *prev[3] = {(Var *)A, gamma, beta};
    return var_node(out, OP_FUSED_BN_ACT, c, prev, 3);
}

/* ---- Fused RMSNorm + Residual Add：y = RMSNorm(x + residual) ---- */
Var *q_fused_rmsnorm_residual(const Var *x, const Var *residual, const Var *gamma, int dim, float eps) {
    if (!x || !x->data || !residual || !residual->data || !gamma || !gamma->data) return NULL;

    /* Step 1: x + residual（广播）—— 结果作为 RMSNorm 的输入
     * 我们先计算 x + residual，保存到 ctx 中，然后做 RMSNorm */
    Tensor *x_plus_res = tensor_empty_like(x->data);
    int total = x->data->size;
    const float *xd = x->data->data;
    const float *rd = residual->data->data;
    float *sd = x_plus_res->data;

    /* 同形状快速路径 */
    if (x->data->ndim == residual->data->ndim && x->data->size == residual->data->size) {
        int same = 1;
        for (int d = 0; d < x->data->ndim; d++)
            if (x->data->shape[d] != residual->data->shape[d]) { same = 0; break; }
        if (same) {
            #pragma omp parallel for schedule(static, 4096)
            for (int i = 0; i < total; i++)
                sd[i] = xd[i] + rd[i];
        } else {
            /* 形状不同但 size 相同（不太可能，但处理一下） */
            goto broadcast_add;
        }
    } else {
    broadcast_add:
        /* 广播加法 */
        int idx[Q_MAX_DIM];
        #pragma omp parallel for schedule(static, 4096) private(idx)
        for (long lin = 0; lin < total; lin++) {
            tensor_decomp(x_plus_res, lin, idx);
            int ridx[Q_MAX_DIM];
            map_bcast(idx, x_plus_res->ndim, residual->data->shape, residual->data->ndim, ridx);
            int roff = 0;
            for (int i = 0; i < residual->data->ndim; i++) roff += ridx[i] * residual->data->stride[i];
            sd[lin] = xd[lin] + rd[roff];
        }
    }

    /* Step 2: RMSNorm(x_plus_res)
     * 与 q_rmsnorm 相同的逻辑，但输入是 x_plus_res */
    int D = dim;
    Tensor *out = tensor_empty_like(x->data);
    int outer = x->data->size / D;

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < outer; r++) {
        float ss = 0;
        for (int j = 0; j < D; j++) { float v = sd[r * D + j]; ss += v * v; }
        float inv = 1.0f / sqrtf(ss / D + eps);
        for (int j = 0; j < D; j++)
            out->data[r * D + j] = sd[r * D + j] * inv * gamma->data->data[j];
    }

    /* 上下文：保存 x_plus_res 供 RMSNorm 反向使用 */
    FusedRmsNormResidualCtx *c = (FusedRmsNormResidualCtx *)calloc(1, sizeof(FusedRmsNormResidualCtx));
    c->dim = D;
    c->eps = eps;
    c->x_plus_res = x_plus_res;

    Var *prev[3] = {(Var *)x, (Var *)residual, (Var *)gamma};
    return var_node(out, OP_FUSED_RMSNORM_RESIDUAL, c, prev, 3);
}
