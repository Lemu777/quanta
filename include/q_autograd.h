#ifndef Q_AUTOGRAD_H
#define Q_AUTOGRAD_H

#include "q_tensor.h"

/* ===========================================================================
 * q_autograd.h — 定义即运行（define-by-run）自动微分
 *
 * 设计取舍（Why）：
 *  - 每个 Var 持有 data/grad 张量 + op 类型 + ctx（反向所需的中间量）+ prev[]。
 *  - 反向用「拓扑排序后逐个调用反向函数」实现，与 PyTorch 的 autograd 同构。
 *  - 不引入全局 tape：图由 Var 之间的 prev 指针隐式构成，前向即建图，backward 即遍历。
 *  - 中间节点标 persistent=0，反向后由 var_clear_graph 统一释放；参数/输入标
 *    persistent=1 跨 step 保留——满足「最少算力、零冗余」的内存纪律。
 * =========================================================================== */

typedef enum {
    OP_INPUT, OP_MATMUL, OP_ADD, OP_MUL, OP_SUB, OP_NEG,
    OP_TRANSPOSE, OP_SUM, OP_RELU, OP_SIGMOID, OP_TANH,
    OP_SOFTMAX, OP_LOGSOFTMAX, OP_DROPOUT, OP_BN1D,
    OP_CONCAT, OP_SLICE, OP_POWSCALAR, OP_MEAN,
    OP_RESHAPE, OP_CONV1D, OP_CONV2D, OP_ABS, OP_SQRT, OP_EXP, OP_LOG, OP_MAXIMUM,
    OP_DIV, OP_HUBER, OP_ADDS, OP_MULS, OP_LOGCOSH,
    OP_RMSNORM, OP_LAYERNORM, OP_GELU, OP_FLASHATTN, OP_KAN,
    OP_CLAMP, OP_SILU, OP_LEAKY_RELU, OP_ELU, OP_SOFTPLUS,
    OP_MISH, OP_HARDSIGMOID, OP_HARDSWISH, OP_SOFTSIGN, OP_SELU,
    OP_GELU_EXACT, OP_SIGN_STE, OP_WHERE, OP_MINIMUM,
    OP_SUBS, OP_DIVS, OP_SQUARE_DIFF, OP_L2NORM,
    OP_CS_ZSCORE, OP_CS_RANK, OP_CS_QUANTILE, OP_NEUTRALIZE,
    OP_DRAWDOWN, OP_TURNOVER, OP_PAIRWISE_RANK,
    OP_CS_RANK_GAUSS, OP_CS_QUANTILE_NORM, OP_CS_ZSCORE_ROBUST, OP_CS_DECILE,
    OP_CUMULATIVE_RETURN, OP_DRAWDOWN_FROM_PEAK,
    OP_ROLLING_CORR, OP_ROLLING_BETA,
    OP_GROUPNORM, OP_MAXPOOL1D, OP_AVGPOOL1D,
    OP_TILE, OP_GATHER, OP_FLATTEN, OP_CUMSUM, OP_CUMPROD,
    OP_DROPOUT2D, OP_ALPHA_DROPOUT, OP_GAUSSIAN_NOISE,
    /* ===== 融合算子（v6 核心优化） ===== */
    OP_FUSED_LINEAR_ACT,        /* Fused GEMM + Bias + Activation */
    OP_FUSED_BN_ACT,            /* Fused BatchNorm + Activation */
    OP_FUSED_RMSNORM_RESIDUAL,  /* Fused RMSNorm + Residual Add */
    OP_MATMUL_T,                /* v7: C = op_A(A) @ op_B(B)，转置信息记在 ctx（AᵀB / ABᵀ / AᵀBᵀ）*/
    OP_CONTIG                   /* D12/9.2.0：非连续（视图）输入 → 逻辑序连续副本；
                                 * 反向是逻辑下标恒等映射（梯度按 shape 标准布局分配），
                                 * 因此无需 scatter、不存在重复累加，也不需要 ctx。 */
} OpKind;

typedef struct { int m, k, n; int tA, tB; } MatmulCtx;  /* v7：tA/tB 支持 OP_MATMUL_T */
typedef struct {
    int sa[Q_MAX_DIM], na, sb[Q_MAX_DIM], nb, so[Q_MAX_DIM], no;
} ElemCtx; /* 广播二元 op（add/mul/sub） */
typedef struct { int perm[Q_MAX_DIM], inv[Q_MAX_DIM], ndim; } TransposeCtx;
/* B71：q_where 的三输入广播形状（反向需要它才能走「独占填充 + 定序归约」范式） */
typedef struct { int sc[Q_MAX_DIM], nc, sa[Q_MAX_DIM], na, sb[Q_MAX_DIM], nb, so[Q_MAX_DIM], no; } WhereCtx;
/* SumCtx（v5 R203 修正）：必须记录「被归约的轴」。
 * 旧版只存 orig_shape，反向被迫用右对齐广播（tensor_expand_like）猜测归约轴，
 * 而 tensor_sum_axes 的语义是「删除」归约轴而非「置 1」，两者只在归约末尾若干轴时
 * 才偶然一致。归约中间轴时梯度散播到错误位置，且当被删轴长度 > 前导轴长度时直接
 * 堆越界读（ASAN 实证）。axes/naxes 让反向能精确还原映射。 */
typedef struct { int orig_shape[Q_MAX_DIM], orig_ndim; int n;
                 int axes[Q_MAX_DIM], naxes; } SumCtx;
typedef struct { int dim, n; } SoftmaxCtx;
typedef struct { Tensor *mask; float scale; int training; } DropoutCtx;
typedef struct {
    Tensor *x, *mean, *invstd, *gamma;
    int N, C; float eps, momentum;
    Tensor *running_mean, *running_var; int training;
} BnCtx;
typedef struct { int dim; int na; int *lens; } ConcatCtx;
typedef struct { int dim, n; Tensor *base; float p; } PowCtx;
typedef struct { int dim; int start, len; int orig_shape[Q_MAX_DIM], orig_ndim; } SliceCtx;
typedef struct { float delta; } HuberCtx;
typedef struct { float s; } ScaleCtx;  /* 标量加/乘 */
typedef struct { int orig_shape[Q_MAX_DIM], orig_ndim; } ReshapeCtx;
typedef struct {
    int in_ch, out_ch, kernel, T;
    Tensor *padded;   /* [N, in_ch, T + kernel - 1]，左填 (k-1) 个 0，owns=1 */
    Tensor *b_zero;   /* b 参数为 NULL 时框架自建的零偏置（v7：允许无 bias 调用） */
} ConvCtx;
typedef struct { int in_ch, out_ch, kH, kW, H, W; } Conv2DCtx;  /* 2D 卷积（valid）上下文 */

/* RMSNorm / LayerNorm：沿最后一维归一化；x 存副本供反向使用 */
typedef struct { int dim; float eps; Tensor *x; } RmsNormCtx;
typedef struct { int dim; float eps; Tensor *x; } LayerNormCtx;
typedef struct { Tensor *x; } GeluCtx;  /* 存输入副本 */
typedef struct { float min, max; Tensor *x; } ClampCtx;  /* 裁剪到 [min,max]，存输入副本 */
typedef struct { float alpha; } LeakyReluCtx;  /* leaky_relu 负斜率 */
typedef struct { float alpha; } EluCtx;  /* ELU alpha */
typedef struct { int dim; float eps; Tensor *x; } L2NormCtx;  /* L2 归一化，存输入 */
/* 横截面算子：沿 dim 对一组样本做横截面标准化/排名 */
typedef struct { int dim; float eps; } CrossSectionCtx;
typedef struct { int dim; } RankCtx;
/* 成对排序损失：pred/target 形状 [N,2] 或 [N]，比较每对 */
typedef struct { int n; float margin; } PairwiseRankCtx;
typedef struct { int G, C, spatial; float eps; Tensor *x; } GroupNormCtx;
typedef struct { int kernel, stride, T_in, T_out; } Pool1DCtx;
typedef struct { int dim, reps; int orig_shape[Q_MAX_DIM], orig_ndim; } TileCtx;
typedef struct { int dim, n; int *indices; } GatherCtx;
typedef struct { int dim; } CumsumCtx;

/* 横截面算子扩展：稳健 z-score / 高斯化排名 / 分位数归一化 / 十分组 */
typedef struct { int dim; float eps; } RobustZscoreCtx;
typedef struct { int dim; } DecileCtx;
/* 滚动算子：相关系数 / Beta */
typedef struct { int dim; int window; } RollingCtx;

/* FlashAttention 风格融合注意力（在线 softmax，不物化 N×N）
 *   反向用存下的 LSE（每 query 一个）重算 softmax 权重，内存 O(N)。 */
typedef struct {
    int B, H, N, D;     /* batch, heads, seqlen, head_dim */
    float scale;        /* 通常 1/sqrt(D) */
    int causal;         /* 1=因果掩码（query i 仅见 j<=i） */
    int has_alibi;      /* 1=施加 ALiBi 线性位置偏置（slopes[h]·(j−i)） */
    float *slopes;      /* [H] 每头斜率（has_alibi 时持有，ctx 释放） */
    Tensor *lse;        /* [B*H*N] log-sum-exp，反向重算 P 用 */
} FlashAttnCtx;

/* KAN（Kolmogorov-Arnold 网络）样条层：每条边是可学习的 B-spline 函数。
 *   y[o] = Σ_i Σ_k W[o,i,k]·B_k(x[i])，B_k 为 nb=G+k 个三次 B-spline 基。
 *   反向需要正向输入处的基 B 及其导数 dB/dx，故一并存于 ctx（前向分配、ctx 释放）。 */
typedef struct {
    int N, in, out, G, k, ng, nb;   /* nb = G + k 基函数个数 */
    float *basis;     /* [N*in*nb] 正向输入处的 B-spline 基评估值 */
    float *dbasis;    /* [N*in*nb] 同位置的 dB/dx */
    float *grid;      /* [in*ng]   每层 knot 网格（所有输入共享范围） */
} KanCtx;

/* ===== 融合算子上下文（v6） ===== */

/* Fused Linear + Activation 上下文：y = act(x @ W + b)
 * 保存前向输入 x、输出 y（部分激活反向需要输出值），以及激活类型/参数 */
typedef struct {
    int m, k, n;          /* x:[m,k], W:[k,n], b:[1,n], y:[m,n] */
    int act_type;         /* 激活类型 */
    float act_param;      /* 激活参数（如 LeakyReLU 的 alpha） */
    Tensor *x;            /* 前向输入 x 的副本 [m,k]，供 dW 计算 */
    Tensor *y;            /* 前向输出 y 的副本 [m,n]，供激活反向使用 */
} FusedLinearActCtx;

/* Fused BatchNorm + Activation 上下文：y = act(BN(x))
 * 复用 BN 的统计量，额外存激活类型和前向输出（供激活反向） */
typedef struct {
    Tensor *x;            /* 归一化后的 xhat [N,C] */
    Tensor *mean, *invstd;
    Tensor *gamma;
    int N, C;
    float eps, momentum;
    Tensor *running_mean, *running_var;
    int training;
    int act_type;         /* 激活类型 */
    Tensor *y;            /* 前向输出 y（激活后），供激活反向 */
} FusedBnActCtx;

/* Fused RMSNorm + Residual Add 上下文：y = RMSNorm(x + residual)
 * 保存 residual add 后的中间值（即 RMSNorm 的输入）供反向 */
typedef struct {
    int dim;
    float eps;
    Tensor *x_plus_res;   /* x + residual 的结果（RMSNorm 的输入） */
} FusedRmsNormResidualCtx;

typedef struct Var Var;
struct Var {
    Tensor *data;
    Tensor *grad;       /* 反向累积梯度；为 NULL 表示尚未计算 */
    int requires_grad;
    int is_leaf;
    int persistent;     /* 1=参数/输入，跨 step 保留；0=中间节点可释放 */
    OpKind op;
    void *ctx;
    Var **prev;
    int nprev;
    char *name;         /* 参数名，序列化用 */
    Var *next;          /* 全局链表，便于清空 */
    unsigned visit;     /* 拓扑时间戳（O(1) 查色，替代 O(n²) 线性查找，见 q_autograd.c） */
    unsigned char tstate; /* 拓扑状态：1=在栈 2=完成 */
};

/* ---- 节点创建 ---- */
Var *var_leaf(Tensor *t, int requires_grad); /* 由已有 Tensor 建叶子（不拷贝） */
Var *var_param(Tensor *t, const char *name);  /* 可学习参数（persistent=1） */
Var *var_input(Tensor *t);                    /* 输入（persistent=1，不需梯度） */
Var *var_const(Tensor *t);                   /* 常量（如 mask） */

/* ---- 反向 / 释放 ---- */
void var_backward(Var *loss);     /* 从 loss 拓扑反向，累积 grad */
/* 从 v 开始反向传播，使用 init_grad 作为 v 的初始梯度（不清零图中已有梯度）。
 * 用于分段梯度检查点等场景：每段输出梯度由下游段传入，参数梯度跨段累积。 */
void var_backward_with_grad(Var *v, Tensor *init_grad);
void var_zero_grad(Var *loss);    /* 清零图中所有 grad（反向前调用） */
void var_clear_graph(Var *root);  /* 释放 persistent=0 的中间节点 */
void var_free(Var *v);            /* 摘除并释放单个 Var 结构体（不含 data，调用方自理） */

/* ---- 取值 / 设值便捷 ---- */
float var_data_at(Var *v, int i);
void  var_set_grad_to_one(Var *v);

/* 供 q_ops.c 创建「计算节点」（非叶子，persistent=0） */
Var *var_node(Tensor *data, OpKind op, void *ctx, Var **prev, int nprev);

/* ---- Var 捕获：跟踪某段前向中新创建的 Var（供梯度检查点使用） ---- */
typedef struct { Var *head; } VarCapture;
VarCapture var_capture_begin(void);                              /* 记录当前全局链表头 */
/* 收集从 capture 开始到当前所有新创建的 Var（不含 capture 时已有的）。
 * 返回数组由调用方 free；返回 0 成功。 */
int var_capture_collect(VarCapture cap, Var ***out_arr, int *out_n);

#endif
