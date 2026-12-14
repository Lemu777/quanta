#ifndef Q_OPS_H
#define Q_OPS_H

#include "q_autograd.h"
#include "q_random.h"

/* 激活类型常量（融合算子使用） */
#define Q_ACT_NONE        0   /* 无激活（仅 bias） */
#define Q_ACT_RELU        1   /* ReLU */
#define Q_ACT_GELU        2   /* GELU（近似） */
#define Q_ACT_TANH        3   /* Tanh */
#define Q_ACT_SIGMOID     4   /* Sigmoid */
#define Q_ACT_SILU        5   /* SiLU / Swish */
#define Q_ACT_LEAKY_RELU  6   /* LeakyReLU */

/* 算子前向（定义即运行）。返回新 Var（persistent=0）。 */

Var *q_matmul(const Var *A, const Var *B);
/* v7：带转置标志的矩阵乘 C = op_A(A) @ op_B(B)（tA/tB ∈ {0,1}，A/B 传物理形状）。
 * 想要 A@Wᵀ（LM head / 注意力投影常见）必须用它，不要再靠 q_transpose+q_matmul 拼。*/
Var *q_matmul_t(const Var *A, const Var *B, int tA, int tB);
Var *q_add(const Var *A, const Var *B);      /* 广播二元加 */
Var *q_mul(const Var *A, const Var *B);      /* 逐元素广播乘 */
Var *q_sub(const Var *A, const Var *B);
Var *q_neg(const Var *A);
Var *q_transpose(const Var *A, const int *perm);
Var *q_sum(const Var *A, const int *axes, int naxes);
Var *q_mean(const Var *A, const int *axes, int naxes);
Var *q_relu(const Var *A);
Var *q_sigmoid(const Var *A);
Var *q_tanh(const Var *A);
Var *q_softmax(const Var *A, int dim);
Var *q_log_softmax(const Var *A, int dim);
Var *q_dropout(const Var *A, float p, int training, RNG *rng);
Var *q_batchnorm1d(const Var *A, Var *gamma, Var *beta,
                   Tensor *running_mean, Tensor *running_var,
                   int training, float momentum, float eps);
Var *q_concat(Var **list, int n, int dim);
Var *q_slice(const Var *A, int dim, int start, int len);
Var *q_pow_scalar(const Var *A, float p);
Var *q_reshape(const Var *A, int ndim, const int *shape);
/* 因果 1D 卷积：A [N,in_ch,T]，W [in_ch*kernel, out_ch]，b [out_ch] -> [N,out_ch,T] */
Var *q_conv1d_causal(const Var *A, const Var *W, const Var *b, int kernel);
Var *q_conv2d(const Var *A, const Var *W, const Var *b, int kH, int kW);  /* valid 2D 卷积 [N,Cin,H,W] */
/* 一元 / 二元数值算子（损失函数常用） */
Var *q_abs(const Var *A);
Var *q_sqrt(const Var *A);
Var *q_exp(const Var *A);
Var *q_log(const Var *A);
Var *q_maximum(const Var *A, const Var *B);
Var *q_div(const Var *A, const Var *B);
Var *q_huber(const Var *pred, const Var *target, float delta);
Var *q_log_cosh_elem(const Var *A);  /* 逐元素 log(cosh(x))：分段稳定（大|x|无溢出，反向=tanh） */
Var *q_add_scalar(const Var *A, float s);   /* 逐元素 + 标量 */
Var *q_mul_scalar(const Var *A, float s);   /* 逐元素 × 标量 */

/* 归一化 / 激活（现代 Transformer 构件） */
Var *q_rmsnorm(const Var *A, const Var *gamma, int dim, float eps);  /* y = x/rms * gamma */
Var *q_layernorm(const Var *A, const Var *gamma, const Var *beta, int dim, float eps);
Var *q_gelu(const Var *A);                                          /* GELU 近似 */
/* 现代激活函数族（R109-R118） */
Var *q_clamp(const Var *A, float min, float max);                   /* 裁剪到 [min,max]（仓位/梯度限制） */
Var *q_silu(const Var *A);                                          /* SiLU/Swish = x*sigmoid(x) */
Var *q_leaky_relu(const Var *A, float alpha);                       /* LeakyReLU（alpha 默认 0.01） */
Var *q_elu(const Var *A, float alpha);                              /* ELU（alpha 默认 1.0） */
Var *q_softplus(const Var *A);                                      /* softplus = log(1+exp(x))，数值稳定 */
Var *q_mish(const Var *A);                                          /* Mish = x*tanh(softplus(x)) */
Var *q_hard_sigmoid(const Var *A);                                  /* hard_sigmoid = clamp((x+3)/6, 0, 1) */
Var *q_hard_swish(const Var *A);                                    /* hard_swish = x*hard_sigmoid(x) */
Var *q_softsign(const Var *A);                                      /* softsign = x/(1+|x|) */
Var *q_selu(const Var *A);                                          /* SELU（自归一化，alpha=1.67326, scale=1.0507） */
/* R119-R128: 工具算子族 */
Var *q_gelu_exact(const Var *A);                                    /* GELU 精确版（erf），数值更准但稍慢 */
Var *q_sign_ste(const Var *A);                                      /* sign 前向，直通估计器反向（梯度=1） */
Var *q_where(const Var *cond, const Var *A, const Var *B);          /* 条件选择：cond>0 ? A : B */
Var *q_minimum(const Var *A, const Var *B);                         /* 逐元素最小值（广播） */
Var *q_sub_scalar(const Var *A, float s);                           /* 逐元素 - 标量 */
Var *q_div_scalar(const Var *A, float s);                           /* 逐元素 / 标量 */
Var *q_squared_difference(const Var *A, const Var *B);              /* (A-B)^2 逐元素（广播） */
Var *q_l2_normalize(const Var *A, int dim, float eps);              /* L2 归一化沿 dim */
/* R129-R138: 金融模型横截面算子族 */
Var *q_cross_section_zscore(const Var *A, int dim, float eps);     /* 横截面 z-score（按 dim 标准化） */
Var *q_cross_section_rank(const Var *A, int dim);                   /* 横截面排名（归一化 [0,1]，平均排名处理并列） */
Var *q_cross_section_quantile(const Var *A, int dim, float q);     /* 横截面分位数截断 */
Var *q_neutralize(const Var *A, const Var *factors, int dim);      /* 对因子回归取残差（中性化） */
Var *q_drawdown(const Var *A, int dim);                             /* 回撤序列（相对累计最大值） */
Var *q_turnover(const Var *position, int dim);                      /* 换手率（相邻仓位差绝对值之和） */
Var *q_pairwise_ranking_loss(const Var *pred, const Var *target, float margin); /* 成对排序损失（BPR） */
/* R260-R270: 金融横截面算子扩展（可微/STE） */
Var *q_cs_rank_gauss(const Var *A, int dim);                        /* 横截面高斯化排名（rank → inverse normal CDF） */
Var *q_cs_quantile_norm(const Var *A, int dim);                     /* 横截面分位数归一化（rank → uniform → normal） */
Var *q_cs_zscore_robust(const Var *A, int dim, float eps);          /* 稳健 z-score（中位数 + MAD） */
Var *q_cs_decile(const Var *A, int dim);                            /* 横截面十分组（decile） */
Var *q_cumulative_return(const Var *A, int dim);                    /* 累计收益率 */
Var *q_drawdown_from_peak(const Var *A, int dim);                   /* 从高点回撤序列（同 drawdown，别名/清晰语义） */
Var *q_rolling_corr(const Var *A, const Var *B, int dim, int window); /* 滚动相关系数 */
Var *q_rolling_beta(const Var *A, const Var *benchmark, int dim, int window); /* 滚动 beta（对基准暴露） */
/* R154-R160: 归一化与池化算子 */
Var *q_group_norm(const Var *A, int G, const Var *gamma, const Var *beta, float eps); /* 组归一化 [N,C,*] */
Var *q_instance_norm(const Var *A, const Var *gamma, const Var *beta, float eps);  /* 实例归一化 = GroupNorm(G=C) */
Var *q_max_pool1d(const Var *A, int kernel, int stride);  /* 1D 最大池化 [N,C,T] -> [N,C,T'] */
Var *q_avg_pool1d(const Var *A, int kernel, int stride);  /* 1D 平均池化 */
Var *q_adaptive_avg_pool1d(const Var *A, int output_size); /* 自适应平均池化到指定长度 */
/* R179-R190: 张量操作与损失函数 */
Var *q_tile(const Var *A, int dim, int reps);           /* 沿 dim 重复 reps 次 */
Var *q_repeat(const Var *A, int dim, int reps);         /* 同 tile */
Var *q_gather(const Var *A, int dim, const int *indices, int n); /* 沿 dim 收集索引 */
Var *q_one_hot(const int *indices, int n, int depth);   /* one-hot 编码 [n, depth] */
Var *q_flatten(const Var *A, int start_dim, int end_dim); /* 展平维度 */
Var *q_unsqueeze(const Var *A, int dim);                /* 插入长度1的维度 */
Var *q_squeeze(const Var *A, int dim);                  /* 移除长度1的维度 */
Var *q_cumsum(const Var *A, int dim);                   /* 累积和 */
Var *q_cumprod(const Var *A, int dim);                  /* 累积积 */
Var *q_log_softmax_stable(const Var *A, int dim);       /* 数值稳定 log_softmax（已有，别名） */
/* R236-R250: 数据增强与正则化 */
Var *q_dropout2d(const Var *A, float p, int training, RNG *rng);  /* 空间 dropout（整通道丢弃） */
Var *q_spatial_dropout(const Var *A, float p, int training, RNG *rng); /* 同 dropout2d */
Var *q_alpha_dropout(const Var *A, float p, int training, RNG *rng); /* SELU 兼容的 alpha dropout */
Var *q_gaussian_noise(const Var *A, float std, int training, RNG *rng); /* 高斯噪声注入 */
Var *q_mixup(const Var *x1, const Var *x2, const Var *y1, const Var *y2, float lambda); /* Mixup 数据增强 */
Var *q_cutmix(const Var *x1, const Var *x2, const Var *y1, const Var *y2, float lambda);  /* CutMix */
Var *q_label_smooth(const Var *target, float smoothing, int num_classes); /* 标签平滑 */
Var *q_random_flip(const Var *A, int dim, float prob, RNG *rng);  /* v8.1 真实现：沿 dim 逐样本翻转，概率 prob；返回叶子（无梯度） */
Var *q_random_crop(const Var *A, int *crop_shape, RNG *rng);      /* v8.1 真实现：随机偏移裁剪到 crop_shape；返回叶子 */
Var *q_normalize(const Var *A, const float *mean, const float *std, int dim);
/* 标准化：A 须 2/3 维；mean/std 长度 ≥ shape[1]（裸指针长度是调用方契约，v8 H6） */
/* FlashAttention 风格融合注意力：Q,K,V 均为 [B,H,N,D]，O 同形。
 *   scale 一般为 1/sqrt(D)；causal=1 启用因果掩码。反向 O(N) 内存重算。
 *   q_flash_attn_alibi：额外施加 ALiBi 线性位置偏置（slopes[H] 每头斜率，NULL=不加）。 */
Var *q_flash_attn(const Var *Q, const Var *K, const Var *V,
                  float scale, int causal);   /* v8 H8：Q/K/V [B,H,N,D] 校验，B/H/D 必一致 */
Var *q_flash_attn_alibi(const Var *Q, const Var *K, const Var *V,
                        float scale, int causal, const float *slopes);
/* KAN 样条边：x 形状 [N,in]，W 形状 [out,in,nb]（nb=G+k），grid 形状 [in,ng]（ng=G+2k+1）。
 *   输出 y[o] = Σ_i Σ_{k=0}^{nb-1} W[o,i,k]·B_k(x[i])。grid 为常量 knot 向量（不求导）。 */
Var *q_kan(const Var *x, const Var *W, int G, int spline_order,
           const float *grid, int ng);   /* v8 H7：grid 须 ≥ (G+2k+1)×in 元素、W 须 [out,in,≥G+k]，违约返回 NULL */

/* 反向/释放（供 q_autograd.c 调用） */
void op_backward(Var *v);
void op_free_ctx(Var *v);
/* 枚举 ctx 独占持有的中间张量（低内存子系统统计/换出用）；返回个数 */
int  op_ctx_tensors(Var *v, Tensor **out, int max);

/* 工具：原地累加 src→dst（同 shape）；确保 grad 张量存在 */
void tensor_add_inplace(Tensor *dst, const Tensor *src);
void ensure_grad(Var *v);

/* 通用矩阵乘（支持转置）：C = A(·transA) @ B(·transB)，A:[m,k]/B:[k,n] 逻辑 */
void tensor_matmul_ex(const Tensor *A, const Tensor *B, int transA, int transB, Tensor *C);
/* 把 grad（可能更小/广播）扩展到 target 形状（沿缩减维复制） */
Tensor *tensor_expand_like(const Tensor *grad, const int *target, int ndim);

/* ===== 融合算子（v6 核心优化） ===== */
/* Fused GEMM + Bias + Activation：y = act(x @ W + b)
 * 减少一次中间张量分配和内存读写，提升 ~15-30% 性能。
 * act_type: 0=无激活(仅bias), 1=ReLU, 2=GELU, 3=Tanh, 4=Sigmoid, 5=SiLU, 6=LeakyReLU */
Var *q_fused_linear_act(const Var *x, const Var *W, const Var *b, int act_type, float act_param);

/* Fused BatchNorm + Activation：y = act(BN(x))
 * act_type: 1=ReLU, 2=GELU, 3=Tanh, 4=Sigmoid, 5=SiLU */
Var *q_fused_bn_act(const Var *A, Var *gamma, Var *beta,
                    Tensor *running_mean, Tensor *running_var,
                    int training, float momentum, float eps,
                    int act_type);

/* Fused RMSNorm + Residual Add：y = RMSNorm(x + residual)
 * Transformer 核心融合模式 */
Var *q_fused_rmsnorm_residual(const Var *x, const Var *residual, const Var *gamma, int dim, float eps);

#endif
