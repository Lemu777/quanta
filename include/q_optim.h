#ifndef Q_OPTIM_H
#define Q_OPTIM_H

#include "q_autograd.h"

/* 优化器：直接作用于 Model 汇总的参数 Var 列表（扁平），零强依赖、可复现。
 * 支持的算法：
 *   SGD / Momentum / RMSProp / Adam / AdamW —— 经典一阶；
 *   Lion  —— Chen et al. 2023，符号动量（sign of momentum），比 Adam 省一半动量缓冲、对 lr 更敏感；
 *   Muon  —— Jordan et al. 2024，对 2D 权重矩阵做 Newton–Schulz 正交化的动量更新
 *           （NanoGPT/CIFAR-10 速度纪录），1D 参数回退 SGD。
 * 学习率调度：0=常数 1=阶梯衰减 2=余弦退火 3=线性预热+余弦衰减。 */

typedef enum { OPT_SGD, OPT_MOMENTUM,
               OPT_RMSPROP, OPT_ADAM, OPT_ADAMW,
               OPT_LION, OPT_MUON, OPT_ADEMAMIX, OPT_SCHEDULEFREE,
               OPT_ADAGRAD, OPT_ADADELTA, OPT_ADAMAX, OPT_NADAM, OPT_AMSGRAD, OPT_RADAM } OptKind;

typedef struct {
    Var   **params;
    int     n;
    float   lr, beta1, beta2, eps, wd;
    float   alpha;         /* AdEMAMix：慢 EMA 衰减（如 0.999） */
    float   mix;           /* AdEMAMix：慢 EMA 混合权重（论文默认 ~5） */
    int     t;
    OptKind kind;
    int    *off;          /* 每个参数在 m/v 扁平缓冲中的偏移 */
    float  *m, *v;        /* 一阶/二阶动量（扁平） */
    float  *n_ema;        /* AdEMAMix 慢 EMA（扁平） */
    float  *tmp;          /* Muon 正交化临时工作区（复用，避免每步 malloc） */
    int     tmpcap;
    float  *sf_y;         /* Schedule-Free 评估点 y（扁平，每参数一份） */
    float  *sf_zsnap;     /* Schedule-Free 迭代点 z 快照（前向用 y 前保存） */
    int     total;
    /* 学习率调度：0=常数 1=阶梯衰减 2=余弦退火
     *            3=线性预热(warmup)+余弦衰减
     *   - total_steps：总步数
     *   - step_size ：预热步数（warmup）
     *   - gamma     ：sched=1 为衰减率；sched=3 为最低 lr 占 lr0 的比例(lr_min=gamma*lr0) */
    int     sched; float lr0; int total_steps, step_size; float gamma;
} Optimizer;

Optimizer *optim_create(Var **params, int n, OptKind kind, float lr);
void optim_set_wd(Optimizer *o, float wd);
void optim_set_scheduler(Optimizer *o, int sched, int total_steps, int step_size, float gamma);
float optim_cur_lr(Optimizer *o);   /* 当前学习率（考虑调度） */
void optim_step(Optimizer *o);      /* 执行一步更新（内部 t++） */
void optim_free(Optimizer *o);
/* Schedule-Free（Defazio et al. 2024）：梯度须在「评估点 y」处计算。
 * 每步训练前调用 eval_begin 把参数临时切到 y（并保存 z 快照），backward 后
 * 调用 optim_step 完成 z/y 更新；普通优化器无需调用（no-op）。 */
void optim_sf_eval_begin(Optimizer *o);
void optim_sf_restore_z(Optimizer *o); /* 验证/快照后把参数从 y 切回 z（非 SF 为 no-op） */

/* Newton–Schulz 正交化（Muon 核心原语，亦可独立用于权重正交初始化 / 白化）。
 * 对 2D 矩阵 M[rows,cols] 输出行正交近似：out·outᵀ ≈ I（平方阵）或行正交（长方阵）。 */
void q_muon_orthogonalize(const float *M, int rows, int cols, float *out);

/* ============================================================
 * EMA（Exponential Moving Average）模型平均
 * ------------------------------------------------------------
 * 训练时维护参数的指数滑动平均，验证/推理时用 EMA 权重替代原始权重。
 * 借鉴：timm 的 ModelEmaV2 / PyTorch 的 torch.optim.swa_utils.AverageMeter。
 *
 * 用法：
 *   EMATracker *e = ema_create(params, n, 0.999f);
 *   for each batch {
 *       forward + backward + optim_step(...);
 *       ema_update(e, params, n);       // 每 step 调一次
 *   }
 *   ema_copy_to(e, params, n);          // eval 前换入 EMA 权重
 *   ... evaluate ...
 *   ema_restore(e, params, n);          // eval 后还原训练权重（继续训练）
 *   ema_free(e);
 *
 * 为什么 EMA 免费提升精度：SGD/Adam 的最优点在平坦区域震荡；
 * EMA 是对轨迹的低通滤波，等价于隐式的 weight averaging（SWA 的特例），
 * 通常比最后一个 checkpoint 好或持平，代价 = 1 份参数的内存。
 * ============================================================ */
typedef struct {
    float *shadow;      /* EMA 影子权重 [total] */
    float *backup;      /* ema_copy_to 时暂存原始权重（供 restore 用） */
    float  decay;       /* EMA 衰减率（0.999 = 每步保留 99.9% 旧值） */
    int    total;       /* 全部参数元素总数 */
    int    step;        /* 已调用 update 的次数（用于 bias correction） */
} EMATracker;

EMATracker *ema_create(Var **params, int n, float decay);
void ema_update(EMATracker *e, Var **params, int n);
void ema_copy_to(EMATracker *e, Var **params, int n);   /* 把 EMA 权重写入模型 */
void ema_restore(EMATracker *e, Var **params, int n);   /* 还原训练权重 */
void ema_free(EMATracker *e);

#endif
