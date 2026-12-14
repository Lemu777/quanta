#ifndef Q_PYAPI_H
#define Q_PYAPI_H

/* ============================================================
 * q_pyapi.h — C→Python 桥接层
 *
 * 目的：为 ctypes 提供一个「干净、无泄漏」的高层入口，避免 Python 侧手动
 * 拼装 Model 结构体或在每轮前向后费力清理 Var。所有内存管理在 C 侧闭环：
 *   - QModel 持有 Model，build 后聚合参数；
 *   - qmodel_forward 每次前向内部建输入张量/Var，结束后清图并释放，
 *     绝不跨调用累积节点（符合「最少算力、零冗余」纪律）。
 * 纯 C、零外部依赖，随主库一并编译为 libquanta.so。
 *
 * v5 新增：quanta_torch 风格 FFI —— 张量级细粒度 API，让 PyTorch 用户
 *   可以几乎无缝迁移。包含：张量创建/属性/操作/autograd/优化器。
 * ============================================================ */

#include "q_layers.h"
#include "q_optim.h"
#include "q_train.h"   /* 完整定义 Trainer / Optimizer（桥接用，避免函数指针） */
#include "q_loss.h"
#include "q_memory.h"
#include "q_technical.h"

/* ---- 原有 QModel / Trainer 桥接 ---- */
typedef struct {
    Model m;       /* 内含 layers / params，build 后有效 */
    int   built;   /* model_init 是否已调用 */
} QModel;

QModel *qmodel_new(void);
void    qmodel_add(QModel *m, Layer *L);
void    qmodel_build(QModel *m);          /* 汇总各层参数 */
void    qmodel_train_mode(QModel *m);
void    qmodel_eval_mode(QModel *m);
void    qmodel_free(QModel *m);

/* 前向：x[N*in_dim]（行主序）-> out[N*out_dim]，返回输出总元素数（=N*out_dim）。
 * N 任意；in_dim 须与模型首层输入维一致。调用方须保证 out 容量 ≥ 返回值。 */
int     qmodel_forward(QModel *m, const float *x, int N, int in_dim, float *out);

/* 前向（自分配输出缓冲）：内部 malloc 输出数组并拷贝，返回指针；*out_total=元素数。
 * 调用方用毕须 qmodel_free_buf 释放。便于 ctypes 免猜输出尺寸。 */
float  *qmodel_forward_buf(QModel *m, const float *x, int N, int in_dim, int *out_total);
void    qmodel_free_buf(float *p);

/* 透传：把内部 Model* 交给 Trainer / Optimizer 使用（Python 侧直接解引用）。 */
Model  *qmodel_model(QModel *m);

/* 参数 introspection（便于 Python 侧持久化/审计/热启动） */
int     qmodel_nparams(QModel *m);
int     qmodel_param_size(QModel *m, int i);
float   qmodel_param_get(QModel *m, int pi, int i);
void    qmodel_param_set(QModel *m, int pi, int i, float v);

/* 命名损失 Trainer 桥接（避免 ctypes 函数指针；loss_kind 见 QLossKind） */
Trainer *qtrainer_new(QModel *m, Optimizer *o, int loss_kind, float delta, float tau,
                      float *X, int n, int xdim, float *Y, int ydim,
                      int batch_size, int max_epoch);
void    qtrainer_set_rng(Trainer *t, unsigned long long seed);
void    qtrainer_set_val(Trainer *t, float *Xv, int nv, int vydim, int patience);
void    qtrainer_set_intrain_val(Trainer *t, float val_frac, int patience);
float   qtrainer_run(Trainer *t, int verbose);
void    qtrainer_free(Trainer *t);

/* ============================================================
 * quanta_torch 风格 FFI（细粒度张量 API）
 *
 * 设计原则：
 *   - 所有张量以 Var* 形式暴露（既是数据又有 autograd 能力）
 *   - 创建的叶子节点 persistent=1，操作结果 persistent=0
 *   - Python 侧负责生命周期管理（通过 qpy_tensor_free 释放）
 *   - 零拷贝：from_numpy 直接共享底层 float*（owns_data=0）
 * ============================================================ */

/* ---- 张量创建 ---- */
/* 创建零值/全值张量，requires_grad=1 时建为可训练叶子 */
Var *qpy_tensor_zeros(int ndim, const int *shape, int requires_grad);
Var *qpy_tensor_ones(int ndim, const int *shape, int requires_grad);
Var *qpy_tensor_randn(int ndim, const int *shape, unsigned long long seed, int requires_grad);

/* 从已有数据创建（拷贝数据，owns_data=1） */
Var *qpy_tensor_from_array(const float *data, int ndim, const int *shape, int requires_grad);

/* 从 numpy 零拷贝创建（共享数据，owns_data=0）。调用方须保证数据生命周期长于张量。 */
Var *qpy_tensor_from_numpy(float *data, int ndim, const int *shape, int requires_grad);

/* 释放张量（叶子节点会释放 data + grad + Var；中间节点仅清理自身） */
void qpy_tensor_free(Var *v);

/* ---- 张量属性 ---- */
int  qpy_tensor_ndim(const Var *v);
void qpy_tensor_shape(const Var *v, int *out_shape);   /* out_shape 至少 Q_MAX_DIM 长 */
int  qpy_tensor_nelem(const Var *v);
int  qpy_tensor_dtype(void);                            /* 0=float32（目前仅支持） */
int  qpy_tensor_requires_grad(const Var *v);
float *qpy_tensor_data_ptr(Var *v);                     /* 直接返回 data 指针（零拷贝读） */

/* 拷贝数据到 out（调用方保证容量足够） */
void qpy_tensor_get_data(Var *v, float *out);

/* 拷贝梯度到 out；无梯度时写 0。返回 1=有梯度，0=无梯度 */
int  qpy_tensor_get_grad(Var *v, float *out, int max_elem);

/* ---- 张量操作（返回新 Var，persistent=0） ---- */
Var *qpy_tensor_add(Var *a, Var *b);
Var *qpy_tensor_sub(Var *a, Var *b);
Var *qpy_tensor_mul(Var *a, Var *b);
Var *qpy_tensor_div(Var *a, Var *b);
Var *qpy_tensor_matmul(Var *a, Var *b);
Var *qpy_tensor_relu(Var *a);
Var *qpy_tensor_sigmoid(Var *a);
Var *qpy_tensor_tanh(Var *a);

/* sum / mean：axes 为 NULL 或 naxes=0 表示全部归约为标量 */
Var *qpy_tensor_sum(Var *a, const int *axes, int naxes);
Var *qpy_tensor_mean(Var *a, const int *axes, int naxes);

Var *qpy_tensor_softmax(Var *a, int dim);

/* 标量运算 */
Var *qpy_tensor_add_scalar(Var *a, float s);
Var *qpy_tensor_mul_scalar(Var *a, float s);
Var *qpy_tensor_pow_scalar(Var *a, float p);

/* ---- autograd ---- */
void qpy_tensor_backward(Var *v);                       /* 从 v 开始反向传播 */
void qpy_zero_grad(Var *v);                             /* 清零 v 所在图所有 grad */
void qpy_tensor_requires_grad_(Var *v, int flag);       /* 就地设置 requires_grad */
Var *qpy_tensor_detach(Var *v);                         /* 返回新叶子，共享数据，无梯度 */

/* ---- 优化器（命名构造器，便于 ctypes 调用） ---- */
Optimizer *qpy_optim_sgd(Var **params, int nparams, float lr, float momentum, float weight_decay);
Optimizer *qpy_optim_adam(Var **params, int nparams, float lr, float beta1, float beta2, float eps, float weight_decay);
Optimizer *qpy_optim_adamw(Var **params, int nparams, float lr, float beta1, float beta2, float eps, float weight_decay);
Optimizer *qpy_optim_lion(Var **params, int nparams, float lr, float beta1, float beta2, float weight_decay);

void qpy_optim_step(Optimizer *o);                       /* 执行一步更新 */
void qpy_optim_zero_grad(Optimizer *o);                  /* 清零优化器所管所有参数梯度 */
void qpy_optim_free(Optimizer *o);                       /* 释放优化器（不释放参数） */

/* ---- 损失函数（返回标量 Var） ---- */
Var *qpy_loss_mse(Var *pred, Var *target);
Var *qpy_loss_mae(Var *pred, Var *target);
Var *qpy_loss_cross_entropy(Var *logits, Var *target, int dim);

/* ---- 低内存配置 API ---- */
long long qpy_mem_budget(void);                          /* 硬预算字节数 */
long long qpy_mem_available(void);                       /* 实时可用字节 */
double    qpy_mem_pressure(void);                        /* 内存压力 0~1 */
int       qpy_mem_fit_batch(long long bytes_per_sample, int desired_batch);
void      qpy_mem_set_soft_limit(long long bytes);
long long qpy_mem_tracked(void);
long long qpy_mem_peak(void);
void      qpy_mem_reset_peak(void);
void      qpy_mem_report(void);

/* 梯度检查点配置（作用于 Trainer） */
void qpy_trainer_set_ckpt(Trainer *t, int mode, int segments);
/* 自动 batch 缩放 */
void qpy_trainer_set_auto_batch(Trainer *t, int enabled);
/* 自动图换出 */
void qpy_trainer_set_graph_offload(Trainer *t, int enabled);

/* ---- 横截面算子（金融量化，可微） ---- */
Var *qpy_cs_zscore(Var *a, int dim, float eps);
Var *qpy_cs_rank(Var *a, int dim);
Var *qpy_cs_quantile(Var *a, int dim, float q);
Var *qpy_drawdown(Var *a, int dim);
Var *qpy_turnover(Var *position, int dim);

/* ---- 技术指标（纯计算，不可微，批量多资产） ---- */
void qpy_tech_sma(const float *prices, int n_assets, int n_days, int period, float *out);
void qpy_tech_ema(const float *prices, int n_assets, int n_days, int period, float *out);
void qpy_tech_rsi(const float *prices, int n_assets, int n_days, int period, float *out);
void qpy_tech_macd(const float *prices, int n_assets, int n_days,
                   int fast, int slow, int signal,
                   float *macd_line, float *signal_line, float *histogram);
void qpy_tech_bollinger(const float *prices, int n_assets, int n_days, int period, float k,
                        float *upper, float *middle, float *lower);
void qpy_tech_atr(const float *high, const float *low, const float *close,
                  int n_assets, int n_days, int period, float *out);

#endif
