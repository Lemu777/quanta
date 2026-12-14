#include "q_pyapi.h"
#include "q_autograd.h"
#include "q_ops.h"
#include "q_train.h"
#include "q_optim.h"
#include "q_loss.h"
#include "q_memory.h"
#include "q_technical.h"
#include <stdlib.h>
#include <string.h>
#include <assert.h>

/* ============================================================
 * 原有 QModel / Trainer 桥接
 * ============================================================ */

QModel *qmodel_new(void) {
    QModel *m = (QModel *)calloc(1, sizeof(QModel));
    m->m.layers = NULL; m->m.nlayers = 0; m->m.params = NULL; m->m.nparams = 0;
    m->built = 0;
    return m;
}

void qmodel_add(QModel *m, Layer *L) {
    m->m.layers = (Layer **)realloc(m->m.layers, sizeof(Layer *) * (m->m.nlayers + 1));
    m->m.layers[m->m.nlayers] = L;
    m->m.nlayers++;
}

void qmodel_build(QModel *m) { model_init(&m->m); m->built = 1; }

void qmodel_train_mode(QModel *m) { model_train(&m->m); }
void qmodel_eval_mode(QModel *m)  { model_eval(&m->m); }

void qmodel_free(QModel *m) {
    if (!m) return;
    model_free(&m->m);
    free(m);
}

int qmodel_forward(QModel *m, const float *x, int N, int in_dim, float *out) {
    int shape[2] = {N, in_dim};
    Tensor *t = tensor_from_array(x, 2, shape);
    Var *vin = var_input(t);                 /* persistent=1 输入节点 */
    Var *vout = model_forward(&m->m, vin);
    int sz = vout->data->size;
    if (out) memcpy(out, vout->data->data, (size_t)sz * sizeof(float));
    var_clear_graph(vout);                   /* 释放中间节点 + vout（persistent=0） */
    tensor_free(t);                          /* 释放输入张量（owns_data=1） */
    var_free(vin);                           /* 摘除并释放输入 Var 结构，避免链表悬挂 */
    return sz;
}

Model *qmodel_model(QModel *m) { return &m->m; }

float *qmodel_forward_buf(QModel *m, const float *x, int N, int in_dim, int *out_total) {
    int sz = qmodel_forward(m, x, N, in_dim, NULL);  /* 先探尺寸（out=NULL 仅算不写） */
    if (sz <= 0) { *out_total = 0; return NULL; }
    float *out = (float *)calloc(1, (size_t)sz * sizeof(float));
    qmodel_forward(m, x, N, in_dim, out);
    *out_total = sz;
    return out;
}
void qmodel_free_buf(float *p) { free(p); }

int qmodel_nparams(QModel *m) { return m->m.nparams; }
int qmodel_param_size(QModel *m, int i) { return m->m.params[i]->data->size; }
float qmodel_param_get(QModel *m, int pi, int i) { return m->m.params[pi]->data->data[i]; }
void qmodel_param_set(QModel *m, int pi, int i, float v) { m->m.params[pi]->data->data[i] = v; }

/* ---- 命名损失 Trainer 桥接 ---- */
Trainer *qtrainer_new(QModel *m, Optimizer *o, int loss_kind, float delta, float tau,
                      float *X, int n, int xdim, float *Y, int ydim,
                      int batch_size, int max_epoch) {
    return trainer_new_kind(&m->m, o, loss_kind, delta, tau,
                            X, n, xdim, Y, ydim, batch_size, max_epoch);
}
void qtrainer_set_rng(Trainer *t, unsigned long long seed) { trainer_set_rng(t, seed); }
void qtrainer_set_val(Trainer *t, float *Xv, int nv, int vydim, int patience) {
    trainer_set_val(t, Xv, nv, vydim, 0.0f, patience);
}
void qtrainer_set_intrain_val(Trainer *t, float val_frac, int patience) {
    trainer_set_intrain_val(t, val_frac, patience);
}
float qtrainer_run(Trainer *t, int verbose) { return trainer_run(t, verbose); }
void qtrainer_free(Trainer *t) { trainer_free(t); }

/* ============================================================
 * quanta_torch 风格 FFI —— 张量创建
 * ============================================================ */

static Var *_make_leaf(Tensor *t, int requires_grad) {
    Var *v = var_leaf(t, requires_grad);
    v->persistent = 1;   /* Python 持有，跨步保留 */
    return v;
}

Var *qpy_tensor_zeros(int ndim, const int *shape, int requires_grad) {
    Tensor *t = tensor_zeros(ndim, shape);
    return _make_leaf(t, requires_grad);
}

Var *qpy_tensor_ones(int ndim, const int *shape, int requires_grad) {
    Tensor *t = tensor_ones(ndim, shape);
    return _make_leaf(t, requires_grad);
}

Var *qpy_tensor_randn(int ndim, const int *shape, unsigned long long seed, int requires_grad) {
    Tensor *t = tensor_create(ndim, shape);  /* 分配、零初始化 */
    RNG rng = rng_create(seed);
    init_normal(t->data, t->size, &rng, 0.0f, 1.0f);
    return _make_leaf(t, requires_grad);
}

Var *qpy_tensor_from_array(const float *data, int ndim, const int *shape, int requires_grad) {
    Tensor *t = tensor_from_array(data, ndim, shape);  /* 拷贝数据 */
    return _make_leaf(t, requires_grad);
}

Var *qpy_tensor_from_numpy(float *data, int ndim, const int *shape, int requires_grad) {
    /* 零拷贝：直接包装外部数据，owns_data=0，调用方保证生命周期 */
    Tensor *t = (Tensor *)calloc(1, sizeof(Tensor));
    t->ndim = ndim;
    for (int i = 0; i < ndim; i++) t->shape[i] = shape[i];
    t->size = tensor_compute_strides(ndim, shape, t->stride);
    t->data = data;
    t->owns_data = 0;
    return _make_leaf(t, requires_grad);
}

void qpy_tensor_free(Var *v) {
    if (!v) return;
    /* 从全局链表摘除 */
    var_free(v);
}

/* ============================================================
 * quanta_torch 风格 FFI —— 张量属性
 * ============================================================ */

int qpy_tensor_ndim(const Var *v) {
    return v->data->ndim;
}

void qpy_tensor_shape(const Var *v, int *out_shape) {
    for (int i = 0; i < v->data->ndim; i++) {
        out_shape[i] = v->data->shape[i];
    }
}

int qpy_tensor_nelem(const Var *v) {
    return v->data->size;
}

int qpy_tensor_dtype(void) {
    return 0;  /* 0 = float32 */
}

int qpy_tensor_requires_grad(const Var *v) {
    return v->requires_grad;
}

float *qpy_tensor_data_ptr(Var *v) {
    return v->data->data;
}

void qpy_tensor_get_data(Var *v, float *out) {
    memcpy(out, v->data->data, (size_t)v->data->size * sizeof(float));
}

int qpy_tensor_get_grad(Var *v, float *out, int max_elem) {
    if (!v->grad) {
        /* 无梯度：写零 */
        int n = (max_elem < v->data->size) ? max_elem : v->data->size;
        memset(out, 0, (size_t)n * sizeof(float));
        return 0;
    }
    int n = (max_elem < v->grad->size) ? max_elem : v->grad->size;
    memcpy(out, v->grad->data, (size_t)n * sizeof(float));
    return 1;
}

/* ============================================================
 * quanta_torch 风格 FFI —— 张量操作
 * ============================================================ */

Var *qpy_tensor_add(Var *a, Var *b) { return q_add(a, b); }
Var *qpy_tensor_sub(Var *a, Var *b) { return q_sub(a, b); }
Var *qpy_tensor_mul(Var *a, Var *b) { return q_mul(a, b); }
Var *qpy_tensor_div(Var *a, Var *b) { return q_div(a, b); }
Var *qpy_tensor_matmul(Var *a, Var *b) { return q_matmul(a, b); }
Var *qpy_tensor_relu(Var *a) { return q_relu(a); }
Var *qpy_tensor_sigmoid(Var *a) { return q_sigmoid(a); }
Var *qpy_tensor_tanh(Var *a) { return q_tanh(a); }

Var *qpy_tensor_sum(Var *a, const int *axes, int naxes) {
    if (naxes <= 0 || axes == NULL) {
        /* 全归约：所有轴 */
        int all_axes[Q_MAX_DIM];
        int ndim = a->data->ndim;
        for (int i = 0; i < ndim; i++) all_axes[i] = i;
        return q_sum(a, all_axes, ndim);
    }
    return q_sum(a, axes, naxes);
}

Var *qpy_tensor_mean(Var *a, const int *axes, int naxes) {
    if (naxes <= 0 || axes == NULL) {
        int all_axes[Q_MAX_DIM];
        int ndim = a->data->ndim;
        for (int i = 0; i < ndim; i++) all_axes[i] = i;
        return q_mean(a, all_axes, ndim);
    }
    return q_mean(a, axes, naxes);
}

Var *qpy_tensor_softmax(Var *a, int dim) {
    return q_softmax(a, dim);
}

Var *qpy_tensor_add_scalar(Var *a, float s) { return q_add_scalar(a, s); }
Var *qpy_tensor_mul_scalar(Var *a, float s) { return q_mul_scalar(a, s); }
Var *qpy_tensor_pow_scalar(Var *a, float p) { return q_pow_scalar(a, p); }

/* ============================================================
 * quanta_torch 风格 FFI —— autograd
 * ============================================================ */

void qpy_tensor_backward(Var *v) {
    var_backward(v);
}

void qpy_zero_grad(Var *v) {
    var_zero_grad(v);
}

void qpy_tensor_requires_grad_(Var *v, int flag) {
    v->requires_grad = flag;
}

Var *qpy_tensor_detach(Var *v) {
    /* 创建新叶子，共享数据指针（不拷贝），无梯度 */
    Tensor *t = (Tensor *)calloc(1, sizeof(Tensor));
    t->ndim = v->data->ndim;
    for (int i = 0; i < t->ndim; i++) {
        t->shape[i] = v->data->shape[i];
        t->stride[i] = v->data->stride[i];
    }
    t->size = v->data->size;
    t->data = v->data->data;
    t->owns_data = 0;  /* 共享数据，不负责释放 */
    Var *nv = var_leaf(t, 0);
    nv->persistent = 1;
    return nv;
}

/* ============================================================
 * quanta_torch 风格 FFI —— 优化器
 * ============================================================ */

Optimizer *qpy_optim_sgd(Var **params, int nparams, float lr, float momentum, float weight_decay) {
    Optimizer *o = optim_create(params, nparams, (momentum > 0) ? OPT_MOMENTUM : OPT_SGD, lr);
    optim_set_wd(o, weight_decay);
    /* note: momentum 已通过 kind=OPT_MOMENTUM 启用；beta1 默认为 0.9 动量系数 */
    (void)momentum;
    return o;
}

Optimizer *qpy_optim_adam(Var **params, int nparams, float lr, float beta1, float beta2, float eps, float weight_decay) {
    Optimizer *o = optim_create(params, nparams, OPT_ADAM, lr);
    o->beta1 = beta1;
    o->beta2 = beta2;
    o->eps = eps;
    optim_set_wd(o, weight_decay);
    return o;
}

Optimizer *qpy_optim_adamw(Var **params, int nparams, float lr, float beta1, float beta2, float eps, float weight_decay) {
    Optimizer *o = optim_create(params, nparams, OPT_ADAMW, lr);
    o->beta1 = beta1;
    o->beta2 = beta2;
    o->eps = eps;
    optim_set_wd(o, weight_decay);
    return o;
}

Optimizer *qpy_optim_lion(Var **params, int nparams, float lr, float beta1, float beta2, float weight_decay) {
    Optimizer *o = optim_create(params, nparams, OPT_LION, lr);
    o->beta1 = beta1;
    o->beta2 = beta2;
    optim_set_wd(o, weight_decay);
    return o;
}

void qpy_optim_step(Optimizer *o) {
    optim_step(o);
}

void qpy_optim_zero_grad(Optimizer *o) {
    /* 清零所有参数的梯度 */
    for (int i = 0; i < o->n; i++) {
        if (o->params[i]->grad) {
            memset(o->params[i]->grad->data, 0, (size_t)o->params[i]->grad->size * sizeof(float));
        }
    }
}

void qpy_optim_free(Optimizer *o) {
    optim_free(o);
}

/* ============================================================
 * quanta_torch 风格 FFI —— 损失函数
 * ============================================================ */

Var *qpy_loss_mse(Var *pred, Var *target) {
    return q_mse(pred, target);
}

Var *qpy_loss_mae(Var *pred, Var *target) {
    return q_mae(pred, target);
}

Var *qpy_loss_cross_entropy(Var *logits, Var *target, int dim) {
    return q_ce_logits(logits, target, dim);
}

/* ============================================================
 * 低内存配置 API
 * ============================================================ */

long long qpy_mem_budget(void)        { return q_mem_budget_bytes(); }
long long qpy_mem_available(void)     { return q_mem_available_bytes(); }
double    qpy_mem_pressure(void)      { return q_mem_pressure(); }
int       qpy_mem_fit_batch(long long bytes_per_sample, int desired_batch) {
    return q_mem_fit_batch(bytes_per_sample, desired_batch);
}
void      qpy_mem_set_soft_limit(long long bytes) { q_mem_set_soft_limit(bytes); }
long long qpy_mem_tracked(void)       { return q_mem_tracked_bytes(); }
long long qpy_mem_peak(void)          { return q_mem_peak_bytes(); }
void      qpy_mem_reset_peak(void)    { q_mem_reset_peak(); }
void      qpy_mem_report(void)        { q_mem_report(); }

void qpy_trainer_set_ckpt(Trainer *t, int mode, int segments) {
    trainer_set_gradient_checkpointing(t, mode, segments);
}
void qpy_trainer_set_auto_batch(Trainer *t, int enabled) {
    trainer_set_auto_batch(t, enabled);
}
void qpy_trainer_set_graph_offload(Trainer *t, int enabled) {
    trainer_set_graph_offload(t, enabled);
}

/* ============================================================
 * 横截面算子（金融量化，可微）
 * ============================================================ */

Var *qpy_cs_zscore(Var *a, int dim, float eps) {
    return q_cross_section_zscore(a, dim, eps);
}
Var *qpy_cs_rank(Var *a, int dim) {
    return q_cross_section_rank(a, dim);
}
Var *qpy_cs_quantile(Var *a, int dim, float q) {
    return q_cross_section_quantile(a, dim, q);
}
Var *qpy_drawdown(Var *a, int dim) {
    return q_drawdown(a, dim);
}
Var *qpy_turnover(Var *position, int dim) {
    return q_turnover(position, dim);
}

/* ============================================================
 * 技术指标（纯计算，不可微，批量多资产）
 * ============================================================ */

void qpy_tech_sma(const float *prices, int n_assets, int n_days, int period, float *out) {
    ta_sma_batch(prices, n_assets, n_days, period, out);
}
void qpy_tech_ema(const float *prices, int n_assets, int n_days, int period, float *out) {
    ta_ema_batch(prices, n_assets, n_days, period, out);
}
void qpy_tech_rsi(const float *prices, int n_assets, int n_days, int period, float *out) {
    ta_rsi_batch(prices, n_assets, n_days, period, out);
}
void qpy_tech_macd(const float *prices, int n_assets, int n_days,
                   int fast, int slow, int signal,
                   float *macd_line, float *signal_line, float *histogram) {
    ta_macd_batch(prices, n_assets, n_days, fast, slow, signal,
                  macd_line, signal_line, histogram);
}
void qpy_tech_bollinger(const float *prices, int n_assets, int n_days, int period, float k,
                        float *upper, float *middle, float *lower) {
    ta_bollinger_batch(prices, n_assets, n_days, period, k, upper, middle, lower);
}
void qpy_tech_atr(const float *high, const float *low, const float *close,
                  int n_assets, int n_days, int period, float *out) {
    ta_atr_batch(high, low, close, n_assets, n_days, period, out);
}
