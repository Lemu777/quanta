#include "q_layers.h"
#include "q_ops.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

/* ============================================================
 * 各层实现：每个 Layer 拥有自己的参数 Var（persistent=1, requires_grad=1），
 * forward 仅用 q_ops 的基础算子组合而成 —— 充分利用已梯度对拍的原子算子，
 * 从而「组合即正确」，无需为每层单独写反向。
 * ============================================================ */

/* ---------------- Linear ---------------- */
typedef struct { Var *W, *b; } LinearPriv;
static Var *linear_fwd(Layer *L, Var *x) {
    LinearPriv *p = (LinearPriv *)L->priv;
    Var *y = q_matmul(x, p->W);
    return q_add(y, p->b);          /* b [1,out] 广播到 [N,out] */
}
static void linear_free(Layer *L) { free(L->priv); free(L->params); free(L); }

Layer *linear_new(int in_dim, int out_dim, RNG *rng, const char *name) {
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    LinearPriv *p = (LinearPriv *)calloc(1, sizeof(LinearPriv));
    int wsh[2] = {in_dim, out_dim};
    Tensor *Wt = tensor_create(2, wsh);
    init_xavier(Wt->data, in_dim, out_dim, rng, 1.0f);
    p->W = var_param(Wt, name ? name : "W");
    int bsh[2] = {1, out_dim};
    p->b = var_param(tensor_zeros(2, bsh), "b");
    L->params = (Var **)calloc(1, 2 * sizeof(Var *));
    L->params[0] = p->W; L->params[1] = p->b; L->nparams = 2;
    L->type = "linear"; L->forward = linear_fwd; L->free_fn = linear_free; L->priv = p;
    return L;
}

/* ---------------- KAN（Kolmogorov-Arnold 样条边） ----------------
 * 传统线性层 y=W·x+b 用固定线性 + 激活；KAN 把「边」本身换成可学习函数：
 *   y[o] = Σ_i φ_{i→o}(x[i])，φ 由 G+k 个 B-spline 基加权求和逼近（系数 W）。
 * 另叠加 silu 基路径（x·σ(x)·Wb）稳定训练，与 KAN 原论文一致。 */
typedef struct {
    int in, out, G, k, ng, nb;
    float rmin, rmax;
    float *grid;     /* [in*ng] knot 网格（所有输入共享范围） */
    Var *W;          /* 样条系数 [out,in,nb] */
    Var *Wb;         /* 基路径权重 [in,out] */
} KanPriv;

static Var *kan_fwd(Layer *L, Var *x) {
    KanPriv *p = (KanPriv *)L->priv;
    Var *spline = q_kan(x, p->W, p->G, p->k, p->grid, p->ng);
    /* 基路径：silu(x)=x·σ(x) 经线性投影，残差叠加 */
    Var *silu = q_mul(x, q_sigmoid(x));
    Var *base = q_matmul(silu, p->Wb);     /* [N,in]@[in,out] -> [N,out] */
    return q_add(spline, base);
}

static void kan_free(Layer *L) {
    KanPriv *p = (KanPriv *)L->priv;
    free(p->grid); free(p); free(L->params); free(L);
}

Layer *kan_layer_new(int in, int out, int G, int k, float rmin, float rmax, RNG *rng) {
    if (in < 1 || out < 1 || G < 1 || k < 1 || rmax <= rmin) return NULL; /* 参数校验 */
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    KanPriv *p = (KanPriv *)calloc(1, sizeof(KanPriv));
    p->in = in; p->out = out; p->G = G; p->k = k; p->rmin = rmin; p->rmax = rmax;
    p->nb = G + k;
    p->ng = G + 2 * k + 1;
    /* knot 网格：arange(-k, G+k) 步长 h=(rmax-rmin)/G，平移到 [rmin,rmax] 区间外扩 k 格 */
    float h = (rmax - rmin) / (float)G;
    p->grid = (float *)calloc(1, sizeof(float) * (size_t)p->ng * in);
    for (int i = 0; i < in; i++)
        for (int j = 0; j < p->ng; j++)
            p->grid[(size_t)i * p->ng + j] = rmin + (j - k) * h;
    /* 样条系数：小随机初始化（量级 ~1/G，仿 efficient-kan），范围对称 */
    int wsh[3] = {out, in, p->nb};
    Tensor *Wt = tensor_create(3, wsh);
    for (int i = 0; i < Wt->size; i++) Wt->data[i] = rng_uniform_range(rng, -1.0f, 1.0f) / (float)G;
    p->W = var_param(Wt, "Wkan");
    /* 基路径权重：极小随机，避免淹没样条 */
    int bsh[2] = {in, out};
    Tensor *Bt = tensor_create(2, bsh);
    for (int i = 0; i < Bt->size; i++) Bt->data[i] = rng_uniform_range(rng, -1e-3f, 1e-3f);
    p->Wb = var_param(Bt, "Wbase");
    L->params = (Var **)calloc(1, 2 * sizeof(Var *));
    L->params[0] = p->W; L->params[1] = p->Wb; L->nparams = 2;
    L->type = "kan"; L->forward = kan_fwd; L->free_fn = kan_free; L->priv = p;
    return L;
}

/* ---------------- Dropout ---------------- */
typedef struct { float p; RNG rng; } DropoutPriv;
static Var *dropout_fwd(Layer *L, Var *x) {
    DropoutPriv *p = (DropoutPriv *)L->priv;
    return q_dropout(x, p->p, L->training, &p->rng);
}
static void dropout_free(Layer *L) { free(L->priv); free(L->params); free(L); }

Layer *dropout_new(float p) {
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    DropoutPriv *pp = (DropoutPriv *)calloc(1, sizeof(DropoutPriv));
    pp->p = p; pp->rng = rng_create(0x9E3779B9u);
    L->params = NULL; L->nparams = 0;
    L->type = "dropout"; L->forward = dropout_fwd; L->free_fn = dropout_free; L->priv = pp;
    return L;
}

/* ---------------- BatchNorm1d ---------------- */
typedef struct { Tensor *rm, *rv; float momentum, eps; } BnPriv;
static Var *bn_fwd(Layer *L, Var *x) {
    BnPriv *p = (BnPriv *)L->priv;
    return q_batchnorm1d(x, L->params[0], L->params[1], p->rm, p->rv,
                         L->training, p->momentum, p->eps);
}
static void bn_free(Layer *L) { BnPriv *p = (BnPriv *)L->priv;
    tensor_free(p->rm); tensor_free(p->rv); free(p); free(L->params); free(L); }

Layer *batchnorm1d_new(int C, float momentum, float eps) {
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    BnPriv *p = (BnPriv *)calloc(1, sizeof(BnPriv));
    p->rm = tensor_zeros(1, (int[1]){C});
    p->rv = tensor_ones(1, (int[1]){C});
    p->momentum = momentum; p->eps = eps;
    L->params = (Var **)calloc(1, 2 * sizeof(Var *));
    L->params[0] = var_param(tensor_ones(1, (int[1]){C}), "gamma");
    L->params[1] = var_param(tensor_zeros(1, (int[1]){C}), "beta");
    L->nparams = 2;
    L->type = "batchnorm1d"; L->forward = bn_fwd; L->free_fn = bn_free; L->priv = p;
    return L;
}

/* ---------------- Conv1d (causal) ---------------- */
typedef struct { int kernel; } ConvPriv;
static Var *conv_fwd(Layer *L, Var *x) {
    ConvPriv *p = (ConvPriv *)L->priv;
    return q_conv1d_causal(x, L->params[0], L->params[1], p->kernel);
}
static void conv_free(Layer *L) { free(L->priv); free(L->params); free(L); }

Layer *conv1d_causal_new(int in_ch, int out_ch, int kernel, RNG *rng) {
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    ConvPriv *p = (ConvPriv *)calloc(1, sizeof(ConvPriv));
    p->kernel = kernel;
    int wsh[2] = {in_ch * kernel, out_ch};
    Tensor *Wt = tensor_create(2, wsh);
    init_xavier(Wt->data, in_ch * kernel, out_ch, rng, 1.0f);
    L->params = (Var **)calloc(1, 2 * sizeof(Var *));
    L->params[0] = var_param(Wt, "W");
    L->params[1] = var_param(tensor_zeros(1, (int[1]){out_ch}), "b");
    L->nparams = 2;
    L->type = "conv1d"; L->forward = conv_fwd; L->free_fn = conv_free; L->priv = p;
    return L;
}

/* ---------------- Conv2d (valid) ---------------- */
typedef struct { int kH, kW; } Conv2DPriv;
static Var *conv2d_fwd(Layer *L, Var *x) {
    Conv2DPriv *p = (Conv2DPriv *)L->priv;
    return q_conv2d(x, L->params[0], L->params[1], p->kH, p->kW);
}
Layer *conv2d_new(int in_ch, int out_ch, int kH, int kW, RNG *rng) {
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    Conv2DPriv *p = (Conv2DPriv *)calloc(1, sizeof(Conv2DPriv));
    p->kH = kH; p->kW = kW;
    int wsh[4] = {out_ch, in_ch, kH, kW};
    Tensor *Wt = tensor_create(4, wsh);
    init_xavier(Wt->data, in_ch * kH * kW, out_ch, rng, 1.0f);
    L->params = (Var **)calloc(1, 2 * sizeof(Var *));
    L->params[0] = var_param(Wt, "W");
    L->params[1] = var_param(tensor_zeros(1, (int[1]){out_ch}), "b");
    L->nparams = 2;
    L->type = "conv2d"; L->forward = conv2d_fwd; L->free_fn = conv_free; L->priv = p;
    return L;
}

/* ---------------- LSTM ---------------- */
typedef struct { int H; } LstmPriv;
/* 单步：输入 x_t[N,F] 与隐状态 h[N,H],c[N,H] -> 新 h,c */
static void lstm_step(Var *x_t, Var *h, Var *c, Layer *L, Var **ph, Var **pc) {
    LstmPriv *p = (LstmPriv *)L->priv;
    int H = p->H;
    /* concat([x_t, h], dim=1) -> [N, F+H] */
    Var *list[2] = {x_t, h};
    Var *cat = q_concat(list, 2, 1);
    Var *gates = q_add(q_matmul(cat, L->params[0]), L->params[1]);  /* [N,4H] */
    int Hn = H;
    Var *gi = q_slice(gates, 1, 0, Hn);
    Var *gf = q_slice(gates, 1, Hn, Hn);
    Var *gg = q_slice(gates, 1, 2 * Hn, Hn);
    Var *go = q_slice(gates, 1, 3 * Hn, Hn);
    Var *i = q_sigmoid(gi), *f = q_sigmoid(gf), *gt = q_tanh(gg), *o = q_sigmoid(go);
    Var *c_new = q_add(q_mul(f, c), q_mul(i, gt));
    Var *h_new = q_mul(o, q_tanh(c_new));
    *ph = h_new; *pc = c_new;
}
Var *lstm_fwd(Layer *L, Var *x) {
    LstmPriv *p = (LstmPriv *)L->priv;
    int N = x->data->shape[0], T = x->data->shape[1], F = x->data->shape[2], H = p->H;
    Var *h = var_const(tensor_zeros(2, (int[2]){N, H}));
    Var *c = var_const(tensor_zeros(2, (int[2]){N, H}));
    Var **parts = (Var **)calloc(1, sizeof(Var *) * T);
    int rsh[3] = {N, 1, H};
    for (int t = 0; t < T; t++) {
        Var *x_t = q_reshape(q_slice(x, 1, t, 1), 2, (int[2]){N, F});
        Var *h_new, *c_new;
        lstm_step(x_t, h, c, L, &h_new, &c_new);
        h = h_new; c = c_new;
        parts[t] = q_reshape(h, 3, rsh);   /* [N,1,H] */
    }
    Var *out = q_concat(parts, T, 1);       /* [N,T,H] */
    free(parts);
    return out;
}
static void lstm_free(Layer *L) { free(L->priv); free(L->params); free(L); }

Layer *lstm_new(int input_dim, int hidden_dim, RNG *rng) {
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    LstmPriv *p = (LstmPriv *)calloc(1, sizeof(LstmPriv));
    p->H = hidden_dim;
    int wsh[2] = {input_dim + hidden_dim, 4 * hidden_dim};
    Tensor *Wt = tensor_create(2, wsh);
    init_xavier(Wt->data, input_dim + hidden_dim, 4 * hidden_dim, rng, 1.0f);
    L->params = (Var **)calloc(1, 2 * sizeof(Var *));
    L->params[0] = var_param(Wt, "W");
    L->params[1] = var_param(tensor_zeros(2, (int[2]){1, 4 * hidden_dim}), "b");
    L->nparams = 2;
    L->type = "lstm"; L->forward = lstm_fwd; L->free_fn = lstm_free; L->priv = p;
    return L;
}

/* ---------------- 激活层（无参数） ---------------- */
typedef struct { int kind; } ActPriv;   /* 0=relu 1=tanh 2=sigmoid 3=mish 4=hardswish */
static Var *act_fwd(Layer *L, Var *x) {
    ActPriv *p = (ActPriv *)L->priv;
    if (p->kind == 0) return q_relu(x);
    if (p->kind == 1) return q_tanh(x);
    if (p->kind == 2) return q_sigmoid(x);
    if (p->kind == 3) {
        /* Mish（2019）：x·tanh(softplus(x))；softplus 稳定式 max(x,0)+log1p(exp(−|x|)) */
        Var *sp = q_add(q_maximum(x, q_mul_scalar(x, 0.0f)),
                        q_log(q_add_scalar(q_exp(q_neg(q_abs(x))), 1.0f)));
        return q_mul(x, q_tanh(sp));
    }
    /* HardSwish（MobileNetV3）：x·min(ReLU(x+3),6)/6；min(u,6)=6−ReLU(6−u) */
    Var *a = q_relu(q_add_scalar(x, 3.0f));
    Var *mn = q_add_scalar(q_neg(q_relu(q_add_scalar(q_neg(a), 6.0f))), 6.0f);
    return q_mul_scalar(q_mul(x, mn), 1.0f / 6.0f);
}
/* R146-R153: 新激活层前向（复用 q_ops 新算子） */
static Var *act_fwd_ex(Layer *L, Var *x) {
    ActPriv *p = (ActPriv *)L->priv;
    switch (p->kind) {
        case 5: return q_silu(x);
        case 6: return q_gelu(x);
        case 7: return q_leaky_relu(x, 0.01f);
        case 8: return q_elu(x, 1.0f);
        case 9: return q_softplus(x);
        case 10: return q_selu(x);
        case 11: return q_hard_sigmoid(x);
        case 12: return q_softsign(x);
        default: return q_relu(x);
    }
}
static void act_free(Layer *L) { free(L->priv); free(L->params); free(L); }
static Layer *act_make(int kind, const char *type) {
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    ActPriv *p = (ActPriv *)calloc(1, sizeof(ActPriv));
    p->kind = kind;
    L->params = NULL; L->nparams = 0;
    L->type = type;
    L->forward = (kind >= 5) ? act_fwd_ex : act_fwd;
    L->free_fn = act_free; L->priv = p;
    return L;
}
Layer *act_relu_new(void)     { return act_make(0, "relu"); }
Layer *act_tanh_new(void)     { return act_make(1, "tanh"); }
Layer *act_sigmoid_new(void)  { return act_make(2, "sigmoid"); }
Layer *act_mish_new(void)     { return act_make(3, "mish"); }
Layer *act_hardswish_new(void){ return act_make(4, "hardswish"); }
Layer *act_silu_new(void)     { return act_make(5, "silu"); }
Layer *act_gelu_new(void)     { return act_make(6, "gelu"); }
Layer *act_leaky_relu_new(void){ return act_make(7, "leaky_relu"); }
Layer *act_elu_new(void)      { return act_make(8, "elu"); }
Layer *act_softplus_new(void) { return act_make(9, "softplus"); }
Layer *act_selu_new(void)     { return act_make(10, "selu"); }
Layer *act_hard_sigmoid_new(void){ return act_make(11, "hard_sigmoid"); }
Layer *act_softsign_new(void) { return act_make(12, "softsign"); }

/* ============================================================
 * 现代注意力与序列层（全部由已对拍的原子算子组合而成）
 * ============================================================ */

/* ---------------- RoPE（Rotary Position Embedding） ----------------
 * 作用于 x[*, T, D]（D 须为偶数），对最后一维成对旋转，位置沿 dim=1。
 * 旋转表（cos/sin）由位置索引与频率 base 决定，不可学习 → 用 var_const 构造，
 * 不带入梯度（RoPE 是正交线性变换，反向即其转置，由原子算子自动给出）。 */
Var *q_rope(const Var *x, float base) {
    int T = x->data->shape[1];
    int D = x->data->shape[2];
    int half = D / 2;
    float *theta = (float *)calloc(1, sizeof(float) * (size_t)half);
    for (int i = 0; i < half; i++) theta[i] = powf(base, -2.0f * i / D);
    Tensor *ct = tensor_create(2, (int[2]){T, half});
    Tensor *st = tensor_create(2, (int[2]){T, half});
    for (int m = 0; m < T; m++)
        for (int i = 0; i < half; i++) {
            float ang = m * theta[i];
            ct->data[m * half + i] = cosf(ang);
            st->data[m * half + i] = sinf(ang);
        }
    Var *cv = var_const(ct), *sv = var_const(st);
    Var *x1 = q_slice(x, 2, 0, half);
    Var *x2 = q_slice(x, 2, half, half);
    Var *rot1 = q_sub(q_mul(x1, cv), q_mul(x2, sv));   /* 前半 = x1·cos - x2·sin */
    Var *rot2 = q_add(q_mul(x2, cv), q_mul(x1, sv));   /* 后半 = x2·cos + x1·sin */
    free(theta);
    return q_concat((Var *[]){rot1, rot2}, 2, 2);
}

/* 把 [B,H,T,d] 视为 [B*H,T,d] 后施加 RoPE，再还原（逐头旋转，位置沿 T）。 */
static Var *rope_bht(Var *x, int B, int H, int T, int d, float base) {
    Var *xf = q_reshape(x, 3, (int[3]){B * H, T, d});
    Var *xfr = q_rope(xf, base);
    return q_reshape(xfr, 4, (int[4]){B, H, T, d});
}

/* ---------------- Dynamic Tanh（2024，深度 Transformer 稳定性） ----------------
 * y = α ⊙ tanh(x·β)：α 逐通道可学习（[1,D]，初值 1），β 标量可学习（初值 1）。
 * 大幅压低深层 Transformer 激活峰值，允许更高的学习率/更稳的训练。 */
typedef struct { int D; Var *alpha, *beta; } DytanPriv;
static Var *dytan_fwd(Layer *L, Var *x) {
    DytanPriv *p = (DytanPriv *)L->priv;
    Var *t = q_tanh(q_mul(x, p->beta));   /* β [1] 广播 */
    return q_mul(t, p->alpha);            /* α [1,D] 广播 */
}
static void dytan_free(Layer *L) { free(L->priv); free(L->params); free(L); }
Layer *dytan_new(int D) {
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    DytanPriv *p = (DytanPriv *)calloc(1, sizeof(DytanPriv));
    p->D = D;
    p->alpha = var_param(tensor_ones(2, (int[2]){1, D}), "dytan_a");
    p->beta  = var_param(tensor_ones(1, (int[1]){1}), "dytan_b");
    L->params = (Var **)calloc(1, 2 * sizeof(Var *));
    L->params[0] = p->alpha; L->params[1] = p->beta; L->nparams = 2;
    L->type = "dytan"; L->forward = dytan_fwd; L->free_fn = dytan_free; L->priv = p;
    return L;
}

/* ---------------- Multi-Head Attention ----------------
 * 输入 x[B,T,D]；线性投影→(可选 RoPE)→分头转置为 [B,H,T,d]→FlashAttention→
 * 合并头→输出投影。causal=1 时启用因果掩码（仅看历史）。 */
typedef struct {
    int H, d, D, use_rope, causal, qk_norm; float base, scale;
    Var *Wq, *Wk, *Wv, *Wo;
    Var *gq, *gk;       /* QK-Norm：Q/K 每头 RMSNorm 的可学习 gamma（[d]） */
} MhaPriv;

static Var *mha_fwd(Layer *L, Var *x) {
    MhaPriv *p = (MhaPriv *)L->priv;
    /* 兼容 Trainer 扁平 2D 输入 [B, T*D]：内部还原为 [B,T,D]（同 GLA 处理） */
    if (x->data->ndim == 2) x = q_reshape(x, 3, (int[3]){x->data->shape[0], x->data->shape[1] / p->D, p->D});
    int B = x->data->shape[0], T = x->data->shape[1], D = p->D, H = p->H, d = p->d;
    Var *x2 = q_reshape(x, 2, (int[2]){B * T, D});
    Var *Q = q_reshape(q_matmul(x2, p->Wq), 3, (int[3]){B, T, D});
    Var *K = q_reshape(q_matmul(x2, p->Wk), 3, (int[3]){B, T, D});
    Var *V = q_reshape(q_matmul(x2, p->Wv), 3, (int[3]){B, T, D});
    /* 先分头转置为 [B,H,T,d] 再施加 RoPE：rope_bht 期望 [B,H,T,d] 布局
     * （reshape [B*H,T,d] 才正确分解）。旧实现把 [B,T,D] 直接 reshape 成
     * [B*H,T,d]，会把 T 与 H 维打乱——该路径此前从未被 use_rope=1 测试覆盖，
     * 由 GQA(G==H)≡MHA 一致性测试（R59）暴露。 */
    int r1[4] = {B, T, H, d};
    int perm[4] = {0, 2, 1, 3};                 /* [B,T,H,d] → [B,H,T,d] */
    Var *Qh = q_transpose(q_reshape(Q, 4, r1), perm);
    Var *Kh = q_transpose(q_reshape(K, 4, r1), perm);
    Var *Vh = q_transpose(q_reshape(V, 4, r1), perm);
    if (p->use_rope) {
        Qh = rope_bht(Qh, B, H, T, d, p->base);
        Kh = rope_bht(Kh, B, H, T, d, p->base);
    }
    /* QK-Norm（LLaMA 3 风格）：softmax 前对 Q/K 逐头 RMSNorm，稳定深网注意力 logits */
    if (p->qk_norm) {
        Qh = q_rmsnorm(Qh, p->gq, d, 1e-5f);
        Kh = q_rmsnorm(Kh, p->gk, d, 1e-5f);
    }
    Var *ctx = q_flash_attn(Qh, Kh, Vh, p->scale, p->causal);   /* [B,H,T,d] */
    int iperm[4] = {0, 2, 1, 3};                /* 还原 [B,T,D] */
    Var *ctx2 = q_reshape(q_transpose(ctx, iperm), 3, (int[3]){B, T, D});
    Var *out = q_reshape(q_matmul(q_reshape(ctx2, 2, (int[2]){B * T, D}), p->Wo),
                         3, (int[3]){B, T, D});
    return out;
}
static void mha_free(Layer *L) { free(L->priv); free(L->params); free(L); }
static Layer *mha_make(int D, int H, RNG *rng, int use_rope, float base, int causal, int qk_norm);

Layer *mha_new(int D, int H, RNG *rng, int use_rope, float base, int causal) {
    return mha_make(D, H, rng, use_rope, base, causal, 0);
}
/* QK-Norm 变体（LLaMA 3 风格：Q/K 逐头 RMSNorm 后再进注意力） */
Layer *mha_new_norm(int D, int H, RNG *rng, int use_rope, float base, int causal) {
    return mha_make(D, H, rng, use_rope, base, causal, 1);
}

static Layer *mha_make(int D, int H, RNG *rng, int use_rope, float base, int causal, int qk_norm) {
    /* C84（qgate6:mha-h0，ASan SIGFPE）：D/H 未校验 ⇒ `D / H` 整数除零、D<=0 时
     *   tensor_create 返回 NULL 又被 var_param 解引用。同文件 gqa_new 已有守卫，同口径。 */
    if (D < 1 || H < 1 || D % H != 0) {
        fprintf(stderr, "quanta[ERROR]: mha 需要 D>=1、H>=1 且 H 整除 D（D=%d H=%d）\n", D, H);
        return NULL;
    }
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    MhaPriv *p = (MhaPriv *)calloc(1, sizeof(MhaPriv));
    p->H = H; p->d = D / H; p->D = D; p->use_rope = use_rope; p->base = base;
    p->causal = causal; p->qk_norm = qk_norm; p->scale = 1.0f / sqrtf((float)p->d);
    int wsh[2] = {D, D};
    p->Wq = var_param(tensor_create(2, wsh), "Wq"); init_xavier(p->Wq->data->data, D, D, rng, 1.0f);
    p->Wk = var_param(tensor_create(2, wsh), "Wk"); init_xavier(p->Wk->data->data, D, D, rng, 1.0f);
    p->Wv = var_param(tensor_create(2, wsh), "Wv"); init_xavier(p->Wv->data->data, D, D, rng, 1.0f);
    p->Wo = var_param(tensor_create(2, wsh), "Wo"); init_xavier(p->Wo->data->data, D, D, rng, 1.0f);
    int np = 4;
    if (qk_norm) {
        p->gq = var_param(tensor_ones(1, (int[1]){p->d}), "gq");
        p->gk = var_param(tensor_ones(1, (int[1]){p->d}), "gk");
        np = 6;
    }
    L->params = (Var **)calloc(1, np * sizeof(Var *));
    L->params[0] = p->Wq; L->params[1] = p->Wk; L->params[2] = p->Wv; L->params[3] = p->Wo;
    if (qk_norm) { L->params[4] = p->gq; L->params[5] = p->gk; }
    L->nparams = np;
    L->type = "mha"; L->forward = mha_fwd; L->free_fn = mha_free; L->priv = p;
    return L;
}

/* ---------------- Grouped-Query Attention (GQA) ----------------
 * MHA 的 KV 压缩变体（LLaMA2/3 采用）：H 个 query 头共享 G 组 K/V（G|H）。
 * 参数量与 KV 缓存降为 MHA 的 G/H，质量损失小；flash_attn 前把 K/V 组广播回 H 头。
 * 输入 x[B,T,D]；Wq[D,D]，Wk/Wv[D,G*d]，Wo[D,D]。 */
typedef struct {
    int H, G, d, D, use_rope, causal, qk_norm; float base, scale;
    Var *Wq, *Wk, *Wv, *Wo;
    Var *gq, *gk;       /* QK-Norm：Q/K 每头 RMSNorm 的可学习 gamma（[d]）；稳定深网注意力 logits */
} GqaPriv;

/* 把 [B,G,T,d] 的每组复制 q_per_g=H/G 份 → [B,H,T,d]（组 g → 头 [g·q, (g+1)·q)） */
static Var *group_repeat(Var *KV, int H, int G, int q_per_g) {
    Var **parts = (Var **)calloc(1, sizeof(Var *) * H);
    int k = 0;
    for (int g = 0; g < G; g++)
        for (int r = 0; r < q_per_g; r++)
            parts[k++] = q_slice(KV, 1, g, 1);      /* [B,1,T,d] */
    Var *out = q_concat(parts, H, 1);               /* [B,H,T,d] */
    free(parts);
    return out;
}

static Var *gqa_fwd(Layer *L, Var *x) {
    GqaPriv *p = (GqaPriv *)L->priv;
    /* 兼容 Trainer 扁平 2D 输入 [B, T*D]：内部还原为 [B,T,D]（同 MHA/GLA） */
    if (x->data->ndim == 2) x = q_reshape(x, 3, (int[3]){x->data->shape[0], x->data->shape[1] / p->D, p->D});
    int B = x->data->shape[0], T = x->data->shape[1], D = p->D, H = p->H, G = p->G, d = p->d;
    int q_per_g = H / G;
    Var *x2 = q_reshape(x, 2, (int[2]){B * T, D});
    Var *Q = q_reshape(q_matmul(x2, p->Wq), 3, (int[3]){B, T, D});
    Var *K = q_reshape(q_matmul(x2, p->Wk), 3, (int[3]){B, T, G * d});
    Var *V = q_reshape(q_matmul(x2, p->Wv), 3, (int[3]){B, T, G * d});
    Var *Qh = q_transpose(q_reshape(Q, 4, (int[4]){B, T, H, d}), (int[4]){0, 2, 1, 3});  /* [B,H,T,d] */
    Var *Kg = q_transpose(q_reshape(K, 4, (int[4]){B, T, G, d}), (int[4]){0, 2, 1, 3});  /* [B,G,T,d] */
    Var *Vg = q_transpose(q_reshape(V, 4, (int[4]){B, T, G, d}), (int[4]){0, 2, 1, 3});
    /* RoPE 施加于正确布局 [B,*,T,d]（reshape [B*H,T,d] 才正确分解） */
    if (p->use_rope) {
        Qh = rope_bht(Qh, B, H, T, d, p->base);
        Kg = rope_bht(Kg, B, G, T, d, p->base);
    }
    Var *Kh = group_repeat(Kg, H, G, q_per_g);      /* [B,H,T,d] */
    Var *Vh = group_repeat(Vg, H, G, q_per_g);
    /* QK-Norm（LLaMA 3 风格）：softmax 前对 Q/K 逐头 RMSNorm，稳定深网注意力 logits，
     * 消除无 norm 时训练偶发发散（数值不稳定，取决于并行归约舍入顺序）。 */
    if (p->qk_norm) {
        Qh = q_rmsnorm(Qh, p->gq, d, 1e-5f);
        Kh = q_rmsnorm(Kh, p->gk, d, 1e-5f);
    }
    Var *ctx = q_flash_attn(Qh, Kh, Vh, p->scale, p->causal);   /* [B,H,T,d] */
    Var *ctx2 = q_reshape(q_transpose(ctx, (int[4]){0, 2, 1, 3}), 3, (int[3]){B, T, D});
    Var *out = q_reshape(q_matmul(q_reshape(ctx2, 2, (int[2]){B * T, D}), p->Wo),
                         3, (int[3]){B, T, D});
    return out;
}
static void gqa_free(Layer *L) { free(L->priv); free(L->params); free(L); }

Layer *gqa_new(int D, int H, int G, RNG *rng, int use_rope, float base, int causal, int qk_norm) {
    if (D < 1 || H < 1 || G < 1 || H % G != 0 || D % H != 0) return NULL;
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    GqaPriv *p = (GqaPriv *)calloc(1, sizeof(GqaPriv));
    p->H = H; p->G = G; p->d = D / H; p->D = D; p->use_rope = use_rope;
    p->base = base; p->causal = causal; p->qk_norm = qk_norm; p->scale = 1.0f / sqrtf((float)p->d);
    int wq[2] = {D, D}, wkv[2] = {D, G * p->d};
    p->Wq = var_param(tensor_create(2, wq), "Wq");  init_xavier(p->Wq->data->data, D, D, rng, 1.0f);
    p->Wk = var_param(tensor_create(2, wkv), "Wk"); init_xavier(p->Wk->data->data, D, G * p->d, rng, 1.0f);
    p->Wv = var_param(tensor_create(2, wkv), "Wv"); init_xavier(p->Wv->data->data, D, G * p->d, rng, 1.0f);
    p->Wo = var_param(tensor_create(2, wq), "Wo");  init_xavier(p->Wo->data->data, D, D, rng, 1.0f);
    int np = 4;
    if (qk_norm) {
        p->gq = var_param(tensor_ones(1, (int[1]){p->d}), "gq");
        p->gk = var_param(tensor_ones(1, (int[1]){p->d}), "gk");
        np = 6;
    } else {
        p->gq = p->gk = NULL;
    }
    L->params = (Var **)calloc(1, np * sizeof(Var *));
    L->params[0] = p->Wq; L->params[1] = p->Wk; L->params[2] = p->Wv; L->params[3] = p->Wo;
    if (qk_norm) { L->params[4] = p->gq; L->params[5] = p->gk; }
    L->nparams = np;
    L->type = "gqa"; L->forward = gqa_fwd; L->free_fn = gqa_free; L->priv = p;
    return L;
}

/* QK-Norm 变体（LLaMA 3 风格：Q/K 逐头 RMSNorm 后再进注意力），稳定深网训练 */
Layer *gqa_new_norm(int D, int H, int G, RNG *rng, int use_rope, float base, int causal) {
    return gqa_new(D, H, G, rng, use_rope, base, causal, 1);
}

/* ---------------- SwiGLU FFN ----------------
 * y = (x·W_up ⊙ σ(x·W_gate))·W_down；无偏置，d_ff 通常 = 8/3·D。 */
typedef struct { int D, dff; Var *W_up, *W_gate, *W_down; } SwigluPriv;
static Var *swiglu_fwd(Layer *L, Var *x) {
    SwigluPriv *p = (SwigluPriv *)L->priv;
    int D = p->D;
    /* 2D 输入 [B,D] 视为 T=1（Python 直接暴露时），输出 [B,D]；
     * 3D 输入 [B,T,D] 为序列语义（transformer_block 内部路径）。 */
    if (x->data->ndim == 2) {
        Var *a = q_matmul(x, p->W_up);          /* [B, dff] */
        Var *g = q_matmul(x, p->W_gate);        /* [B, dff] */
        Var *h = q_mul(a, q_sigmoid(g));        /* 门控 */
        return q_matmul(h, p->W_down);          /* [B, D] */
    }
    int B = x->data->shape[0], T = x->data->shape[1];
    Var *x2 = q_reshape(x, 2, (int[2]){B * T, D});
    Var *a = q_matmul(x2, p->W_up);          /* [B*T, dff] */
    Var *g = q_matmul(x2, p->W_gate);        /* [B*T, dff] */
    Var *h = q_mul(a, q_sigmoid(g));         /* 门控 */
    Var *out = q_matmul(h, p->W_down);       /* [B*T, D] */
    return q_reshape(out, 3, (int[3]){B, T, D});
}
static void swiglu_free(Layer *L) { free(L->priv); free(L->params); free(L); }

Layer *swiglu_ffn_new(int D, int dff, RNG *rng) {
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    SwigluPriv *p = (SwigluPriv *)calloc(1, sizeof(SwigluPriv));
    p->D = D; p->dff = dff;
    int wu[2] = {D, dff}, wd[2] = {dff, D};
    p->W_up   = var_param(tensor_create(2, wu), "W_up");   init_xavier(p->W_up->data->data, D, dff, rng, 1.0f);
    p->W_gate = var_param(tensor_create(2, wu), "W_gate"); init_xavier(p->W_gate->data->data, D, dff, rng, 1.0f);
    p->W_down = var_param(tensor_create(2, wd), "W_down"); init_xavier(p->W_down->data->data, dff, D, rng, 1.0f);
    L->params = (Var **)calloc(1, 3 * sizeof(Var *));
    L->params[0] = p->W_up; L->params[1] = p->W_gate; L->params[2] = p->W_down;
    L->nparams = 3;
    L->type = "swiglu"; L->forward = swiglu_fwd; L->free_fn = swiglu_free; L->priv = p;
    return L;
}

/* ---------------- Transformer Block（Pre-Norm） ----------------
 * y = x + Attn(LN1(x));  y = y + FFN(LN2(y))；LN 自带可学习 gamma/beta。 */
typedef struct { int D; Layer *attn, *ffn; Var *g1, *b1, *g2, *b2; } TransPriv;
static Var *trans_fwd(Layer *L, Var *x) {
    TransPriv *p = (TransPriv *)L->priv;
    /* 兼容 Trainer 扁平 2D 输入 [B,T*D]：内部还原为 [B,T,D]，全程保持 3D
     * （与 mha/gla/gqa 一致，使下游 pool_mean 可消费）。 */
    if (x->data->ndim == 2) x = q_reshape(x, 3, (int[3]){x->data->shape[0], x->data->shape[1] / p->D, p->D});
    Var *h = q_add(x, p->attn->forward(p->attn, q_layernorm(x, p->g1, p->b1, p->D, 1e-5f)));
    Var *o = q_add(h, p->ffn->forward(p->ffn, q_layernorm(h, p->g2, p->b2, p->D, 1e-5f)));
    return o;
}
static void trans_free(Layer *L) {
    TransPriv *p = (TransPriv *)L->priv;
    p->attn->free_fn(p->attn); p->ffn->free_fn(p->ffn);
    free(p); free(L->params); free(L);
}
static Layer *transformer_block_new_impl(int D, int H, int dff, RNG *rng, int use_rope, float base, int causal, int qk_norm) {
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    TransPriv *p = (TransPriv *)calloc(1, sizeof(TransPriv));
    p->D = D;
    p->attn = qk_norm ? mha_new_norm(D, H, rng, use_rope, base, causal)
                      : mha_new(D, H, rng, use_rope, base, causal);
    p->ffn  = swiglu_ffn_new(D, dff, rng);
    p->g1 = var_param(tensor_ones(1,  (int[1]){D}), "ln1_g");
    p->b1 = var_param(tensor_zeros(1, (int[1]){D}), "ln1_b");
    p->g2 = var_param(tensor_ones(1,  (int[1]){D}), "ln2_g");
    p->b2 = var_param(tensor_zeros(1, (int[1]){D}), "ln2_b");
    int np = 4 + p->attn->nparams + p->ffn->nparams;
    L->params = (Var **)calloc(1, sizeof(Var *) * np);
    L->params[0] = p->g1; L->params[1] = p->b1; L->params[2] = p->g2; L->params[3] = p->b2;
    int k = 4;
    for (int i = 0; i < p->attn->nparams; i++)
        L->params[k++] = p->attn->params[i];
    for (int i = 0; i < p->ffn->nparams;  i++)
        L->params[k++] = p->ffn->params[i];
    L->nparams = np;
    L->type = "transformer_block"; L->forward = trans_fwd; L->free_fn = trans_free; L->priv = p;
    return L;
}
Layer *transformer_block_new(int D, int H, int dff, RNG *rng, int use_rope, float base, int causal) {
    return transformer_block_new_impl(D, H, dff, rng, use_rope, base, causal, 0);
}
/* +QK-Norm（注意力内部 Q/K 逐头 RMSNorm，稳定训练，对齐 MHA/GQA-norm） */
Layer *transformer_block_new_norm(int D, int H, int dff, RNG *rng, int use_rope, float base, int causal) {
    return transformer_block_new_impl(D, H, dff, rng, use_rope, base, causal, 1);
}

/* ---------------- Gated Linear Attention (GLA, 2024) ----------------
 * Yang et al. "Gated Linear Attention Transformers with Hardware-Efficient
 * Training" 的教学版递归实现（线性注意力 + 数据相关门控衰减，复杂度 O(T·H²)）：
 *   q_t = x_t·Wq, k_t = x_t·Wk, v_t = x_t·Wv, g_t = σ(x_t·Wg)
 *   S_t = diag(g_t)·S_{t-1} + k_t⊗v_t       状态 [N,H,H] 递归
 *   r_t = diag(g_t)·r_{t-1} + k_t           row-sum 归一化
 *   o_t = (q_t·S_t) / (q_t·r_t + eps)
 * 纯组合算子（define-by-run）实现，T 步递归建图。 */
typedef struct { int F, H; Var *Wq, *Wk, *Wv, *Wg, *beta; } GlaPriv;
static Var *gla_fwd(Layer *L, Var *x) {
    GlaPriv *p = (GlaPriv *)L->priv;
    /* 接受扁平 2D 序列输入 [N, T*F]（Trainer 默认喂法），内部还原为 [N,T,F]；
     * 直接 3D 输入（如 test_layers 手工建图）路径不变。 */
    if (x->data->ndim == 2) {
        int T = x->data->shape[1] / p->F;
        x = q_reshape(x, 3, (int[3]){x->data->shape[0], T, p->F});
    }
    int N = x->data->shape[0], T = x->data->shape[1], F = x->data->shape[2], H = p->H;
    Var *S = var_const(tensor_zeros(3, (int[3]){N, H, H}));
    Var **parts = (Var **)calloc(1, sizeof(Var *) * T);
    int rsh3[3] = {N, 1, H};
    int ax1[1] = {1};
    for (int t = 0; t < T; t++) {
        Var *x_t = q_reshape(q_slice(x, 1, t, 1), 2, (int[2]){N, F});
        /* q 预缩放 1/√H：与标准注意力 1/√d 同一动机，见下方 R202 稳定性说明 */
        Var *q_t = q_div_scalar(q_matmul(x_t, p->Wq), sqrtf((float)H));  /* [N,H] */
        Var *k_t = q_matmul(x_t, p->Wk);
        Var *v_t = q_matmul(x_t, p->Wv);
        Var *g_logit = q_matmul(x_t, p->Wg);
        Var *g_t  = q_sigmoid(g_logit);            /* 保留门 g   ∈(0,1) */
        Var *gc_t = q_sigmoid(q_neg(g_logit));     /* 写入门 1-g，用恒等式 σ(-z)=1-σ(z) */
        Var *kv = q_mul(q_reshape(k_t, 3, (int[3]){N, H, 1}),
                        q_reshape(v_t, 3, (int[3]){N, 1, H})); /* k⊗v [N,H,H] */
        /* ---- 状态递归（v5 R202 稳定化）----
         * 原式 S_t = g⊙S_{t-1} + k⊗v 是「衰减 + 无界累加」：k⊗v 全额注入，S 的量级随 T
         * 累积增长，与数据相关门控构成正反馈。q·S 又是 q/k/v 三线性投影相乘的三次型，
         * 于是整条轨迹对 1 ulp 级浮点扰动混沌敏感 —— 实测在 GEMM 输出注入 1e-6 相对扰动
         * （数值上完全合法、54872 例对拍全过），best loss 即在 0.031 ↔ 0.277 间非单调跳变。
         * 对浮点累加顺序敏感的层不能作为框架底座。
         *
         * 改为凸组合（门控 EMA，同 GRU/LSTM 的有界形式）：
         *     S_t = g⊙S_{t-1} + (1-g)⊙(k_t⊗v_t)
         * 逐元素看是两点凸组合，故 |S_t| ≤ max(|S_{t-1}|, |k_t⊗v_t|)，归纳得
         *     |S_t| ≤ max_{τ≤t} |k_τ⊗v_τ|          ——「严格有界」，正反馈被切断。
         * 相比 RMSNorm 收口，本式不含任何数据相关除法：qS 在 t=0（S=k⊗v，若 q⊥k 则
         * qS≈0）时 1/rms 会放大梯度达 1/√eps≈316 倍，那是新的奇点；凸组合无此问题。
         * 配合上方 q 的 1/√H 预缩放，三次型量级与标准注意力 1/√d 同阶。 */
        S = q_add(q_mul(q_reshape(g_t,  3, (int[3]){N, H, 1}), S),
                  q_mul(q_reshape(gc_t, 3, (int[3]){N, H, 1}), kv));
        Var *qS = q_sum(q_mul(q_reshape(q_t, 3, (int[3]){N, H, 1}), S), ax1, 1);             /* [N,H] */
        /* 可学逐通道增益 γ[H]（广播到 [N,H]），由头部 Linear 协同学习最终尺度 */
        Var *o_t = q_mul(qS, q_reshape(p->beta, 2, (int[2]){1, H}));  /* [N,H] */
        parts[t] = q_reshape(o_t, 3, rsh3);
    }
    Var *out = q_concat(parts, T, 1);                          /* [N,T,H] */
    free(parts);
    return out;
}
/* ---------------- 序列均值池化（[N,T,H] -> [N,H] 等） ----------------
 * 在指定轴（默认时间轴）上求均值并消除该轴；序列->标签任务的标准收口。
 * 无参数层；free_fn 释放极简 priv（仅存 axis）。 */
typedef struct { int axis; } PoolPriv;
static Var *pool_mean_fwd(Layer *L, Var *x) {
    PoolPriv *p = (PoolPriv *)L->priv;
    int ax[1] = { p->axis };
    return q_mean(x, ax, 1);
}
static void pool_mean_free(Layer *L) { free(L->priv); free(L->params); free(L); }
Layer *pool_mean_new(int axis) {
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    PoolPriv *p = (PoolPriv *)calloc(1, sizeof(PoolPriv));
    p->axis = axis;
    L->params = NULL; L->nparams = 0;
    L->type = "pool_mean"; L->forward = pool_mean_fwd; L->free_fn = pool_mean_free; L->priv = p;
    return L;
}

/* ---------------- Sequential 容器 ----------------
 * 把若干子层按序链式组合：out = L[n-1](...(L[1](L[0](x))...))。
 * 子层的参数被收集到本容器的 params（同一批 Var 指针，不重复拥有），
 * 故经 model_init 参与训练；free_fn 释放各子层（子层自管其参数数组与结构体），
 * model_free 负责释放参数 Var 本体。 */
typedef struct { int n; Layer **layers; } SeqPriv;
static Var *seq_fwd(Layer *L, Var *x) {
    SeqPriv *p = (SeqPriv *)L->priv;
    Var *o = x;
    for (int i = 0; i < p->n; i++) o = p->layers[i]->forward(p->layers[i], o);
    return o;
}
static void seq_free(Layer *L) {
    SeqPriv *p = (SeqPriv *)L->priv;
    for (int i = 0; i < p->n; i++) p->layers[i]->free_fn(p->layers[i]);
    free(p->layers); free(p); free(L->params); free(L);
}
Layer *sequential_new(Layer **layers, int n) {
    if (n < 1) return NULL;
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    SeqPriv *p = (SeqPriv *)calloc(1, sizeof(SeqPriv));
    p->n = n;
    p->layers = (Layer **)calloc(1, sizeof(Layer *) * n);
    for (int i = 0; i < n; i++) p->layers[i] = layers[i];
    int tot = 0; for (int i = 0; i < n; i++) tot += layers[i]->nparams;
    L->params = (Var **)calloc(1, sizeof(Var *) * (tot > 0 ? tot : 1));
    int k = 0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < layers[i]->nparams; j++)
            L->params[k++] = layers[i]->params[j];
    L->nparams = tot;
    L->type = "sequential"; L->forward = seq_fwd; L->free_fn = seq_free; L->priv = p;
    return L;
}
static void gla_free(Layer *L) { free(L->priv); free(L->params); free(L); }
Layer *gla_new(int input_dim, int hidden_dim, RNG *rng) {
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    GlaPriv *p = (GlaPriv *)calloc(1, sizeof(GlaPriv));
    p->F = input_dim; p->H = hidden_dim;
    int wsh[2] = {input_dim, hidden_dim};
    p->Wq = var_param(tensor_create(2, wsh), "Wq"); init_xavier(p->Wq->data->data, input_dim, hidden_dim, rng, 1.0f);
    p->Wk = var_param(tensor_create(2, wsh), "Wk"); init_xavier(p->Wk->data->data, input_dim, hidden_dim, rng, 1.0f);
    p->Wv = var_param(tensor_create(2, wsh), "Wv"); init_xavier(p->Wv->data->data, input_dim, hidden_dim, rng, 1.0f);
    p->Wg = var_param(tensor_create(2, wsh), "Wg"); init_xavier(p->Wg->data->data, input_dim, hidden_dim, rng, 1.0f);
    /* R202：beta 由 [1] 标量增益升级为 [H] 的 RMSNorm 可学增益 γ，初值全 1。
     * 参数个数不变（仍 5），checkpoint 结构按 shape 自描述，无兼容性断裂。 */
    int bh[1] = {hidden_dim};
    p->beta = var_param(tensor_create(1, bh), "beta");
    for (int i = 0; i < hidden_dim; i++) p->beta->data->data[i] = 1.0f;
    L->params = (Var **)calloc(1, 5 * sizeof(Var *));
    L->params[0] = p->Wq; L->params[1] = p->Wk; L->params[2] = p->Wv; L->params[3] = p->Wg;
    L->params[4] = p->beta;
    L->nparams = 5;
    L->type = "gla"; L->forward = gla_fwd; L->free_fn = gla_free; L->priv = p;
    return L;
}

/* ---------------- MoE（软路由专家混合，教学版） ----------------
 * E 个专家（Linear [F→H]）+ router 门控：w = softmax(x·Wr) [N,E]，
 * out = Σ_e w[:,e]·expert_e(x)。软路由（全专家加权）为硬 top-2 的可微松弛，
 * 保留「不同输入路由到不同专家」的核心思想。 */
typedef struct { int E, F, H; Var **Wexp; Var *Wr; } MoePriv;
static Var *moe_fwd(Layer *L, Var *x) {
    MoePriv *p = (MoePriv *)L->priv;
    int N = x->data->shape[0];
    Var *lg = q_matmul(x, p->Wr);                 /* [N,E] */
    Var *w = q_softmax(lg, 1);                    /* [N,E] */
    Var *acc = NULL;
    for (int e = 0; e < p->E; e++) {
        Var *ei = q_matmul(x, p->Wexp[e]);        /* [N,H] */
        Var *we = q_reshape(q_slice(w, 1, e, 1), 2, (int[2]){N, 1});
        Var *term = q_mul(ei, we);                /* 广播 [N,1] */
        acc = acc ? q_add(acc, term) : term;
    }
    return acc;
}
static void moe_free(Layer *L) {
    MoePriv *p = (MoePriv *)L->priv;
    free(p->Wexp); free(p); free(L->params); free(L);
}
Layer *moe_new(int in_dim, int out_dim, int n_experts, RNG *rng) {
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    MoePriv *p = (MoePriv *)calloc(1, sizeof(MoePriv));
    p->E = n_experts; p->F = in_dim; p->H = out_dim;
    p->Wexp = (Var **)calloc(1, sizeof(Var *) * n_experts);
    int wsh[2] = {in_dim, out_dim};
    int wr[2] = {in_dim, n_experts};
    L->params = (Var **)calloc(1, sizeof(Var *) * (n_experts + 1));
    char nm[32];
    for (int e = 0; e < n_experts; e++) {
        Tensor *t = tensor_create(2, wsh);
        init_xavier(t->data, in_dim, out_dim, rng, 1.0f);
        snprintf(nm, sizeof(nm), "exp%d", e);
        p->Wexp[e] = var_param(t, nm);
        L->params[e] = p->Wexp[e];
    }
    p->Wr = var_param(tensor_create(2, wr), "router");
    init_xavier(p->Wr->data->data, in_dim, n_experts, rng, 1.0f);
    L->params[n_experts] = p->Wr;
    L->nparams = n_experts + 1;
    L->type = "moe"; L->forward = moe_fwd; L->free_fn = moe_free; L->priv = p;
    return L;
}

/* ---------------- GRU ----------------
 * 单步：z,sigmoid(·); r,sigmoid(·); n,tanh(W_n·[x, r⊙h]+b); h=(1−z)⊙n+z⊙h。
 * 输入 [N,T,F] → 输出 [N,T,H]。 */
typedef struct { int H; } GruPriv;
static void gru_step(Var *x_t, Var *h, Layer *L, Var **ph) {
    GruPriv *p = (GruPriv *)L->priv;
    int H = p->H;
    Var *cat = q_concat((Var *[]){x_t, h}, 2, 1);                          /* [N,F+H] */
    Var *zr = q_sigmoid(q_add(q_matmul(cat, L->params[0]), L->params[1])); /* [N,2H] */
    Var *z = q_slice(zr, 1, 0, H);
    Var *r = q_slice(zr, 1, H, H);
    Var *catn = q_concat((Var *[]){x_t, q_mul(r, h)}, 2, 1);               /* [N,F+H] */
    Var *n = q_tanh(q_add(q_matmul(catn, L->params[2]), L->params[3]));    /* [N,H] */
    *ph = q_sub(n, q_mul(z, q_sub(n, h)));                                 /* (1−z)⊙n+z⊙h */
}
static Var *gru_fwd(Layer *L, Var *x) {
    GruPriv *p = (GruPriv *)L->priv;
    int N = x->data->shape[0], T = x->data->shape[1], F = x->data->shape[2], H = p->H;
    Var *h = var_const(tensor_zeros(2, (int[2]){N, H}));
    Var **parts = (Var **)calloc(1, sizeof(Var *) * T);
    int rsh[3] = {N, 1, H};
    for (int t = 0; t < T; t++) {
        Var *x_t = q_reshape(q_slice(x, 1, t, 1), 2, (int[2]){N, F});
        Var *h_new; gru_step(x_t, h, L, &h_new); h = h_new;
        parts[t] = q_reshape(h, 3, rsh);
    }
    Var *out = q_concat(parts, T, 1);   /* [N,T,H] */
    free(parts);
    return out;
}
static void gru_free(Layer *L) { free(L->priv); free(L->params); free(L); }

Layer *gru_new(int input_dim, int hidden_dim, RNG *rng) {
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    GruPriv *p = (GruPriv *)calloc(1, sizeof(GruPriv));
    p->H = hidden_dim;
    int w1[2] = {input_dim + hidden_dim, 2 * hidden_dim};
    int w2[2] = {input_dim + hidden_dim, hidden_dim};
    L->params = (Var **)calloc(1, 4 * sizeof(Var *));
    L->params[0] = var_param(tensor_create(2, w1), "W_zr"); init_xavier(L->params[0]->data->data, input_dim + hidden_dim, 2 * hidden_dim, rng, 1.0f);
    L->params[1] = var_param(tensor_zeros(2, (int[2]){1, 2 * hidden_dim}), "b_zr");
    L->params[2] = var_param(tensor_create(2, w2), "W_n");  init_xavier(L->params[2]->data->data, input_dim + hidden_dim, hidden_dim, rng, 1.0f);
    L->params[3] = var_param(tensor_zeros(2, (int[2]){1, hidden_dim}), "b_n");
    L->nparams = 4;
    L->type = "gru"; L->forward = gru_fwd; L->free_fn = gru_free; L->priv = p;
    return L;
}

/* q_sparsify 的绝对值降序比较器 */
static int q_cmp_abs_desc(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) ? -1 : (x < y) ? 1 : 0;
}

/* 权重稀疏化：保留绝对值 top-k，其余置 0（阈值取第 ⌈keep_ratio·n⌉ 大 |w|）。 */
float q_sparsify(Tensor *t, float keep_ratio) {
    if (!t || keep_ratio <= 0.0f) { if (t) tensor_fill(t, 0.0f); return 0.0f; }
    if (keep_ratio >= 1.0f) return 1.0f;
    int n = t->size, k = (int)(n * keep_ratio);
    if (k < 1) k = 1;
    float *absv = (float *)calloc(1, sizeof(float) * (size_t)n);
    for (int i = 0; i < n; i++) absv[i] = fabsf(t->data[i]);
    qsort(absv, (size_t)n, sizeof(float), q_cmp_abs_desc);
    float thr = absv[k - 1];
    int kept = 0;
    for (int i = 0; i < n; i++) {
        if (fabsf(t->data[i]) >= thr) kept++;
        else t->data[i] = 0.0f;
    }
    free(absv);
    return (float)kept / (float)n;
}

/* ============================================================
 * Model 容器
 * ============================================================ */
void model_init(Model *m) {
    int total = 0;
    for (int i = 0; i < m->nlayers; i++) total += m->layers[i]->nparams;
    m->params = (Var **)calloc(1, sizeof(Var *) * (total > 0 ? total : 1));
    m->nparams = 0;
    for (int i = 0; i < m->nlayers; i++)
        for (int j = 0; j < m->layers[i]->nparams; j++)
            m->params[m->nparams++] = m->layers[i]->params[j];
}
void model_free(Model *m) {
    /* 释放各层参数 Var（权重张量 + 梯度 + 结构体）——此前只释放结构体数组，
     * 权重张量随 model_free 泄漏；逐一定向释放，每个参数唯一出现一次。 */
    for (int i = 0; i < m->nparams; i++) {
        Var *p = m->params[i];
        if (p->data) tensor_free(p->data);
        if (p->grad) tensor_free(p->grad);
        var_free(p);
    }
    for (int i = 0; i < m->nlayers; i++) m->layers[i]->free_fn(m->layers[i]);
    free(m->layers); free(m->params);
    m->layers = NULL; m->params = NULL; m->nlayers = m->nparams = 0;
}
void model_zero_grad(Model *m) {
    for (int i = 0; i < m->nparams; i++)
        if (m->params[i]->grad) tensor_fill(m->params[i]->grad, 0.0f);
}
void model_train(Model *m) { for (int i = 0; i < m->nlayers; i++) m->layers[i]->training = 1; }
void model_eval(Model *m)  { for (int i = 0; i < m->nlayers; i++) m->layers[i]->training = 0; }

Var *model_forward(Model *m, Var *x) {
    Var *y = x;
    for (int i = 0; i < m->nlayers; i++) y = m->layers[i]->forward(m->layers[i], y);
    return y;
}

/* ===================== R161-R170: 金融组合与风控层 ===================== */
typedef struct { int n_assets; float param; } FinancePriv;

static Var *portfolio_softmax_fwd(Layer *L, Var *x) {
    (void)L;
    /* 输入 [N, n_assets] 分数 → softmax 归一化权重 */
    return q_softmax(x, x->data->ndim - 1);
}
static Var *position_clamp_fwd(Layer *L, Var *x) {
    FinancePriv *p = (FinancePriv *)L->priv;
    return q_clamp(x, -p->param, p->param);
}
static Var *risk_parity_fwd(Layer *L, Var *x) {
    (void)L;
    /* 输入 [N, n_assets] 波动率 → 逆波动率归一化权重 */
    Var *inv = q_div_scalar(q_add_scalar(x, 1e-6f), 1.0f); /* 1/(vol+eps) */
    Var *sum = q_sum(inv, (int[1]){inv->data->ndim - 1}, 1);
    return q_div(inv, sum);
}
static Var *stop_loss_fwd(Layer *L, Var *x) {
    /* x 为累计收益 [N, T]，低于 threshold 时后续仓位为 0 */
    FinancePriv *p = (FinancePriv *)L->priv;
    Var *mask = q_where(q_add_scalar(x, -p->param), x, q_mul_scalar(x, 0.0f));
    return mask;
}
static Var *leverage_fwd(Layer *L, Var *x) {
    /* 总杠杆限制：如果 sum(|pos|) > max_leverage，等比例缩放 */
    FinancePriv *p = (FinancePriv *)L->priv;
    Var *abs_pos = q_abs(x);
    Var *total = q_sum(abs_pos, (int[1]){x->data->ndim - 1}, 1);
    /* 缩放因子 = max_leverage / max(total, max_leverage) */
    Var *factor = q_div(q_add_scalar(q_mul_scalar(total, 0.0f), p->param),
                        q_maximum(total, q_add_scalar(q_mul_scalar(total, 0.0f), p->param)));
    return q_mul(x, factor);
}
static Var *drawdown_control_fwd(Layer *L, Var *x) {
    /* x 为权益序列，回撤超限则降仓到 (1 - dd/max_dd) */
    FinancePriv *p = (FinancePriv *)L->priv;
    Var *dd = q_drawdown(x, x->data->ndim - 1);
    Var *scale = q_clamp(q_sub_scalar(q_div(dd, q_add_scalar(q_mul_scalar(dd, 0.0f), p->param)), 1.0f), 0.0f, 1.0f);
    return q_mul(x, scale);
}
static Var *long_short_fwd(Layer *L, Var *x) {
    (void)L;
    /* 多空层：减去均值（零和），正为多头负为空头 */
    Var *mean = q_mean(x, (int[1]){x->data->ndim - 1}, 1);
    return q_sub(x, mean);
}

static void finance_free(Layer *L) { free(L->priv); free(L->params); free(L); }

static Layer *finance_make(const char *type, float param, Var *(*fwd)(Layer *, Var *)) {
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    FinancePriv *p = (FinancePriv *)calloc(1, sizeof(FinancePriv));
    p->param = param;
    L->params = NULL; L->nparams = 0;
    L->type = type; L->forward = fwd; L->free_fn = finance_free; L->priv = p;
    return L;
}

Layer *portfolio_softmax_new(int n_assets) { (void)n_assets; return finance_make("portfolio_softmax", 0, portfolio_softmax_fwd); }
Layer *position_clamp_new(float max_pos) { return finance_make("position_clamp", max_pos, position_clamp_fwd); }
Layer *risk_parity_new(int n_assets) { (void)n_assets; return finance_make("risk_parity", 0, risk_parity_fwd); }
Layer *stop_loss_layer_new(float threshold) { return finance_make("stop_loss", threshold, stop_loss_fwd); }
Layer *leverage_layer_new(float max_leverage) { return finance_make("leverage", max_leverage, leverage_fwd); }
Layer *drawdown_control_new(float max_dd) { return finance_make("drawdown_control", max_dd, drawdown_control_fwd); }
Layer *long_short_layer_new(void) { return finance_make("long_short", 0, long_short_fwd); }

/* ===================== 融合层（v6 核心优化） ===================== */

/* ---- FusedLinearAct：y = act(x @ W + b) ---- */
typedef struct {
    Var *W, *b;
    int act_type;
    float act_param;
} FusedLinearActPriv;

static Var *fused_linear_act_fwd(Layer *L, Var *x) {
    FusedLinearActPriv *p = (FusedLinearActPriv *)L->priv;
    return q_fused_linear_act(x, p->W, p->b, p->act_type, p->act_param);
}

static void fused_linear_act_free(Layer *L) {
    free(L->priv); free(L->params); free(L);
}

Layer *fused_linear_act_new(int in_dim, int out_dim, int act_type, float act_param, RNG *rng, const char *name) {
    if (in_dim < 1 || out_dim < 1) return NULL;
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    FusedLinearActPriv *p = (FusedLinearActPriv *)calloc(1, sizeof(FusedLinearActPriv));
    p->act_type = act_type;
    p->act_param = act_param;

    int wsh[2] = {in_dim, out_dim};
    Tensor *Wt = tensor_create(2, wsh);
    init_xavier(Wt->data, in_dim, out_dim, rng, 1.0f);
    p->W = var_param(Wt, name ? name : "W");

    int bsh[2] = {1, out_dim};
    p->b = var_param(tensor_zeros(2, bsh), "b");

    L->params = (Var **)calloc(1, 2 * sizeof(Var *));
    L->params[0] = p->W; L->params[1] = p->b; L->nparams = 2;
    L->type = "fused_linear_act";
    L->forward = fused_linear_act_fwd;
    L->free_fn = fused_linear_act_free;
    L->priv = p;
    return L;
}

/* ---- FusedBNAct：y = act(BN(x)) ---- */
typedef struct {
    Tensor *rm, *rv;
    float momentum, eps;
    int act_type;
} FusedBnActPriv;

static Var *fused_bn_act_fwd(Layer *L, Var *x) {
    FusedBnActPriv *p = (FusedBnActPriv *)L->priv;
    return q_fused_bn_act(x, L->params[0], L->params[1],
                          p->rm, p->rv,
                          L->training, p->momentum, p->eps,
                          p->act_type);
}

static void fused_bn_act_free(Layer *L) {
    FusedBnActPriv *p = (FusedBnActPriv *)L->priv;
    tensor_free(p->rm); tensor_free(p->rv);
    free(p); free(L->params); free(L);
}

Layer *fused_bn_act_new(int C, float momentum, float eps, int act_type) {
    if (C < 1) return NULL;
    Layer *L = (Layer *)calloc(1, sizeof(Layer));
    FusedBnActPriv *p = (FusedBnActPriv *)calloc(1, sizeof(FusedBnActPriv));
    p->rm = tensor_zeros(1, (int[1]){C});
    p->rv = tensor_ones(1, (int[1]){C});
    p->momentum = momentum;
    p->eps = eps;
    p->act_type = act_type;

    L->params = (Var **)calloc(1, 2 * sizeof(Var *));
    L->params[0] = var_param(tensor_ones(1, (int[1]){C}), "gamma");
    L->params[1] = var_param(tensor_zeros(1, (int[1]){C}), "beta");
    L->nparams = 2;
    L->type = "fused_bn_act";
    L->forward = fused_bn_act_fwd;
    L->free_fn = fused_bn_act_free;
    L->priv = p;
    return L;
}
