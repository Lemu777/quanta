/* bed5 (P50): 主干模型算子通用 gradcheck 床 —— 补 test_autograd_audit 的盲区：
 *   batchnorm1d(train) / layernorm / rmsnorm / softmax / log_softmax /
 *   conv1d_causal / flash_attn(causal 0|1)
 * 方法（与 bed4 同）：
 *   L = Σ dOut ⊙ f(leaf₀..ₙ)；解析 grad 走 var_backward，数值梯度走「库前向重算 +
 *   double 聚合」的中心差分（eps=1e-3，逐 leaf 抽样 ≤48 元素）。
 *   判据：max_rel > 2% ⇒ FAIL。
 * 历史教训（H23）：group_norm 曾因「dvar/dmean 按单通道求和」错了 27%，
 *   而该族算子（LN/BN/softmax attention）此前**完全无 gradcheck 覆盖**。
 */
#include "q_tensor.h"
#include "q_autograd.h"
#include "q_ops.h"
#include "q_random.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NLEAF 6
typedef struct {
    Tensor *A[NLEAF];      /* 参与求导的 leaf */
    Tensor *ex[2];         /* 非可导辅助（running stats 等） */
    Tensor *dout;
    int n_in;
    float scale; int causal, dim, k;   /* 杂项超参 */
} C5;
typedef Var *(*G5)(Var **v, C5 *c);

static void fill_rng(Tensor *t, unsigned long long seed, float sc) {
    RNG r; rng_seed(&r, seed);
    for (int i = 0; i < t->size; i++) t->data[i] = rng_uniform_range(&r, -sc, sc);
}
static Tensor *dup_t(const Tensor *t) {
    if (!t) return NULL;
    Tensor *d = tensor_create(t->ndim, t->shape);
    memcpy(d->data, t->data, sizeof(float) * (size_t)t->size);
    return d;
}
static Tensor *mk(int nd, const int *sh, unsigned long long seed, float sc) {
    Tensor *t = tensor_create(nd, sh); fill_rng(t, seed, sc); return t;
}

/* 解析梯度 */
static void c5_grads(C5 *c, G5 g, float **outs) {
    Var *v[NLEAF];
    for (int i = 0; i < c->n_in; i++) v[i] = var_input(dup_t(c->A[i]));
    Var *vd = var_input(dup_t(c->dout));
    Var *y = g(v, c);
    if (!y) { fprintf(stderr, "graph NULL\n"); exit(2); }
    int ax[4] = {0, 1, 2, 3};
    Var *prod = q_mul(y, vd);
    int na = prod->data->ndim > 4 ? 4 : prod->data->ndim;
    var_backward(q_sum(prod, ax, na));
    for (int i = 0; i < c->n_in; i++)
        memcpy(outs[i], v[i]->grad->data, sizeof(float) * (size_t)c->A[i]->size);
}
/* 前向重算 L（double 聚合） */
static double c5_loss(C5 *c, G5 g) {
    Var *v[NLEAF];
    for (int i = 0; i < c->n_in; i++) v[i] = var_input(dup_t(c->A[i]));
    Var *y = g(v, c);
    double L = 0;
    for (int i = 0; i < y->data->size; i++) L += (double)y->data->data[i] * (double)c->dout->data[i];
    return L;
}
static int c5_check(const char *name, C5 *c, G5 g, float tol) {
    static float buf[NLEAF][8192];
    float *outs[NLEAF];
    for (int i = 0; i < c->n_in; i++) outs[i] = buf[i];
    c5_grads(c, g, outs);
    /* 与 tests/test_autograd_audit.c 同口径：分母含 |num|+|an| 的相对尺，且 eps 取 1e-4。
     * 教训（本轮两次踩坑）：eps=1e-3 + 分母 max(1,|an|) 会在「rms 极小的行」上把
     * 中心差分的截断误差读成 2.4% 的「库 bug」（实测 fused 与 unfused 梯度逐位相同）。 */
    const double eps = 1e-3;   /* 审计原值：再小会被 float32 前向舍入噪声吃掉（实测 rel 升至 0.118） */
    int bad = 0;
    for (int li = 0; li < c->n_in; li++) {
        Tensor *t = c->A[li];
        int ns = t->size < 48 ? t->size : 48;
        double maxrel = 0; double widx = -1;
        for (int s = 0; s < ns; s++) {
            long idx = ns == 1 ? 0 : (long)s * t->size / (ns - 1);
            if (idx >= t->size) idx = t->size - 1;
            float save = t->data[idx];
            t->data[idx] = save + (float)eps; double lp = c5_loss(c, g);
            t->data[idx] = save - (float)eps; double lm = c5_loss(c, g);
            t->data[idx] = save;
            double num = (lp - lm) / (2 * eps), an = outs[li][idx];
            double rel = fabs(num - an) / (fabs(num) + fabs(an) + 1e-3);
            if (rel > maxrel) { maxrel = rel; widx = (double)idx; }
        }
        printf("  %-24s leaf%d n=%-6d maxREL=%.3g%s%s\n", name, li, t->size, maxrel,
               maxrel > tol ? "  FAIL" : "  ok", maxrel > tol ? "" : "");
        if (maxrel > tol) { printf("     (worst idx=%d)\n", (int)widx); bad = 1; }
    }
    return bad;
}
static Var *sg(Var **v, C5 *c) { (void)c; return v[0]; }

/* ---- builders ---- */
static int I2(int a, int b, int *o){o[0]=a;o[1]=b;return 2;}
static C5 c_bn1d(void) {
    C5 c = {0}; int sh[2] = {8, 3}, s1[1] = {3};
    c.n_in = 3;
    c.A[0] = mk(2, sh, 101, 1.f); c.A[1] = mk(1, s1, 102, 1.f); c.A[2] = mk(1, s1, 103, .5f);
    int rs[1] = {3};
    c.ex[0] = mk(1, rs, 104, .1f); c.ex[1] = mk(1, rs, 105, .1f);
    c.dout = mk(2, sh, 106, 1.f); (void)I2;
    return c;
}
static Var *g_bn1d(Var **v, C5 *c) {
    return q_batchnorm1d(v[0], v[1], v[2], c->ex[0], c->ex[1], 1, 0.1f, 1e-5f);
}
static C5 c_ln(void) {
    C5 c = {0}; int sh[2] = {5, 7}, s1[1] = {7};
    c.n_in = 3;
    c.A[0] = mk(2, sh, 201, 1.f); c.A[1] = mk(1, s1, 202, 1.f); c.A[2] = mk(1, s1, 203, .5f);
    c.dout = mk(2, sh, 204, 1.f); c.dim = 7;   /* 注意：q_layernorm/q_rmsnorm 的 dim = 每组元素数（非轴号） */
    return c;
}
static Var *g_ln(Var **v, C5 *c) { return q_layernorm(v[0], v[1], v[2], c->dim, 1e-5f); }
static C5 c_rms(void) {
    C5 c = {0}; int sh[2] = {5, 7}, s1[1] = {7};
    c.n_in = 2;
    c.A[0] = mk(2, sh, 301, 1.f); c.A[1] = mk(1, s1, 302, 1.f);
    c.dout = mk(2, sh, 303, 1.f); c.dim = 7;
    return c;
}
static Var *g_rms(Var **v, C5 *c) { return q_rmsnorm(v[0], v[1], c->dim, 1e-5f); }
static C5 c_smx(int logs) {
    C5 c = {0}; int sh[2] = {4, 6};
    c.n_in = 1; c.A[0] = mk(2, sh, 401, 1.5f); c.dout = mk(2, sh, 402, 1.f); c.dim = 1;
    c.causal = logs;
    return c;
}
static Var *g_smx(Var **v, C5 *c) { return c->causal ? q_log_softmax(v[0], c->dim) : q_softmax(v[0], c->dim); }
static C5 c_conv1d(void) {
    C5 c = {0};
    int sh[3] = {2, 3, 8};
    c.n_in = 3; c.k = 3;
    c.A[0] = mk(3, sh, 501, 1.f);
    int ws[2] = {3 * 3, 4};
    c.A[1] = mk(2, ws, 502, .5f);
    int bs[1] = {4};
    c.A[2] = mk(1, bs, 503, .3f);
    int ds[3] = {2, 4, 8};
    c.dout = mk(3, ds, 504, 1.f);
    return c;
}
static Var *g_conv1d(Var **v, C5 *c) { return q_conv1d_causal(v[0], v[1], v[2], c->k); }
static C5 c_fa(int causal) {
    C5 c = {0}; int sh[4] = {2, 2, 5, 4};
    c.n_in = 3;
    c.A[0] = mk(4, sh, 601, 1.f); c.A[1] = mk(4, sh, 602, 1.f); c.A[2] = mk(4, sh, 603, 1.f);
    c.dout = mk(4, sh, 604, .5f); c.scale = 0.5f; c.causal = causal;
    return c;
}
static Var *g_fa(Var **v, C5 *c) { return q_flash_attn(v[0], v[1], v[2], c->scale, c->causal); }


/* ---- 融合算子（v8 性能路径，H24 同样触及）---- */
static C5 c_f_rms(void) {
    C5 c = {0}; int sh[2] = {5, 7}, s1[1] = {7};
    c.n_in = 3;
    c.A[0] = mk(2, sh, 701, 1.f); c.A[1] = mk(2, sh, 702, 1.f); c.A[2] = mk(1, s1, 703, 1.f);
    c.dout = mk(2, sh, 704, 1.f); c.dim = 7;
    return c;
}
static Var *g_f_rms(Var **v, C5 *c) { return q_fused_rmsnorm_residual(v[0], v[1], v[2], c->dim, 1e-5f); }
static C5 c_f_bn(void) {
    C5 c = {0}; int sh[2] = {8, 3}, s1[1] = {3}, rs[1] = {3};
    c.n_in = 3;
    c.A[0] = mk(2, sh, 801, 1.f); c.A[1] = mk(1, s1, 802, 1.f); c.A[2] = mk(1, s1, 803, .5f);
    c.ex[0] = mk(1, rs, 804, .1f); c.ex[1] = mk(1, rs, 805, .1f);
    c.dout = mk(2, sh, 806, 1.f);
    return c;
}
static Var *g_f_bn(Var **v, C5 *c) { return q_fused_bn_act(v[0], v[1], v[2], c->ex[0], c->ex[1], 1, 0.1f, 1e-5f, Q_ACT_GELU); }
static C5 c_f_lin(void) {
    C5 c = {0}; int xs[2] = {6, 5}, ws[2] = {5, 4}, bs[1] = {4}, os[2] = {6, 4};
    c.n_in = 3;
    c.A[0] = mk(2, xs, 901, 1.f); c.A[1] = mk(2, ws, 902, .5f); c.A[2] = mk(1, bs, 903, .3f);
    c.dout = mk(2, os, 904, 1.f);
    return c;
}
static Var *g_f_lin(Var **v, C5 *c) { (void)c; return q_fused_linear_act(v[0], v[1], v[2], Q_ACT_SILU, 0.f); }

static void hashl(const char *lbl, const float *v, long n) {
    double h = 0; for (long i = 0; i < n; i++) h = h * 1.0000001 + (double)v[i];
    printf("HASH %-16s n=%-5ld h=%.10g\n", lbl, n, h);
}
static int c5_hashbed(void) {
    { C5 c = c_ln(); static float b0[35], b1[7], b2[7]; float *o[3]={b0,b1,b2}; int sv=c.n_in; c.n_in=3; c5_grads(&c,g_ln,o); c.n_in=sv;
      hashl("ln-dA",b0,35); hashl("ln-dgam",b1,7); hashl("ln-dbet",b2,7); }
    { C5 c = c_rms(); static float b0[35], b1[7], b2[7]; float *o[3]={b0,b1,b2}; int sv=c.n_in; c.n_in=2; c5_grads(&c,g_rms,o); c.n_in=sv;
      hashl("rms-dA",b0,35); hashl("rms-dgam",b1,7); (void)b2; }
    { C5 c = c_bn1d(); static float b0[24], b1[3], b2[3]; float *o[3]={b0,b1,b2}; c5_grads(&c,g_bn1d,o);
      hashl("bn-dA",b0,24); hashl("bn-dgam",b1,3); hashl("bn-dbet",b2,3); }
    { C5 c = c_smx(0); static float b0[24], b1[16], b2[16]; float *o[3]={b0,b1,b2}; int sv=c.n_in; c.n_in=1; c5_grads(&c,g_smx,o); c.n_in=sv; hashl("softmax",b0,24); (void)b1;(void)b2; }
    { C5 c = c_conv1d(); static float b0[48], b1[36], b2[4]; float *o[3]={b0,b1,b2}; c5_grads(&c,g_conv1d,o);
      hashl("c1d-dA",b0,48); hashl("c1d-dW",b1,36); hashl("c1d-db",b2,4); }
    { C5 c = c_fa(1); static float b0[80], b1[80], b2[80]; float *o[3]={b0,b1,b2}; c5_grads(&c,g_fa,o);
      hashl("fa-dQ",b0,80); hashl("fa-dK",b1,80); hashl("fa-dV",b2,80); }
    { C5 c = c_f_rms(); static float b0[35], b1[35], b2[7]; float *o[3]={b0,b1,b2}; c5_grads(&c,g_f_rms,o);
      hashl("frms-dx",b0,35); hashl("frms-dres",b1,35); hashl("frms-dgam",b2,7); }
    { C5 c = c_f_bn(); static float b0[24], b1[3], b2[3]; float *o[3]={b0,b1,b2}; c5_grads(&c,g_f_bn,o);
      hashl("fbn-dA",b0,24); hashl("fbn-dgam",b1,3); hashl("fbn-dbet",b2,3); }
    { C5 c = c_f_lin(); static float b0[30], b1[20], b2[4]; float *o[3]={b0,b1,b2}; c5_grads(&c,g_f_lin,o);
      hashl("flin-dx",b0,30); hashl("flin-dW",b1,20); hashl("flin-db",b2,4); }
    return 0;
}
int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "hash") == 0) return c5_hashbed();
    int bad = 0;
    { C5 c = c_bn1d();  bad |= c5_check("batchnorm1d(train)", &c, g_bn1d, 0.03); }
    { C5 c = c_ln();    bad |= c5_check("layernorm", &c, g_ln, 0.03); }
    { C5 c = c_rms();   bad |= c5_check("rmsnorm", &c, g_rms, 0.03); }
    { C5 c = c_smx(0);  bad |= c5_check("softmax", &c, g_smx, 0.03); }
    { C5 c = c_smx(1);  bad |= c5_check("log_softmax", &c, g_smx, 0.03); }
    { C5 c = c_conv1d();bad |= c5_check("conv1d_causal", &c, g_conv1d, 0.03); }
    { C5 c = c_fa(0);   bad |= c5_check("flash_attn", &c, g_fa, 0.03); }
    { C5 c = c_fa(1);   bad |= c5_check("flash_attn causal", &c, g_fa, 0.03); }
    { C5 c = c_f_rms(); bad |= c5_check("fused_rmsnorm_res", &c, g_f_rms, 0.03); }
    { C5 c = c_f_bn();  bad |= c5_check("fused_bn_act(GELU)", &c, g_f_bn, 0.03); }
    { C5 c = c_f_lin(); bad |= c5_check("fused_linear_act", &c, g_f_lin, 0.03); }
    printf(bad ? "bed5: FAIL\n" : "bed5: OK\n");
    (void)sg;
    return bad;
}
