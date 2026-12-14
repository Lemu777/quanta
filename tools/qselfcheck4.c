/* P40-P42: valid-conv2d / group_norm / KAN 反传的「跨线程确定性 + 数值正确性」探针。
 *
 * 背景（交接 v8.2.0-opt 遗留 bug，H20/H21/H22）：v7 的分槽范式
 *   「collapse(2) 的 (n,*) 对按 pair_id*nslots/npairs 映射」在同列冲突时
 *   让两个线程对同一标量做非原子 float +=（数据竞争），且 nslots 随线程数变
 *   ⇒ 同 seed 跨配置梯度不可复现。修复统一为「n 连续块私有槽 + blk 升序定长归并」。
 *
 * 模式：
 *   ./bed4          # 默认：打印 conv/gn/kan 反传梯度哈希（供 qrun.sh 跨 OMP 比对）
 *   ./bed4 gc       # gradcheck：中心差分（double 聚合的库前向重算） vs 解析梯度
 * 判据：任一 maxREL>2% ⇒ FAIL(1)。
 */
#include "q_tensor.h"
#include "q_autograd.h"
#include "q_ops.h"
#include "q_random.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

static void fill_rng(Tensor *t, unsigned long long seed, float scale) {
    RNG r; rng_seed(&r, seed);
    for (int i = 0; i < t->size; i++) t->data[i] = rng_uniform_range(&r, -scale, scale);
}
static Tensor *dup_t(const Tensor *t) {
    Tensor *d = tensor_create(t->ndim, t->shape);
    memcpy(d->data, t->data, sizeof(float) * (size_t)t->size);
    return d;
}

/* ---------- 共用张量构造：conv / gn / kan ---------- */
typedef struct { Tensor *A, *W, *b, *g; int N, Cin, Cout, H, Wd, kH, kW; } ConvCase;
static ConvCase conv_build(void) {
    ConvCase x = { .N = 3, .Cin = 4, .Cout = 6, .H = 7, .Wd = 6, .kH = 3, .kW = 3 };
    x.A = tensor_create(4, (int[4]){x.N, x.Cin, x.H, x.Wd});    fill_rng(x.A, 11, 1.f);
    x.W = tensor_create(4, (int[4]){x.Cout, x.Cin, x.kH, x.kW}); fill_rng(x.W, 12, .5f);
    x.b = tensor_create(1, (int[1]){x.Cout});                    fill_rng(x.b, 13, .3f);
    x.g = tensor_create(4, (int[4]){x.N, x.Cout, x.H - x.kH + 1, x.Wd - x.kW + 1}); fill_rng(x.g, 14, 1.f);
    return x;
}
static void conv_grad(const ConvCase *x, float *gA, float *gW, float *gb) {
    Var *va = var_input(dup_t(x->A)), *vw = var_input(dup_t(x->W));
    Var *vb = var_input(dup_t(x->b)), *vg = var_input(dup_t(x->g));
    Var *o = q_conv2d(va, vw, vb, x->kH, x->kW);
    int ax[4] = {0, 1, 2, 3};
    var_backward(q_sum(q_mul(o, vg), ax, 4));
    memcpy(gA, va->grad->data, sizeof(float) * x->A->size);
    memcpy(gW, vw->grad->data, sizeof(float) * x->W->size);
    memcpy(gb, vb->grad->data, sizeof(float) * x->b->size);
}
typedef struct { Tensor *A, *gam, *bet, *g; int N, C, G, H, Wd; } GnCase;
static GnCase gn_build(void) {
    GnCase x = { .N = 4, .C = 8, .G = 2, .H = 5, .Wd = 4 };
    x.A = tensor_create(4, (int[4]){x.N, x.C, x.H, x.Wd});  fill_rng(x.A, 21, 1.f);
    x.gam = tensor_create(1, (int[1]){x.C});               fill_rng(x.gam, 22, 1.f);
    x.bet = tensor_create(1, (int[1]){x.C});               fill_rng(x.bet, 23, .5f);
    x.g = tensor_create(4, (int[4]){x.N, x.C, x.H, x.Wd});  fill_rng(x.g, 24, 1.f);
    return x;
}
static void gn_grad(const GnCase *x, float *gA, float *gG, float *gB) {
    Var *va = var_input(dup_t(x->A)), *vg = var_input(dup_t(x->gam)), *vb = var_input(dup_t(x->bet));
    Var *vgg = var_input(dup_t(x->g));
    Var *o = q_group_norm(va, x->G, vg, vb, 1e-5f);
    int ax[4] = {0, 1, 2, 3};
    var_backward(q_sum(q_mul(o, vgg), ax, 4));
    memcpy(gA, va->grad->data, sizeof(float) * x->A->size);
    memcpy(gG, vg->grad->data, sizeof(float) * x->gam->size);
    memcpy(gB, vb->grad->data, sizeof(float) * x->bet->size);
}
typedef struct { Tensor *X, *W, *g; float grid[512]; int N, in, out, G, k, nb, ng; } KanCase;
static KanCase kan_build(void) {
    KanCase x = { .N = 5, .in = 4, .out = 3, .G = 5, .k = 3 };
    x.nb = x.G + x.k; x.ng = x.G + 2 * x.k + 1;
    for (int f = 0; f < 6 && f < x.in; f++)   /* grid 约定 [1,in,ng]：逐特征复制同一无关节点 */
        for (int i = 0; i < x.ng; i++) x.grid[f * x.ng + i] = -3.f + 6.f * i / (float)(x.ng - 1);
    x.X = tensor_create(2, (int[2]){x.N, x.in});                  fill_rng(x.X, 31, 1.f);
    x.W = tensor_create(3, (int[3]){x.out, x.in, x.nb});           fill_rng(x.W, 32, .5f);
    x.g = tensor_create(2, (int[2]){x.N, x.out});                  fill_rng(x.g, 33, 1.f);
    return x;
}
static void kan_grad(const KanCase *x, float *gX, float *gW) {
    Var *vx = var_input(dup_t(x->X)), *vw = var_input(dup_t(x->W)), *vg = var_input(dup_t(x->g));
    Var *o = q_kan(vx, vw, x->G, x->k, x->grid, x->ng);
    int ax[2] = {0, 1};
    var_backward(q_sum(q_mul(o, vg), ax, 2));
    memcpy(gX, vx->grad->data, sizeof(float) * x->X->size);
    memcpy(gW, vw->grad->data, sizeof(float) * x->W->size);
}

/* ---------- 前向重算（double 聚合）：用于中心差分 ---------- */
typedef double (*fwd_fn)(void *ctx);
static double conv_loss_fwd(void *c) {
    ConvCase *x = c;
    Var *va = var_input(dup_t(x->A)), *vw = var_input(dup_t(x->W));
    Var *vb = var_input(dup_t(x->b));
    Var *o = q_conv2d(va, vw, vb, x->kH, x->kW);
    double L = 0;
    for (long i = 0; i < o->data->size; i++) L += (double)o->data->data[i] * (double)x->g->data[i];
    return L;
}
static double gn_loss_fwd(void *c) {
    GnCase *x = c;
    Var *va = var_input(dup_t(x->A)), *vg = var_input(dup_t(x->gam)), *vb = var_input(dup_t(x->bet));
    Var *o = q_group_norm(va, x->G, vg, vb, 1e-5f);
    double L = 0;
    for (long i = 0; i < o->data->size; i++) L += (double)o->data->data[i] * (double)x->g->data[i];
    return L;
}
static double kan_loss_fwd(void *c) {
    KanCase *x = c;
    Var *vx = var_input(dup_t(x->X)), *vw = var_input(dup_t(x->W));
    Var *o = q_kan(vx, vw, x->G, x->k, x->grid, x->ng);
    double L = 0;
    for (long i = 0; i < o->data->size; i++) L += (double)o->data->data[i] * (double)x->g->data[i];
    return L;
}
static int gc_sweep(const char *lbl, fwd_fn fwd, void *ctx, Tensor *t, const float *an,
                    int samples, double eps, double *maxrel) {
    (void)samples;
    long n = t->size;
    for (long idx = 0; idx < n; idx++) {
        float save = t->data[idx];
        t->data[idx] = save + (float)eps; double lp = fwd(ctx);
        t->data[idx] = save - (float)eps; double lm = fwd(ctx);
        t->data[idx] = save;
        double num = (lp - lm) / (2 * eps), a = an[idx];
        double sc = fabs(a) > 1.0 ? fabs(a) : 1.0, rel = fabs(num - a) / sc;
        if (rel > *maxrel) *maxrel = rel;
    }
    (void)lbl;
    return 0;
}

static int gradcheck_all(void) {
    const double eps = 1e-3;
    int bad = 0;
    {   ConvCase x = conv_build();
        static float gA[600], gW[216], gb[8];
        conv_grad(&x, gA, gW, gb);
        double m = 0;
        gc_sweep("conv A", conv_loss_fwd, &x, x.A, gA, 0, eps, &m);
        double m2 = 0; gc_sweep("conv W", conv_loss_fwd, &x, x.W, gW, 0, eps, &m2);
        double m3 = 0, *mm = &m3; gc_sweep("conv b", conv_loss_fwd, &x, x.b, gb, 0, eps, mm);
        printf("gradcheck conv2d(valid):  dA=%.3g dW=%.3g db=%.3g\n", m, m2, m3);
        if (m > 0.02 || m2 > 0.02 || m3 > 0.02) bad = 1;
    }
    {   GnCase x = gn_build();
        static float gA[640], gG[16], gB[16];
        gn_grad(&x, gA, gG, gB);
        double m = 0; gc_sweep("gn A", gn_loss_fwd, &x, x.A, gA, 0, eps, &m);
        double m2 = 0; gc_sweep("gn gam", gn_loss_fwd, &x, x.gam, gG, 0, eps, &m2);
        double m3 = 0; gc_sweep("gn bet", gn_loss_fwd, &x, x.bet, gB, 0, eps, &m3);
        printf("gradcheck group_norm:     dA=%.3g dgamma=%.3g dbeta=%.3g\n", m, m2, m3);
        if (m > 0.02 || m2 > 0.02 || m3 > 0.02) bad = 1;
    }
    {   KanCase x = kan_build();
        static float gX[24], gW[128];   /* kan W = out*in*nb = 3*4*8 = 96 */
        kan_grad(&x, gX, gW);
        double m = 0; gc_sweep("kan X", kan_loss_fwd, &x, x.X, gX, 0, eps, &m);
        double m2 = 0; gc_sweep("kan W", kan_loss_fwd, &x, x.W, gW, 0, eps, &m2);
        printf("gradcheck kan:            dX=%.3g dW=%.3g\n", m, m2);
        if (m > 0.02 || m2 > 0.02) bad = 1;
    }
    printf(bad ? "gradcheck: FAIL\n" : "gradcheck: OK\n");
    return bad;
}

static void hash_line(const char *lbl, const float *v, long n) {
    double h = 0; for (long i = 0; i < n; i++) h = h * 1.0000001 + (double)v[i];
    printf("HASH %-10s n=%-5ld h=%.10g\n", lbl, n, h);
}
int main(int argc, char **argv) {
    (void)argc;
    if (argc > 1 && strcmp(argv[1], "gc") == 0) return gradcheck_all();
    { ConvCase x = conv_build(); static float gA[600], gW[216], gb[8];
      conv_grad(&x, gA, gW, gb);
      hash_line("conv-dA", gA, x.A->size); hash_line("conv-dW", gW, x.W->size); hash_line("conv-db", gb, x.b->size); }
    { GnCase x = gn_build(); static float gA[640], gG[16], gB[16];
      gn_grad(&x, gA, gG, gB);
      hash_line("gn-dA", gA, x.A->size); hash_line("gn-dgam", gG, x.gam->size); hash_line("gn-dbet", gB, x.bet->size); }
    { KanCase x = kan_build(); static float gX[24], gW[128];   /* kan W = out*in*nb = 3*4*8 = 96 */
      kan_grad(&x, gX, gW);
      hash_line("kan-dX", gX, x.X->size); hash_line("kan-dW", gW, x.W->size); }
    return 0;
}
