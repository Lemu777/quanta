/* Quanta 性能基准：量化 matmul（各尺寸 GFLOPs）+ 端到端 MLP 训练 step 吞吐。
 * 用法：make bench  或  cc -O2 -Iinclude bench/bench.c -o bench/bench -L. -lquanta -lm
 * 环境变量 OMP_NUM_THREADS 控制并行度。 */
#include "q_tensor.h"
#include "q_ops.h"
#include "q_layers.h"
#include "q_autograd.h"
#include "q_optim.h"
#include "q_train.h"
#include "q_random.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

static double now_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static float *randf(int n, unsigned seed) {
    float *a = (float *)malloc((size_t)n * sizeof(float));
    RNG r = rng_create(seed);
    for (int i = 0; i < n; i++) a[i] = rng_normal(&r);
    return a;
}

static void bench_matmul(int m, int k, int n, int iters) {
    int shA[2] = {m, k}, shB[2] = {k, n}, shC[2] = {m, n};
    float *ra = randf(m * k, 1), *rb = randf(k * n, 2);
    Tensor *A = tensor_from_array(ra, 2, shA);
    Tensor *B = tensor_from_array(rb, 2, shB);
    Tensor *C = tensor_create(2, shC);
    for (int i = 0; i < 3; i++) tensor_matmul_ex(A, B, 0, 0, C);  /* warm */
    double t0 = now_sec();
    for (int i = 0; i < iters; i++) tensor_matmul_ex(A, B, 0, 0, C);
    double t1 = now_sec();
    double gf = 2.0 * (double)m * (double)k * (double)n * iters / (t1 - t0) / 1e9;
    printf("  matmul %4d x %4d x %4d : %7.2f ms/iter  %8.2f GFLOP/s\n",
           m, k, n, (t1 - t0) * 1e3 / iters, gf);
    tensor_free(A); tensor_free(B); tensor_free(C);
    free(ra); free(rb);
}

/* 端到端：MLP fwd+bwd+optim 单 step 平均耗时（用全局 mean 损失） */
static double bench_step(int Nin, int H, int N, int batch, int steps) {
    (void)N;   /* 数据量由 batch×steps 决定，N 保留为调用方语义参数 */
    RNG rng = rng_create(12345);
    Layer **layers = (Layer **)malloc(sizeof(Layer *) * 5);
    layers[0] = linear_new(Nin, H, &rng, "W1");
    layers[1] = act_tanh_new();
    layers[2] = linear_new(H, H, &rng, "W2");
    layers[3] = act_tanh_new();
    layers[4] = linear_new(H, 1, &rng, "W3");
    Model m; m.layers = layers; m.nlayers = 5; model_init(&m);

    Optimizer *o = optim_create(m.params, m.nparams, OPT_ADAM, 1e-2f);
    optim_set_wd(o, 0.0f);

    int shx[2] = {batch, Nin}, shy[2] = {batch, 1};
    float *X = randf(batch * Nin, 11), *Y = randf(batch * 1, 22);
    Tensor *xt = tensor_from_array(X, 2, shx);
    Tensor *yt = tensor_from_array(Y, 2, shy);
    Var *vx = var_input(xt), *vy = var_input(yt);
    int ax[2] = {0, 1};

    for (int s = 0; s < 2; s++) {              /* warm */
        Var *pred = model_forward(&m, vx);
        Var *diff = q_sub(pred, vy);
        Var *sq = q_mul(diff, diff);
        Var *l = q_mean(sq, ax, 2);
        var_backward(l); optim_step(o);
        var_clear_graph(l);
    }
    double t0 = now_sec();
    for (int s = 0; s < steps; s++) {
        Var *pred = model_forward(&m, vx);
        Var *diff = q_sub(pred, vy);
        Var *sq = q_mul(diff, diff);
        Var *l = q_mean(sq, ax, 2);
        var_backward(l); optim_step(o);
        var_clear_graph(l);
    }
    double t1 = now_sec();
    double ms = (t1 - t0) * 1e3 / steps;

    optim_free(o);
    for (int i = 0; i < m.nlayers; i++) m.layers[i]->free_fn(m.layers[i]);
    free(m.layers); free(m.params);
    tensor_free(xt); tensor_free(yt);
    var_free(vx); var_free(vy);
    free(X); free(Y);
    return ms;
}

/* ---- 归一化 / 注意力 / KAN / 优化器吞吐基准 ---- */
static void bench_rmsnorm(int N, int D, int iters) {
    RNG rng = rng_create(5);
    Tensor *x = tensor_create(2, (int[2]){N, D}), *g = tensor_ones(1, (int[1]){D});
    for (int i = 0; i < x->size; i++) x->data[i] = rng_normal(&rng);
    Var *Lx = var_input(x), *Lg = var_input(g);
    for (int i = 0; i < 3; i++) { Var *y = q_rmsnorm(Lx, Lg, D, 1e-5f); var_clear_graph(y); }
    double t0 = now_sec();
    for (int i = 0; i < iters; i++) { Var *y = q_rmsnorm(Lx, Lg, D, 1e-5f); var_clear_graph(y); }
    double t1 = now_sec();
    printf("  rmsnorm [%d x %d]        : %8.3f ms/op\n", N, D, (t1 - t0) * 1e3 / iters);
    var_free(Lx); var_free(Lg); tensor_free(x); tensor_free(g);
}
static void bench_flash(int B, int H, int N, int D, int iters) {
    RNG rng = rng_create(6);
    int sh[4] = {B, H, N, D};
    Tensor *qt = tensor_create(4, sh), *kt = tensor_create(4, sh), *vt = tensor_create(4, sh);
    for (int i = 0; i < qt->size; i++) { qt->data[i] = rng_normal(&rng); kt->data[i] = rng_normal(&rng); vt->data[i] = rng_normal(&rng); }
    Var *LQ = var_input(qt), *LK = var_input(kt), *LV = var_input(vt);
    for (int i = 0; i < 3; i++) { Var *y = q_flash_attn(LQ, LK, LV, 1.0f / sqrtf((float)D), 1); var_clear_graph(y); }
    double t0 = now_sec();
    for (int i = 0; i < iters; i++) { Var *y = q_flash_attn(LQ, LK, LV, 1.0f / sqrtf((float)D), 1); var_clear_graph(y); }
    double t1 = now_sec();
    printf("  flash_attn [%d,%d,%d,%d]   : %8.3f ms/op\n", B, H, N, D, (t1 - t0) * 1e3 / iters);
    var_free(LQ); var_free(LK); var_free(LV); tensor_free(qt); tensor_free(kt); tensor_free(vt);
}
static void bench_kan(int N, int in, int out, int G, int iters) {
    RNG rng = rng_create(7);
    Tensor *xt = tensor_create(2, (int[2]){N, in});
    int nb = G + 3, ng = G + 7;
    Tensor *Wt = tensor_create(3, (int[3]){out, in, nb});
    float *grid = (float *)malloc(sizeof(float) * (size_t)ng * in);
    for (int i = 0; i < in; i++)
        for (int j = 0; j < ng; j++) grid[(size_t)i * ng + j] = (float)(j - 3);
    for (int i = 0; i < xt->size; i++) xt->data[i] = rng_normal(&rng);
    for (int i = 0; i < Wt->size; i++) Wt->data[i] = rng_normal(&rng) * 0.1f;
    Var *Lx = var_input(xt), *LW = var_input(Wt);
    for (int i = 0; i < 3; i++) { Var *y = q_kan(Lx, LW, G, 3, grid, ng); var_clear_graph(y); }
    double t0 = now_sec();
    for (int i = 0; i < iters; i++) { Var *y = q_kan(Lx, LW, G, 3, grid, ng); var_clear_graph(y); }
    double t1 = now_sec();
    printf("  kan [%d,%d->%d] G=%d       : %8.3f ms/op\n", N, in, out, G, (t1 - t0) * 1e3 / iters);
    var_free(Lx); var_free(LW); tensor_free(xt); tensor_free(Wt); free(grid);
}
static void bench_optim(int nparams, int sz, OptKind kind, const char *name, int iters) {
    RNG rng = rng_create(8);
    Var **ps = (Var **)malloc(sizeof(Var *) * nparams);
    for (int i = 0; i < nparams; i++) {
        Tensor *t = tensor_create(1, (int[1]){sz});
        for (int j = 0; j < sz; j++) t->data[j] = rng_normal(&rng);
        ps[i] = var_param(t, "p");
        ps[i]->grad = tensor_create(1, (int[1]){sz});
        for (int j = 0; j < sz; j++) ps[i]->grad->data[j] = rng_normal(&rng);
    }
    Optimizer *o = optim_create(ps, nparams, kind, 1e-3f);
    for (int i = 0; i < 3; i++) optim_step(o);
    double t0 = now_sec();
    for (int i = 0; i < iters; i++) optim_step(o);
    double t1 = now_sec();
    printf("  optim %-9s %4d x %5d    : %8.3f ms/step\n", name, nparams, sz, (t1 - t0) * 1e3 / iters);
    for (int i = 0; i < nparams; i++) { tensor_free(ps[i]->grad); tensor_free(ps[i]->data); var_free(ps[i]); }
    optim_free(o); free(ps);
}

int main(void) {
    printf("=== Quanta 性能基准 (OMP_NUM_THREADS=%s, 生效线程=%d) ===\n",
           getenv("OMP_NUM_THREADS") ? getenv("OMP_NUM_THREADS") : "default",
           omp_get_max_threads());
    printf("-- 纯 matmul GFLOP/s（越大越好）--\n");
    bench_matmul(128, 128, 128, 2000);
    bench_matmul(256, 256, 256, 800);
    bench_matmul(512, 512, 512, 200);
    bench_matmul(1024, 1024, 1024, 60);
    bench_matmul(2048, 2048, 2048, 15);
    bench_matmul(64, 1024, 1024, 200);
    bench_matmul(1024, 1024, 64, 200);
    bench_matmul(512, 2048, 512, 60);
    printf("-- 端到端 MLP 训练 step（越小越好）--\n");
    printf("  MLP[64->256->256->1] batch=128 N=512 : %7.3f ms/step\n", bench_step(64, 256, 512, 128, 100));
    printf("  MLP[128->512->512->1] batch=256 N=1024 : %7.3f ms/step\n", bench_step(128, 512, 1024, 256, 60));
    printf("  MLP[256->1024->1024->1] batch=512 N=4096 : %7.3f ms/step\n", bench_step(256, 1024, 4096, 512, 30));
    printf("-- 算子吞吐（越小越好）--\n");
    bench_rmsnorm(1024, 128, 200);
    bench_flash(8, 4, 128, 32, 50);
    bench_flash(2, 8, 512, 64, 20);
    bench_kan(256, 16, 32, 8, 50);
    printf("-- 优化器 step（越小越好）--\n");
    bench_optim(4, 65536, OPT_ADAM, "adam", 200);
    bench_optim(4, 65536, OPT_LION, "lion", 200);
    bench_optim(4, 65536, OPT_MUON, "muon", 100);
    return 0;
}
