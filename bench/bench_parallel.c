/* R101/R102: CPU 并行扩展性基准（GEMM + 训练）
 *
 * 目标：实测 1→32 线程下 GEMM 吞吐（GFLOPs）与训练吞吐（samples/s）的扩展曲线，
 * 验证/推翻 q_gemm.c 的 "8 线程封顶" 假设（32 逻辑核 = 16 物理核 × SMT）。
 *
 * 用法：OMP_NUM_THREADS=N ./bench_parallel [mode] [m] [k] [n]
 *   mode=gemm   大矩阵 GEMM 吞吐（默认 m=k=n=2048）
 *   mode=train  MLP 训练吞吐（IN=1200→512→512→256→1，10 万样本 1 epoch）
 */
#include "q_gemm.h"
#include "q_tensor.h"
#include "q_layers.h"
#include "q_train.h"
#include "q_optim.h"
#include "q_loss.h"
#include "q_pyapi.h"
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
    srand(seed);
    for (int i = 0; i < n; i++) a[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
    return a;
}

static void bench_gemm(int m, int k, int n, int iters, int threads) {
    float *fa = randf(m * k, 1), *fb = randf(k * n, 2), *fc = randf(m * n, 3);
    int shA[2] = {m, k}, shB[2] = {k, n}, shC[2] = {m, n};
    Tensor *A = tensor_from_array(fa, 2, shA);
    Tensor *B = tensor_from_array(fb, 2, shB);
    Tensor *C = tensor_from_array(fc, 2, shC);
    double flop = 2.0 * m * k * n * iters;
    omp_set_num_threads(threads);
    double t0 = now_sec();
    for (int i = 0; i < iters; i++) q_gemm(A, 0, B, 0, 1.0f, 0.0f, C);
    double dt = now_sec() - t0;
    printf("  GEMM(%dx%dx%d) %2d 线程: %8.1f GFLOPs  (%.2f ms/iter)\n",
           m, n, k, threads, flop / dt / 1e9, dt / iters * 1e3);
    tensor_free(A); tensor_free(B); tensor_free(C);
    free(fa); free(fb); free(fc);
}

static void bench_train(int threads) {
    RNG r = rng_create(20260819);
    Layer *layers[7];
    layers[0] = linear_new(1200, 512, &r, "W1");
    layers[1] = act_relu_new();
    layers[2] = linear_new(512, 512, &r, "W2");
    layers[3] = act_relu_new();
    layers[4] = linear_new(512, 256, &r, "W3");
    layers[5] = act_relu_new();
    layers[6] = linear_new(256, 1, &r, "W4");
    QModel *qm = qmodel_new();
    for (int i = 0; i < 7; i++) qmodel_add(qm, layers[i]);
    qmodel_build(qm);
    Model *m = qmodel_model(qm);

    int N = 100000;
    float *X = randf(N * 1200, 11), *Y = randf(N, 12);
    for (int i = 0; i < N; i++) Y[i] = (Y[i] > 0) ? 1.0f : 0.0f;
    Optimizer *opt = optim_create(m->params, m->nparams, OPT_ADAM, 1e-3f);
    Trainer *tr = trainer_new_kind(m, opt, QLOSS_BCE, 0.0f, 0.5f, X, N, 1200, Y, 1, 2048, 1);

    omp_set_num_threads(threads);
    double t0 = now_sec();
    trainer_run(tr, 0);
    double dt = now_sec() - t0;
    printf("  MLP训练(65万参数) %2d 线程: %9.0f samples/s  (1 epoch/10万样本 %.1fs)\n",
           threads, (double)N / dt, dt);
    trainer_free(tr); optim_free(opt); qmodel_free(qm);
    free(X); free(Y);
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "gemm";
    int m = argc > 2 ? atoi(argv[2]) : 2048;
    int k = argc > 3 ? atoi(argv[3]) : 2048;
    int n = argc > 4 ? atoi(argv[4]) : 2048;
    int threads[6] = {1, 2, 4, 8, 16, 32};
    printf("=== CPU 并行扩展性基准（EPYC 9754，逻辑核=%d）===\n", omp_get_num_procs());
    if (strcmp(mode, "gemm") == 0)
        for (int i = 0; i < 6; i++) bench_gemm(m, k, n, 30, threads[i]);
    else
        for (int i = 0; i < 6; i++) bench_train(threads[i]);
    return 0;
}
