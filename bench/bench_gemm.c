/* ============================================================
 * bench_gemm.c — Quanta GEMM 纯 C 性能基准
 * 直接调用 C 层 q_gemm，无 Python FFI 开销
 * ============================================================ */
#include "q_gemm.h"
#include "q_tensor.h"
#include "q_cpuinfo.h"
#include "q_random.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static double bench_gemm(int M, int K, int N, int iters) {
    int a_shape[] = {M, K}, b_shape[] = {K, N}, c_shape[] = {M, N};
    RNG rng = rng_create(42);
    Tensor *A = tensor_zeros(2, a_shape);
    Tensor *B = tensor_zeros(2, b_shape);
    Tensor *C = tensor_zeros(2, c_shape);
    /* fill with random */
    for (int i = 0; i < A->size; i++) A->data[i] = rng_normal(&rng);
    for (int i = 0; i < B->size; i++) B->data[i] = rng_normal(&rng);
    /* warmup */
    for (int i = 0; i < 3; i++)
        q_gemm(A, 0, B, 0, 1.0f, 0.0f, C);
    /* timed */
    double t0 = now_ms();
    for (int i = 0; i < iters; i++)
        q_gemm(A, 0, B, 0, 1.0f, 0.0f, C);
    double t1 = now_ms();
    double ms = (t1 - t0) / iters;
    double gflops = 2.0 * M * N * K / (ms * 1e-3) / 1e9;
    printf("  %4dx%4dx%4d  %8.3f ms  %8.2f GFLOPS\n", M, K, N, ms, gflops);
    tensor_free(A); tensor_free(B); tensor_free(C);
    return gflops;
}

int main(void) {
    q_device_print();
    printf("\n=== Quanta GEMM Benchmark (pure C, no Python overhead) ===\n");
    printf("  %-16s %10s  %12s\n", "size", "ms", "GFLOPS");
    printf("  %s\n", "------------------------------------------------");
    
    double peak = 0;
    int sizes[][3] = {
        {64, 64, 64},
        {128, 128, 128},
        {256, 256, 256},
        {384, 384, 384},
        {512, 512, 512},
        {768, 768, 768},
        {1024, 1024, 1024},
        {2048, 256, 2048},
        {64, 4096, 64},
    };
    int n = sizeof(sizes) / sizeof(sizes[0]);
    
    for (int i = 0; i < n; i++) {
        int M = sizes[i][0], K = sizes[i][1], N = sizes[i][2];
        long long flop = 2LL * M * K * N;
        int iters = flop < 10LL*1000*1000 ? 100 :
                    flop < 100LL*1000*1000 ? 30 :
                    flop < 1000LL*1000*1000 ? 10 : 3;
        double g = bench_gemm(M, K, N, iters);
        if (g > peak) peak = g;
    }
    printf("  %s\n", "------------------------------------------------");
    printf("  Peak: %.2f GFLOPS\n", peak);
    return 0;
}
