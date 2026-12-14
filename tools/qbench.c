/* ============================================================
 * qbench.c — v8.0.2 夜巡微基准（第一性原理优化的度量尺）
 *
 * 统计口径（与 bench_fusion v7 重写同源）：预热 → N 组交替重复 → 中位数 +
 * 全组极差；spread>30% 判噪。所有用例固定迭代数、固定数据（seed）。
 * 覆盖：本次夜巡要动的每条热路径（改前改后同尺同数据）。
 * ============================================================ */
#include "q_ops.h"
#include "q_gemm.h"
#include "q_tensor.h"
#include "q_random.h"
#include "q_layers.h"
#include "q_autograd.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static double now_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static Tensor *tmk(int nd, const int *sh, unsigned long long seed, float sc) {
    Tensor *t = tensor_create(nd, sh);
    RNG r = rng_create(seed);
    for (long i = 0; i < t->size; i++) t->data[i] = rng_normal(&r) * sc;
    return t;
}
typedef void (*BenchFn)(int iters);

static void run_one(const char *name, BenchFn fn, int iters, int reps) {
    double *v = (double *)malloc(sizeof(double) * reps);
    fn(iters); fn(iters);   /* 预热×2 */
    for (int rep = 0; rep < reps; rep++) {
        double t0 = now_sec();
        fn(iters);
        v[rep] = (now_sec() - t0) / iters;
    }
    qsort(v, reps, sizeof(double), cmp_d);
    double med = (reps & 1) ? v[reps/2] : 0.5*(v[reps/2-1]+v[reps/2]);
    double spread = (v[reps-1] - v[0]) / (med > 0 ? med : 1e-30);
    /* min 是最受干扰最少的观测（timeit 同款口径）；median 仅作参考 */
    printf("BENCH|%s|min=%.4f ms med=%.4f ms|spread=%.0f%%%s\n", name, v[0]*1000, med*1000, spread*100,
           spread > 0.30 ? " [噪]" : "");
    free(v);
}

/* ---- 1. 广播加（每层 Linear 的 bias-add：[512,256] ⊕ [1,256]） ---- */
static Tensor *g_A, *g_B;
static Var *g_va, *g_vb;
static void b_bcast_add(int iters) {
    for (int i = 0; i < iters; i++) {
        Var *y = q_add(g_va, g_vb);
        var_clear_graph(y);
    }
}
/* ---- 2. 广播乘（同形状对 gating 模式） ---- */
static void b_bcast_mul(int iters) {
    for (int i = 0; i < iters; i++) {
        Var *y = q_mul(g_va, g_vb);
        var_clear_graph(y);
    }
}
/* ---- 3. fused linear+ReLU（GEMM+mod 去除目标） ---- */
static Var *g_fx, *g_fw, *g_fb;
static void b_fused(int iters) {
    for (int i = 0; i < iters; i++) {
        Var *y = q_fused_linear_act(g_fx, g_fw, g_fb, Q_ACT_RELU, 0.0f);
        var_clear_graph(y);
    }
}
/* ---- 4. softmax 行方向 ---- */
static Var *g_sv;
static void b_softmax(int iters) {
    for (int i = 0; i < iters; i++) {
        Var *y = q_softmax(g_sv, 1);
        var_clear_graph(y);
    }
}
/* ---- 5. 2D 转置（注意力/优化器路径） ---- */
static Var *g_tv;
static void b_transpose(int iters) {
    for (int i = 0; i < iters; i++) {
        Var *y = q_transpose(g_tv, (int[2]){1, 0});
        var_clear_graph(y);
    }
}
/* ---- 6. concat（GLA/attention 的 cat） ---- */
static Var *g_cv;
static void b_concat(int iters) {
    for (int i = 0; i < iters; i++) {
        Var *y = q_concat((Var *[2]){g_cv, g_cv}, 2, 1);
        var_clear_graph(y);
    }
}
/* ---- 7. pow_scalar(x,2)（量化特征平方项） ---- */
static void b_pow2(int iters) {
    for (int i = 0; i < iters; i++) {
        Var *y = q_pow_scalar(g_sv, 2.0f);
        var_clear_graph(y);
    }
}
/* ---- 8. GEMM 512³（大头上限参照） ---- */
static Tensor *g_ga, *g_gb; static Tensor *g_gc;
static void b_gemm(int iters) {
    for (int i = 0; i < iters; i++) q_gemm(g_ga, 0, g_gb, 0, 1.0f, 0.0f, g_gc);
}
/* ---- 9. matmul 算子路径（含 tensor_create+zhint 目标） ---- */
static void b_matmul_op(int iters) {
    for (int i = 0; i < iters; i++) {
        Var *y = q_matmul(g_va, g_fw);
        var_clear_graph(y);
    }
}
/* ---- 10. layernorm ---- */
static void b_layernorm(int iters) {
    for (int i = 0; i < iters; i++) {
        Var *y = q_layernorm(g_sv, NULL, NULL, 256, 1e-5f);
        var_clear_graph(y);
    }
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    const char *rep_e = getenv("QBENCH_REPS");  int reps = rep_e ? atoi(rep_e) : 15;
    const char *itr_e = getenv("QBENCH_ITERS"); int iters = itr_e ? atoi(itr_e) : 30;
    printf("=== qbench v8.0.2 夜巡基线（median of %d reps × %d iters）===\n", reps, iters);

    /* 数据准备（固定 seed，改前改后同一数据） */
    g_A = tmk(2, (int[2]){512, 256}, 1, 1.0f);
    g_B = tmk(2, (int[2]){1, 256}, 2, 1.0f);
    g_va = var_input(g_A); g_vb = var_input(g_B);
    g_fx = var_input(g_A);
    { Tensor *W = tmk(2, (int[2]){256, 256}, 3, 0.05f);
      Tensor *b = tmk(2, (int[2]){1, 256}, 4, 0.1f);
      g_fw = var_param(W, "bw"); g_fb = var_param(b, "bb"); }
    g_sv = var_input(g_A);
    g_tv = var_input(g_A);
    g_cv = var_input(tmk(2, (int[2]){64, 256}, 5, 1.0f));
    g_ga = tmk(2, (int[2]){512, 512}, 6, 1.0f);
    g_gb = tmk(2, (int[2]){512, 512}, 7, 1.0f);
    g_gc = tensor_create(2, (int[2]){512, 512});

    run_one("bcast_add_512x256+b1x256", b_bcast_add, iters, reps);
    run_one("bcast_mul_512x256*b1x256", b_bcast_mul, iters, reps);
    run_one("fused_linear_relu_512x256x256", b_fused, iters, reps);
    run_one("softmax_512x256", b_softmax, iters, reps);
    run_one("transpose_512x256", b_transpose, iters, reps);
    run_one("concat_2x64x256", b_concat, iters, reps);
    run_one("pow2_512x256", b_pow2, iters, reps);
    run_one("gemm_512", b_gemm, iters < 10 ? iters : 10, reps);
    run_one("matmul_op_512x256x256", b_matmul_op, iters, reps);
    run_one("layernorm_512x256", b_layernorm, iters, reps);
    return 0;
}
