/* 融合算子性能基准（v7 重写统计方法）
 *
 * v6 版基准的三个方法缺陷（实测会让数字漂到不可用的程度，例如同一台机器
 * 同一份代码，GELU 一会儿 0.31x 一会儿 0.53x）：
 *   1) 无预热：头几十次迭代要把 arena/页表焐热，直接被平均进结果；
 *   2) 只报单次平均：没有方差，无法判断差异是否大于噪声；
 *   3) 被测代码若算错，基准照样给出漂亮数字 —— 性能声明必须建立在正确性之上。
 *
 * v7 做法：预热 → N 组交替重复（fused/参考 交替，抵消漂移与频率起伏）→
 *           报中位数与相对极差 → **先校验正确性，不正确则标记 UNTRUSTED 不出 speedup**。
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include "q_tensor.h"
#include "q_autograd.h"
#include "q_ops.h"
#include "q_random.h"

static double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmp_d);
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* 非融合参考路径：matmul + add + act */
static Var *ref_linear_act(Var *x, Var *W, Var *b, int act_type, float ap) {
    Var *y_mm = q_matmul(x, W);
    Var *y_add = q_add(y_mm, b);
    switch (act_type) {
        case Q_ACT_NONE:       return y_add;
        case Q_ACT_RELU:       return q_relu(y_add);
        case Q_ACT_GELU:       return q_gelu(y_add);
        case Q_ACT_TANH:       return q_tanh(y_add);
        case Q_ACT_SIGMOID:    return q_sigmoid(y_add);
        case Q_ACT_SILU:       return q_silu(y_add);
        case Q_ACT_LEAKY_RELU: return q_leaky_relu(y_add, ap);
        default:               return y_add;
    }
}

static void bench_fused_linear(int batch, int in_dim, int out_dim, int act_type,
                               const char *name, int reps) {
    RNG r = rng_create(42);
    Tensor *xt = tensor_create(2, (int[2]){batch, in_dim});
    Tensor *Wt = tensor_create(2, (int[2]){in_dim, out_dim});
    Tensor *bt = tensor_create(2, (int[2]){1, out_dim});
    for (int i = 0; i < xt->size; i++) xt->data[i] = rng_uniform_range(&r, -1.0f, 1.0f);
    for (int i = 0; i < Wt->size; i++) Wt->data[i] = rng_uniform_range(&r, -0.5f, 0.5f);
    for (int i = 0; i < bt->size; i++) bt->data[i] = rng_uniform_range(&r, -0.1f, 0.1f);

    const float AP = 0.01f;
    Var *x = var_input(xt), *W = var_param(Wt, "W"), *b = var_param(bt, "b");

    /* ---- 0. 正确性前置校验：数值不一致就不许谈性能 ---- */
    int correct = 1; double worst = 0.0;
    {
        Var *yf = q_fused_linear_act(x, W, b, act_type, AP);
        Var *yr = ref_linear_act(x, W, b, act_type, AP);
        if (!yf || !yr) { correct = 0; }
        else {
            for (long i = 0; i < yf->data->size; i++) {
                double a = yf->data->data[i], c = yr->data->data[i];
                double rel = fabs(a - c) / (fabs(c) + 1e-6);
                if (rel > worst) worst = rel;
            }
            correct = worst < 1e-4;
        }
        if (yf) var_clear_graph(yf);
        if (yr) var_clear_graph(yr);
    }

    int niter = 50;
    { const char *ni = getenv("QUANTA_BENCH_ITERS"); if (ni && atoi(ni) > 0) niter = atoi(ni); }
    double *tf = (double *)malloc(sizeof(double) * reps);
    double *tr = (double *)malloc(sizeof(double) * reps);

    /* ---- 1. 预热（两侧各一次，把 arena/页表/分支预测焐热） ---- */
    for (int i = 0; i < 10; i++) {
        Var *a = q_fused_linear_act(x, W, b, act_type, AP); var_clear_graph(a);
        Var *c = ref_linear_act(x, W, b, act_type, AP);     var_clear_graph(c);
    }

    /* ---- 2. 交替重复：同一次迭代里两侧相邻，抵消机器漂移 ---- */
    for (int rep = 0; rep < reps; rep++) {
        double t0 = get_time_sec();
        for (int i = 0; i < niter; i++) { Var *y = q_fused_linear_act(x, W, b, act_type, AP); var_clear_graph(y); }
        double t1 = get_time_sec();
        for (int i = 0; i < niter; i++) { Var *y = ref_linear_act(x, W, b, act_type, AP); var_clear_graph(y); }
        double t2 = get_time_sec();
        tf[rep] = (t1 - t0) / niter;
        tr[rep] = (t2 - t1) / niter;
    }
    double mf = median(tf, reps), mr = median(tr, reps);
    /* 稳定性用「全组极差 / 中位数」度量。>30% 说明这台机器此刻不可用于计时，
     * 此时 speedup 只当参考，不当结论 —— 报数而不报噪声，是基准最常见的骗法。 */
    double fmin = tf[0], fmax = tf[0], rmin = tr[0], rmax = tr[0];
    for (int i = 1; i < reps; i++) {
        if (tf[i] < fmin) fmin = tf[i];
        if (tf[i] > fmax) fmax = tf[i];
        if (tr[i] < rmin) rmin = tr[i];
        if (tr[i] > rmax) rmax = tr[i];
    }
    double spread_f = (fmax - fmin) / (mf > 0 ? mf : 1.0);
    double spread_r = (rmax - rmin) / (mr > 0 ? mr : 1.0);
    double spread = spread_f > spread_r ? spread_f : spread_r;
    int noisy = spread > 0.30;
    const char *verdict = !correct ? "[正确性未过，不评价性能]"
                          : (noisy ? "[噪声大，仅参考]" : "[稳定]");
    printf("  %-20s fused=%7.3f ms  ref=%7.3f ms  speedup=%.2fx  spread=%5.0f%%  %s\n",
           name, mf * 1000, mr * 1000,
           (correct && mf > 0) ? mr / mf : 0.0, spread * 100.0, verdict);
    if (!correct) printf("      └ 融合与参考最大相对偏差 %.2e（阈值 1e-4）\n", worst);

    free(tf); free(tr);
    var_free(x); var_free(W); var_free(b);
    tensor_free(xt); tensor_free(Wt); tensor_free(bt);
}

int main(void) {
    int reps = 7;
    const char *e = getenv("QUANTA_BENCH_REPS");
    if (e && atoi(e) >= 3) reps = atoi(e);
    printf("=== 融合算子性能基准（v7 统计方法）===\n");
    printf("配置: batch=256, in=512, out=256; 每次 %d 迭代，%d 组交替重复取中位数\n", 50, reps);
    printf("说明: 每组报中位数与全组极差；spread>30%% 判为噪声（机器在忙），只当参考。\n");
    printf("      可调: QUANTA_BENCH_REPS=7 QUANTA_BENCH_ITERS=50；独占核请用 taskset -c 0-N\n\n");

    printf("--- Fused Linear + Act 前向 ---\n");
    bench_fused_linear(256, 512, 256, Q_ACT_NONE,       "Linear (bias only)", reps);
    bench_fused_linear(256, 512, 256, Q_ACT_RELU,       "Linear+ReLU", reps);
    bench_fused_linear(256, 512, 256, Q_ACT_GELU,       "Linear+GELU", reps);
    bench_fused_linear(256, 512, 256, Q_ACT_TANH,       "Linear+Tanh", reps);
    bench_fused_linear(256, 512, 256, Q_ACT_SIGMOID,    "Linear+Sigmoid", reps);
    bench_fused_linear(256, 512, 256, Q_ACT_SILU,       "Linear+SiLU", reps);
    bench_fused_linear(256, 512, 256, Q_ACT_LEAKY_RELU, "Linear+LeakyReLU", reps);

    printf("\n--- 小尺寸（移动端场景）---\n");
    bench_fused_linear(32, 128, 64, Q_ACT_RELU, "Linear+ReLU (small)", reps);
    bench_fused_linear(32, 128, 64, Q_ACT_GELU, "Linear+GELU (small)", reps);

    printf("\n--- 大尺寸（服务器场景）---\n");
    bench_fused_linear(512, 1024, 512, Q_ACT_RELU, "Linear+ReLU (large)", reps);
    bench_fused_linear(512, 1024, 512, Q_ACT_GELU, "Linear+GELU (large)", reps);

    printf("\nDone.\n");
    return 0;
}
