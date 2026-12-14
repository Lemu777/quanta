/* bench_vs_torch.c —— Quanta q_gemm vs PyTorch 同尺寸 SGEMM 基准（Quanta 侧）
 *
 * 设计要点（Why）：
 *  1) 本机运行在 cgroup 容器内，cpu.max=400000/100000 → 真实配额 4 核，
 *     而 nproc/omp_get_num_procs() 会报 32（宿主逻辑核）。基准必须把线程数
 *     钉在真实配额上，否则 OpenMP 起 32 线程会被 CFS 节流，测出的是抖动而非性能。
 *     线程数：命令行 -t / 环境变量 QUANTA_BENCH_THREADS / 默认 4。
 *  2) 尺寸谱系与 bench_torch_ref.py 必须逐位一致，否则对比无意义。
 *  3) 计时 clock_gettime(CLOCK_MONOTONIC)（不受墙钟跳变影响）；FLOPs = 2*M*N*K。
 *  4) 每尺寸：先 warmup（暖 cache/暖线程池），再按单次耗时自适应标定迭代次数，
 *     使每个 rep 至少 TARGET_SEC，跑 NREPS 个 rep，报告中位数与最优值。
 *     小矩阵的 GFLOPS 天然低——那正是我们要暴露的调用开销/尾块代价。
 *  5) C 缓冲区跨迭代复用（beta=0 每次覆盖写），与 Python 侧 matmul(out=C) 对齐，
 *     两边都不把输出分配计入。
 *
 * 用法：./bench_vs_torch [csv_path] [-t threads]
 */
#include "q_tensor.h"
#include "q_gemm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define NREPS       5      /* 每尺寸重复测量次数 */
#define TARGET_SEC  0.25   /* 每个 rep 的目标耗时 */
#define MAX_ITERS   400000
#define MIN_ITERS   3

typedef struct {
    const char *tag;
    int M, N, K;
} Shape;

/* 与 bench_torch_ref.py 的 SHAPES 必须完全一致 */
static const Shape SHAPES[] = {
    /* 大方阵：吞吐上限 */
    {"sq512",            512,  512,  512},
    {"sq1024",          1024, 1024, 1024},
    {"sq2048",          2048, 2048, 2048},
    /* 长瘦 / 扁平：访存受限 */
    {"flat_4096x4096x64", 4096, 4096,   64},
    {"thin_64x64x4096",     64,   64, 4096},
    /* 小矩阵：调用开销与尾部处理 */
    {"tiny_96x8x3",         96,    8,    3},
    {"small_128",          128,  128,  128},
    /* 典型 Transformer 形状 */
    {"xf_512x2048x512",    512, 2048,  512},
    {"xf_512x512x2048",    512,  512, 2048},
};
#define NSHAPES ((int)(sizeof(SHAPES) / sizeof(SHAPES[0])))

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* 可复现伪随机（不用 rand()，避免 glibc 版本差异影响数据分布） */
static unsigned rs = 987654321u;
static float frand(void) {
    rs = rs * 1664525u + 1013904223u;
    return (float)((rs >> 8) & 0xFFFF) / 32768.0f - 1.0f;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* 正确性抽查：小尺寸对 naive 双精度参考做相对残差校验。
 * 目的：防止"很快但算错"的无意义数字进入交付物。 */
static int sanity_check(void) {
    const int m = 67, n = 53, k = 41;   /* 刻意非 MR/NR 倍数，打尾块路径 */
    int sha[2] = {m, k}, shb[2] = {k, n}, shc[2] = {m, n};
    Tensor *A = tensor_create(2, sha);
    Tensor *B = tensor_create(2, shb);
    Tensor *C = tensor_create(2, shc);
    if (!A || !B || !C) return -1;
    for (int i = 0; i < A->size; i++) A->data[i] = frand();
    for (int i = 0; i < B->size; i++) B->data[i] = frand();

    q_gemm(A, 0, B, 0, 1.0f, 0.0f, C);

    double num = 0.0, den = 0.0;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int p = 0; p < k; p++)
                s += (double)A->data[(size_t)i * k + p] * (double)B->data[(size_t)p * n + j];
            double got = C->data[(size_t)i * n + j];
            num += (got - s) * (got - s);
            den += s * s;
        }
    }
    double rel = sqrt(num / (den > 0.0 ? den : 1.0));
    tensor_free(A); tensor_free(B); tensor_free(C);
    printf("正确性抽查 GEMM(67x53x41) 相对残差 = %.3e  %s\n\n",
           rel, rel < 1e-5 ? "[OK]" : "[FAIL]");
    return rel < 1e-5 ? 0 : -1;
}

static int bench_one(const Shape *s, FILE *csv) {
    const int M = s->M, N = s->N, K = s->K;
    int sha[2] = {M, K}, shb[2] = {K, N}, shc[2] = {M, N};
    Tensor *A = tensor_create(2, sha);
    Tensor *B = tensor_create(2, shb);
    Tensor *C = tensor_create(2, shc);
    if (!A || !B || !C) {
        fprintf(stderr, "分配失败 %s\n", s->tag);
        if (A) tensor_free(A);
        if (B) tensor_free(B);
        if (C) tensor_free(C);
        return -1;
    }
    for (int i = 0; i < A->size; i++) A->data[i] = frand();
    for (int i = 0; i < B->size; i++) B->data[i] = frand();

    const double flop = 2.0 * (double)M * (double)N * (double)K;

    /* --- warmup：暖 OpenMP 线程池 + 首触页 + cache --- */
    for (int i = 0; i < 3; i++) q_gemm(A, 0, B, 0, 1.0f, 0.0f, C);

    /* --- 标定迭代次数：让每个 rep ≈ TARGET_SEC --- */
    double t0 = now_sec();
    q_gemm(A, 0, B, 0, 1.0f, 0.0f, C);
    double t_single = now_sec() - t0;
    if (t_single <= 0.0) t_single = 1e-9;
    long iters = (long)(TARGET_SEC / t_single);
    if (iters < MIN_ITERS) iters = MIN_ITERS;
    if (iters > MAX_ITERS) iters = MAX_ITERS;

    /* --- 正式测量：NREPS 个 rep，各自内部 iters 次 --- */
    double g[NREPS];
    for (int r = 0; r < NREPS; r++) {
        double a = now_sec();
        for (long i = 0; i < iters; i++) q_gemm(A, 0, B, 0, 1.0f, 0.0f, C);
        double dt = now_sec() - a;
        g[r] = flop * (double)iters / dt / 1e9;
    }

    double best = g[0];
    for (int r = 1; r < NREPS; r++) if (g[r] > best) best = g[r];
    qsort(g, NREPS, sizeof(double), cmp_double);
    double med = g[NREPS / 2];
    double ms_med = flop / (med * 1e9) * 1e3;

    printf("  %-20s M=%-5d N=%-5d K=%-5d iters=%-7ld  中位 %8.2f GFLOPS  最优 %8.2f  (%.4f ms/call)\n",
           s->tag, M, N, K, iters, med, best, ms_med);
    if (csv)
        fprintf(csv, "%s,%d,%d,%d,%.4f,%.4f,%.6f\n", s->tag, M, N, K, med, best, ms_med);

    tensor_free(A); tensor_free(B); tensor_free(C);
    return 0;
}

int main(int argc, char **argv) {
    const char *csv_path = NULL;
    int threads = 4;   /* 默认贴合 cgroup 4 核配额 */
    const char *env = getenv("QUANTA_BENCH_THREADS");
    if (env && *env) threads = atoi(env);

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (argv[i][0] != '-') csv_path = argv[i];
    }
    if (threads < 1) threads = 1;

#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    printf("=== Quanta q_gemm SGEMM 基准（OpenMP，线程数=%d，omp_get_num_procs()=%d 为宿主值不可信）===\n",
           threads, omp_get_num_procs());
#else
    printf("=== Quanta q_gemm SGEMM 基准（未启用 OpenMP，单线程；threads 参数 %d 被忽略）===\n", threads);
#endif
    printf("计时: clock_gettime(CLOCK_MONOTONIC)   FLOPs = 2*M*N*K   reps=%d 取中位数\n\n", NREPS);

    if (sanity_check() != 0) {
        fprintf(stderr, "正确性抽查失败，拒绝输出性能数字。\n");
        return 1;
    }

    FILE *csv = NULL;
    if (csv_path) {
        csv = fopen(csv_path, "w");
        if (!csv) { fprintf(stderr, "无法写入 %s\n", csv_path); return 1; }
        fprintf(csv, "tag,M,N,K,gflops_median,gflops_best,ms_median\n");
    }

    int rc = 0;
    for (int i = 0; i < NSHAPES; i++)
        if (bench_one(&SHAPES[i], csv) != 0) rc = 1;

    if (csv) fclose(csv);
    printf("\n完成。%s\n", csv_path ? csv_path : "(未写 CSV)");
    return rc;
}
