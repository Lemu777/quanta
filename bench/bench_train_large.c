/* R103: 大规模参数 CPU 训练实证（亿级参数 Transformer）
 *
 * 目标：用 quanta C 底座在 CPU 上训练 ~1 亿参数 Transformer（QK-Norm 稳定训练），
 * 实测：参数量 / 训练吞吐（samples/s）/ 内存 RSS / 能效估算（FLOPs/W）。
 * 配置：D=1024, H=16, dff=4096, nl=8, T=32（序列长度）。
 *
 * 用法：./bench_train_large [nl] [N样本] [batch]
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
#include <time.h>
#include <omp.h>

static double now(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
static float *randf(int n, unsigned s) {
    float *a = (float *)malloc((size_t)n * sizeof(float));
    srand(s);
    for (int i = 0; i < n; i++) a[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
    return a;
}
static long rss_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256]; long kb = 0;
    while (f && fgets(line, sizeof line, f))
        if (sscanf(line, "VmRSS: %ld kB", &kb) == 1) break;
    if (f) fclose(f);
    return kb;
}

int main(int argc, char **argv) {
    int nl = argc > 1 ? atoi(argv[1]) : 8;
    int N = argc > 2 ? atoi(argv[2]) : 512;      /* 训练样本数 */
    int batch = argc > 3 ? atoi(argv[3]) : 128;
    int D = 1024, H = 16, dff = 4096, T = 32;
    int in_dim = T * D;

    RNG r = rng_create(20260819);
    Layer **layers = (Layer **)malloc(sizeof(Layer *) * nl);
    for (int i = 0; i < nl; i++)
        layers[i] = transformer_block_new_norm(D, H, dff, &r, 0, 10000.0f, 0);
    Layer *head = linear_new(in_dim, 1, &r, "head");
    QModel *qm = qmodel_new();
    for (int i = 0; i < nl; i++) qmodel_add(qm, layers[i]);
    qmodel_add(qm, head);
    qmodel_build(qm);
    Model *m = qmodel_model(qm);

    long nparams = 0;
    for (int i = 0; i < qmodel_nparams(qm); i++) nparams += qmodel_param_size(qm, i);  /* 参数元素数 */
    printf("=== R103 大规模参数 CPU 训练实证 ===\n");
    printf("模型: Transformer(D=%d,H=%d,dff=%d,nl=%d,T=%d)  参数=%.2f M (%ld)\n",
           D, H, dff, nl, T, nparams / 1e6, nparams);
    printf("输入维度: %d (T×D)  样本=%d batch=%d  OMP_MAX_THREADS=%d\n",
           in_dim, N, batch, omp_get_max_threads());

    float *X = randf(N * in_dim, 1), *Y = randf(N, 2);
    for (int i = 0; i < N; i++) Y[i] = (Y[i] > 0) ? 1.0f : 0.0f;
    Optimizer *opt = optim_create(m->params, m->nparams, OPT_ADAMW, 3e-4f);
    Trainer *tr = trainer_new_kind(m, opt, QLOSS_BCE, 0.0f, 0.5f, X, N, in_dim, Y, 1, batch, 1);

    long rss0 = rss_kb();
    double t0 = now();
    float best = trainer_run(tr, 0);
    double dt = now() - t0;
    long rss = rss_kb() - rss0;
    double tps = (double)N / dt;

    /* 训练 FLOPs/样本 ≈ 6×参数量×T（前向+反向的经验系数 6），能效 = FLOPs/s / W */
    double flops_sample = 6.0 * nparams * T;
    double gfps = tps * flops_sample / 1e9;
    double epoch_tflop = tps * flops_sample / 1e12;
    printf("训练: %.0f samples/s  (%.2f s/epoch)  best_loss=%.4f\n", tps, dt, best);
    printf("算力: %.1f GFLOPs 训练等效  (%.3f TFLOPs/epoch)\n", gfps, epoch_tflop);
    printf("内存: RSS 增量 ≈ %.0f MB\n", rss / 1024.0);
    printf("能效: 估算 %.1f GFLOPs/W （按整机 100W 估算，含 IO）\n", gfps / 100.0);

    trainer_free(tr); optim_free(opt); qmodel_free(qm);
    free(layers); free(X); free(Y);
    return 0;
}
