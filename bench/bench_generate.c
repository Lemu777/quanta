/* Quanta 端到端生成基准（R93/R94）：实证"单台多核 CPU 能跑多大 Transformer"。
 *
 * 流程：建模型 → int8 量化权重 → int8 KV-cache 批量预填充长上下文 T → 自回归解码 N 个新 token。
 * 输出：预填充/解码吞吐（tok/s，含批量 B）、KV-cache 显存（int8 vs fp32）、权重体积（int8 vs fp32）。
 * 正确性守门：单序列 fp32-KV step(末位) ≡ full(末位)（金标准不变式）。
 *
 * 用法：cc -O3 -Iinclude bench/bench_generate.c -o bench/bench_generate -L. -lquanta -lm -fopenmp
 *       OMP_NUM_THREADS=N ./bench/bench_generate [D] [H] [dff] [nl] [vocab] [T] [N] [B]
 */
#include "q_generate.h"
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

int main(int argc, char **argv) {
    int D = argc > 1 ? atoi(argv[1]) : 256;
    int H = argc > 2 ? atoi(argv[2]) : 8;
    int dff = argc > 3 ? atoi(argv[3]) : 512;
    int nl = argc > 4 ? atoi(argv[4]) : 6;
    int vocab = argc > 5 ? atoi(argv[5]) : 32000;
    int T = argc > 6 ? atoi(argv[6]) : 1024;     /* 上下文长度 */
    int N = argc > 7 ? atoi(argv[7]) : 64;        /* 新生成 token 数 */
    int B = argc > 8 ? atoi(argv[8]) : 1;         /* 批量序列数 */
    if (D % H != 0) { fprintf(stderr, "D 必须被 H 整除\n"); return 1; }

    printf("=== Quanta 端到端生成基准 (CPU) ===\n");
    printf("模型: D=%d H=%d dff=%d nl=%d vocab=%d | 上下文 T=%d 新token N=%d 批量 B=%d | OMP_THREADS=%d\n",
           D, H, dff, nl, vocab, T, N, B, omp_get_max_threads());

    GenModel *m = gen_model_new(D, H, dff, nl, vocab, 10000.0f, 12345);
    if (!m) { fprintf(stderr, "gen_model_new 失败\n"); return 1; }
    gen_model_quantize_int8(m);

    /* 权重体积（int8 量化后） */
    long w_fp32 = 0, w_int8 = 0;
    for (int l = 0; l < nl; l++) {
        w_fp32 += (long)(11 * D * D + 2 * D * dff + dff * D) * (long)sizeof(float);
        w_int8  += (long)(7 * D * D + 2 * D * dff + dff * D) * 1L
                 + (long)(7 * D + 2 * dff + D) * (long)sizeof(float);
    }
    w_fp32 += (long)vocab * D * (long)sizeof(float);
    w_int8  += (long)vocab * D * 1L + (long)vocab * (long)sizeof(float);
    printf("权重体积: fp32=%.1f MB  int8=%.1f MB  节省=%.2fx\n",
           w_fp32 / 1e6, w_int8 / 1e6, (double)w_fp32 / w_int8);

    float *prompt = randf(B * T * D, 777);

    /* ---- 批量预填充（int8 KV-cache）---- */
    KVCache **c = (KVCache **)malloc(sizeof(KVCache *) * nl);
    for (int l = 0; l < nl; l++) c[l] = gen_kvcache_new_int8(B, H, D / H, T + N + 8);
    float *logits = (float *)malloc(sizeof(float) * (size_t)B * vocab);
    float *xt = (float *)malloc(sizeof(float) * (size_t)B * D);
    double t0 = now_sec();
    for (int t = 0; t < T; t++) {
        for (int b = 0; b < B; b++)
            memcpy(xt + (size_t)b * D, prompt + (size_t)(b * T + t) * D, sizeof(float) * D);
        gen_step_int8(m, c, nl, xt, B, t, logits);
    }
    double t1 = now_sec();
    double prefill_tps = (double)(B * T) / (t1 - t0);
    printf("预填充: %d token(批量B=%d,共%d) / %.3f s = %.1f tok/s (%.1f tok/s·seq)\n",
           B * T, B, B * T, t1 - t0, prefill_tps, prefill_tps / B);

    /* ---- 批量解码 N 个新 token（自回归）---- */
    float *next_emb = randf(B * N * D, 4242);
    int *out = (int *)malloc(sizeof(int) * (size_t)B * N);
    double t2 = now_sec();
    gen_generate_int8(m, c, B, T, N, prompt, next_emb, out, 1.0f);
    double t3 = now_sec();
    double decode_tps = (double)(B * N) / (t3 - t2);
    printf("解码:   %d token(批量B=%d,共%d) / %.3f s = %.1f tok/s (%.1f ms/token·seq)\n",
           B * N, B, B * N, t3 - t2, decode_tps, 1000.0 / decode_tps * B);

    /* ---- KV-cache 显存（int8 vs fp32，含批量 B）---- */
    size_t kv_int8 = (size_t)2 * B * H * (T + N) * (D / H) * 1
                   + (size_t)2 * B * H * (T + N) * sizeof(float);
    size_t kv_fp32 = (size_t)2 * B * H * (T + N) * (D / H) * sizeof(float);
    printf("KV-cache 显存(@T+N=%d,B=%d): int8=%.2f MB  fp32=%.2f MB  节省=%.2fx\n",
           T + N, B, kv_int8 / 1e6, kv_fp32 / 1e6, (double)kv_fp32 / kv_int8);

    /* ---- 正确性守门：单序列 fp32-KV step(末位) ≡ full(末位)（金标准不变式）---- */
    float *full = (float *)malloc(sizeof(float) * (size_t)T * vocab);
    gen_forward_full_int8(m, prompt, 1, T, full);
    KVCache **cf = (KVCache **)malloc(sizeof(KVCache *) * nl);
    for (int l = 0; l < nl; l++) cf[l] = gen_kvcache_new(1, H, D / H, T + 8);
    float *logits_f = (float *)malloc(sizeof(float) * vocab);
    for (int t = 0; t < T; t++) {
        memcpy(xt, prompt + (size_t)t * D, sizeof(float) * D);
        gen_step_int8(m, cf, nl, xt, 1, t, logits_f);
    }
    float md = 0.0f;
    for (int v = 0; v < vocab; v++) { float d = fabsf(logits_f[v] - full[(size_t)(T - 1) * vocab + v]); if (d > md) md = d; }
    printf("正确性守门(fp32-KV): step(末位) vs full(末位) max|Δ| = %.3e  %s\n", md, md < 1e-2f ? "PASS" : "FAIL");
    for (int l = 0; l < nl; l++) gen_kvcache_free(cf[l]);
    free(cf); free(logits_f);

    for (int l = 0; l < nl; l++) gen_kvcache_free(c[l]);
    free(c); free(prompt); free(next_emb); free(out); free(logits); free(xt); free(full);
    gen_model_free(m);
    printf("=== 基准结束 ===\n");
    return 0;
}
