/* q_blockquant.c —— 固定小块（32 元素）int8 对称量化
 * API 契约 / 缓冲区布局 / 与 GGML Q8_0 的取舍差异见 include/q_blockquant.h。
 * 零依赖（libc + libm），纯标量、无并行归约 → 逐位可复现。 */
#include "q_blockquant.h"
#include <math.h>
#include <stdlib.h>

static int qbq_nscales(int n) { return (n + QBQ_BLOCK - 1) / QBQ_BLOCK; }

long qbq_enc_bytes(int n) {
    if (n < 0) return 0; /* 无效长度按 no-op 语义给 0，不做负数回绕 */
    return (long)n + (long)qbq_nscales(n) * (long)sizeof(float);
}

void qbq_encode(const float *x, int n, int8_t *q_out, float *s_out) {
    if (!x || !q_out || !s_out || n <= 0) return;
    int nb = qbq_nscales(n);
    for (int b = 0; b < nb; b++) {
        int lo = b * QBQ_BLOCK;
        int hi = lo + QBQ_BLOCK;
        if (hi > n) hi = n; /* 行尾/序列尾短块 */
        float amax = 0.0f;
        int nonsane = 0;
        for (int i = lo; i < hi; i++) {
            float a = fabsf(x[i]);
            if (!(a <= INFINITY)) nonsane = 1;      /* NaN：任何比较皆 false */
            if (a > amax) amax = a;
        }
        /* S115（审计 A11/D1）：旧写法 `if (a > amax)` 会**无视** NaN（amax 取别的元素），
         *   随后 (int)lrintf(NaN/scale) 属未定义行为、饱和后变成一个看似合法的 int8 码；
         *   块内含 ±Inf 时 amax=inf ⇒ scale=inf ⇒ 有限元素全编成 0，反量化 0*inf=NaN
         *   —— 一个 Inf 污染整块 32 个值，全程零日志。现在显式侦测并给可检测标记。 */
        if (nonsane || amax == INFINITY) {
            s_out[b] = NAN;
            for (int i = lo; i < hi; i++) q_out[i] = 0;
            continue;
        }
        float scale = amax / (float)127;
        if (!(amax > 0.0f) || !(scale > 0.0f)) {
            /* amax==0、或 amax 小到使 scale 下溢为 0（极端非规格化）：
             * 该块整块置 0 码 + scale=0；反量化误差 ≤ amax ≤ ~1e-43，可忽略。 */
            s_out[b] = 0.0f;
            for (int i = lo; i < hi; i++) q_out[i] = 0;
            continue;
        }
        s_out[b] = scale;
        for (int i = lo; i < hi; i++) {
            /* 就近取整（lrintf，默认 FE_TONEAREST → ties-to-even，与 GGML Q8_0
             * 的 nearbyint 同族），再显式饱和到 [-127,127] 保 0 码点对称域。 */
            int v = (int)lrintf(x[i] / scale);
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            q_out[i] = (int8_t)v;
        }
    }
}

void qbq_decode(const int8_t *q, const float *s, int n, float *x_out) {
    if (!q || !s || !x_out || n <= 0) return;
    /* 乘法顺序固定 q*scale：反量化结果逐位确定，可复现纪律要求。 */
    for (int i = 0; i < n; i++) x_out[i] = (float)q[i] * s[i / QBQ_BLOCK];
}

float qbq_roundtrip_rmse(const float *x, int n) {
    if (!x || n <= 0) return 0.0f;
    int nb = qbq_nscales(n);
    int8_t *q = (int8_t *)malloc((size_t)n);
    float *sc = (float *)malloc((size_t)nb * sizeof(float));
    float *dq = (float *)malloc((size_t)n * sizeof(float));
    if (!q || !sc || !dq) { free(q); free(sc); free(dq); return -1.0f; }
    qbq_encode(x, n, q, sc);
    qbq_decode(q, sc, n, dq);
    float acc = 0.0f;
    for (int i = 0; i < n; i++) { float d = x[i] - dq[i]; acc += d * d; }
    free(q); free(sc); free(dq);
    return sqrtf(acc / (float)n);
}

void qbq_dot_rows(const int8_t *aq, const float *as, int T, int C,
                  const int8_t *b, float b_scale, float *y) {
    if (!aq || !as || !b || !y || T <= 0 || C <= 0) return;
    int nb = qbq_nscales(C); /* as 按「逐行独立块量化」堆叠：长度 T*nb */
    for (int i = 0; i < T; i++) {
        const int8_t *ar = aq + (size_t)i * C;
        const float *asr = as + (size_t)i * nb;
        float sum = 0.0f;
        for (int blk = 0; blk < nb; blk++) {
            int lo = blk * QBQ_BLOCK;
            int hi = lo + QBQ_BLOCK;
            if (hi > C) hi = C;
            int32_t acc = 0; /* 块内 int32 累加，上界 32*127*127=516098，无溢出 */
            for (int k = lo; k < hi; k++)
                acc += (int32_t)ar[k] * (int32_t)b[k];
            sum += asr[blk] * (float)acc; /* 逐块 scale 校正，块序固定 → 逐位可复现 */
        }
        y[i] = sum * b_scale;
    }
}
