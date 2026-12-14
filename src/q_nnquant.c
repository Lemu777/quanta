/* q_nnquant.c —— 神经网络对称量化（int8）+ int8 矩阵乘
 * 详见 include/q_nnquant.h（API 契约与注意事项）。 */
#include "q_nnquant.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>    /* S116：溢出闸门需要 fprintf/stderr */

void nnquant_sym_encode(const float *x, int n, float *out_scale, int8_t *out_q) {
    float amax = 0;
    int nonsane = 0;
    for (int i = 0; i < n; i++) {
        float a = fabsf(x[i]);
        if (!(a <= INFINITY)) nonsane = 1;            /* S115b：NaN 不再被 `a > amax` 静默跳过 */
        if (a > amax) amax = a;
    }
    if (nonsane) { *out_scale = NAN; for (int i = 0; i < n; i++) out_q[i] = 0; return; }
    float scale = amax > 1e-12f ? amax / 127.0f : 1.0f;
    for (int i = 0; i < n; i++) {
        int v = (int)lroundf(x[i] / scale);
        if (v > 127) v = 127;
        else if (v < -127) v = -127;
        out_q[i] = (int8_t)v;
    }
    *out_scale = scale;
}

void nnquant_sym_decode(const int8_t *q, int n, float scale, float *y) {
    for (int i = 0; i < n; i++) y[i] = (float)q[i] * scale;
}

void q_gemm_int8(const int8_t *A, int rA, int cA, const float *sa,
                 const int8_t *B, int rB, int cB, const float *sb, int tB, float *C) {
    /* 维度守卫：tB=0 时 C=A@B 要求 cA==rB；tB=1 时 C=A@B^T 要求 cA==cB。
     * 不符则静默无操作（不做越界写）。
     * sa 长度 rA（逐激活行/token）；sb 长度 = tB? rB : cB（逐输出列/行）。
     * 反量化：C[i,j] = acc[i,j] * sa[i] * sb[output_j]。 */
    if (tB ? (cA != cB) : (cA != rB)) return;
    if ((long long)cA * 16129LL > 2147483647LL) {   /* S116（审计 D2）：int32 累加器上界
                                                       *   127*127*cA，超限会回绕成任意错值且无日志。 */
        fprintf(stderr, "quanta[ERROR]: q_gemm_int8 cA=%d 会使 int32 累加溢出（上限 133143）\n", cA);
        return;
    }
    int outcols = tB ? rB : cB;
    for (int i = 0; i < rA; i++) {
        const int8_t *ar = A + (size_t)i * cA;
        float *Cr = C + (size_t)i * outcols;
        for (int j = 0; j < outcols; j++) {
            int32_t acc = 0;
            if (tB) {
                const int8_t *br = B + (size_t)j * cB;
                for (int k = 0; k < cA; k++)
                    acc += (int32_t)ar[k] * (int32_t)br[k];
            } else {
                for (int k = 0; k < cA; k++)
                    acc += (int32_t)ar[k] * (int32_t)B[(size_t)k * cB + j];
            }
            Cr[j] = sa[i] * sb[j] * (float)acc;
        }
    }
}
