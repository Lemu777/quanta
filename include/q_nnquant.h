#ifndef Q_NNQUANT_H
#define Q_NNQUANT_H

#include <stddef.h>
#include <stdint.h>

/* ============================================================
 * q_nnquant —— 神经网络对称量化（int8）
 *
 * ⚠️ 区别于 q_quant.h：该文件是「金融量化」，本文件是「神经网络量化」。
 * 二者不可混用。本模块为 CPU 大规模推理的带宽/体积降本提供原语。
 *
 * 对称量化：scale = max|x| / 127；q = round(x/scale) ∈ [-127, 127]（保留 0 码点）。
 * 反量化：x̂ = q * scale。
 * ============================================================ */

/* 对称量化编码：x[n] → (scale, q[n]) */
void nnquant_sym_encode(const float *x, int n, float *out_scale, int8_t *out_q);

/* 对称量化解码：q[n] → y[n] = q * scale */
void nnquant_sym_decode(const int8_t *q, int n, float scale, float *out_y);

/* int8 矩阵乘：C = A @ B（tB=0）或 A @ B^T（tB=1），要求 cA == rB。
 * 反量化：C[i,j] = acc[i,j] * sa[i] * sb[output_j]，int32 累加（朴素内核，
 * 先保证正确性；后续可换 AVX2 vpmaddubsw 加速）。
 *   A [rA, cA] 行主序，sa 长度 rA（逐激活行/token 量化）；
 *   B [rB, cB] 行主序，sb 长度 = tB? rB : cB（逐输出行/列 量化）。
 * 激活按 token 逐行量化、权重按输出通道逐行/列量化，正是推理量化所需。 */
void q_gemm_int8(const int8_t *A, int rA, int cA, const float *sa,
                 const int8_t *B, int rB, int cB, const float *sb, int tB, float *C);

#endif
