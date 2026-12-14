#ifndef Q_GEMM_H
#define Q_GEMM_H

#include "q_tensor.h"

/* ============================================================
 * 高性能 SGEMM（quanta 性能底座核心）
 * ------------------------------------------------------------
 * 计算  C = alpha * A * B + beta * C
 *   - A: [m,k] 若 transA=0；[k,m] 若 transA=1
 *   - B: [k,n] 若 transB=0；[n,k] 若 transB=1
 *   - C: [m,n]
 * 支持任意连续 / 视图布局（按 stride 读取，按 stride 写回）。
 *
 * 优化手段：
 *   - 缓存分块（MC×KC × KC×NC），算术强度逼近峰值；
 *   - AVX2+FMA 1×8 微内核（运行时 cpuid 派发，标量回退保可移植）；
 *   - OpenMP 对 (ic,jc) 块网格 collapse(2) 多核并行，C 块互不写交，无竞争。
 * 数值等价于原朴素 matmul（前向 / 反向对拍一致）。
 * ============================================================ */

void q_gemm(const Tensor *A, int transA,
            const Tensor *B, int transB,
            float alpha, float beta,
            Tensor *C);

#endif /* Q_GEMM_H */
