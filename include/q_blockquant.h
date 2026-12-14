#ifndef Q_BLOCKQUANT_H
#define Q_BLOCKQUANT_H

#include <stdint.h>
#include <stddef.h>

/* ============================================================
 * q_blockquant —— 固定小块（32 元素）int8 对称量化（v8 新增，零改动既有模块）
 *
 * 借鉴对象：llama.cpp / GGML 的 Q8_0 —— 每 32 个元素一块、块内独立 amax/scale。
 * 与 GGML 的差异（刻意的取舍，不照抄）：
 *   1) scale 用 float32 而非 fp16：fp16 scale 本身带 ~5e-4 相对表示误差，会乘性
 *      污染整块 32 个反量化值；float32 把 scale 误差推到 ~6e-8。代价：每 32 元素
 *      元数据从 2B → 4B（每元素位宽 34/32 → 36/32 bit，+5.9%），用位宽换精度。
 *   2) 保留 [-127,127] 对称域（0 码点保留、饱和截断），与 Q8_0 同族做法。
 *
 * 动机：q_nnquant 的「整行/整列一个 scale」在含离群值的权重行上被 max|x| 拉爆
 * 步长（v8 自主发现 F13：LM head int8 路径 mm_int8_t1 按输出行 scale，
 * P13 探针 rms_rel_err=0.0053 即该粒度基线）。块量化把离群值的影响限制在
 * 其所在的 32 元素小块内。
 *
 * 编码缓冲区顺序布局（qbq_enc_bytes 说明）：
 *   byte 偏移:  0 ............. n-1 | n .............. n+4*ns-1
 *   内容      :  q[0..n-1] (int8)   |  s[0..ns-1] (float32LE)   ns = (n+31)/32
 *   总字节    :  n + 4*ceil(n/32)。scale 区起始偏移 = n，不保证 4B 对齐，
 *   序列化/反序列化请用 memcpy 搬运（简单顺序布局，不引入对齐 padding）。
 * ============================================================ */

#define QBQ_BLOCK 32

/* 编码缓冲区（q 区 + s 区顺序布局）所需总字节数；n<0 → 0。 */
long qbq_enc_bytes(int n);

/* 块对称量化编码：x[n] → 每块 q_out[n] + s_out[ceil(n/32)]。
 * 每块：amax=max|x|，scale=amax/127；q = lrintf(x/scale) 就近取整后显式饱和
 * 到 [-127,127]（默认舍入模式 FE_TONEAREST：half-to-even，与 GGML Q8_0 同族）。
 * amax==0（或 scale 下溢为 0）→ 该块 scale=0、q 全 0。
 * 校验：x/q_out/s_out 任一为 NULL 或 n<=0 → no-op。NaN/Inf 输入未定义。 */
void qbq_encode(const float *x, int n, int8_t *q_out, float *s_out);

/* 逐块反量化：x_out[i] = (float)q[i] * s[i/32]。
 * 乘法顺序固定为 q*scale（左侧为整数码），保证逐位可复现。
 * 校验：任一 NULL 或 n<=0 → no-op。 */
void qbq_decode(const int8_t *q, const float *s, int n, float *x_out);

/* 往返均方根误差 sqrt(mean((x - dequant(quant(x)))^2))，供测试/工具复用。
 * 校验：x 为 NULL 或 n<=0 → 0.0f；内部缓冲分配失败 → -1.0f。 */
float qbq_roundtrip_rmse(const float *x, int n);

/* 块量化 int8 点积核：A[T x C] 逐「行」独立块量化（每行 32 元素一块；行尾块可短），
 * as 长度 = T * ceil(C/32)，行优先（即对每行各调用一次 qbq_encode 的堆叠）。
 * b[C] 为 int8 量化 + 单一 float scale（b_scale）。
 *   y[i] = b_scale * sum_blk( as[i*nb+blk] * (int32)sum_{k in blk} aq[i*C+k]*b[k] )
 * int32 块内累加不会溢出（32*127*127 = 516098 << 2^31），随后逐块 scale 校正；
 * 块序固定为正序，累加顺序确定 → 逐位可复现。
 * 用途：对比「块量化 vs 整行/列量化」的点积误差（见 tests/test_blockquant.c）。
 * 校验：任一指针 NULL 或 T<=0 或 C<=0 → no-op。 */
void qbq_dot_rows(const int8_t *aq, const float *as, int T, int C,
                  const int8_t *b, float b_scale, float *y);

#endif
