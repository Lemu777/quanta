/* ============================================================
 * q_generate.c —— CPU 自回归生成引擎（KV-cache 解码）
 *
 * 与训练期 define-by-run 图解耦：本模块用张量级原语直接算前向，
 * 避免每步重建计算图，适配长序列高吞吐推理。
 *
 * 关键正确性保证：单步解码（带 KV-cache）与全序列前向（因果掩码、无缓存）
 * 在数学上逐位一致——核心在于 RoPE 使用「绝对位置偏移」：
 *   全序列：token t 在位置 t；单步：token t 也在位置 t（pos0=t）。
 *   KV-cache 模式下 query 仅 attend 到 [cache(0..t-1) ++ 当前 t]，与全序列
 *   的因果注意力集合 {0..t} 完全相同 → 输出一致。
 *   见 tests/test_generate.c 的对拍验证。
 * ============================================================ */
#include "q_generate.h"
#include "q_tensor.h"
#include "q_ops.h"
#include "q_gemm.h"
#include "q_nnquant.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

/* ---------------- 小型本地 RNG（用于权重初始化，确定性） ---------------- */
static uint32_t xs(uint32_t *s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return *s; }
static float rnd(uint32_t *s) { return (float)(xs(s) & 0x7fffffff) / (float)0x7fffffff; }
static float gauss(uint32_t *s) {
    float u = rnd(s); if (u < 1e-7f) u = 1e-7f;
    float v = rnd(s);
    return sqrtf(-2.0f * logf(u)) * cosf(2.0f * M_PI * v);
}
static float *wx(int r, int c, uint32_t *s) {
    float *W = (float *)malloc(sizeof(float) * (size_t)r * c);
    float std = sqrtf(2.0f / (r + c));
    for (int i = 0; i < r * c; i++) W[i] = gauss(s) * std;
    return W;
}
static float *vones(int n) { float *o = (float *)malloc(sizeof(float) * n); for (int i = 0; i < n; i++) o[i] = 1.0f; return o; }
static float *vzeros(int n) { float *o = (float *)calloc(1, sizeof(float) * n); return o; }

/* ---------------- 矩阵乘（包装 q_gemm，复用 AVX2 内核） ---------------- */
static void mm(const float *A, int rA, int cA, const float *B, int rB, int cB,
              float *C, int tA, int tB) {
    Tensor Ta = {0}, Tb = {0}, Tc = {0};
    Ta.ndim = 2; Ta.data = (float *)A; Ta.owns_data = 0;
    Tb.ndim = 2; Tb.data = (float *)B; Tb.owns_data = 0;
    Tc.ndim = 2; Tc.data = C;       Tc.owns_data = 0;
    /* v7 修正：shape 一律填「物理」尺寸 [r,c]，转置语义由 tA/tB 标志表达。
     * 原实现在 tA/tB 分支里把 shape 又交换了一次 —— 与 q_gemm 的 trans 语义叠加成
     * 「双重转置」，于是 q_gemm 用错的 k/n 去打包 B → 堆越界读（v7 的 q_gemm 契约
     * 闸门把这条静默错误暴露了出来）。lm_head 走 tB=1，正好踩中。 */
    Ta.shape[0] = rA; Ta.shape[1] = cA; Ta.stride[0] = cA; Ta.stride[1] = 1; Ta.size = (size_t)rA * cA;
    Tb.shape[0] = rB; Tb.shape[1] = cB; Tb.stride[0] = cB; Tb.stride[1] = 1; Tb.size = (size_t)rB * cB;
    Tc.shape[0] = (tA ? cA : rA); Tc.shape[1] = (tB ? rB : cB);
    Tc.stride[0] = Tc.shape[1]; Tc.stride[1] = 1; Tc.size = (size_t)Tc.shape[0] * Tc.shape[1];
    tensor_matmul_ex(&Ta, &Tb, tA, tB, &Tc);
}

/* ---- int8 推理辅助：权重逐列/逐行量化 + 激活逐行量化 GEMM ---- */
/* 权重 [r,c] 逐列量化（tB=0：输出列 j 用 W 第 j 列），q 同布局，s 长度 c */
static void quantize_per_col(const float *W, int r, int c, int8_t *q, float *s) {
    int8_t *tmp = (int8_t *)malloc(r);
    float *col = (float *)malloc(sizeof(float) * r);
    for (int j = 0; j < c; j++) {
        for (int k = 0; k < r; k++) col[k] = W[(size_t)k * c + j];
        nnquant_sym_encode(col, r, &s[j], tmp);
        for (int k = 0; k < r; k++) q[(size_t)k * c + j] = tmp[k];
    }
    free(tmp); free(col);
}
/* 权重 [r,c] 逐行量化（tB=1：输出行 j 用 W 第 j 行），q 同布局，s 长度 r */
static void quantize_per_row(const float *W, int r, int c, int8_t *q, float *s) {
    for (int j = 0; j < r; j++) nnquant_sym_encode(W + (size_t)j * c, c, &s[j], q + (size_t)j * c);
}
/* 激活 A[rA,cA] 逐行量化 → 调 int8 GEMM（tB=0：C=A@B，B 已逐列量化） */
static void mm_int8(const float *A, int rA, int cA, const int8_t *Bq, const float *BsB,
                    int rB, int cB, float *C) {
    int8_t *qA = (int8_t *)malloc((size_t)rA * cA);
    float *sa = (float *)malloc(sizeof(float) * rA);
    for (int i = 0; i < rA; i++) nnquant_sym_encode(A + (size_t)i * cA, cA, &sa[i], qA + (size_t)i * cA);
    q_gemm_int8(qA, rA, cA, sa, Bq, rB, cB, BsB, 0, C);
    free(qA); free(sa);
}
/* tB=1：C=A@B^T，B 已逐行量化（输出行 j=B 行 j） */
static void mm_int8_t1(const float *A, int rA, int cA, const int8_t *Bq, const float *BsB,
                       int rB, int cB, float *C) {
    int8_t *qA = (int8_t *)malloc((size_t)rA * cA);
    float *sa = (float *)malloc(sizeof(float) * rA);
    for (int i = 0; i < rA; i++) nnquant_sym_encode(A + (size_t)i * cA, cA, &sa[i], qA + (size_t)i * cA);
    q_gemm_int8(qA, rA, cA, sa, Bq, rB, cB, BsB, 1, C);
    free(qA); free(sa);
}
/* 单一 matmul 调度：use_int8 时走 int8 路径（投影权重 tB=0） */
static void mmw(const float *A, int rA, int cA, const float *Wf, const int8_t *Wq8,
                const float *Ws, int rB, int cB, float *C, int use_int8) {
    if (use_int8) mm_int8(A, rA, cA, Wq8, Ws, rB, cB, C);
    else          mm(A, rA, cA, Wf, rB, cB, C, 0, 0);
}

static void layernorm(const float *x, const float *g, const float *b, int N, int D, float *out) {
    for (int n = 0; n < N; n++) {
        const float *xr = x + (size_t)n * D; float *yr = out + (size_t)n * D;
        float mean = 0; for (int i = 0; i < D; i++) mean += xr[i]; mean /= D;
        float var = 0; for (int i = 0; i < D; i++) { float d = xr[i] - mean; var += d * d; } var /= D;
        float inv = 1.0f / sqrtf(var + 1e-5f);
        for (int i = 0; i < D; i++) yr[i] = (xr[i] - mean) * inv * g[i] + b[i];
    }
}

/* RoPE：对 X[B,H,T,d] 施加旋转，位置从 pos0 起算（绝对位置偏移） */
static void rope(float *X, int B, int H, int T, int d, float base, int pos0) {
    int half = d / 2;
    for (int b = 0; b < B; b++)
        for (int h = 0; h < H; h++)
            for (int t = 0; t < T; t++) {
                int m = pos0 + t;
                float *x = X + ((size_t)(b * H + h) * T + t) * d;
                for (int i = 0; i < half; i++) {
                    float ang = m * powf(base, -2.0f * i / d);
                    float c = cosf(ang), s = sinf(ang);
                    float x1 = x[i], x2 = x[i + half];
                    x[i] = x1 * c - x2 * s;
                    x[i + half] = x2 * c + x1 * s;
                }
            }
}

/* softmax 注意力（密集参考实现）：Q[B,H,Tq,d] 对 K/V[B,H,Tk,d]，causal 时对 j>t 加掩码 */
void gen_attention_ref(const float *Q, int B, int H, int Tq, int Tk,
                       const float *K, const float *V, int d, float scale,
                       int causal, float *out) {
    float *sc = (float *)malloc(sizeof(float) * Tk);
    for (int b = 0; b < B; b++)
        for (int h = 0; h < H; h++) {
            const float *q = Q + (size_t)(b * H + h) * Tq * d;
            const float *k = K + (size_t)(b * H + h) * Tk * d;
            const float *v = V + (size_t)(b * H + h) * Tk * d;
            float *o = out + (size_t)(b * H + h) * Tq * d;
            for (int t = 0; t < Tq; t++) {
                for (int j = 0; j < Tk; j++) {
                    float s = 0; const float *qr = q + t * d, *kr = k + j * d;
                    for (int i = 0; i < d; i++) s += qr[i] * kr[i];
                    s *= scale;
                    if (causal && j > t) s = -INFINITY;   /* S126：与 q_flash_attn 同一掩码值（旧 -1e30f 是有限数，
                                                      *   全遮行下 exp 归一会算出 1，与 flash 的 NaN 不一致） */
                    sc[j] = s;
                }
                /* S125：归约初值取**首元素**而不是 -1e30f 假哨兵（否则全 -inf 行会被
                 *   哨兵「托住」，把 -inf-inf 变成有限的减法）。 */
                float mx = sc[0]; for (int j = 1; j < Tk; j++) if (sc[j] > mx) mx = sc[j];
                float sum = 0; for (int j = 0; j < Tk; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
/* S125：与 q_flash_attn / q_softmax 同一退化政策 —— 「整行权重和为 0（全部 logit 为 -inf，
 *   例如 padding + 因果掩码把某一行完全遮掉）」时，旧写法给 **零向量**：下游看到的是一个
 *   数值完全合法的向量，注意力却已失效，是量化研究里最难回溯的一类静默错误。
 *   现在让 NaN 如实出现（可被 NaN 保险丝、gradcheck、以及 bed6 的锁抓到）。*/
                float inv = 1.0f / sum;
                float *orow = o + t * d;
                for (int i = 0; i < d; i++) orow[i] = 0;
                for (int j = 0; j < Tk; j++) {
                    float w = sc[j] * inv; const float *vr = v + j * d;
                    for (int i = 0; i < d; i++) orow[i] += w * vr[i];
                }
            }
        }
    free(sc);
}

/* flash-decoding 风格分块注意力（在线 softmax）：
 * 把 K/V 切分为长 C 的块，逐块更新 running max / running sum / 加权累加，
 * 峰值分数缓冲 O(C·d) 而非 O(Tk·d)，对长上下文显存更稳。
 * 数学上 ≡ 密集 softmax 注意力（同数值稳定：减运行最大值）。 */
void gen_attention_chunked(const float *Q, int B, int H, int Tq, int Tk,
                           const float *K, const float *V, int d, float scale,
                           int causal, int C, float *out) {
    if (B < 1 || H < 1 || Tq < 1 || Tk < 1 || d < 1 || C < 1 || !Q || !K || !V || !out) {
        fprintf(stderr, "quanta[ERROR]: gen_attention_chunked 参数非法（Tq=%d Tk=%d d=%d C=%d）\n",
                Tq, Tk, d, C);                                     /* C85（qgate6:chunked-c0 SIGFPE）：C==0 时
                                                                    *   `(Tk + C - 1) / C` 整数除零 */
        return;
    }
    size_t NQ = (size_t)B * H * Tq;
    float *o = (float *)calloc(1, sizeof(float) * NQ * d);   /* 加权累加（已归一） */
    float *mrun = (float *)malloc(sizeof(float) * NQ);        /* 运行最大值 */
    float *lrun = (float *)malloc(sizeof(float) * NQ);        /* 运行 sum(exp) */
    if (!o || !mrun || !lrun) {                                /* M106：OOM 时旧代码直接写空指针；
                                                                    同文件下方对 Kf/Vf 已有判空样板 */
        free(o); free(mrun); free(lrun);
        fprintf(stderr, "quanta[ERROR]: gen_attention_chunked 工作缓冲分配失败\n");
        return;
    }
    for (size_t i = 0; i < NQ; i++) { mrun[i] = -INFINITY; lrun[i] = 0.0f; }   /* S126：真 -inf，非有限哨兵 */
    int nC = (Tk + C - 1) / C;
    float *sc = (float *)malloc(sizeof(float) * C);
    for (int b = 0; b < B; b++)
        for (int h = 0; h < H; h++)
            for (int t = 0; t < Tq; t++) {
                size_t qidx = ((size_t)b * H + h) * Tq + t;
                const float *q = Q + qidx * d;
                float *orow = o + qidx * d;
                for (int c = 0; c < nC; c++) {
                    int j0 = c * C, j1 = c * C + C; if (j1 > Tk) j1 = Tk;
                    float mc = -INFINITY;   /* S126 */
                    for (int jj = 0; jj < j1 - j0; jj++) {
                        int j = j0 + jj;
                        if (causal && j > t) { sc[jj] = -INFINITY; continue; }   /* S126：同 gen_attention_ref */
                        float s = 0; const float *kr = K + ((size_t)((b * H + h) * Tk + j)) * d;
                        for (int i = 0; i < d; i++) s += q[i] * kr[i];
                        s *= scale; sc[jj] = s; if (s > mc) mc = s;
                    }
                    float m_old = mrun[qidx];
                    float m_new = m_old > mc ? m_old : mc;
                    float corr = expf(m_old - m_new);
                    float l_block = 0;
                    for (int jj = 0; jj < j1 - j0; jj++) l_block += expf(sc[jj] - m_new);
                    float l_new = lrun[qidx] * corr + l_block;
                    float rscale = lrun[qidx] * corr / l_new;   /* S125：空行不再折成 0 */
                    for (int i = 0; i < d; i++) orow[i] *= rscale;
                    for (int jj = 0; jj < j1 - j0; jj++) {
                        float w = expf(sc[jj] - m_new) / l_new;   /* S125：同上 */
                        const float *vr = V + ((size_t)((b * H + h) * Tk + (j0 + jj))) * d;
                        for (int i = 0; i < d; i++) orow[i] += w * vr[i];
                    }
                    mrun[qidx] = m_new; lrun[qidx] = l_new;
                }
            }
    memcpy(out, o, sizeof(float) * NQ * d);
    free(o); free(mrun); free(lrun); free(sc);
}

/* 单个 Pre-Norm Transformer 块前向（含残差），输出 out[B,T,D]。
 * cache!=NULL：把本步 K/V 追加进缓存，注意力覆盖 [cache ++ 当前]（无因果，因已是最新）；
 * cache==NULL：在 [0,T) 内做因果注意力（全序列前向）。 */
/* 注：GCC 在 -fsanitize=address 下对「malloc 可能返回 NULL」路径误报 Kf/Vf 未初始化；
 * 已通过 ASAN 实测确认无真实未初始化使用，故局部抑制该 false positive。 */

/* R92：int8 KV-cache 辅助。
 * 布局：K8/V8 形状 [B,H,cap,d]，索引 = ((b*H+h)*cap + pos)*d + i；
 *       Ks/Vs 形状 [B,H,cap]，索引 = (b*H+h)*cap + pos（每 (b,h,pos) 一个 scale）。
 * kv_write_int8：把 src[ BH, T, d ]（BH=B*H）的 T 个新 token 量化写入缓存偏移 L 处。
 * kv_read_int8：把缓存 [0,Tfull) 整体反量化到 dst[ BH, Tfull, d ]（供注意力用，与历史 token 同口径）。 */
static void kv_write_int8(const float *src, int BH, int T, int d, int L, int cap,
                          int8_t *dst8, float *dst_s) {
    for (int bh = 0; bh < BH; bh++)
        for (int t = 0; t < T; t++) {
            int idx = bh * cap + (L + t);
            nnquant_sym_encode(src + (size_t)bh * T * d + (size_t)t * d, d,
                               dst_s + idx, dst8 + (size_t)idx * d);
        }
}
static void kv_read_int8(const int8_t *src8, const float *src_s, int BH, int Tfull,
                         int d, int cap, float *dst) {
    for (int bh = 0; bh < BH; bh++)
        for (int t = 0; t < Tfull; t++) {
            int idx = bh * cap + t;
            float s = src_s[idx];
            const int8_t *q = src8 + (size_t)idx * d;
            float *o = dst + (size_t)(bh * Tfull + t) * d;
            for (int i = 0; i < d; i++) o[i] = s * (float)q[i];
        }
}

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
static void block_run(const GenModel *m, int l, const float *x, int B, int T,
                      int pos0, KVCache *cache, float *out, int use_int8) {
    const GenLayer *g = &m->layers[l];
    int D = m->D, H = m->H, d = m->d;
    int N = B * T;

    /* ---- 注意力子层：LN1 -> QKV -> RoPE -> Attn -> Wo ---- */
    float *h = (float *)malloc(sizeof(float) * (size_t)N * D);
    layernorm(x, g->ln1_g, g->ln1_b, N, D, h);
    float *Q = (float *)malloc(sizeof(float) * (size_t)N * D);
    float *K = (float *)malloc(sizeof(float) * (size_t)N * D);
    float *V = (float *)malloc(sizeof(float) * (size_t)N * D);
    mmw(h, N, D, g->Wq, g->Wq8, g->Wq_s, D, D, Q, use_int8);
    mmw(h, N, D, g->Wk, g->Wk8, g->Wk_s, D, D, K, use_int8);
    mmw(h, N, D, g->Wv, g->Wv8, g->Wv_s, D, D, V, use_int8);

    float *Qh = (float *)malloc(sizeof(float) * (size_t)N * H * d);
    float *Kh = (float *)malloc(sizeof(float) * (size_t)N * H * d);
    float *Vh = (float *)malloc(sizeof(float) * (size_t)N * H * d);
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++)
            for (int hh = 0; hh < H; hh++)
                for (int i = 0; i < d; i++) {
                    Qh[((size_t)(b * H + hh) * T + t) * d + i] = Q[((size_t)(b * T + t) * D + hh * d + i)];
                    Kh[((size_t)(b * H + hh) * T + t) * d + i] = K[((size_t)(b * T + t) * D + hh * d + i)];
                    Vh[((size_t)(b * H + hh) * T + t) * d + i] = V[((size_t)(b * T + t) * D + hh * d + i)];
                }
    rope(Qh, B, H, T, d, m->base, pos0);
    rope(Kh, B, H, T, d, m->base, pos0);

    float *attn = (float *)malloc(sizeof(float) * (size_t)N * H * d);
    float *Kf = NULL, *Vf = NULL;
    if (cache) {
        int L = cache->len;
        int Tfull = L + T;
        int BH = B * H;
        int use_int8_kv = (cache->K8 != NULL);
        Kf = (float *)malloc(sizeof(float) * (size_t)BH * Tfull * d);
        Vf = (float *)malloc(sizeof(float) * (size_t)BH * Tfull * d);
        if (!Kf || !Vf) {  /* OOM 守卫：释放已分配缓冲并提前返回，避免把 NULL 传给注意力 */
            free(Kf); free(Vf); free(attn);
            free(h); free(Q); free(K); free(V); free(Qh); free(Kh); free(Vh);
            return;
        }
        if (use_int8_kv) {
            /* 先量化写入新 token，再整体反量化到 Kf/Vf——新 token 与历史 token 同口径 */
            kv_write_int8(Kh, BH, T, d, L, cache->cap, cache->K8, cache->Ks);
            kv_write_int8(Vh, BH, T, d, L, cache->cap, cache->V8, cache->Vs);
            kv_read_int8(cache->K8, cache->Ks, BH, Tfull, d, cache->cap, Kf);
            kv_read_int8(cache->V8, cache->Vs, BH, Tfull, d, cache->cap, Vf);
            cache->len = Tfull;
        } else {
            /* cache->K/V 布局 [B,H,cap,d]；Kf/Vf 布局 [B,H,Tfull,d]；逐 (b,h) 带 stride 拷贝 */
            for (int bh = 0; bh < BH; bh++) {
                memcpy(Kf + (size_t)bh * Tfull * d,
                       cache->K + (size_t)bh * cache->cap * d,
                       sizeof(float) * (size_t)L * d);
                memcpy(Vf + (size_t)bh * Tfull * d,
                       cache->V + (size_t)bh * cache->cap * d,
                       sizeof(float) * (size_t)L * d);
            }
            for (int bh = 0; bh < BH; bh++) {
                memcpy(Kf + (size_t)bh * Tfull * d + (size_t)L * d,
                       Kh + (size_t)bh * T * d,
                       sizeof(float) * (size_t)T * d);
                memcpy(Vf + (size_t)bh * Tfull * d + (size_t)L * d,
                       Vh + (size_t)bh * T * d,
                       sizeof(float) * (size_t)T * d);
            }
            gen_attention_chunked(Qh, B, H, T, Tfull, Kf, Vf, d, m->scale, 0, 64, attn);
            for (int bh = 0; bh < BH; bh++) {
                memcpy(cache->K + (size_t)bh * cache->cap * d + (size_t)L * d,
                       Kh + (size_t)bh * T * d,
                       sizeof(float) * (size_t)T * d);
                memcpy(cache->V + (size_t)bh * cache->cap * d + (size_t)L * d,
                       Vh + (size_t)bh * T * d,
                       sizeof(float) * (size_t)T * d);
            }
            cache->len = Tfull;
        }
        gen_attention_chunked(Qh, B, H, T, Tfull, Kf, Vf, d, m->scale, 0, 64, attn);
        free(Kf); free(Vf);
    } else {
        gen_attention_chunked(Qh, B, H, T, T, Kh, Vh, d, m->scale, 1, 64, attn);
    }
    float *ctx = (float *)malloc(sizeof(float) * (size_t)N * D);
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++)
            for (int hh = 0; hh < H; hh++)
                for (int i = 0; i < d; i++)
                    ctx[((size_t)(b * T + t) * D + hh * d + i)] =
                        attn[((size_t)(b * H + hh) * T + t) * d + i];
    float *attn_out = (float *)malloc(sizeof(float) * (size_t)N * D);
    mmw(ctx, N, D, g->Wo, g->Wo8, g->Wo_s, D, D, attn_out, use_int8);

    /* 残差 1：x + attn */
    float *after1 = (float *)malloc(sizeof(float) * (size_t)N * D);
    for (size_t i = 0; i < (size_t)N * D; i++) after1[i] = x[i] + attn_out[i];

    /* ---- FFN 子层：LN2 -> SwiGLU -> Wo_down ---- */
    float *h2 = (float *)malloc(sizeof(float) * (size_t)N * D);
    layernorm(after1, g->ln2_g, g->ln2_b, N, D, h2);
    float *Up = (float *)malloc(sizeof(float) * (size_t)N * m->dff);
    float *Gate = (float *)malloc(sizeof(float) * (size_t)N * m->dff);
    mmw(h2, N, D, g->Wup, g->Wup8, g->Wup_s, D, m->dff, Up, use_int8);
    mmw(h2, N, D, g->Wgate, g->Wgate8, g->Wgate_s, D, m->dff, Gate, use_int8);
    float *act = (float *)malloc(sizeof(float) * (size_t)N * m->dff);
    for (size_t i = 0; i < (size_t)N * m->dff; i++) act[i] = Up[i] / (1.0f + expf(-Gate[i])); /* sigmoid */
    for (size_t i = 0; i < (size_t)N * m->dff; i++) act[i] *= Up[i];                          /* gate */
    float *ffn = (float *)malloc(sizeof(float) * (size_t)N * D);
    mmw(act, N, m->dff, g->Wdown, g->Wdown8, g->Wdown_s, m->dff, D, ffn, use_int8);

    /* 残差 2：after1 + ffn */
    for (size_t i = 0; i < (size_t)N * D; i++) out[i] = after1[i] + ffn[i];

    free(h); free(Q); free(K); free(V); free(Qh); free(Kh); free(Vh);
    free(attn); free(ctx); free(attn_out); free(after1); free(h2);
    free(Up); free(Gate); free(act); free(ffn);
}
#pragma GCC diagnostic pop

/* 最终 LN + LM head → logits[B*T, vocab] */
static void final_head(const GenModel *m, const float *x, int B, int T, float *logits, int use_int8) {
    int D = m->D, N = B * T;
    float *h = (float *)malloc(sizeof(float) * (size_t)N * D);
    layernorm(x, m->fln_g, m->fln_b, N, D, h);
    if (use_int8) mm_int8_t1(h, N, D, m->lm_head8, m->lm_head_s, m->vocab, D, logits); /* x @ lm_head^T */
    else          mm(h, N, D, m->lm_head, m->vocab, D, logits, 0, 1);
    free(h);
}

/* ============================================================
 * 公开 API
 * ============================================================ */
GenModel *gen_model_new(int D, int H, int dff, int n_layers, int vocab, float base, unsigned int seed) {
    if (D < 1 || H < 1 || D % H != 0 || n_layers < 1 || vocab < 1) return NULL;
    GenModel *m = (GenModel *)calloc(1, sizeof(GenModel));
    m->D = D; m->H = H; m->d = D / H; m->dff = dff; m->n_layers = n_layers;
    m->vocab = vocab; m->base = base; m->scale = 1.0f / sqrtf((float)m->d);
    m->layers = (GenLayer *)calloc(n_layers, sizeof(GenLayer));
    uint32_t s = seed ? seed : 0x9e3779b9u;
    for (int l = 0; l < n_layers; l++) {
        GenLayer *g = &m->layers[l];
        g->ln1_g = vones(D);  g->ln1_b = vzeros(D);
        g->Wq = wx(D, D, &s); g->Wk = wx(D, D, &s); g->Wv = wx(D, D, &s); g->Wo = wx(D, D, &s);
        g->ln2_g = vones(D);  g->ln2_b = vzeros(D);
        g->Wup = wx(D, dff, &s); g->Wgate = wx(D, dff, &s); g->Wdown = wx(dff, D, &s);
    }
    m->fln_g = vones(D); m->fln_b = vzeros(D);
    m->lm_head = wx(vocab, D, &s);
    return m;
}

/* ======================== R91: 权重序列化 + mmap 零拷贝加载 ======================== */
#define GENM_MAGIC    0x314E4547u   /* 'GEN1' 小端 */
#define GENM_VERSION  1
/* 张量枚举顺序（save/load 共用，单一真相）：
 *   fp32 段：每层 N_FP32_LAYER 个，随后全局 N_FP32_GLOBAL 个
 *   scale/int8 段（仅含 int8 的文件）：每层 N_Q_LAYER 个，随后全局 N_Q_GLOBAL 个 */
#define N_FP32_LAYER   11   /* ln1_g,ln1_b,Wq,Wk,Wv,Wo,ln2_g,ln2_b,Wup,Wgate,Wdown */
#define N_FP32_GLOBAL  3    /* fln_g,fln_b,lm_head */
#define N_Q_LAYER      7    /* Wq_,Wk_,Wv_,Wo_,Wup_,Wgate_,Wdown_ (s 或 8) */
#define N_Q_GLOBAL     1    /* lm_head_ (s 或 8) */
#define GENM_HDR_BYTES 64   /* header 固定 64 字节（前 36 字节已用，余下保留） */

/* mmap 区间检测：指针是否落在模型 mmap 区内（用于统一两种模型的释放） */
static int gen_in_mmap(const GenModel *m, const void *p) {
    if (!m->mmap_base || !p) return 0;
    const uint8_t *bp = (const uint8_t *)m->mmap_base;
    return (const uint8_t *)p >= bp && (const uint8_t *)p < bp + m->mmap_len;
}

/* 写入一个张量：size(int32, 元素个数) + data（esz 字节/元素，fp32=4，int8=1）。
 * 与 gen_read_tensor 的 want/esz 语义一致：size 记元素个数。 */
static void gen_write_tensor(FILE *f, const void *data, int nelem, int esz, int *ok) {
    int sz = nelem;
    *ok |= (fwrite(&sz, 4, 1, f) != 1);
    *ok |= (fwrite(data, (size_t)esz, (size_t)nelem, f) != (size_t)nelem);
}

int gen_model_save(const GenModel *m, const char *path) {
    if (!m || !path) return -1;
    int has_int8 = (m->layers && m->layers[0].Wq8 != NULL);
    FILE *f = fopen(path, "wb");
    if (!f) return -2;
    uint32_t magic = GENM_MAGIC, ver = GENM_VERSION, flags = has_int8 ? 1u : 0u;
    int D = m->D, H = m->H, d = m->d, dff = m->dff, nl = m->n_layers, vocab = m->vocab;
    float base = m->base;
    int ok = 0;
    ok |= (fwrite(&magic, 4, 1, f) != 1);
    ok |= (fwrite(&ver,   4, 1, f) != 1);
    ok |= (fwrite(&flags, 4, 1, f) != 1);
    ok |= (fwrite(&D, 4, 1, f) != 1);
    ok |= (fwrite(&H, 4, 1, f) != 1);
    ok |= (fwrite(&d, 4, 1, f) != 1);
    ok |= (fwrite(&dff,  4, 1, f) != 1);
    ok |= (fwrite(&nl,   4, 1, f) != 1);
    ok |= (fwrite(&vocab,4, 1, f) != 1);
    ok |= (fwrite(&base, 4, 1, f) != 1);
    { uint32_t zero = 0; for (int i = 40; i < GENM_HDR_BYTES; i += 4) ok |= (fwrite(&zero, 4, 1, f) != 1); }
    /* ---- fp32 段 ---- */
    for (int l = 0; l < nl; l++) {
        const GenLayer *g = &m->layers[l];
        const float *t[11] = {g->ln1_g, g->ln1_b, g->Wq, g->Wk, g->Wv, g->Wo,
                              g->ln2_g, g->ln2_b, g->Wup, g->Wgate, g->Wdown};
        int sz[11] = {D, D, D*D, D*D, D*D, D*D, D, D, D*dff, D*dff, dff*D};
        for (int i = 0; i < 11; i++) gen_write_tensor(f, t[i], sz[i], 4, &ok);
    }
    { const float *t[3] = {m->fln_g, m->fln_b, m->lm_head};
      int sz[3] = {D, D, vocab*D};
      for (int i = 0; i < 3; i++) gen_write_tensor(f, t[i], sz[i], 4, &ok); }
    /* ---- scale 段 + int8 段（仅量化文件） ---- */
    if (has_int8) {
        for (int l = 0; l < nl; l++) {
            const GenLayer *g = &m->layers[l];
            const float *t[7] = {g->Wq_s, g->Wk_s, g->Wv_s, g->Wo_s, g->Wup_s, g->Wgate_s, g->Wdown_s};
            int sz[7] = {D, D, D, D, dff, dff, D};
            for (int i = 0; i < 7; i++) gen_write_tensor(f, t[i], sz[i], 4, &ok);
        }
        { const float *t[1] = {m->lm_head_s}; int sz[1] = {vocab};
          gen_write_tensor(f, t[0], sz[0], 4, &ok); }
        for (int l = 0; l < nl; l++) {
            const GenLayer *g = &m->layers[l];
            const int8_t *t[7] = {g->Wq8, g->Wk8, g->Wv8, g->Wo8, g->Wup8, g->Wgate8, g->Wdown8};
            int sz[7] = {D*D, D*D, D*D, D*D, D*dff, D*dff, dff*D};
            for (int i = 0; i < 7; i++) gen_write_tensor(f, t[i], sz[i], 1, &ok);
        }
        { const int8_t *t[1] = {m->lm_head8}; int sz[1] = {vocab*D};
          gen_write_tensor(f, t[0], sz[0], 1, &ok); }
    }
    if (fclose(f) != 0) ok = 1;
    return ok ? -3 : 0;
}

/* 从 mmap 区顺序读一个张量：校验 size 与应有尺寸，把指针写入 *out（结构体字段地址）并推进。
 * 不一致或越界则返回非 0（调用方 goto fail）。使用 memcpy 写入字段，规避严格别名 UB。 */
static int gen_read_tensor(const uint8_t **pp, uint32_t want, int esz, void **out,
                           const uint8_t *end) {
    if (*pp + 4 > end) return -1;   /* J99：先判「读得动 size 头」，再做长度一致性 ——
                                     *   旧顺序在文件尾部截断时会先越界读 4 字节。 */
    uint32_t s; memcpy(&s, *pp, 4); *pp += 4;
    if (s != want) return -1;
    if (*pp + (size_t)s * esz > end) return -1;
    void *v = (void *)(uintptr_t)(*pp);
    memcpy(out, &v, sizeof(v));   /* 写入结构体字段（指针） */
    *pp += (size_t)s * esz;
    return 0;
}

GenModel *gen_model_load_mmap(const char *path) {
    if (!path) return NULL;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return NULL; }
    if (st.st_size < GENM_HDR_BYTES) { close(fd); return NULL; }
    void *base = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { close(fd); return NULL; }
    const uint8_t *p = (const uint8_t *)base;
    const uint8_t *end = p + st.st_size;
    uint32_t magic, ver, flags;
    int D, H, d, dff, nl, vocab; float basev;
    memcpy(&magic, p, 4); p += 4;
    if (magic != GENM_MAGIC) { munmap(base, st.st_size); close(fd); return NULL; }
    memcpy(&ver, p, 4); p += 4;
    if (ver != GENM_VERSION) { munmap(base, st.st_size); close(fd); return NULL; }
    memcpy(&flags, p, 4); p += 4;
    memcpy(&D, p, 4); p += 4; memcpy(&H, p, 4); p += 4; memcpy(&d, p, 4); p += 4;
    memcpy(&dff, p, 4); p += 4; memcpy(&nl, p, 4); p += 4; memcpy(&vocab, p, 4); p += 4;
    memcpy(&basev, p, 4); p += 4;
    if (D < 1 || H < 1 || dff < 1 || nl < 1 || vocab < 1 || d != D / H) {
        munmap(base, st.st_size); close(fd); return NULL;
    }
    p = (const uint8_t *)base + GENM_HDR_BYTES;   /* 跳到数据段 */
    GenModel *m = (GenModel *)calloc(1, sizeof(GenModel));
    if (!m) { munmap(base, st.st_size); close(fd); return NULL; }
    m->D = D; m->H = H; m->d = d; m->dff = dff; m->n_layers = nl; m->vocab = vocab;
    m->base = basev; m->scale = 1.0f / sqrtf((float)d);
    m->layers = (GenLayer *)calloc(nl, sizeof(GenLayer));
    if (!m->layers) { free(m); munmap(base, st.st_size); close(fd); return NULL; }
    m->mmap_base = base; m->mmap_len = st.st_size; m->mmap_fd = fd;
    int has_int8 = (flags & 1u);
    /* fp32 段 */
    for (int l = 0; l < nl; l++) {
        GenLayer *g = &m->layers[l];
        void **t[11] = {(void**)&g->ln1_g,(void**)&g->ln1_b,(void**)&g->Wq,(void**)&g->Wk,(void**)&g->Wv,(void**)&g->Wo,
                        (void**)&g->ln2_g,(void**)&g->ln2_b,(void**)&g->Wup,(void**)&g->Wgate,(void**)&g->Wdown};
        /* J99-2：尺寸乘积在 uint32 里算，D=65536 一类输入会溢出成 0 ⇒ 文件里写 0
         *   就能通过「want 一致」校验，而后续按 D*D 读会越出 mmap 区。显式测溢出。 */
        uint64_t dd64 = (uint64_t)(uint32_t)D * (uint64_t)(uint32_t)D;
        uint64_t df64 = (uint64_t)(uint32_t)D * (uint64_t)(uint32_t)dff;
        if (dd64 > 0xFFFFFFFFull || df64 > 0xFFFFFFFFull) {
            fprintf(stderr, "quanta[ERROR]: gen 权重尺寸溢出（D=%u dff=%u）\n", D, dff);
            munmap(base, (size_t)st.st_size); close(fd); return NULL;
        }
        uint32_t sz[11] = {D, D, (uint32_t)dd64, (uint32_t)dd64, (uint32_t)dd64, (uint32_t)dd64,
                           D, D, (uint32_t)df64, (uint32_t)df64, (uint32_t)df64};
        for (int i = 0; i < 11; i++)
            if (gen_read_tensor(&p, sz[i], 4, t[i], end)) goto fail;
    }
    { void **t[3] = {(void**)&m->fln_g,(void**)&m->fln_b,(void**)&m->lm_head};
      uint32_t sz[3] = {D, D, vocab*D};
      for (int i = 0; i < 3; i++)
          if (gen_read_tensor(&p, sz[i], 4, t[i], end)) goto fail; }
    /* scale 段 + int8 段 */
    if (has_int8) {
        for (int l = 0; l < nl; l++) {
            GenLayer *g = &m->layers[l];
            void **t[7] = {(void**)&g->Wq_s,(void**)&g->Wk_s,(void**)&g->Wv_s,(void**)&g->Wo_s,(void**)&g->Wup_s,(void**)&g->Wgate_s,(void**)&g->Wdown_s};
            uint32_t sz[7] = {D, D, D, D, dff, dff, D};
            for (int i = 0; i < 7; i++)
                if (gen_read_tensor(&p, sz[i], 4, t[i], end)) goto fail;
        }
        { void **t[1] = {(void**)&m->lm_head_s}; uint32_t sz[1] = {vocab};
          if (gen_read_tensor(&p, sz[0], 4, t[0], end)) goto fail; }
        for (int l = 0; l < nl; l++) {
            GenLayer *g = &m->layers[l];
            void **t[7] = {(void**)&g->Wq8,(void**)&g->Wk8,(void**)&g->Wv8,(void**)&g->Wo8,(void**)&g->Wup8,(void**)&g->Wgate8,(void**)&g->Wdown8};
            uint32_t sz[7] = {D*D, D*D, D*D, D*D, D*dff, D*dff, dff*D};
            for (int i = 0; i < 7; i++)
                if (gen_read_tensor(&p, sz[i], 1, t[i], end)) goto fail;
        }
        { void **t[1] = {(void**)&m->lm_head8}; uint32_t sz[1] = {vocab*D};
          if (gen_read_tensor(&p, sz[0], 1, t[0], end)) goto fail; }
    }
    if (p != end) goto fail;   /* 多余字节：文件损坏 */
    return m;
fail:
    if (m->layers) free(m->layers);
    free(m);
    munmap(base, st.st_size);
    close(fd);
    return NULL;
}

void gen_model_get_dims(const GenModel *m, int *D, int *H, int *dff,
                        int *n_layers, int *vocab, float *base) {
    if (!m) return;
    if (D) *D = m->D;
    if (H) *H = m->H;
    if (dff) *dff = m->dff;
    if (n_layers) *n_layers = m->n_layers;
    if (vocab) *vocab = m->vocab;
    if (base) *base = m->base;
}

void gen_model_free(GenModel *m) {
    if (!m) return;
    for (int l = 0; l < m->n_layers; l++) {
        GenLayer *g = &m->layers[l];
        if (g->ln1_g && !gen_in_mmap(m, g->ln1_g)) free(g->ln1_g);
        if (g->ln1_b && !gen_in_mmap(m, g->ln1_b)) free(g->ln1_b);
        if (g->Wq    && !gen_in_mmap(m, g->Wq))    free(g->Wq);
        if (g->Wk    && !gen_in_mmap(m, g->Wk))    free(g->Wk);
        if (g->Wv    && !gen_in_mmap(m, g->Wv))    free(g->Wv);
        if (g->Wo    && !gen_in_mmap(m, g->Wo))    free(g->Wo);
        if (g->ln2_g && !gen_in_mmap(m, g->ln2_g)) free(g->ln2_g);
        if (g->ln2_b && !gen_in_mmap(m, g->ln2_b)) free(g->ln2_b);
        if (g->Wup   && !gen_in_mmap(m, g->Wup))   free(g->Wup);
        if (g->Wgate && !gen_in_mmap(m, g->Wgate)) free(g->Wgate);
        if (g->Wdown && !gen_in_mmap(m, g->Wdown)) free(g->Wdown);
        if (g->Wq8   && !gen_in_mmap(m, g->Wq8))   free(g->Wq8);
        if (g->Wk8   && !gen_in_mmap(m, g->Wk8))   free(g->Wk8);
        if (g->Wv8   && !gen_in_mmap(m, g->Wv8))   free(g->Wv8);
        if (g->Wo8   && !gen_in_mmap(m, g->Wo8))   free(g->Wo8);
        if (g->Wup8  && !gen_in_mmap(m, g->Wup8))  free(g->Wup8);
        if (g->Wgate8&& !gen_in_mmap(m, g->Wgate8))free(g->Wgate8);
        if (g->Wdown8&& !gen_in_mmap(m, g->Wdown8))free(g->Wdown8);
        if (g->Wq_s  && !gen_in_mmap(m, g->Wq_s))  free(g->Wq_s);
        if (g->Wk_s  && !gen_in_mmap(m, g->Wk_s))  free(g->Wk_s);
        if (g->Wv_s  && !gen_in_mmap(m, g->Wv_s))  free(g->Wv_s);
        if (g->Wo_s  && !gen_in_mmap(m, g->Wo_s))  free(g->Wo_s);
        if (g->Wup_s && !gen_in_mmap(m, g->Wup_s)) free(g->Wup_s);
        if (g->Wgate_s&&!gen_in_mmap(m, g->Wgate_s))free(g->Wgate_s);
        if (g->Wdown_s&&!gen_in_mmap(m, g->Wdown_s))free(g->Wdown_s);
    }
    if (m->layers) free(m->layers);
    if (m->fln_g   && !gen_in_mmap(m, m->fln_g))   free(m->fln_g);
    if (m->fln_b   && !gen_in_mmap(m, m->fln_b))   free(m->fln_b);
    if (m->lm_head && !gen_in_mmap(m, m->lm_head)) free(m->lm_head);
    if (m->lm_head8&& !gen_in_mmap(m, m->lm_head8))free(m->lm_head8);
    if (m->lm_head_s&&!gen_in_mmap(m, m->lm_head_s))free(m->lm_head_s);
    if (m->mmap_base) { munmap(m->mmap_base, m->mmap_len); close(m->mmap_fd); }
    free(m);
}

KVCache *gen_kvcache_new(int B, int H, int d, int cap) {
    KVCache *c = (KVCache *)calloc(1, sizeof(KVCache));
    c->B = B; c->H = H; c->d = d; c->cap = cap; c->len = 0;
    c->K = (float *)calloc(1, sizeof(float) * (size_t)B * H * cap * d);
    c->V = (float *)calloc(1, sizeof(float) * (size_t)B * H * cap * d);
    return c;
}
/* R92：int8 KV-cache——K/V 以 int8 存储（逐 (b,h,pos) 量化），K/V 为 NULL（不分配 fp32）。 */
KVCache *gen_kvcache_new_int8(int B, int H, int d, int cap) {
    KVCache *c = (KVCache *)calloc(1, sizeof(KVCache));
    c->B = B; c->H = H; c->d = d; c->cap = cap; c->len = 0;
    c->K = NULL; c->V = NULL;
    c->K8 = (int8_t *)calloc(1, sizeof(int8_t) * (size_t)B * H * cap * d);
    c->V8 = (int8_t *)calloc(1, sizeof(int8_t) * (size_t)B * H * cap * d);
    c->Ks = (float *)calloc(1, sizeof(float) * (size_t)B * H * cap);
    c->Vs = (float *)calloc(1, sizeof(float) * (size_t)B * H * cap);
    return c;
}
void gen_kvcache_reset(KVCache *c) { if (c) c->len = 0; }
void gen_kvcache_free(KVCache *c) {
    if (!c) return;
    free(c->K); free(c->V); free(c->K8); free(c->V8); free(c->Ks); free(c->Vs); free(c);
}

int gen_step(const GenModel *m, KVCache **caches, int n_layers,
             const float *x, int B, int pos, float *logits) {
    if (!m || !caches || n_layers != m->n_layers) return -1;
    for (int l = 0; l < n_layers; l++)
        if (caches[l] && caches[l]->len + 1 > caches[l]->cap) return -1;  /* 容量不足 */
    float *cur = (float *)malloc(sizeof(float) * (size_t)B * m->D);
    memcpy(cur, x, sizeof(float) * (size_t)B * m->D);
    float *out = (float *)malloc(sizeof(float) * (size_t)B * m->D);
    for (int l = 0; l < n_layers; l++) {
        block_run(m, l, cur, B, 1, pos, caches[l], out, 0);
        memcpy(cur, out, sizeof(float) * (size_t)B * m->D);
    }
    final_head(m, cur, B, 1, logits, 0);
    free(cur); free(out);
    return 0;
}

void gen_forward_full(const GenModel *m, const float *x, int B, int T, float *logits) {
    float *cur = (float *)malloc(sizeof(float) * (size_t)B * T * m->D);
    memcpy(cur, x, sizeof(float) * (size_t)B * T * m->D);
    float *out = (float *)malloc(sizeof(float) * (size_t)B * T * m->D);
    for (int l = 0; l < m->n_layers; l++) {
        block_run(m, l, cur, B, T, 0, NULL, out, 0);
        memcpy(cur, out, sizeof(float) * (size_t)B * T * m->D);
    }
    final_head(m, cur, B, T, logits, 0);
    free(cur); free(out);
}

/* 把模型全部权重预量化为 int8（幂等：已量化则跳过）。推理期直接走 int8 GEMM。 */
void gen_model_quantize_int8(GenModel *m) {
    if (!m || m->lm_head8) return;  /* 已量化 */
    for (int l = 0; l < m->n_layers; l++) {
        GenLayer *g = &m->layers[l];
        int D = m->D, dff = m->dff;
        g->Wq8 = (int8_t *)malloc((size_t)D * D);       g->Wq_s = (float *)malloc(sizeof(float) * D);
        g->Wk8 = (int8_t *)malloc((size_t)D * D);       g->Wk_s = (float *)malloc(sizeof(float) * D);
        g->Wv8 = (int8_t *)malloc((size_t)D * D);       g->Wv_s = (float *)malloc(sizeof(float) * D);
        g->Wo8 = (int8_t *)malloc((size_t)D * D);       g->Wo_s = (float *)malloc(sizeof(float) * D);
        g->Wup8 = (int8_t *)malloc((size_t)D * dff);    g->Wup_s = (float *)malloc(sizeof(float) * dff);
        g->Wgate8 = (int8_t *)malloc((size_t)D * dff);  g->Wgate_s = (float *)malloc(sizeof(float) * dff);
        g->Wdown8 = (int8_t *)malloc((size_t)dff * D);  g->Wdown_s = (float *)malloc(sizeof(float) * D);
        quantize_per_col(g->Wq, D, D, g->Wq8, g->Wq_s);
        quantize_per_col(g->Wk, D, D, g->Wk8, g->Wk_s);
        quantize_per_col(g->Wv, D, D, g->Wv8, g->Wv_s);
        quantize_per_col(g->Wo, D, D, g->Wo8, g->Wo_s);
        quantize_per_col(g->Wup, D, dff, g->Wup8, g->Wup_s);
        quantize_per_col(g->Wgate, D, dff, g->Wgate8, g->Wgate_s);
        quantize_per_col(g->Wdown, dff, D, g->Wdown8, g->Wdown_s);
    }
    int vocab = m->vocab, D = m->D;
    m->lm_head8 = (int8_t *)malloc((size_t)vocab * D);
    m->lm_head_s = (float *)malloc(sizeof(float) * vocab);
    quantize_per_row(m->lm_head, vocab, D, m->lm_head8, m->lm_head_s);  /* tB=1：逐输出行 */
}

int gen_step_int8(const GenModel *m, KVCache **caches, int n_layers,
                  const float *x, int B, int pos, float *logits) {
    if (!m || !caches || n_layers != m->n_layers || !m->lm_head8) return -1;
    for (int l = 0; l < n_layers; l++)
        if (caches[l] && caches[l]->len + 1 > caches[l]->cap) return -1;
    float *cur = (float *)malloc(sizeof(float) * (size_t)B * m->D);
    memcpy(cur, x, sizeof(float) * (size_t)B * m->D);
    float *out = (float *)malloc(sizeof(float) * (size_t)B * m->D);
    for (int l = 0; l < n_layers; l++) {
        block_run(m, l, cur, B, 1, pos, caches[l], out, 1);
        memcpy(cur, out, sizeof(float) * (size_t)B * m->D);
    }
    final_head(m, cur, B, 1, logits, 1);
    free(cur); free(out);
    return 0;
}

void gen_forward_full_int8(const GenModel *m, const float *x, int B, int T, float *logits) {
    float *cur = (float *)malloc(sizeof(float) * (size_t)B * T * m->D);
    memcpy(cur, x, sizeof(float) * (size_t)B * T * m->D);
    float *out = (float *)malloc(sizeof(float) * (size_t)B * T * m->D);
    for (int l = 0; l < m->n_layers; l++) {
        block_run(m, l, cur, B, T, 0, NULL, out, 1);
        memcpy(cur, out, sizeof(float) * (size_t)B * T * m->D);
    }
    final_head(m, cur, B, T, logits, 1);
    free(cur); free(out);
}

int gen_generate_int8(const GenModel *m, KVCache **caches, int B, int P, int max_new,
                      const float *prompt, const float *next_emb, int *out, float temp) {
    (void)temp;
    if (!m || !caches || !m->lm_head8 || P < 1 || max_new < 1) return -1;
    float *logits = (float *)malloc(sizeof(float) * (size_t)B * m->vocab);
    float *xt = (float *)malloc(sizeof(float) * (size_t)B * m->D);
    for (int p = 0; p < P; p++) {
        for (int b = 0; b < B; b++)
            memcpy(xt + (size_t)b * m->D, prompt + (size_t)(b * P + p) * m->D, sizeof(float) * m->D);
        gen_step_int8(m, caches, m->n_layers, xt, B, p, logits);
    }
    for (int b = 0; b < B; b++) {
        const float *lg = logits + (size_t)b * m->vocab;
        int best = 0; float bv = lg[0];
        for (int v = 1; v < m->vocab; v++) if (lg[v] > bv) { bv = lg[v]; best = v; }
        out[(size_t)b * max_new + 0] = best;
    }
    for (int i = 0; i < max_new - 1; i++) {
        for (int b = 0; b < B; b++)
            memcpy(xt + (size_t)b * m->D, next_emb + (size_t)(b * (max_new) + i) * m->D,
                   sizeof(float) * m->D);
        gen_step_int8(m, caches, m->n_layers, xt, B, P + i, logits);
        for (int b = 0; b < B; b++) {
            const float *lg = logits + (size_t)b * m->vocab;
            int best = 0; float bv = lg[0];
            for (int v = 1; v < m->vocab; v++) if (lg[v] > bv) { bv = lg[v]; best = v; }
            out[(size_t)b * max_new + (i + 1)] = best;
        }
    }
    free(logits); free(xt);
    return 0;
}

int gen_generate(const GenModel *m, KVCache **caches, int B, int P, int max_new,
                 const float *prompt, const float *next_emb, int *out, float temp) {
    (void)temp;
    if (!m || !caches || P < 1 || max_new < 1) return -1;
    float *logits = (float *)malloc(sizeof(float) * (size_t)B * m->vocab);
    float *xt = (float *)malloc(sizeof(float) * (size_t)B * m->D);
    /* 用 prompt 逐位置（T=1、带缓存）建缓存，并记录末位 logits */
    for (int p = 0; p < P; p++) {
        for (int b = 0; b < B; b++)
            memcpy(xt + (size_t)b * m->D, prompt + (size_t)(b * P + p) * m->D, sizeof(float) * m->D);
        gen_step(m, caches, m->n_layers, xt, B, p, logits);
    }
    for (int b = 0; b < B; b++) {
        const float *lg = logits + (size_t)b * m->vocab;
        int best = 0; float bv = lg[0];
        for (int v = 1; v < m->vocab; v++) if (lg[v] > bv) { bv = lg[v]; best = v; }
        out[(size_t)b * max_new + 0] = best;
    }
    /* 续生成 max_new-1 步，每步喂 next_emb[:,i] */
    for (int i = 0; i < max_new - 1; i++) {
        for (int b = 0; b < B; b++)
            memcpy(xt + (size_t)b * m->D, next_emb + (size_t)(b * (max_new) + i) * m->D,
                   sizeof(float) * m->D);
        gen_step(m, caches, m->n_layers, xt, B, P + i, logits);
        for (int b = 0; b < B; b++) {
            const float *lg = logits + (size_t)b * m->vocab;
            int best = 0; float bv = lg[0];
            for (int v = 1; v < m->vocab; v++) if (lg[v] > bv) { bv = lg[v]; best = v; }
            out[(size_t)b * max_new + (i + 1)] = best;
        }
    }
    free(logits); free(xt);
    return 0;
}
