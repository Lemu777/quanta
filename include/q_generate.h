#ifndef Q_GENERATE_H
#define Q_GENERATE_H

#include <stddef.h>
#include <stdint.h>

/* ============================================================
 * q_generate —— CPU 自回归生成引擎（KV-cache 解码）
 *
 * 设计目标：让 quanta 能在纯 CPU 上"跑一个 Transformer"——自回归逐 token 解码，
 * 逐层缓存历史 K/V（KV-cache），新 token 仅与 [cache ++ new] 做注意力，
 * 显存 O(已生成长度) 而非 O(N²)，每步计算 O(1)。
 *
 * 与训练期 define-by-run 图解耦：本模块用张量级（Tensor-free）原语直接算前向，
 * 避免每步重建计算图，适合长序列高吞吐推理。所有权重以 float* 平铺存储，
 * 便于后续对接神经网络量化（int8/bf16）与 mmap 权重加载。
 *
 * 注意力默认采用 flash-decoding 风格分块 softmax（在线 softmax，峰值分数缓冲 O(C·d)），
 * 与密集 softmax 数学等价；超长上下文可改用框架已有的 GLA 线性注意力（O(N) 计算）。
 * RoPE 带绝对位置偏移，保证 KV-cache 逐步解码与全序列前向逐位一致（见 tests/test_generate.c）。
 * ============================================================ */

typedef struct {
    float *ln1_g, *ln1_b;          /* [D] */
    float *Wq, *Wk, *Wv, *Wo;     /* [D, D] */
    float *ln2_g, *ln2_b;         /* [D] */
    float *Wup, *Wgate, *Wdown;   /* [D, dff] / [D, dff] / [dff, D] */
    /* int8 推理权重（每输出列逐通道对称量化）；NULL 表示未量化 */
    int8_t *Wq8, *Wk8, *Wv8, *Wo8, *Wup8, *Wgate8, *Wdown8;
    float *Wq_s, *Wk_s, *Wv_s, *Wo_s, *Wup_s, *Wgate_s, *Wdown_s; /* 逐列 scale，长度=输出维 */
} GenLayer;

typedef struct {
    int D, H, d, dff, n_layers, vocab;
    float base, scale;            /* scale = 1/sqrt(d) */
    GenLayer *layers;
    float *fln_g, *fln_b;        /* [D] 最终层 Layernorm */
    float *lm_head;              /* [vocab, D] */
    int8_t *lm_head8;            /* lm_head 逐行量化（tB=1 输出行=vocab 行） */
    float *lm_head_s;            /* 逐行 scale，长度=vocab */
    /* R91 mmap 权重加载：mmap_base 非 NULL 表示该模型权重位于 mmap 区
     * （由 gen_model_load_mmap 创建），gen_model_free 时 munmap 而非 free 各权重指针。 */
    void *mmap_base;              /* NULL = 普通模型（权重各自 malloc，见 gen_model_new） */
    size_t mmap_len;
    int mmap_fd;
} GenModel;

/* 单层 KV 缓存：K/V 形状 [B, H, cap, d]；len 为当前已缓存 token 数。
 * 两种存储模式（互斥，由创建函数决定，block_run 自动路由）：
 *   - fp32：K/V 为 float*（gen_kvcache_new）—— 精度无损，作为正确性金标准。
 *   - int8：K8/V8 为 int8_t*（逐 (b,h,pos) 对称量化，按向量最优 scale），
 *           Ks/Vs 为每 (b,h,pos) 一个 scale（长度 B*H*cap）。
 *           int8 缓存把长上下文 KV 存储再降 ~4×，直接放大 CPU 可承载的上下文长度。 */
typedef struct {
    int B, H, d, cap, len;
    float *K, *V;             /* fp32 路径（gen_kvcache_new） */
    int8_t *K8, *V8;          /* int8 路径（gen_kvcache_new_int8）：K/V 逐 (b,h,pos) 量化 */
    float *Ks, *Vs;           /* 每 (b,h,pos) 一个 scale，长度 B*H*cap */
} KVCache;

/* 创建解码器模型（Pre-Norm Transformer 栈 + LM head），Xavier 初始化 */
GenModel *gen_model_new(int D, int H, int dff, int n_layers, int vocab, float base, unsigned int seed);
void      gen_model_free(GenModel *m);

/* R91：权重持久化 + mmap 零拷贝加载（支撑大模型权重：GB 级零拷贝、按需换页、多进程共享）
 *   gen_model_save      —— 把 fp32（及已量化时的 int8/scale）权重序列化到二进制文件
 *   gen_model_load_mmap —— 零拷贝 mmap 载入：权重指针直指 mmap 区，返回新 GenModel（维度取自文件）
 *   gen_model_get_dims  —— 读取模型维度（mmap 模型维度来自文件，普通模型来自创建参数）
 * 返回码：gen_model_save 返回 0=成功，负=失败；gen_model_load_mmap 失败返回 NULL。 */
int  gen_model_save(const GenModel *m, const char *path);
GenModel *gen_model_load_mmap(const char *path);
void gen_model_get_dims(const GenModel *m, int *D, int *H, int *dff, int *n_layers, int *vocab, float *base);

KVCache *gen_kvcache_new(int B, int H, int d, int cap);
/* R92：int8 KV-cache（K/V 逐 (b,h,pos) 量化，scale 每位置一个），长上下文显存再降 ~4× */
KVCache *gen_kvcache_new_int8(int B, int H, int d, int cap);
void     gen_kvcache_reset(KVCache *c);   /* len 归零，保留容量 */
void     gen_kvcache_free(KVCache *c);

/* 单步自回归：x 为 [B, D] 当前 token 嵌入（已含词+位置信息），pos 为绝对位置。
 * 就地更新 caches[0..n_layers-1]，写出 logits[B, vocab]。
 * 成功返回 0；cache 容量不足返回 -1。 */
int gen_step(const GenModel *m, KVCache **caches, int n_layers,
             const float *x, int B, int pos, float *logits);

/* 全序列前向（无缓存 + 因果掩码）：x[B,T,D] → logits[B,T,vocab]。用于对拍验证。 */
void gen_forward_full(const GenModel *m, const float *x, int B, int T, float *logits);

/* 贪心解码：prompt[B,P,D] 经 caches 逐步解码（建缓存 + 取 last logits），
 * 再以 next_emb[B,max_new,D] 作为每步新 token 嵌入，生成 max_new 个 token 写入 out[B,max_new]。
 * temp 暂保留（0=贪心）。next_emb 由调用方提供（真实场景下按 token 查嵌入表）。 */
int gen_generate(const GenModel *m, KVCache **caches, int B, int P, int max_new,
                 const float *prompt, const float *next_emb, int *out, float temp);

/* 注意力原语（暴露用于单元测试对拍）：
 *   gen_attention_ref      —— 密集 softmax 参考实现（单块减最大值，数值稳定）
 *   gen_attention_chunked  —— flash-decoding 风格分块在线 softmax（峰值 O(C·d)）
 * 二者数学等价（见 tests/test_attn_chunked.c）。 */
void gen_attention_ref(const float *Q, int B, int H, int Tq, int Tk,
                       const float *K, const float *V, int d, float scale,
                       int causal, float *out);
void gen_attention_chunked(const float *Q, int B, int H, int Tq, int Tk,
                           const float *K, const float *V, int d, float scale,
                           int causal, int C, float *out);

/* int8 推理路径：权重/激活 int8 量化（逐通道对称），CPU 每 token 吞吐/体积降本。
 * 1) gen_model_quantize_int8：把模型全部权重预量化为 int8 + 逐输出列/行 scale（幂等）；
 * 2) gen_step_int8 / gen_forward_full_int8 / gen_generate_int8：与 fp32 同名函数
 *    语义一致，但内部投影/FFN/LM-head 走 int8 GEMM（反量化回 fp32 后再做 LN/RoPE/Softmax）。
 * 量化误差为固有（与 fp32 对数几率差通常在 0.1 量级），详见 tests/test_generate_int8.c。 */
void gen_model_quantize_int8(GenModel *m);
int  gen_step_int8(const GenModel *m, KVCache **caches, int n_layers,
                   const float *x, int B, int pos, float *logits);
void gen_forward_full_int8(const GenModel *m, const float *x, int B, int T, float *logits);
int  gen_generate_int8(const GenModel *m, KVCache **caches, int B, int P, int max_new,
                       const float *prompt, const float *next_emb, int *out, float temp);

#endif
