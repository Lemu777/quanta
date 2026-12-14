#include "q_random.h"
#include <math.h>
#include <stdlib.h>

static inline unsigned long long splitmix64(unsigned long long *x) {
    unsigned long long z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

RNG rng_create(unsigned long long seed) {
    RNG r;
    unsigned long long s = seed ? seed : 0x123456789ULL;
    for (int i = 0; i < 4; i++) r.s[i] = splitmix64(&s);
    return r;
}

void rng_seed(RNG *r, unsigned long long seed) { *r = rng_create(seed); }

float rng_uniform(RNG *r) {
    /* xoshiro256** */
    unsigned long long *s = r->s;
    const unsigned long long result = ((s[1] << 17) + s[3]) * 5;
    const unsigned long long t = s[1] << 7;
    s[0] ^= s[3];
    s[1] ^= s[0];
    s[2] ^= s[1];
    s[3] ^= s[2];
    s[1] ^= t;
    s[3] = ((s[3] << 45) | (s[3] >> (64 - 45)));
    return (float)((double)(result >> 11) * (1.0 / 9007199254740992.0));
}

float rng_normal(RNG *r) {
    /* Box-Muller，避免 u==0 */
    float u1 = rng_uniform(r);
    float u2 = rng_uniform(r);
    if (u1 < 1e-12f) u1 = 1e-12f;
    return (float)(sqrt(-2.0 * log((double)u1)) * cos(2.0 * 3.141592653589793 * (double)u2));
}

float rng_uniform_range(RNG *r, float lo, float hi) {
    return lo + (hi - lo) * rng_uniform(r);
}

void init_uniform(float *data, int n, RNG *r, float lo, float hi) {
    for (int i = 0; i < n; i++) data[i] = rng_uniform_range(r, lo, hi);
}

void init_normal(float *data, int n, RNG *r, float mean, float std) {
    for (int i = 0; i < n; i++) data[i] = mean + std * rng_normal(r);
}

void init_xavier(float *data, int fan_in, int fan_out, RNG *r, float gain) {
    float std = gain * (float)sqrt(2.0 / (fan_in + fan_out));
    init_normal(data, fan_in * fan_out, r, 0.0f, std);
}

void init_lecun(float *data, int fan_in, RNG *r) {
    float std = (float)sqrt(1.0 / fan_in);
    init_normal(data, fan_in, r, 0.0f, std);
}

/* ===================== R201-R210: 更多初始化方法 ===================== */
/* He/Kaiming: mode="fan_in" → std=gain*sqrt(2/fan_in); "fan_out" → sqrt(2/fan_out) */
void init_kaiming(float *data, int fan_in, int fan_out, RNG *r, const char *mode, float gain) {
    int fan = (mode && mode[0] == 'o') ? fan_out : fan_in;
    float std = gain * (float)sqrt(2.0 / fan);
    init_normal(data, fan_in * fan_out, r, 0.0f, std);
}
/* Orthogonal: 用 QR 分解生成正交矩阵 */
void init_orthogonal(float *data, int rows, int cols, RNG *r, float gain) {
    int n = rows < cols ? rows : cols;
    /* 生成随机高斯矩阵 */
    float *A = (float *)malloc(rows * cols * sizeof(float));
    for (int i = 0; i < rows * cols; i++) A[i] = rng_normal(r);
    /* 简化版 Gram-Schmidt 正交化（取前 n 行/列） */
    for (int i = 0; i < n; i++) {
        /* 减去之前向量的投影 */
        for (int j = 0; j < i; j++) {
            float dot = 0;
            for (int k = 0; k < cols; k++) dot += A[i * cols + k] * A[j * cols + k];
            for (int k = 0; k < cols; k++) A[i * cols + k] -= dot * A[j * cols + k];
        }
        /* 归一化 */
        float norm = 0;
        for (int k = 0; k < cols; k++) norm += A[i * cols + k] * A[i * cols + k];
        norm = sqrtf(norm) + 1e-12f;
        for (int k = 0; k < cols; k++) A[i * cols + k] /= norm;
    }
    /* 复制到 data 并缩放 */
    for (int i = 0; i < rows * cols; i++) data[i] = gain * A[i];
    free(A);
}
/* Sparse: 保留 (1-sparsity) 比例的非零元素 */
void init_sparse(float *data, int rows, int cols, RNG *r, float sparsity, float std) {
    int n = rows * cols;
    for (int i = 0; i < n; i++) data[i] = 0;
    int keep = (int)(n * (1.0f - sparsity));
    for (int i = 0; i < keep; i++) {
        int idx = (int)(rng_uniform(r) * n);
        if (idx >= n) idx = n - 1;
        data[idx] = std * rng_normal(r);
    }
}
/* Constant */
void init_constant(float *data, int n, float val) {
    for (int i = 0; i < n; i++) data[i] = val;
}
/* Dirac: 用于卷积核，保留中心脉冲 */
void init_dirac(float *data, int rows, int cols) {
    for (int i = 0; i < rows * cols; i++) data[i] = 0;
    int center = (rows / 2) * cols + cols / 2;
    if (center < rows * cols) data[center] = 1.0f;
}
/* Truncated normal: 重采样超出 [a,b] 的值 */
void init_trunc_normal(float *data, int n, RNG *r, float mean, float std, float a, float b) {
    for (int i = 0; i < n; i++) {
        float v;
        do { v = mean + std * rng_normal(r); } while (v < a || v > b);
        data[i] = v;
    }
}
/* Eye: 单位矩阵 */
void init_eye(float *data, int rows, int cols) {
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            data[i * cols + j] = (i == j) ? 1.0f : 0.0f;
}
