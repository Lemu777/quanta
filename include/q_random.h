#ifndef Q_RANDOM_H
#define Q_RANDOM_H

/* 确定性 PRNG（splitmix64 + xoshiro256**），保证可复现训练，便于 vibe coding 复现。 */

typedef struct { unsigned long long s[4]; } RNG;

RNG  rng_create(unsigned long long seed);
void rng_seed(RNG *r, unsigned long long seed);

/* [0,1) 均匀 */
float rng_uniform(RNG *r);
/* 标准正态（Box-Muller） */
float rng_normal(RNG *r);
/* [lo,hi) 均匀 */
float rng_uniform_range(RNG *r, float lo, float hi);

/* 参数初始化助手（写入已分配的内存） */
void init_uniform(float *data, int n, RNG *r, float lo, float hi);
void init_normal(float *data, int n, RNG *r, float mean, float std);
/* Xavier/Glorot 正态：std = gain * sqrt(2/(fan_in+fan_out)) */
void init_xavier(float *data, int fan_in, int fan_out, RNG *r, float gain);
/* Lecun 正态：std = sqrt(1/fan_in) */
void init_lecun(float *data, int fan_in, RNG *r);
/* R201-R210: 更多初始化方法 */
void init_kaiming(float *data, int fan_in, int fan_out, RNG *r, const char *mode, float gain); /* He/Kaiming */
void init_orthogonal(float *data, int rows, int cols, RNG *r, float gain);                   /* 正交初始化 */
void init_sparse(float *data, int rows, int cols, RNG *r, float sparsity, float std);       /* 稀疏初始化 */
void init_constant(float *data, int n, float val);                                          /* 常数初始化 */
void init_dirac(float *data, int rows, int cols);                                           /* Dirac 初始化 */
void init_trunc_normal(float *data, int n, RNG *r, float mean, float std, float a, float b); /* 截断正态 */
void init_eye(float *data, int rows, int cols);                                             /* 单位矩阵初始化 */

#endif
