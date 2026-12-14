#ifndef Q_TENSOR_H
#define Q_TENSOR_H

/* ===========================================================================
 * q_tensor.h — 轻量 N 维张量（连续内存，float32，纯 CPU）
 *
 * 设计取舍（Why）：
 *  - 用「连续行主序 + 显式 stride」而非指针数组，单次 malloc 即可，缓存友好，
 *    适合沙箱 32 核做 OpenMP 并行（见 q_ops.c）。
 *  - 视图（view）共享底层 data、owns_data=0，避免切片/转置的拷贝开销；
 *    只有真正需要独立内存时才 owns_data=1。
 *  - 不引入 BLAS：轻量框架的卖点是「零依赖 + 最少算力」，手写循环 + -O2/-O3
 *    在百万参内模型上足够快，且可移植到任何只有 libc 的环境。
 * =========================================================================== */

#define Q_MAX_DIM 8

typedef struct {
    int ndim;
    int shape[Q_MAX_DIM];   /* 各维长度 */
    int stride[Q_MAX_DIM];  /* 各维步长（元素数） */
    int size;               /* 总元素数 = product(shape) */
    float *data;            /* 连续内存；视图可共享 */
    int owns_data;          /* 1=析构时 free(data)，0=仅释放结构体 */
} Tensor;

/* ---- 创建 / 释放 ---- */
Tensor *tensor_create(int ndim, const int *shape);     /* 分配零值内存，owns=1 */
Tensor *tensor_zeros(int ndim, const int *shape);
Tensor *tensor_ones(int ndim, const int *shape);
Tensor *tensor_empty_like(const Tensor *t);            /* 同形状，未初始化 */
Tensor *tensor_zeros_like(const Tensor *t);            /* 同形状，零初始化 */
Tensor *tensor_view(Tensor *src, int ndim, const int *shape,
                    const int *stride, int offset);    /* 共享 data，owns=0 */
void    tensor_free(Tensor *t);                        /* owns_data 才 free data */
void    tensor_release(Tensor *t);                     /* 总是 free 底层 data */

/* ---- 填充 / 拷贝 / 访问 ---- */
void    tensor_fill(Tensor *t, float v);

/* 2D float 转置的缓存友好实现（v9 P3）—— 库内**唯一**的转置原语。
 *
 * 语义：dst[r*dld + c] = src[c*sld + r]（nr 行 × nc 列，源沿 r 连续）。
 *
 * 为什么需要它：朴素写法要么内层散射写（每次 j+1 跨 dld，store buffer 打满），
 * 要么内层散射读（每元素一次缓存缺失）。实测 1024² 朴素分块转置 1.763ms
 * （8MB 流量 ⇒ 仅 4.5GB/s，远低于本机带宽）。
 * 本实现按 16×16 小片在寄存器里转置：读侧一次搬 16 个连续 float（一条缓存行），
 * 写侧每次 16 个连续 float —— 两侧都用满缓存行。纯数据搬运，输出逐位不变。
 * q_gemm 的转置打包与 tensor_transpose 共用它，避免同一份实现抄两遍。 */
void q_transpose_2d(const float *src, int sld, float *dst, int dld, int nr, int nc);
int tensor_copy(Tensor *dst, const Tensor *src); /* 形状必须逐维一致；0=成功 -1=形状不符 */
void tensor_set1d(Tensor *t, int idx, float v);
float tensor_get1d(const Tensor *t, int idx);

/* 由 C 数组构造（row-major 拷贝） */
Tensor *tensor_from_array(const float *arr, int ndim, const int *shape);

/* 把线性下标 lin 分解为多维下标 idx（适用任何标准行主序 stride） */
void tensor_decomp(const Tensor *t, long lin, int *idx);

/* ---- 形状工具 ---- */
int  tensor_prod(const int *shape, int n);
/* 计算行主序 stride；返回总 size。stride 可为 NULL */
int  tensor_compute_strides(int ndim, const int *shape, int *stride);
/* 把多维下标转线性偏移（用 stride） */
int  tensor_offset(const Tensor *t, const int *idx);
/* 重塑为连续（要求元素数不变）；返回新 Tensor（owns=1），旧的可释放 */
Tensor *tensor_reshape(const Tensor *t, int ndim, const int *shape);

/* ---- 转置 / 轴重排（返回新连续 Tensor）---- */
/* perm[i] = 原轴映射到新轴 i 的位置，例如 perm={1,0} 做 2D 转置 */
Tensor *tensor_transpose(const Tensor *t, const int *perm);

/* ---- 沿轴求和 / 均值，结果 ndim 减 1 ---- */
/* axes: 要归约的轴数组；naxes 个数。keep 时保留长度 1 的维（暂未用） */
Tensor *tensor_sum_axes(const Tensor *t, const int *axes, int naxes);

/* ---- 广播 shape：a,b 形状按 numpy 规则广播成 out；返回 1 成功 ---- */
int broadcast_shapes(const int *sa, int na, const int *sb, int nb,
                     int *out, int *nout);

/* ---- 把 grad（可能带广播维）沿被广播的轴求和，缩回 target 形状 ---- */
Tensor *tensor_reduce_to_shape(const Tensor *grad, const int *target, int ndim);

/* 调试：打印形状与（至多）前 n 个元素 */
void tensor_print(const Tensor *t, const char *name, int max_elem);

#endif
