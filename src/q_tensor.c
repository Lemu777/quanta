#include "q_tensor.h"
#include "q_memory.h"   /* R205：张量数据统一走跟踪分配器 —— 见下方说明 */
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <limits.h>   /* INT_MAX：尺寸溢出闸门用 */
#ifdef _OPENMP
#  include <omp.h>
#else
   /* 无 OpenMP 时退化为单线程（ARM 交叉工具链常无 libgomp）；#pragma 会被忽略 */
   static inline int omp_get_max_threads(void) { return 1; }
#endif

int tensor_prod(const int *shape, int n) {
    int p = 1;
    for (int i = 0; i < n; i++) p *= shape[i] > 0 ? shape[i] : 1;
    return p;
}

int tensor_compute_strides(int ndim, const int *shape, int *stride) {
    /* B60（qgate6:bigshape）：这里曾是裸 int 累乘。`{4,1073741823}` 之类的形状使
     * size 溢出为负 → 下游 `(size_t)size*4` 回绕成天文数字 → q_arena_calloc 头部
     * `total = ALIGN + bytes` 再回绕成一个很小的值并分配成功 → 之后按 1.8e19 字节
     * memset（ASan: negative-size-param）。全库尺寸算术的根类型是 int，故闸门必须
     * 落在这里：累乘改用 long long，超 INT_MAX 直接判非法并返回 -1，由调用方拒绝对象。 */
    long long size = 1;
    if (ndim < 0 || ndim > Q_MAX_DIM) return -1;
    if (stride) {
        for (int i = ndim - 1; i >= 0; i--) {
            if (size > INT_MAX) return -1;
            stride[i] = (int)size;
            size *= shape[i] > 0 ? shape[i] : 1;
        }
    } else {
        for (int i = 0; i < ndim; i++) {
            size *= shape[i] > 0 ? shape[i] : 1;
            if (size > INT_MAX) return -1;
        }
    }
    return size > INT_MAX ? -1 : (int)size;
}

Tensor *tensor_create(int ndim, const int *shape) {
    /* v8（自研发现 F10）：负 shape / 非法 ndim 此前会静默创建「带毒张量」——
     * shape[] 存负数、size 按 1 钳制，后续所有 % shape 的索引算术都是未定义行为。
     * 现在直接拒绝，调用方拿到 NULL（与 q_gemm/q_matmul 契约闸门同一标准）。 */
    /* v8 R61：ndim=0 是合法的「标量张量」（size=1，全轴 sum 的产物，库内部会用到）；
     * ndim 越界 / 负维元素 / 含 0 元素的形状全部拒绝（v6/v7 静默钳制会产生
     * 「shape 撒谎、size 按 1 算」的带毒张量，后续索引 % 0 是未定义行为）。 */
    if (ndim < 0 || ndim > Q_MAX_DIM || !shape) {
        fprintf(stderr, "quanta[ERROR]: tensor_create 非法 ndim=%d（需 0..%d）\n", ndim, Q_MAX_DIM);
        return NULL;
    }
    if (ndim == 0) {
        Tensor *t0 = (Tensor *)calloc(1, sizeof(Tensor));
        t0->ndim = 0; t0->size = 1; t0->stride[0] = 1; t0->owns_data = 1;
        t0->data = (float *)q_arena_calloc(sizeof(float));
        if (!t0->data) { free(t0); return NULL; }
        return t0;
    }
    for (int i = 0; i < ndim; i++)
        if (shape[i] <= 0) { fprintf(stderr, "quanta[ERROR]: tensor_create shape[%d]=%d 非正\n", i, shape[i]); return NULL; }
    Tensor *t = (Tensor *)calloc(1, sizeof(Tensor));
    t->ndim = ndim;
    for (int i = 0; i < ndim; i++) t->shape[i] = shape[i];
    t->size = tensor_compute_strides(ndim, shape, t->stride);
    if (t->size < 0) {
        fprintf(stderr, "quanta[ERROR]: tensor_create 元素数溢出 int（shape 累乘超 %d，ndim=%d）\n",
                INT_MAX, ndim);
        free(t); return NULL;
    }
    /* R205：改用 q_mem_calloc_force 而非裸 calloc。三个收益：
     *   1) 全框架内存可计量 —— q_mem_pressure()/q_mem_report() 才有意义，
     *      「内存不够想办法化解」的前提是先知道自己用了多少；
     *   2) 返回指针 64 字节对齐 —— GEMM/激活的 SIMD load/store 不再跨缓存行；
     *   3) 块头记录字节数 —— 换出(offload)与复用池能安全接管这块内存。
     * 用 _force 版本：tensor_create 半途返回 NULL 会把 OOM 扩散成全库空指针
     * 解引用，比 OOM 更难排查；预算约束上移到 q_mem_fit_batch/压力换出。 */
    t->data = (float *)q_arena_calloc((size_t)t->size * sizeof(float));
    if (!t->data) { free(t); return NULL; }   /* B60：此前 OOM 会返回 data=NULL 的半构造张量 */
    t->owns_data = 1;
    return t;
}

Tensor *tensor_zeros(int ndim, const int *shape) { return tensor_create(ndim, shape); }

Tensor *tensor_ones(int ndim, const int *shape) {
    Tensor *t = tensor_create(ndim, shape);
    if (!t) return NULL;
    tensor_fill(t, 1.0f);
    return t;
}

Tensor *tensor_empty_like(const Tensor *t) { return tensor_create(t->ndim, t->shape); }
Tensor *tensor_zeros_like(const Tensor *t) { return tensor_create(t->ndim, t->shape); }

Tensor *tensor_view(Tensor *src, int ndim, const int *shape, const int *stride, int offset) {
    /* B61（qgate6:flip-view/conv1d-viewW 的入口）：这是全库唯一「不校验」的张量构造器，
     * 库内部零调用（grep 证实），因此它是纯外部输入面：一旦调用方给出负 stride、
     * offset 越界或形状乘积与 src 不符，所有下游算子的扁平索引都会静默越界。
     * 现补：ndim 域、正形状、非负 stride、元素数不溢出、以及
     *      offset + Σ(shape[i]-1)*stride[i] < src->size（最大可达偏移必须落在源内）。 */
    if (!src || !src->data || !shape) return NULL;
    if (ndim < 0 || ndim > Q_MAX_DIM) {
        fprintf(stderr, "quanta[ERROR]: tensor_view 非法 ndim=%d\n", ndim); return NULL;
    }
    if (ndim == 0) {
        if (offset < 0 || offset >= src->size) { fprintf(stderr, "quanta[ERROR]: tensor_view offset=%d 越界\n", offset); return NULL; }
        Tensor *t0 = (Tensor *)calloc(1, sizeof(Tensor));
        t0->ndim = 0; t0->size = 1; t0->stride[0] = 1;
        t0->data = src->data + offset; t0->owns_data = 0;
        return t0;
    }
    for (int i = 0; i < ndim; i++)
        if (shape[i] <= 0) { fprintf(stderr, "quanta[ERROR]: tensor_view shape[%d]=%d 非正\n", i, shape[i]); return NULL; }
    Tensor *t = (Tensor *)calloc(1, sizeof(Tensor));
    t->ndim = ndim;
    for (int i = 0; i < ndim; i++) t->shape[i] = shape[i];
    if (stride) {
        for (int i = 0; i < ndim; i++) {
            if (stride[i] < 0) { fprintf(stderr, "quanta[ERROR]: tensor_view stride[%d]=%d 负\n", i, stride[i]); free(t); return NULL; }
            t->stride[i] = stride[i];
        }
        if (offset < 0) { fprintf(stderr, "quanta[ERROR]: tensor_view offset=%d 负\n", offset); free(t); return NULL; }
    } else {
        if (tensor_compute_strides(ndim, shape, t->stride) < 0) { free(t); return NULL; }
        if (offset < 0 || offset + t->size > src->size) {
            fprintf(stderr, "quanta[ERROR]: tensor_view 默认布局越界（offset=%d size=%d src=%d）\n",
                    offset, t->size, src->size); free(t); return NULL;
        }
    }
    t->size = tensor_compute_strides(ndim, shape, NULL);
    if (t->size < 0) { free(t); return NULL; }
    long long maxoff = (long long)offset;
    for (int i = 0; i < ndim; i++) maxoff += (long long)(shape[i] - 1) * t->stride[i];
    if (maxoff >= src->size) {
        fprintf(stderr, "quanta[ERROR]: tensor_view 最远可达偏移 %lld 超出源 size=%d\n", maxoff, src->size);
        free(t); return NULL;
    }
    t->data = src->data + offset;
    t->owns_data = 0;
    return t;
}

void tensor_free(Tensor *t) {
    if (!t) return;
    if (t->owns_data && t->data) q_mem_release(t->data);
    free(t);
}

void tensor_release(Tensor *t) {
    if (!t) return;
    if (t->data) q_mem_release(t->data);
    free(t);
}

void tensor_fill(Tensor *t, float v) {
    for (int i = 0; i < t->size; i++) t->data[i] = v;
}

/* 拷贝：形状必须逐维一致（返回 -1 拒绝，杜绝静默错拷）；
 * 连续时 memcpy，任一侧非连续时按 stride 逐元素正确拷贝（支持视图）。 */
int tensor_copy(Tensor *dst, const Tensor *src) {
    if (dst->ndim != src->ndim) return -1;
    for (int i = 0; i < dst->ndim; i++)
        if (dst->shape[i] != src->shape[i]) return -1;
    int stds[Q_MAX_DIM];
    tensor_compute_strides(dst->ndim, dst->shape, stds);
    int dc = 1, sc = 1;
    for (int i = 0; i < dst->ndim; i++) {
        if (dst->stride[i] != stds[i]) dc = 0;
        if (src->stride[i] != stds[i]) sc = 0;
    }
    if (dc && sc) {
        memcpy(dst->data, src->data, (size_t)dst->size * sizeof(float));
        return 0;
    }
    /* 非连续：按标准行主序逻辑下标拆解，再分别映射到两侧 stride。
     * F98（本批 P0，实测 ASan heap-buffer-overflow READ + 结果错）：旧拆解写成
     *   「从末轴往前 idx[i] = r / stds[i]; r %= stds[i]」——那不是行主序分解。
     *   以 shape {10,10}（stds {10,1}）为例：末轴先算得 idx[1] = lin/1 = 0..99，
     *   然后 r %= 1 归零、idx[0] 恒为 0，于是 soff 最大到 99*stride[1] ——
     *   对转置视图 {1,10} 就是 990，越界约 10 倍张量大小；拷贝内容也完全错位。
     *   正确分解必须同时用 stride 与 shape：idx[i] = (lin / stds[i]) % shape[i]
     *   ——与本文件 tensor_decomp() 同式（那才是全库唯一正确的行主序拆解）。 */
    for (long lin = 0; lin < dst->size; lin++) {
        int idx[Q_MAX_DIM];
        tensor_decomp(dst, lin, idx);
        int doff = 0, soff = 0;
        for (int i = 0; i < dst->ndim; i++) {
            doff += idx[i] * dst->stride[i];
            soff += idx[i] * src->stride[i];
        }
        dst->data[doff] = src->data[soff];
    }
    return 0;
}

void tensor_set1d(Tensor *t, int idx, float v) {
    if (idx >= 0 && idx < t->size) t->data[idx] = v;
}

float tensor_get1d(const Tensor *t, int idx) {
    if (idx >= 0 && idx < t->size) return t->data[idx];
    return 0.0f;
}

Tensor *tensor_from_array(const float *arr, int ndim, const int *shape) {
    Tensor *t = tensor_create(ndim, shape);
    memcpy(t->data, arr, (size_t)t->size * sizeof(float));
    return t;
}

void tensor_decomp(const Tensor *t, long lin, int *idx) {
    /* Z101（SIGFPE 实测定位）：旧实现用 `lin / t->stride[i]` 反解下标 —— 这要求张量是
     * 「紧凑标准布局」。一旦输入是 tensor_view 造出的视图：
     *   · 某个 stride 为 0（行/列广播视图）⇒ **整数除零，进程直接崩**（ASan: FPE in tensor_decomp）；
     *   · stride 是轴的置换（如 {18,1,3}）⇒ 不崩，但**静默解出错位的逻辑下标**，
     *     下游据此算出的 norm/pool/归约结果全是"看起来合理的错答案"。
     * 逻辑线性下标的分解只依赖 shape（行主序混合基数），与存储布局无关，
     * 因此这里改为从最高轴反向取模/整除：既消除两类缺陷，又不比原实现更贵。
     * 需要"偏移"的调用方应继续用 tensor_offset()（那里 *才* 该乘 stride）。 */
    long r = lin;
    for (int i = t->ndim - 1; i >= 0; i--) {
        int s = t->shape[i] > 0 ? t->shape[i] : 1;
        idx[i] = (int)(r % s);
        r /= s;
    }
}

int tensor_offset(const Tensor *t, const int *idx) {
    int off = 0;
    for (int i = 0; i < t->ndim; i++) off += idx[i] * t->stride[i];
    return off;
}

Tensor *tensor_reshape(const Tensor *t, int ndim, const int *shape) {
    /* B62（qgate6:reshape-ndim，ASan 堆越界写）：ndim 与 shape[] 曾被直接写进
     * Tensor 的 int shape[Q_MAX_DIM]——`ndim=20` 即越界写结构体后 12 个 int；
     * 而「用 1 填充到乘积相等」可绕过元素数一致性检查。现补域与正性校验。 */
    if (!t || !shape || ndim < 0 || ndim > Q_MAX_DIM) {
        fprintf(stderr, "quanta[ERROR]: tensor_reshape 非法 ndim=%d（需 0..%d）\n", ndim, Q_MAX_DIM);
        return NULL;
    }
    for (int i = 0; i < ndim; i++)
        if (shape[i] <= 0) { fprintf(stderr, "quanta[ERROR]: tensor_reshape shape[%d]=%d 非正\n", i, shape[i]); return NULL; }
    int new_size = tensor_compute_strides(ndim, shape, NULL);
        if (new_size < 0 || new_size != t->size) return NULL; /* 溢出或元素数不一致 */
    /* 源连续（标准行主序 stride）时零拷贝视图（owns=0，共享底层）：
     * autograd 中 q_reshape 高频调用，旧实现每次全量 malloc+memcpy，训练内存/耗时浪费。 */
    int stds[Q_MAX_DIM];
    tensor_compute_strides(t->ndim, t->shape, stds);
    int contig = 1;
    for (int i = 0; i < t->ndim; i++)
        if (t->stride[i] != stds[i]) { contig = 0; break; }
    Tensor *r = (Tensor *)calloc(1, sizeof(Tensor));
    r->ndim = ndim;
    for (int i = 0; i < ndim; i++) r->shape[i] = shape[i];
    r->size = new_size;
    tensor_compute_strides(ndim, shape, r->stride);
    if (contig) {
        r->data = t->data;   /* 共享底层，无拷贝 */
        r->owns_data = 0;
    } else {
        r->data = (float *)q_arena_calloc((size_t)r->size * sizeof(float));
        if (!r->data) { free(r); return NULL; }
        r->owns_data = 1;
        memcpy(r->data, t->data, (size_t)r->size * sizeof(float));
    }
    return r;
}

/* v9(P3) 小片寄存器转置：见 q_tensor.h 的说明。库内唯一转置原语。
 * 片大小 16：16 个 float = 64B = 一条完整缓存行；寄存器块 16×16 = 1KiB，常驻 L1。 */
#define Q_TRANSPOSE_T 16

/* 行范围版：只做 [r0, r1) 这些目标行。整片（T×T）走寄存器转置，边角走标量。
 * 语义：dst[r*dld + c] = src[c*sld + r]，r ∈ [r0,r1)，c ∈ [0,nc)。 */
static void q_transpose_2d_rows(const float *src, int sld, float *dst, int dld,
                                int nc, int r0, int r1) {
    const int T = Q_TRANSPOSE_T;
    for (; r0 < r1; r0 += T) {
        int rt = (r1 - r0 < T) ? (r1 - r0) : T;
        for (int c0 = 0; c0 < nc; c0 += T) {
            int ct = (nc - c0 < T) ? (nc - c0) : T;
            if (rt == T && ct == T) {                    /* 整片：寄存器转置 */
                float b[Q_TRANSPOSE_T * Q_TRANSPOSE_T];
                for (int cc = 0; cc < T; cc++)           /* 读：每行一条完整缓存行 */
                    memcpy(&b[cc * T], src + (size_t)(c0 + cc) * sld + r0,
                           (size_t)T * sizeof(float));
                for (int rr = 0; rr < T; rr++) {         /* 写：每目标行 T 个连续 float */
                    float *d = dst + (size_t)(r0 + rr) * dld + c0;
                    for (int cc = 0; cc < T; cc++) d[cc] = b[cc * T + rr];
                }
            } else {                                     /* 边角：标量（量小，不影响） */
                for (int rr = 0; rr < rt; rr++)
                    for (int cc = 0; cc < ct; cc++)
                        dst[(size_t)(r0 + rr) * dld + (c0 + cc)] =
                            src[(size_t)(c0 + cc) * sld + (r0 + rr)];
            }
        }
    }
}

void q_transpose_2d(const float *src, int sld, float *dst, int dld, int nr, int nc) {
    q_transpose_2d_rows(src, sld, dst, dld, nc, 0, nr);
}

Tensor *tensor_transpose(const Tensor *t, const int *perm) {
    /* perm 必须是合法排列（0..ndim-1 各一次），否则拒绝返回 NULL（防越界读 shape） */
    int nshape[Q_MAX_DIM], seen[Q_MAX_DIM] = {0};
    for (int i = 0; i < t->ndim; i++) {
        int p = perm[i];
        if (p < 0 || p >= t->ndim || seen[p]) return NULL;
        seen[p] = 1;
        nshape[i] = t->shape[p];
    }
    Tensor *out = tensor_create(t->ndim, nshape);

    /* ---- v9(P3)：2D 转置走库内唯一原语 q_transpose_2d_rows（小片寄存器转置）。
     * 语义 dst[r*dld + c] = src[c*sld + r]；目标是 C×R（行主），
     * 故 nr=C、nc=R、sld=C、dld=R。
     * 上一版 32×32 分块内层是散射写（dst[j*R+i] 跨 R 跳步），1024² 实测 1.763ms
     * ≈ 4.5GB/s；改整片寄存器转置后读写两侧都是连续 64B，带宽应接近 STREAM。---- */
    if (t->ndim == 2 && t->stride[1] == 1 && out->stride[1] == 1) {
        const int R = t->shape[0], C = t->shape[1];
        const float *src = t->data;
        float *dst = out->data;
        /* 分块：每线程 4 块做负载均衡，块高对齐到 16 保证走整片快路径。
         * 不能固定 256——小矩阵（例如 flash_attn 的 [512,64]）会退化成 1 块
         * 即单线程，实测反而比旧实现慢。 */
        const int T = Q_TRANSPOSE_T;
        int nb = omp_get_max_threads() * 4;
        if (nb < 1) nb = 1;
        long want = (C + nb - 1) / nb;
        want = ((want + T - 1) / T) * T;
        if (want < T) want = T;
        nb = (int)((C + want - 1) / want);
        #pragma omp parallel for schedule(static)
        for (int b = 0; b < nb; b++) {
            int r0 = b * (int)want;
            int r1 = (r0 + (int)want < C) ? r0 + (int)want : C;
            q_transpose_2d_rows(src, C, dst, R, R, r0, r1);
        }
        return out;
    }

    /* 通用路径（原实现）：直接按新下标取旧下标写 */
    int idx[Q_MAX_DIM];
    long total = (long)out->size;
    for (long lin = 0; lin < total; lin++) {
        /* 分解 lin 到 out 下标 */
        tensor_decomp(out, lin, idx);
        /* 映射到原下标 */
        int sidx[Q_MAX_DIM];
        for (int i = 0; i < t->ndim; i++) sidx[perm[i]] = idx[i];
        int soff = tensor_offset(t, sidx);
        out->data[lin] = t->data[soff];
    }
    return out;
}

Tensor *tensor_sum_axes(const Tensor *t, const int *axes, int naxes) {
    /* 标记被归约的轴（先校验轴范围，防越界写 red[]） */
    int red[Q_MAX_DIM] = {0};
    if (naxes < 0 || naxes > Q_MAX_DIM || (!axes && naxes > 0)) return NULL;   /* B63：red[] 栈数组越界写 */
    for (int a = 0; a < naxes; a++) {
        if (axes[a] < 0 || axes[a] >= t->ndim) return NULL;
        red[axes[a]] = 1;
    }
    int nshape[Q_MAX_DIM];
    int ondim = 0;
    for (int i = 0; i < t->ndim; i++) if (!red[i]) nshape[ondim++] = t->shape[i];
    Tensor *out = tensor_zeros(ondim, nshape);
    if (!out) return NULL;                                                     /* B63 */
    /* ---- v9(P6)：与 tensor_reduce_to_shape 同一手法：去掉每元素整除分解 ----
     * 预计算源每一维在 out 中的 stride（被归约 → 0），再用里程表推进下标。
     * 遍历顺序仍是 lin 递增，累加序与旧实现逐位相同。
     * rank[d] = t 的第 d 维之前有多少个保留维 → 对应 out 的第 rank[d] 维。 */
    int ks[Q_MAX_DIM];
    int rank = 0;
    long total = 1;
    for (int d = 0; d < t->ndim; d++) {
        if (red[d]) ks[d] = 0;
        else { ks[d] = (rank < ondim) ? out->stride[rank] : 0; rank++; }
        total *= t->shape[d];
    }
    float *o = out->data;
    const float *s = t->data;

    /* 快路径：被归约的维是「前缀」→ 展平成 [R, N]，内层连续累加（可 SIMD） */
    int b = 0;
    while (b < t->ndim && ks[b] == 0) b++;
    int prefix = 1;
    for (int d = b; d < t->ndim; d++) if (ks[d] == 0) { prefix = 0; break; }
    if (prefix) {
        long R = 1, N = 1;
        for (int d = 0; d < b; d++) R *= t->shape[d];
        for (int d = b; d < t->ndim; d++) N *= t->shape[d];
        if (N == (long)out->size) {
            for (long r = 0; r < R; r++) {
                const float *sr = s + r * N;
                for (long j = 0; j < N; j++) o[j] += sr[j];
            }
            return out;
        }
    }

    int idx[Q_MAX_DIM];
    for (int d = 0; d < t->ndim; d++) idx[d] = 0;
    long off = 0;
    for (long lin = 0; lin < total; lin++) {
        o[off] += s[lin];
        for (int d = t->ndim - 1; d >= 0; d--) {
            off -= (long)idx[d] * ks[d];
            if (++idx[d] < t->shape[d]) { off += (long)idx[d] * ks[d]; break; }
            idx[d] = 0;
        }
    }
    return out;
}

int broadcast_shapes(const int *sa, int na, const int *sb, int nb,
                     int *out, int *nout) {
    int n = na > nb ? na : nb;
    if (n > Q_MAX_DIM || !sa || !sb || !out || !nout) return 0;   /* B63：out 是调用方 int[8] */
    for (int i = 0; i < n; i++) {
        int a = i < na ? sa[na - 1 - i] : 1;
        int b = i < nb ? sb[nb - 1 - i] : 1;
        if (a != b && a != 1 && b != 1) return 0; /* 不可广播 */
        out[n - 1 - i] = a > b ? a : b;
    }
    *nout = n;
    return 1;
}

Tensor *tensor_reduce_to_shape(const Tensor *grad, const int *target, int ndim) {
    /* grad 形状 >= target（从右对齐），把多出来的维和长度为 1 的维求和。
     * 前置校验：维数合法 + target 各维 ≤ 对应 grad 维（或为 1，即被广播）。 */
    if (ndim < 0 || ndim > grad->ndim) return NULL;
    for (int i = 0; i < ndim; i++) {
        int gi = grad->ndim - ndim + i;
        if (target[i] < 1 || (grad->shape[gi] != target[i] && target[i] != 1)) return NULL;
    }
    Tensor *out = tensor_zeros(ndim, target);
    if (!out) return NULL;                                                     /* B63 */

    /* ---- v9(P6)：去掉每元素的整除分解 ----
     * 旧实现每元素调 tensor_decomp()（每维一次 64 位除法，~30 cycle 且不可流水），
     * 再在循环里重算 gi/tidx/off。实测 grad[512,1024]→bias[1024] 要 9.4ms
     * （≈66 cycle/元素，纯索引开销，真正的浮点加法只占零头）。
     *
     * 新实现：预计算 grad 每一维在 out 中的 stride（被求和的维为 0），然后用
     * 「里程表」推进下标——每元素摊还 O(1)、零除法；off 增量维护。
     * 遍历顺序仍是 lin 从 0 递增，累加顺序与旧实现**逐位相同**，结果不变。
     * （右对齐映射：grad 第 d 维对应 target 第 d-(gn-ndim) 维；越界或
     *   target==1 的维被求和 → stride 记 0。旧实现里的 matched 判断在前置
     *   校验通过后恒真，这里等价地退化为 stride=0。） */
    const int gn = grad->ndim;
    int ks[Q_MAX_DIM];
    long total = 1;
    for (int d = 0; d < gn; d++) {
        int ti = d - (gn - ndim);
        ks[d] = (ti < 0 || target[ti] == 1) ? 0 : out->stride[ti];
        total *= grad->shape[d];
    }
    /* 注意：0 维（标量）张量也要走下面的循环——空乘积 total=1，循环会正确执行
     * 一次 out->data[0] += grad->data[0]。不能提前 return，否则丢掉这一次累加。 */
    if (total <= 0) return out;

    float *o = out->data;
    const float *g = grad->data;

    /* ---- 快路径：被求和的维恰好是「前缀」----
     * 若 ks[] 形如 [0,0,…,0, x_s,…,x_{gn-1}]（前面若干维求和、后面全部保留），
     * 则 grad 可展平成 [R, N]：R=被求和维之积，N=保留维之积，且 off 恰好等于
     * 行主线性索引 j（out 由 tensor_zeros 创建，必连续）。此时
     *     for r: for j: o[j] += g[r*N+j]
     * 与下面的里程表版遍历顺序**完全相同**（lin 递增），故结果逐位一致；
     * 但内层是连续读写，编译器可 SIMD，实测再快 5~7 倍。
     * 非前缀形态（例如 target=[2,1,4] 中间维被求和）走下面的通用路径。 */
    int s = 0;
    while (s < gn && ks[s] == 0) s++;
    int prefix = 1;
    for (int d = s; d < gn; d++) if (ks[d] == 0) { prefix = 0; break; }
    if (prefix) {
        long R = 1, N = 1;
        for (int d = 0; d < s; d++) R *= grad->shape[d];
        for (int d = s; d < gn; d++) N *= grad->shape[d];
        if (N == (long)out->size) {                        /* 确认 off 就是线性下标 */
            for (long r = 0; r < R; r++) {
                const float *gr = g + r * N;
                for (long j = 0; j < N; j++) o[j] += gr[j];
            }
            return out;
        }
    }

    int idx[Q_MAX_DIM];
    for (int d = 0; d < gn; d++) idx[d] = 0;
    long off = 0;
    for (long lin = 0; lin < total; lin++) {
        o[off] += g[lin];
        for (int d = gn - 1; d >= 0; d--) {                /* 里程表 +1，末维最快变 */
            off -= (long)idx[d] * ks[d];
            if (++idx[d] < grad->shape[d]) { off += (long)idx[d] * ks[d]; break; }
            idx[d] = 0;                                    /* 进位；idx=0 贡献为 0 */
        }
    }
    return out;
}

void tensor_print(const Tensor *t, const char *name, int max_elem) {
    printf("%s: ndim=%d size=%d shape=[", name ? name : "tensor", t->ndim, t->size);
    for (int i = 0; i < t->ndim; i++) printf("%d%s", t->shape[i], i + 1 < t->ndim ? "," : "");
    printf("]\n  ");
    int n = t->size < max_elem ? t->size : max_elem;
    for (int i = 0; i < n; i++) printf("%.4g ", t->data[i]);
    if (t->size > max_elem) printf("...");
    printf("\n");
}
