#!/usr/bin/env python3
# A 批：张量核心尺寸溢出 / 视图校验 / 归约族闸门（证据来自 tools/qgate6.c bigshape、
# reshape-ndim、mean-axes、concat-bad-dim 的 ASan 复现）
import io, sys
F = "/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/src/q_tensor.c"
s = io.open(F, encoding="utf-8").read()
def rep(old, new, tag):
    global s
    n = s.count(old)
    if n != 1:
        print("FAIL %s count=%d" % (tag, n)); sys.exit(1)
    s = s.replace(old, new); print("ok " + tag)

# 1) tensor_compute_strides：int 累乘 → 溢出返回 -1
rep('''int tensor_compute_strides(int ndim, const int *shape, int *stride) {
    int size = 1;
    if (stride) {
        for (int i = ndim - 1; i >= 0; i--) {
            stride[i] = size;
            size *= shape[i] > 0 ? shape[i] : 1;
        }
    } else {
        for (int i = 0; i < ndim; i++) size *= shape[i] > 0 ? shape[i] : 1;
    }
    return size;
}''',
'''int tensor_compute_strides(int ndim, const int *shape, int *stride) {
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
}''', "compute_strides overflow gate")

# 2) tensor_create：size<0 拒绝 + data 分配失败回收
rep('''    t->size = tensor_compute_strides(ndim, shape, t->stride);''',
'''    t->size = tensor_compute_strides(ndim, shape, t->stride);
    if (t->size < 0) {
        fprintf(stderr, "quanta[ERROR]: tensor_create 元素数溢出 int（shape 累乘超 %d，ndim=%d）\\n",
                INT_MAX, ndim);
        free(t); return NULL;
    }''', "tensor_create size<0 reject")
rep('''    t->data = (float *)q_arena_calloc((size_t)t->size * sizeof(float));
    t->owns_data = 1;
    return t;
}''',
'''    t->data = (float *)q_arena_calloc((size_t)t->size * sizeof(float));
    if (!t->data) { free(t); return NULL; }   /* B60：此前 OOM 会返回 data=NULL 的半构造张量 */
    t->owns_data = 1;
    return t;
}''', "tensor_create OOM cleanup")
rep('''Tensor *tensor_ones(int ndim, const int *shape) {
    Tensor *t = tensor_create(ndim, shape);
    tensor_fill(t, 1.0f);''',
'''Tensor *tensor_ones(int ndim, const int *shape) {
    Tensor *t = tensor_create(ndim, shape);
    if (!t) return NULL;
    tensor_fill(t, 1.0f);''', "tensor_ones NULL check")

# 3) tensor_view：全库唯一零校验构造器 → 全量校验
rep('''Tensor *tensor_view(Tensor *src, int ndim, const int *shape, const int *stride, int offset) {
    Tensor *t = (Tensor *)calloc(1, sizeof(Tensor));
    t->ndim = ndim;
    for (int i = 0; i < ndim; i++) t->shape[i] = shape[i];
    if (stride) for (int i = 0; i < ndim; i++) t->stride[i] = stride[i];
    else tensor_compute_strides(ndim, shape, t->stride);
    t->size = tensor_compute_strides(ndim, shape, NULL);
    t->data = src->data + offset;
    t->owns_data = 0;
    return t;
}''',
'''Tensor *tensor_view(Tensor *src, int ndim, const int *shape, const int *stride, int offset) {
    /* B61（qgate6:flip-view/conv1d-viewW 的入口）：这是全库唯一「不校验」的张量构造器，
     * 库内部零调用（grep 证实），因此它是纯外部输入面：一旦调用方给出负 stride、
     * offset 越界或形状乘积与 src 不符，所有下游算子的扁平索引都会静默越界。
     * 现补：ndim 域、正形状、非负 stride、元素数不溢出、以及
     *      offset + Σ(shape[i]-1)*stride[i] < src->size（最大可达偏移必须落在源内）。 */
    if (!src || !src->data || !shape) return NULL;
    if (ndim < 0 || ndim > Q_MAX_DIM) {
        fprintf(stderr, "quanta[ERROR]: tensor_view 非法 ndim=%d\\n", ndim); return NULL;
    }
    if (ndim == 0) {
        if (offset < 0 || offset >= src->size) { fprintf(stderr, "quanta[ERROR]: tensor_view offset=%d 越界\\n", offset); return NULL; }
        Tensor *t0 = (Tensor *)calloc(1, sizeof(Tensor));
        t0->ndim = 0; t0->size = 1; t0->stride[0] = 1;
        t0->data = src->data + offset; t0->owns_data = 0;
        return t0;
    }
    for (int i = 0; i < ndim; i++)
        if (shape[i] <= 0) { fprintf(stderr, "quanta[ERROR]: tensor_view shape[%d]=%d 非正\\n", i, shape[i]); return NULL; }
    Tensor *t = (Tensor *)calloc(1, sizeof(Tensor));
    t->ndim = ndim;
    for (int i = 0; i < ndim; i++) t->shape[i] = shape[i];
    if (stride) {
        for (int i = 0; i < ndim; i++) {
            if (stride[i] < 0) { fprintf(stderr, "quanta[ERROR]: tensor_view stride[%d]=%d 负\\n", i, stride[i]); free(t); return NULL; }
            t->stride[i] = stride[i];
        }
        if (offset < 0) { fprintf(stderr, "quanta[ERROR]: tensor_view offset=%d 负\\n", offset); free(t); return NULL; }
    } else {
        if (tensor_compute_strides(ndim, shape, t->stride) < 0) { free(t); return NULL; }
        if (offset < 0 || offset + t->size > src->size) {
            fprintf(stderr, "quanta[ERROR]: tensor_view 默认布局越界（offset=%d size=%d src=%d）\\n",
                    offset, t->size, src->size); free(t); return NULL;
        }
    }
    t->size = tensor_compute_strides(ndim, shape, NULL);
    if (t->size < 0) { free(t); return NULL; }
    long long maxoff = (long long)offset;
    for (int i = 0; i < ndim; i++) maxoff += (long long)(shape[i] - 1) * t->stride[i];
    if (maxoff >= src->size) {
        fprintf(stderr, "quanta[ERROR]: tensor_view 最远可达偏移 %lld 超出源 size=%d\\n", maxoff, src->size);
        free(t); return NULL;
    }
    t->data = src->data + offset;
    t->owns_data = 0;
    return t;
}''', "tensor_view full validation")

# 4) tensor_reshape：ndim 上界 + 形状正 + 溢出 + 拷贝路径 OOM
rep('''Tensor *tensor_reshape(const Tensor *t, int ndim, const int *shape) {
    int new_size = tensor_prod(shape, ndim);
    if (new_size != t->size) return NULL; /* 元素数必须一致 */''',
'''Tensor *tensor_reshape(const Tensor *t, int ndim, const int *shape) {
    /* B62（qgate6:reshape-ndim，ASan 堆越界写）：ndim 与 shape[] 曾被直接写进
     * Tensor 的 int shape[Q_MAX_DIM]——`ndim=20` 即越界写结构体后 12 个 int；
     * 而「用 1 填充到乘积相等」可绕过元素数一致性检查。现补域与正性校验。 */
    if (!t || !shape || ndim < 0 || ndim > Q_MAX_DIM) {
        fprintf(stderr, "quanta[ERROR]: tensor_reshape 非法 ndim=%d（需 0..%d）\\n", ndim, Q_MAX_DIM);
        return NULL;
    }
    for (int i = 0; i < ndim; i++)
        if (shape[i] <= 0) { fprintf(stderr, "quanta[ERROR]: tensor_reshape shape[%d]=%d 非正\\n", i, shape[i]); return NULL; }
    int new_size = tensor_compute_strides(ndim, shape, NULL);
        if (new_size < 0 || new_size != t->size) return NULL; /* 溢出或元素数不一致 */''', "reshape ndim/shape gates")
rep('''        r->data = (float *)q_arena_calloc((size_t)r->size * sizeof(float));
        r->owns_data = 1;
        memcpy(r->data, t->data, (size_t)r->size * sizeof(float));''',
'''        r->data = (float *)q_arena_calloc((size_t)r->size * sizeof(float));
        if (!r->data) { free(r); return NULL; }
        r->owns_data = 1;
        memcpy(r->data, t->data, (size_t)r->size * sizeof(float));''', "reshape copy OOM check")

# 5) tensor_sum_axes：naxes 域 + out 判空（q_mean/q_sum 的 NULL 解引用源头）
rep('''    int red[Q_MAX_DIM] = {0};
    for (int a = 0; a < naxes; a++) {
        if (axes[a] < 0 || axes[a] >= t->ndim) return NULL;
        red[axes[a]] = 1;
    }''',
'''    int red[Q_MAX_DIM] = {0};
    if (naxes < 0 || naxes > Q_MAX_DIM || (!axes && naxes > 0)) return NULL;   /* B63：red[] 栈数组越界写 */
    for (int a = 0; a < naxes; a++) {
        if (axes[a] < 0 || axes[a] >= t->ndim) return NULL;
        red[axes[a]] = 1;
    }''', "sum_axes naxes domain")
rep('''    Tensor *out = tensor_zeros(ondim, nshape);
    int idx[Q_MAX_DIM];
    long total = (long)t->size;
    for (long lin = 0; lin < total; lin++) {
        tensor_decomp(t, lin, idx);
        /* 目标下标 = 去掉被归约轴 */''',
'''    Tensor *out = tensor_zeros(ondim, nshape);
    if (!out) return NULL;                                                     /* B63 */
    int idx[Q_MAX_DIM];
    long total = (long)t->size;
    for (long lin = 0; lin < total; lin++) {
        tensor_decomp(t, lin, idx);
        /* 目标下标 = 去掉被归约轴 */''', "sum_axes out check")
rep('''    Tensor *out = tensor_zeros(ndim, target);
    int idx[Q_MAX_DIM];
    long total = (long)grad->size;''',
'''    Tensor *out = tensor_zeros(ndim, target);
    if (!out) return NULL;                                                     /* B63 */
    int idx[Q_MAX_DIM];
    long total = (long)grad->size;''', "reduce_to_shape out check")
rep('''int broadcast_shapes(const int *sa, int na, const int *sb, int nb,
                     int *out, int *nout) {
    int n = na > nb ? na : nb;''',
'''int broadcast_shapes(const int *sa, int na, const int *sb, int nb,
                     int *out, int *nout) {
    int n = na > nb ? na : nb;
    if (n > Q_MAX_DIM || !sa || !sb || !out || !nout) return 0;   /* B63：out 是调用方 int[8] */''',
    "broadcast_shapes ndim gate")
rep("#include <stdio.h>\n#include <math.h>", "#include <stdio.h>\n#include <math.h>\n#include <limits.h>   /* INT_MAX：尺寸溢出闸门用 */", "limits.h")
io.open(F, "w", encoding="utf-8").write(s)
print("A 批补丁已写入", F)
