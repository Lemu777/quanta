p = '/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/'
f = p + 'src/q_ops.c'
s = open(f).read()
n = 0
def rep(a, b, tag):
    global s, n
    assert s.count(a) == 1, (tag, s.count(a))
    s = s.replace(a, b); n += 1; print('ok', tag)

# H6: q_normalize —— ndim 前提 + 文档契约 + n==0 早退
rep('''Var *q_normalize(const Var *A, const float *mean, const float *std, int dim) {
    (void)dim;
    /* 简化：逐元素减去均值除以标准差 */
    Tensor *out = tensor_empty_like(A->data);
    int C = A->data->ndim > 1 ? A->data->shape[1] : 1;''',
'''Var *q_normalize(const Var *A, const float *mean, const float *std, int dim) {
    (void)dim;
    /* v8 H6：mean/std 是裸指针且按 shape[1] 索引——此前 1 维输入（C=1）与
     * 4+ 维（把宽轴当通道）都会静默越读 caller 数组。维度前提必须成立；
     * 数组长度契约（≥C）写进 q_ops.h（裸指针无长度参数，只能以契约约束）。*/
    if (!A || !A->data || !mean || !std) return NULL;
    if (A->data->ndim < 2 || A->data->ndim > 3) {
        fprintf(stderr, "quanta[ERROR]: q_normalize 仅支持 [N,C](mean/std 长 C) 或 [N,C,spatial]；实为 %d 维\\n",
                A->data->ndim);
        return NULL;
    }
    Tensor *out = tensor_empty_like(A->data);
    if (!out) return NULL;
    int C = A->data->shape[1];
    if (C <= 0 || A->data->shape[0] <= 0) { return NULL; }''', 'H6')

# H7: q_kan 形状/网格校验
rep('''Var *q_kan(const Var *x, const Var *W, int G, int k, const float *grid, int ng) {
    if (k < 1 || G < 1) return NULL;   /* B-spline 阶数与网格数必须 ≥1（k=0 时导数基越界读） */''',
'''Var *q_kan(const Var *x, const Var *W, int G, int k, const float *grid, int ng) {
    if (k < 1 || G < 1) return NULL;   /* B-spline 阶数与网格数必须 ≥1（k=0 时导数基越界读） */
    /* v8 H7：网格长度必须 ng ≥ G+2k+1（bspline_basis_deriv 会读到 idx+k+1），
     * W 必须 3 维 [out,in,nb≥G+k]——此前任何违约都是静默 OOB 读取。 */
    if (!x || !x->data || !W || !W->data || !grid) return NULL;
    if (x->data->ndim != 2) { fprintf(stderr, "quanta[ERROR]: q_kan 输入须 2 维 [N,in]\\n"); return NULL; }
    if (ng < G + 2 * k + 1 || ng <= 0) {
        fprintf(stderr, "quanta[ERROR]: q_kan 网格长度 ng=%d 须 ≥ G+2k+1 = %d\\n", ng, G + 2 * k + 1);
        return NULL;
    }
    if (W->data->ndim != 3 || W->data->shape[1] != x->data->shape[1] || W->data->shape[2] < G + k) {
        fprintf(stderr, "quanta[ERROR]: q_kan 权重须为 [out,in,nb≥%d]，实为 [%d,%d,%d](ndim=%d)\\n",
                G + k,
                W->data->ndim > 0 ? W->data->shape[0] : 0, W->data->ndim > 1 ? W->data->shape[1] : 0,
                W->data->ndim > 2 ? W->data->shape[2] : 0, W->data->ndim);
        return NULL;
    }''', 'H7')

# flash_attn Q/K/V 形状一致性 + slopes 契约
rep('''static Var *flash_attn_fwd(const Var *Q, const Var *K, const Var *V,
                           float scale, int causal, const float *slopes) {
    int B = Q->data->shape[0], H = Q->data->shape[1], N = Q->data->shape[2], D = Q->data->shape[3];''',
'''static Var *flash_attn_fwd(const Var *Q, const Var *K, const Var *V,
                           float scale, int causal, const float *slopes) {
    /* v8 H8：契约闸门——Q/K/V 必须 4 维 [B,H,N,D]，B/H/D 三方一致；
     * N（序列长）允许 K≠Q（cross-attn：K 提供 Tk）。此前不校验 = 负/错形静默越界。
     * slopes 契约（头文件同款）：非 NULL 时长度 ≥ H，调用方保证。 */
    if (!Q || !Q->data || !K || !K->data || !V || !V->data) return NULL;
    if (Q->data->ndim != 4 || K->data->ndim != 4 || V->data->ndim != 4) {
        fprintf(stderr, "quanta[ERROR]: flash_attn 需要 Q/K/V 均为 4 维 [B,H,N,D]\\n"); return NULL;
    }
    if (Q->data->shape[0] != K->data->shape[0] || Q->data->shape[0] != V->data->shape[0] ||
        Q->data->shape[1] != K->data->shape[1] || Q->data->shape[1] != V->data->shape[1] ||
        Q->data->shape[3] != K->data->shape[3] || Q->data->shape[3] != V->data->shape[3]) {
        fprintf(stderr, "quanta[ERROR]: flash_attn B/H/D 不一致\\n"); return NULL;
    }
    int B = Q->data->shape[0], H = Q->data->shape[1], N = Q->data->shape[2], D = Q->data->shape[3];
    if (B < 1 || H < 1 || N < 1 || D < 1) { fprintf(stderr, "quanta[ERROR]: flash_attn 含非正维度\\n"); return NULL; }''', 'H8')

# random_flip：rng NULL 安全 + 存根语义注释
rep('''Var *q_random_flip(const Var *A, int dim, float prob, RNG *rng) {
    (void)dim;
    if (rng_uniform(rng) > prob) return (Var *)A;
    return (Var *)A;
}
Var *q_random_crop(const Var *A, int *crop_shape, RNG *rng) {
    (void)crop_shape; (void)rng;
    return (Var *)A;
}''',
'''Var *q_random_flip(const Var *A, int dim, float prob, RNG *rng) {
    (void)dim; (void)prob;
    /* v8 H10 显式语义：当前为「恒等增强钩子」——两个分支都原样返回。
     * 这不是缺陷是占位（flip/crop 未实现），但 rng=NULL 会段错误，先修： */
    if (!A || !A->data) return NULL;
    if (!rng) return (Var *)A;
    double u = rng_uniform(rng); (void)u;
    /* v8.1 待办（登记残缺清单 F10）：实现真翻转；现版本只消耗随机数以保持流位置。 */
    return (Var *)A;
}
Var *q_random_crop(const Var *A, int *crop_shape, RNG *rng) {
    (void)crop_shape; (void)rng;
    if (!A || !A->data) return NULL;   /* 同上：恒等占位 + NULL 安全；实现列入 v8.1 */
    return (Var *)A;
}''', 'H10')

open(f, 'w').write(s)
print('q_ops edited', n)

# 头文件契约注释（q_ops.h）
f = p + 'include/q_ops.h'
s = open(f).read()
s = s.replace('Var *q_normalize(const Var *A, const float *mean, const float *std, int dim); /* 标准化 */',
'''Var *q_normalize(const Var *A, const float *mean, const float *std, int dim);
/* 标准化：A 须 2/3 维；mean/std 长度 ≥ shape[1]（裸指针长度是调用方契约，v8 H6） */''', 1)
s = s.replace('Var *q_random_flip(const Var *A, int dim, float prob, RNG *rng);  /* 随机翻转（数据增强） */',
              'Var *q_random_flip(const Var *A, int dim, float prob, RNG *rng);  /* v8 显式：当前恒等钩子（真实现列 v8.1），rng 可为 NULL */', 1)
s = s.replace('Var *q_random_crop(const Var *A, int *crop_shape, RNG *rng);      /* 随机裁剪 */',
              'Var *q_random_crop(const Var *A, int *crop_shape, RNG *rng);      /* v8 显式：当前恒等钩子（真实现列 v8.1） */', 1)
s = s.replace('''Var *q_kan(const Var *x, const Var *W, int G, int spline_order,
           const float *grid, int ng);''',
'''Var *q_kan(const Var *x, const Var *W, int G, int spline_order,
           const float *grid, int ng);   /* v8 H7：grid 须 ≥ (G+2k+1)×in 元素、W 须 [out,in,≥G+k]，违约返回 NULL */''', 1)
s = s.replace('''Var *q_flash_attn(const Var *Q, const Var *K, const Var *V,
                  float scale, int causal);''',
'''Var *q_flash_attn(const Var *Q, const Var *K, const Var *V,
                  float scale, int causal);   /* v8 H8：Q/K/V [B,H,N,D] 校验，B/H/D 必一致 */''', 1)
s = s.replace('''Var *q_one_hot(const int *indices, int n, int depth);              /* 独热编码 */''',
'''Var *q_one_hot(const int *indices, int n, int depth);              /* 独热编码；n/depth 非正返回 NULL */''', 1)
open(f, 'w').write(s); print('q_ops.h doc ok')

f = p + 'src/q_ops.c'
s = open(f).read()
s = s.replace('''Var *q_one_hot(const int *indices, int n, int depth) {
    int sh[2] = {n, depth};''', '''Var *q_one_hot(const int *indices, int n, int depth) {
    if (n <= 0 || depth <= 0 || !indices) return NULL;   /* v8：负维曾造 size 负数 → arena 巨计 */
    int sh[2] = {n, depth};''', 1)
open(f, 'w').write(s); print('one_hot guard')
