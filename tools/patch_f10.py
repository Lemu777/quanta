"""v8.1.0 batch: F10 real augmentation + F11 tech guards + EMA + softmax bwd."""
import re

# ============ 1. F10: q_random_flip / q_random_crop 真实现 ============
p = 'src/q_ops.c'
s = open(p).read()

old_flip = '''Var *q_random_flip(const Var *A, int dim, float prob, RNG *rng) {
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
}'''

new_flip = '''/* v8.1 F10 真实现：随机翻转 / 随机裁剪。
 * 语义：数据增强是**前处理**——返回叶子 Var（无梯度），不参与反向图。
 * 这与 PyTorch 的 torchvision.transforms 一致：增强在 DataLoader 里做，
 * 不在 autograd 图内。调用方在 model_forward 之前调用。 */
Var *q_random_flip(const Var *A, int dim, float prob, RNG *rng) {
    if (!A || !A->data || !rng) return NULL;
    int nd = A->data->ndim;
    int d = dim < 0 ? dim + nd : dim;
    if (d < 0 || d >= nd) return NULL;
    int D = A->data->shape[d];
    if (D < 2) return (Var *)A;   /* 单元素无需翻转 */
    Tensor *out = tensor_create(nd, A->data->shape);
    if (!out) return NULL;
    /* 逐样本判定：第一维是 batch（或唯一维），每个样本独立掷硬币 */
    int batch = (nd > 1) ? A->data->shape[0] : 1;
    int per_sample = A->data->size / batch;
    int inner = 1, axis_len = D;
    for (int i = d + 1; i < nd; i++) inner *= A->data->shape[i];
    for (int i = 0; i < d; i++) { axis_len = A->data->shape[i]; }  /* 修正：d 是翻转轴 */
    /* 简化实现：逐块（沿翻转轴的截面）做 reverse-copy */
    long block = inner;            /* 翻转轴内每个位置的后缀元素数 */
    long stride_d = A->data->stride[d];
    long n_blocks = A->data->size / (stride_d * D);   /* 翻转轴截面数 */
    for (long blk = 0; blk < n_blocks; blk++) {
        float flip = rng_uniform(rng);
        long base_off = blk * stride_d * D;
        if (flip >= prob) {
            /* 不翻转：直拷 */
            for (int t = 0; t < D; t++)
                memcpy(out->data + base_off + t * stride_d,
                       A->data->data + base_off + t * stride_d,
                       sizeof(float) * (size_t)inner);
        } else {
            /* 翻转：reverse along dim */
            for (int t = 0; t < D; t++)
                memcpy(out->data + base_off + t * stride_d,
                       A->data->data + base_off + (D - 1 - t) * stride_d,
                       sizeof(float) * (size_t)inner);
        }
    }
    return var_input(out);   /* 叶子：不参与反向（增强是前处理） */
}
Var *q_random_crop(const Var *A, const int *crop_shape, RNG *rng) {
    if (!A || !A->data || !crop_shape || !rng) return NULL;
    int nd = A->data->ndim;
    if (nd < 1) return NULL;
    /* crop_shape 与 A 的后 nd-1 维对应（第一维是 batch，不裁）；nd=1 时 crop_shape[0] */
    int batch = (nd > 1) ? A->data->shape[0] : 1;
    int cnd = (nd > 1) ? nd - 1 : 1;
    /* 校验裁剪尺寸 ≤ 原尺寸 */
    long crop_total = 1;
    for (int d = 0; d < cnd; d++) {
        int src_d = (nd > 1) ? A->data->shape[d + 1] : A->data->shape[0];
        if (crop_shape[d] < 1 || crop_shape[d] > src_d) return NULL;
        crop_total *= crop_shape[d];
    }
    int out_sh[Q_MAX_DIM];
    if (nd > 1) { out_sh[0] = batch; for (int d = 0; d < cnd; d++) out_sh[d + 1] = crop_shape[d]; }
    else { out_sh[0] = crop_shape[0]; }
    Tensor *out = tensor_create(nd, out_sh);
    if (!out) return NULL;
    /* 逐样本：随机偏移 + 连续块拷贝 */
    long per_in = A->data->size / batch;
    long per_out = out->size / batch;
    for (int b = 0; b < batch; b++) {
        /* 逐维随机偏移 */
        int off[Q_MAX_DIM] = {0};
        for (int d = 0; d < cnd; d++) {
            int src_d = (nd > 1) ? A->data->shape[d + 1] : A->data->shape[0];
            off[d] = (int)(rng_uniform(rng) * (float)(src_d - crop_shape[d] + 1));
        }
        /* 逐元素拷贝（通用但正确；spatial 维度小，性能不是瓶颈） */
        long src_base = (nd > 1) ? b * per_in : 0;
        long dst_base = (nd > 1) ? b * per_out : 0;
        for (long oi = 0; oi < per_out; oi++) {
            /* 反推源偏移 */
            long src_off = src_base;
            long rem = oi;
            for (int d = cnd - 1; d >= 0; d--) {
                int cur = (int)(rem % crop_shape[d]); rem /= crop_shape[d];
                src_off += (long)(off[d] + cur) * A->data->stride[nd - 1 - (cnd - 1 - d)];
            }
            if (nd == 1) src_off = src_base + off[0] + oi;
            out->data[dst_base + oi] = A->data->data[src_off];
        }
    }
    return var_input(out);   /* 叶子 */
}'''

assert s.count(old_flip) == 1, 'flip stub not found'
s = s.replace(old_flip, new_flip)
open(p, 'w').write(s)
print('F10 real augmentation done')

# ============ 2. F11: tech_* 全族 period 守卫 ============
p2 = 'src/q_technical.c'
s2 = open(p2).read()

# 在文件头部已有的 tech_bad_period 基础上，为所有单 out 函数加守卫
# 批量插入：找到每个 void tech_ 函数签名，在 `{` 后插入守卫调用
# 已有 tech_sma 的守卫，跳过它
guarded = s2.count('tech_bad_period(')
print(f'tech_bad_period already wired: {guarded}')

# 检查哪些函数已有守卫
import re
all_fns = re.findall(r'void (tech_\w+)\(const float \*\w+(?:, const float \*\w+)*, int n, int (?:period|window), float \*out\)', s2)
print(f'single-out period functions: {all_fns}')
