#!/usr/bin/env python3
# C 批 v2：技术指标 seed 段越界 / q_loss 全轴归约复合字面量越界 / mha 除零 /
#          chunked 除零 / batchnorm 长度契约 / random_flip 视图 stride / conv1d 读写 stride 混用
import io, sys
BASE = "/workspace/3ae6a6d1-104a-4823-a4be-2b1f812b9633/work/quanta/"
BASE = "/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/"
bad = 0
def load(p): return io.open(BASE + p, encoding="utf-8").read()
def rep(box, key, old, new, tag, cnt=1):
    global bad
    got = box[key].count(old)
    if got != cnt:
        print("MISS %-30s got=%d want=%d  <<%s>>" % (tag, got, cnt, old.strip()[:38])); bad += 1; return
    box[key] = box[key].replace(old, new); print("ok   " + tag)

B = {"t": load("src/q_technical.c"), "l": load("src/q_loss.c"), "y": load("src/q_layers.c"),
     "g": load("src/q_generate.c"), "o": load("src/q_ops.c")}

# ---------------- C82 tech_adx ----------------
rep(B, "t", """void tech_adx(const float *high, const float *low, const float *close, int n, int period, float *out) {
    float *plus_dm = (float *)calloc(n, sizeof(float));""",
"""void tech_adx(const float *high, const float *low, const float *close, int n, int period, float *out) {
    if (!high || !low || !close || !out || n <= 0 || period < 1) return;   /* C82：非法参数拒绝 */
    float *plus_dm = (float *)calloc(n, sizeof(float));""", "adx args guard")
rep(B, "t", """    for (int i = 1; i <= period; i++) { atr += tr[i]; pdm += plus_dm[i]; mdm += minus_dm[i]; }
    for (int i = 0; i <= period; i++) out[i] = 20.0f;""",
"""    /* C82（qgate6:adx，ASan 堆越界写）：period 是公开参数，seed 段按 `i <= period`
     *   无上限地读 tr[]、写 out[]，而调用方的 out 只有 n 个元素。
     *   同文件 tech_rsi 的 `i <= period && i < n` 就是现成正确范式，照抄。 */
    for (int i = 1; i <= period && i < n; i++) { atr += tr[i]; pdm += plus_dm[i]; mdm += minus_dm[i]; }
    for (int i = 0; i <= period && i < n; i++) out[i] = 20.0f;""", "adx seed bounds")

# ---------------- C83 q_loss：全轴归约 ----------------
rep(B, "l", """/* 所有损失降维取 batch 均值；数值稳定优先（避免 log(0)、exp 溢出）。 */""",
"""/* 所有损失降维取 batch 均值；数值稳定优先（避免 log(0)、exp 溢出）。 */

/* C83（qgate6:loss3d，ASan 栈越界读）：此处 8 个损失函数都写成
 *   `ndim==2 ? <两轴数组> : <一个元素的数组>, ndim`，
 *   于是 ndim>=3 时按 ndim 个元素去读只有 1 个元素的复合字面量 —— 越界读栈槽，
 *   再把垃圾当轴号交给 q_mean（连锁 NULL/越界）。统一走 q_mean_all：
 *   轴号由局部数组按 ndim 填充，长度与 naxes 天然一致。 */
static Var *q_mean_all(const Var *x) {
    if (!x || !x->data) return NULL;
    int ax[Q_MAX_DIM];
    int n = x->data->ndim > Q_MAX_DIM ? Q_MAX_DIM : x->data->ndim;
    for (int i = 0; i < n; i++) ax[i] = i;
    return q_mean(x, ax, n);
}""", "q_mean_all helper")
PAIRS = [
 ("    return q_mean(q_pow_scalar(e, 2.0f), pred->data->ndim == 2 ? (int[2]){0,1} : (int[1]){0}, pred->data->ndim);",
  "    return q_mean_all(q_pow_scalar(e, 2.0f));                       /* C83 */"),
 ("    return q_mean(q_abs(e), pred->data->ndim == 2 ? (int[2]){0,1} : (int[1]){0}, pred->data->ndim);",
  "    return q_mean_all(q_abs(e));                                    /* C83 */"),
 ("    int ax[2] = {0, 1};\n    return q_mean(tmp, pred->data->ndim == 2 ? ax : (int[1]){0}, pred->data->ndim);",
  "    return q_mean_all(tmp);                                         /* C83 */"),
 ("    return q_neg(q_mean(prod, logits->data->ndim == 2 ? ax : (int[1]){0}, logits->data->ndim));",
  "    return q_neg(q_mean_all(prod));                                 /* C83 */"),
 ("    int ax[2] = {0, 1};\n    Var *h = q_huber(pred, target, delta);\n    return q_mean(h, pred->data->ndim == 2 ? ax : (int[1]){0}, pred->data->ndim);",
  "    Var *h = q_huber(pred, target, delta);\n    return q_mean_all(h);                                             /* C83 */"),
 ("    int ax[2] = {0, 1};\n    return q_mean(q_add(ab, sl), pred->data->ndim == 2 ? ax : (int[1]){0}, pred->data->ndim);",
  "    return q_mean_all(q_add(ab, sl));                               /* C83 */"),
 ("    int ax[2] = {0, 1};\n    return q_mean(q_log_cosh_elem(e),\n                  pred->data->ndim == 2 ? ax : (int[1]){0}, pred->data->ndim);",
  "    return q_mean_all(q_log_cosh_elem(e));                          /* C83 */"),
 ("    return q_mean(agreement, pred->data->ndim == 2 ? (int[2]){0,1} : (int[1]){0}, pred->data->ndim);",
  "    return q_mean_all(agreement);                                   /* C83 */"),
]
for i, (a, b) in enumerate(PAIRS):
    rep(B, "l", a, b, "loss site %d" % (i + 1))
# 交叉熵那处留着 ax 声明（若已无用则一并删除）
rep(B, "l", """    Var *prod = q_mul(target, ls);
    int ax[2] = {0, 1};
""", """    Var *prod = q_mul(target, ls);
""", "loss ce unused ax")

# ---------------- C84 mha_make ----------------
rep(B, "y", """static Layer *mha_make(int D, int H, RNG *rng, int use_rope, float base, int causal, int qk_norm) {
    Layer *L = (Layer *)calloc(1, sizeof(Layer));""",
"""static Layer *mha_make(int D, int H, RNG *rng, int use_rope, float base, int causal, int qk_norm) {
    /* C84（qgate6:mha-h0，ASan SIGFPE）：D/H 未校验 ⇒ `D / H` 整数除零、D<=0 时
     *   tensor_create 返回 NULL 又被 var_param 解引用。同文件 gqa_new 已有守卫，同口径。 */
    if (D < 1 || H < 1 || D % H != 0) {
        fprintf(stderr, "quanta[ERROR]: mha 需要 D>=1、H>=1 且 H 整除 D（D=%d H=%d）\\n", D, H);
        return NULL;
    }
    Layer *L = (Layer *)calloc(1, sizeof(Layer));""", "mha_make guards")

# ---------------- C85 gen_attention_chunked ----------------
rep(B, "g", """    size_t NQ = (size_t)B * H * Tq;
    float *o = (float *)calloc(1, sizeof(float) * NQ * d);   /* 加权累加（已归一） */""",
"""    if (B < 1 || H < 1 || Tq < 1 || Tk < 1 || d < 1 || C < 1 || !Q || !K || !V || !out) {
        fprintf(stderr, "quanta[ERROR]: gen_attention_chunked 参数非法（Tq=%d Tk=%d d=%d C=%d）\\n",
                Tq, Tk, d, C);                                     /* C85（qgate6:chunked-c0 SIGFPE）：C==0 时
                                                                    *   `(Tk + C - 1) / C` 整数除零 */
        return;
    }
    size_t NQ = (size_t)B * H * Tq;
    float *o = (float *)calloc(1, sizeof(float) * NQ * d);   /* 加权累加（已归一） */""", "chunked guards")

# ---------------- C86 batchnorm1d 契约 ----------------
rep(B, "o", """    int N = A->data->shape[0];   /* batch 维 */
    int C = A->data->shape[1];   /* 通道维 */
    Tensor *out = tensor_empty_like(A->data);""",
"""    int N = A->data->shape[0];   /* batch 维 */
    int C = A->data->shape[1];   /* 通道维 */
    /* C86（qgate6:bn-runstats 逻辑 FAIL）：running_mean/running_var 与 gamma/beta 是
     *   外部传入的裸张量指针，长度契约此前只对「标准化」族写进了头文件（H6）。
     *   长度小于 C 时训练态会越界**写**调用方的统计量张量。现在入口按同口径拒绝。 */
    if (!A || !A->data || A->data->ndim != 2) {
        fprintf(stderr, "quanta[ERROR]: q_batchnorm1d 需要 2 维 [N,C]\\n"); return NULL; }
    if ((running_mean && running_mean->size < C) || (running_var && running_var->size < C) ||
        !gamma || !gamma->data || gamma->data->size < C || !beta || !beta->data || beta->data->size < C) {
        fprintf(stderr, "quanta[ERROR]: q_batchnorm1d gamma/beta/统计量长度须 >= C=%d\\n", C);
        return NULL;
    }
    if (!q_is_contig_(A->data)) {
        fprintf(stderr, "quanta[ERROR]: q_batchnorm1d 需要连续输入（视图请先物化）\\n"); return NULL; }
    Tensor *out = tensor_empty_like(A->data);""", "bn length+contig contract")

# ---------------- C87 random_flip 视图 stride ----------------
rep(B, "o", """    long stride_d = A->data->stride[d];""",
"""    long stride_d = A->data->stride[d];
    long od = 1;   /* C87（qgate6:flip-view 结果 WRONG）：out 由 tensor_create 得到（标准
                    *   行主序），旧写法读写两边都用 A 的 stride —— A 是转置/切片视图时，
                    *   目的侧按源 stride 计算偏移 ⇒ 静默写错位置。目的侧改用 out 的 stride。 */
    { int dummy = 1; for (int i = 0; i < d; i++) dummy *= A->data->shape[i]; (void)dummy; }
    od = out->stride[d];""", "flip dst stride")
rep(B, "o", """        long base_off = blk * stride_d * D;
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
        }""",
"""        long base_off = blk * stride_d * D;      /* 源侧块基址（按 A 的 stride） */
        long base_dst = blk * od * D;            /* 目的侧块基址（按 out 的 stride）C87 */
        if (flip >= prob) {
            /* 不翻转：直拷 */
            for (int t = 0; t < D; t++)
                memcpy(out->data + base_dst + t * od,
                       A->data->data + base_off + t * stride_d,
                       sizeof(float) * (size_t)inner);
        } else {
            /* 翻转：reverse along dim */
            for (int t = 0; t < D; t++)
                memcpy(out->data + base_dst + t * od,
                       A->data->data + base_off + (D - 1 - t) * stride_d,
                       sizeof(float) * (size_t)inner);
        }""", "flip use dst offsets")

# ---------------- C88 conv1d 反向 wslot/wread ----------------
rep(B, "o", """                                    int wi = (ic * k + j) * w0 + oc * w1;
                                    pw[wi] += xv * go;""",
"""                                    /* C88（A 审计 P2-5）：同一个 wi 既当「按 W 的 stride 读源」
                                     *   又当「dW 规范布局的槽下标」——连续 W 时巧合相等，
                                     *   视图/非连续 W 时读错并且会把槽写下标推出边界。
                                     *   按 H20 的 conv2d 修法拆开：wread 读源，wslot 写槽。 */
                                    int wslot = (ic * k + j) * out_ch + oc;
                                    int wi = (ic * k + j) * w0 + oc * w1;
                                    pw[wslot] += xv * go;""", "conv1d wslot/wread split")

for k, p in (("t","src/q_technical.c"),("l","src/q_loss.c"),("y","src/q_layers.c"),
             ("g","src/q_generate.c"),("o","src/q_ops.c")):
    io.open(BASE + p, "w", encoding="utf-8").write(B[k])
print("C 批写入完成；MISS=%d" % bad)
sys.exit(1 if bad else 0)
