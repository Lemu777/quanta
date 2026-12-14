#!/usr/bin/env python3
# M 批：残余守卫（视图静默错值 / 除零 / 空指针 / 溢出），逐条给出行号证据。
import io, sys
BASE = "/workspace/3ae6a6d1-104a-4823-a4be-2b1f812b9633/work/quanta/"
BASE = "/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/"
bad = 0
def load(p): return io.open(BASE + p, encoding="utf-8").read()
B = {"o": load("src/q_ops.c"), "p": load("src/q_optim.c"), "t": load("src/q_train.c"),
     "g": load("src/q_generate.c")}
def rep(k, old, new, tag):
    global bad
    if B[k].count(old) != 1:
        print("MISS %-30s got=%d" % (tag, B[k].count(old))); bad += 1; return
    B[k] = B[k].replace(old, new); print("ok   " + tag)

# M101 dropout2d：扁平读 A->data 在视图输入下静默算错 ⇒ 统一走 q_flat_src()
rep("o", "int q_is_contig_(const Tensor *t) {",
"""static const Tensor *q_flat_src(const Tensor *t, Tensor **mat);  /* 前向引用 */
int q_is_contig_(const Tensor *t) {""", "q_flat_src 前置声明")
rep("o", "int q_is_contig_(const Tensor *t) {                       /* B68：扁平索引前的连续性判据 */",
"""/* M101：把「可能非连续的输入张量」变成可安全扁平索引的源。
 * 连续时零开销（原样返回）；否则按 stride 物化一份校正副本（由调用方负责释放）。
 * 这是 N68/B61 之后的收尾：库内自建张量都是连续的，只有 tensor_view 能造出视图，
 * 所以这条路的代价只在「显式使用视图」的用户身上出现，热路径完全不受影响。 */
static const Tensor *q_flat_src(const Tensor *t, Tensor **mat) {
    *mat = NULL;
    if (q_is_contig_(t)) return t;
    Tensor *m = tensor_create(t->ndim, t->shape);
    if (!m) return NULL;
    if (tensor_copy(m, t) != 0) { tensor_free(m); return NULL; }
    *mat = m;
    return m;
}
int q_is_contig_(const Tensor *t) {                       /* B68：扁平索引前的连续性判据 */""",
 "q_flat_src helper")
rep("o", """Var *q_dropout2d(const Var *A, float p, int training, RNG *rng) {
    if (!training || p <= 0) return (Var *)A;
    int N = A->data->shape[0], C = A->data->shape[1];""",
"""Var *q_dropout2d(const Var *A, float p, int training, RNG *rng) {
    if (!training || p <= 0) return (Var *)A;
    if (!gate_tensor_("q_dropout2d", A) || !rng) { fprintf(stderr, "quanta[ERROR]: q_dropout2d 需要输入与随机源\\n"); return NULL; }
    if (A->data->ndim < 2) { fprintf(stderr, "quanta[ERROR]: q_dropout2d 需要 >=2 维\\n"); return NULL; }
    Tensor *dmat = NULL;
    const Tensor *xsrc = q_flat_src(A->data, &dmat);        /* M101：视图输入先物化（连续时零开销） */
    if (!xsrc) return NULL;
    int N = A->data->shape[0], C = A->data->shape[1];""", "dropout2d gates+物化")
rep("o", """                out->data[idx] = A->data->data[idx] * keep;
                c->mask->data[idx] = keep;""",
"""                out->data[idx] = xsrc->data[idx] * keep;      /* M101：读校正副本 */
                c->mask->data[idx] = keep;""", "dropout2d 读校正副本")
rep("o", """    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_DROPOUT2D, c, prev, 1);""",
"""    if (dmat) tensor_free(dmat);
    Var *prev[1] = {(Var *)A};
    return var_node(out, OP_DROPOUT2D, c, prev, 1);""", "dropout2d free")

# M102 label_smooth：smoothing/num_classes 除零与负类数 → inf/NaN 静默
rep("o", """Var *q_label_smooth(const Var *target, float smoothing, int num_classes) {
    Var *ones = q_add_scalar(q_mul_scalar(target, 0.0f), 1.0f);""",
"""Var *q_label_smooth(const Var *target, float smoothing, int num_classes) {
    if (!gate_tensor_("q_label_smooth", target)) return NULL;
    if (num_classes <= 0) {                      /* M102：旧写法 smoothing/0 = inf ⇒ 全 NaN 静默扩散 */
        fprintf(stderr, "quanta[ERROR]: q_label_smooth num_classes=%d 须为正\\n", num_classes); return NULL;
    }
    if (smoothing < 0 || smoothing >= 1) {
        fprintf(stderr, "quanta[ERROR]: q_label_smooth smoothing=%g 须落在 [0,1)\\n", smoothing); return NULL;
    }
    Var *ones = q_add_scalar(q_mul_scalar(target, 0.0f), 1.0f);""", "label_smooth guards")

# M103 random_crop：batch/size 为 0 → SIGFPE；rng 上取整可能 ==1.0 → off 越界
rep("o", """    long per_in = A->data->size / batch;""",
"""    if (batch <= 0 || A->data->size <= 0 || A->data->size % batch != 0) {
        fprintf(stderr, "quanta[ERROR]: q_random_crop batch=%d 与 size=%d 不能整除\\n",
                batch, A->data->size);                          /* M103：旧写法直接除，可 SIGFPE */
        return NULL;
    }
    long per_in = A->data->size / batch;""", "random_crop div guard")

# M104 optim_create：总元素数溢出 + calloc 失败不再返回半成品
rep("p", """    Optimizer *o = (Optimizer *)calloc(1, sizeof(Optimizer));
    o->params = params; o->n = n; o->kind = kind;""",
"""    Optimizer *o = (Optimizer *)calloc(1, sizeof(Optimizer));
    if (!o) return NULL;                          /* M104：OOM 时旧代码返回半成品 */
    o->params = params; o->n = n; o->kind = kind;""", "optim_create oom")
rep("p", """    o->total = 0;
    for (int i = 0; i < n; i++) {
        o->off[i] = o->total;
        o->total += params[i]->data->size;
    }""",
"""    o->total = 0;
    long long acc = 0;                            /* M104：元素总数用 long long 累加并测溢出
                                                     （旧写法 int 累加，超大模型下会回绕成负数，
                                                     后面 calloc 直接拿到巨量/负尺寸） */
    for (int i = 0; i < n; i++) {
        if (!params[i] || !params[i]->data) { fprintf(stderr, "quanta[ERROR]: optim_create 第 %d 个参数无效\\n", i); free(o->off); free(o); return NULL; }
        o->off[i] = (int)acc;
        acc += params[i]->data->size;
        if (acc > 0x7fffffffLL) { fprintf(stderr, "quanta[ERROR]: optim_create 参数总元素数超 int 上限\\n"); free(o->off); free(o); return NULL; }
    }
    o->total = (int)acc;""", "optim_create overflow/validity")

# M105 trainer_new：入参判空（旧代码直接用 X/Y 建张量，NULL 时段错误）
rep("t", """    Trainer *t = (Trainer *)calloc(1, sizeof(Trainer));
    t->model = m; t->opt = o; t->loss_fn = loss;""",
"""    if (!m || !o || !X || !Y || n <= 0 || xdim <= 0 || ydim <= 0 || batch_size <= 0 || max_epoch <= 0) {
        fprintf(stderr, "quanta[ERROR]: trainer_new 参数非法（m/o/X/Y 为空或尺寸<=0）\\n");
        return NULL;                              /* M105：旧写法把非法输入变成后续空指针解引用 */
    }
    Trainer *t = (Trainer *)calloc(1, sizeof(Trainer));
    if (!t) return NULL;
    t->model = m; t->opt = o; t->loss_fn = loss;""", "trainer_new guards")

# M106 gen_attention_*：malloc 不判空即写（同文件已有正确样板，照抄口径）
for tag, ln in (("gen_attention_ref", "float *o = (float *)calloc(1, sizeof(float) * NQ * d);   /* 加权累加（已归一） */"),):
    pass
rep("g", """    float *mrun = (float *)malloc(sizeof(float) * NQ);        /* 运行最大值 */
    float *lrun = (float *)malloc(sizeof(float) * NQ);        /* 运行 sum(exp) */""",
"""    float *mrun = (float *)malloc(sizeof(float) * NQ);        /* 运行最大值 */
    float *lrun = (float *)malloc(sizeof(float) * NQ);        /* 运行 sum(exp) */
    if (!o || !mrun || !lrun) {                                /* M106：OOM 时旧代码直接写空指针；
                                                                    同文件下方对 Kf/Vf 已有判空样板 */
        free(o); free(mrun); free(lrun);
        fprintf(stderr, "quanta[ERROR]: gen_attention_chunked 工作缓冲分配失败\\n");
        return;
    }""", "chunked oom guard")
for k, p in (("o","src/q_ops.c"),("p","src/q_optim.c"),("t","src/q_train.c"),("g","src/q_generate.c")):
    io.open(BASE + p, "w", encoding="utf-8").write(B[k])
print("M 批完成；MISS=%d" % bad)
sys.exit(1 if bad else 0)
