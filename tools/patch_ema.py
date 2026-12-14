p = '/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/'

# ---- include/q_optim.h: EMA API ----
f = p + 'include/q_optim.h'
s = open(f).read()
s += '''

/* ============================================================
 * EMA（Exponential Moving Average）模型平均
 * ------------------------------------------------------------
 * 训练时维护参数的指数滑动平均，验证/推理时用 EMA 权重替代原始权重。
 * 借鉴：timm 的 ModelEmaV2 / PyTorch 的 torch.optim.swa_utils.AverageMeter。
 *
 * 用法：
 *   EMATracker *e = ema_create(params, n, 0.999f);
 *   for each batch {
 *       forward + backward + optim_step(...);
 *       ema_update(e, params, n);       // 每 step 调一次
 *   }
 *   ema_copy_to(e, params, n);          // eval 前换入 EMA 权重
 *   ... evaluate ...
 *   ema_restore(e, params, n);          // eval 后还原训练权重（继续训练）
 *   ema_free(e);
 *
 * 为什么 EMA 免费 提升精度：SGD/Adam 的最优点在平坦区域震荡；
 * EMA 是对轨迹的低通滤波，等价于隐式的 weight averaging（SWA 的特例），
 * 通常比最后一个 checkpoint 好或持平，代价 = 1 份参数的内存。
 * ============================================================ */
typedef struct {
    float *shadow;      /* EMA 影子权重 [total] */
    float *backup;      /* ema_copy_to 时暂存原始权重（供 restore 用） */
    float  decay;       /* EMA 衰减率（0.999 = 每步保留 99.9% 旧值） */
    int    total;       /* 全部参数元素总数 */
    int    step;        /* 已调用 update 的次数（用于 bias correction） */
} EMATracker;

EMATracker *ema_create(Var **params, int n, float decay);
void ema_update(EMATracker *e, Var **params, int n);
void ema_copy_to(EMATracker *e, Var **params, int n);   /* 把 EMA 权重写入模型 */
void ema_restore(EMATracker *e, Var **params, int n);   /* 还原训练权重 */
void ema_free(EMATracker *e);
'''
open(f, 'w').write(s)
print('ema header ok')

# ---- src/q_optim.c: EMA 实现 ----
f = p + 'src/q_optim.c'
s = open(f).read()
s += '''

/* ===================== EMA 模型平均（v8.1 新增） ===================== */

EMATracker *ema_create(Var **params, int n, float decay) {
    if (!params || n <= 0) return NULL;
    for (int i = 0; i < n; i++)
        if (!params[i] || !params[i]->data) { fprintf(stderr, "quanta[ERROR]: ema_create 参数 #%d 无效\\n", i); return NULL; }
    EMATracker *e = (EMATracker *)calloc(1, sizeof(EMATracker));
    if (!e) return NULL;
    e->decay = decay > 0.0f && decay < 1.0f ? decay : 0.999f;
    e->step = 0;
    long total = 0;
    for (int i = 0; i < n; i++) total += params[i]->data->size;
    e->total = (int)total;
    e->shadow = (float *)calloc((size_t)total, sizeof(float));
    e->backup = (float *)calloc((size_t)total, sizeof(float));
    if (!e->shadow || !e->backup) { free(e->shadow); free(e->backup); free(e); return NULL; }
    /* 初始化 shadow = 当前权重 */
    long off = 0;
    for (int i = 0; i < n; i++) {
        memcpy(e->shadow + off, params[i]->data->data, sizeof(float) * (size_t)params[i]->data->size);
        off += params[i]->data->size;
    }
    return e;
}

void ema_update(EMATracker *e, Var **params, int n) {
    if (!e || !params) return;
    e->step++;
    /* bias correction（前几步 EMA 偏向 0）：decay_eff = min(decay, (1+step)/(10+step)) */
    float d = e->decay;
    if (e->step < 10) d = (float)(1.0 + e->step) / (10.0f + e->step);
    if (d > e->decay) d = e->decay;
    float inv_d = 1.0f - d;
    long off = 0;
    for (int i = 0; i < n; i++) {
        int sz = params[i]->data->size;
        const float *w = params[i]->data->data;
        float *sh = e->shadow + off;
        for (int j = 0; j < sz; j++) sh[j] = d * sh[j] + inv_d * w[j];
        off += sz;
    }
}

void ema_copy_to(EMATracker *e, Var **params, int n) {
    if (!e || !params) return;
    long off = 0;
    for (int i = 0; i < n; i++) {
        int sz = params[i]->data->size;
        float *w = params[i]->data->data;
        memcpy(e->backup + off, w, sizeof(float) * (size_t)sz);       /* 暂存原始 */
        memcpy(w, e->shadow + off, sizeof(float) * (size_t)sz);       /* 换入 EMA */
        off += sz;
    }
}

void ema_restore(EMATracker *e, Var **params, int n) {
    if (!e || !params) return;
    long off = 0;
    for (int i = 0; i < n; i++) {
        int sz = params[i]->data->size;
        memcpy(params[i]->data->data, e->backup + off, sizeof(float) * (size_t)sz);
        off += sz;
    }
}

void ema_free(EMATracker *e) {
    if (!e) return;
    free(e->shadow); free(e->backup); free(e);
}
'''
open(f, 'w').write(s)
print('ema impl ok')
