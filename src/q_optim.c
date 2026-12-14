#include "q_optim.h"
#include <stdio.h>
#include "q_gemm.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

Optimizer *optim_create(Var **params, int n, OptKind kind, float lr) {
    /* v8：入口契约（自研发现 P7-probe 引出的健壮性收紧）——
     * 参数必须是有数据的 Var。此前 params[i]==NULL 或 ->data==NULL 直接段错误。 */
    if (n < 0) n = 0;
    for (int i = 0; i < n; i++)
        if (!params || !params[i] || !params[i]->data) {
            fprintf(stderr, "quanta[ERROR]: optim_create 参数 #%d 为空或无数据\n", i);
            return NULL;
        }
    /* M104 修正：n==0 是**合法**的「空优化器」（tests/test_optim.c 把它作为契约：
     *   全冻结/空模型场景），只拒绝「n>0 却没有 params 数组」这种真违约。 */
    if (n < 0 || (n > 0 && !params)) {
        fprintf(stderr, "quanta[ERROR]: optim_create n=%d 与 params=%p 不匹配\n", n, (void *)params);
        return NULL;
    }
    if (n == 0) n = 0;   /* 下面所有循环天然空转 */
    Optimizer *o = (Optimizer *)calloc(1, sizeof(Optimizer));
    if (!o) return NULL;                          /* M104：OOM 时旧代码返回半成品 */
    o->params = params; o->n = n; o->kind = kind;
    o->lr = lr; o->lr0 = lr;
    o->eps = 1e-8f; o->wd = 0.0f;
    /* 各算法超参默认值：经典 Adam 族沿用；Lion/Muon 按论文设定 */
    if (kind == OPT_LION)      { o->beta1 = 0.9f;  o->beta2 = 0.99f; }   /* β1=组合, β2=动量EMA */
    else if (kind == OPT_MUON) { o->beta1 = 0.95f; o->beta2 = 0.95f; }    /* β=动量 */
    else if (kind == OPT_ADEMAMIX) { o->beta1 = 0.9f; o->beta2 = 0.999f;  /* Adam 快动量 + 慢 EMA α=0.999、混合权重 5.0 */
                                    o->alpha = 0.999f; o->mix = 5.0f; }
    else if (kind == OPT_SCHEDULEFREE) { o->beta1 = 0.9f; o->beta2 = 0.999f; }  /* β=评估点插值；动量/二阶用 β1/β2 */
    else                       { o->beta1 = 0.9f;  o->beta2 = 0.999f; }   /* Adam 族 */
    o->t = 0; o->sched = 0; o->total_steps = 0; o->step_size = 1; o->gamma = 0.1f;
    o->off = (int *)calloc(1, sizeof(int) * (n > 0 ? n : 1));
    o->total = 0;
    long long acc = 0;                            /* M104：元素总数用 long long 累加并测溢出
                                                     （旧写法 int 累加，超大模型下会回绕成负数，
                                                     后面 calloc 直接拿到巨量/负尺寸） */
    for (int i = 0; i < n; i++) {
        if (!params[i] || !params[i]->data) { fprintf(stderr, "quanta[ERROR]: optim_create 第 %d 个参数无效\n", i); free(o->off); free(o); return NULL; }
        o->off[i] = (int)acc;
        acc += params[i]->data->size;
        if (acc > 0x7fffffffLL) { fprintf(stderr, "quanta[ERROR]: optim_create 参数总元素数超 int 上限\n"); free(o->off); free(o); return NULL; }
    }
    o->total = (int)acc;
    o->m = (float *)calloc((size_t)o->total, sizeof(float));
    o->v = (float *)calloc((size_t)o->total, sizeof(float));
    o->n_ema = (float *)calloc((size_t)o->total, sizeof(float));
    o->sf_y = (float *)calloc((size_t)o->total, sizeof(float));
    o->sf_zsnap = (float *)calloc(1, (size_t)(o->total > 0 ? o->total : 1) * sizeof(float));
    o->tmp = NULL; o->tmpcap = 0;
    /* Schedule-Free 初始：评估点 y = z（参数初值） */
    for (int i = 0; i < n; i++)
        memcpy(o->sf_y + o->off[i], params[i]->data->data,
               (size_t)params[i]->data->size * sizeof(float));
    return o;
}

void optim_set_wd(Optimizer *o, float wd) { o->wd = wd; }
void optim_set_scheduler(Optimizer *o, int sched, int total_steps, int step_size, float gamma) {
    o->sched = sched; o->total_steps = total_steps; o->step_size = step_size; o->gamma = gamma;
    o->lr0 = o->lr;
}

float optim_cur_lr(Optimizer *o) {
    float lr = o->lr0;
    if (o->sched == 1) {                       /* 阶梯衰减 */
        int step = (o->t - 1) / (o->step_size > 0 ? o->step_size : 1);
        if (step < 0) step = 0;
        lr = o->lr0 * (float)pow((double)o->gamma, (double)step);
    } else if (o->sched == 2) {                /* 余弦退火 */
        if (o->total_steps > 0) {
            float frac = (float)(o->t - 1) / (float)o->total_steps;
            if (frac > 1.0f) frac = 1.0f;
            lr = o->lr0 * 0.5f * (1.0f + cosf(3.14159265f * frac));
            if (lr < 1e-8f) lr = 1e-8f;
        }
    } else if (o->sched == 3) {                /* 线性预热 + 余弦衰减 */
        int warm = o->step_size, total = o->total_steps;
        float lr_min = o->gamma * o->lr0;     /* gamma = lr_min/lr0 比例 */
        if (warm <= 0) warm = 0;
        if (o->t <= warm) {                     /* 预热：lr 从 0 线性升到 lr0 */
            lr = (warm > 0) ? o->lr0 * (float)o->t / (float)warm : o->lr0;
        } else if (total > warm && o->t >= total) {
            lr = lr_min;
        } else {
            float prog = (float)(o->t - warm) / (float)(total - warm);
            if (prog > 1.0f) prog = 1.0f;
            lr = lr_min + 0.5f * (o->lr0 - lr_min) * (1.0f + cosf(3.14159265f * prog));
        }
    } else if (o->sched == 4) {                /* 指数衰减：lr = lr0 * gamma^t */
        lr = o->lr0 * (float)pow((double)o->gamma, (double)o->t);
    } else if (o->sched == 5) {                /* 多项式衰减：lr = lr0 * (1 - t/total)^power */
        if (o->total_steps > 0) {
            float frac = (float)o->t / (float)o->total_steps;
            if (frac > 1.0f) frac = 1.0f;
            float power = o->gamma > 0 ? o->gamma : 1.0f; /* gamma 用作 power */
            lr = o->lr0 * (float)pow((double)(1.0f - frac), (double)power);
            if (lr < 1e-8f) lr = 1e-8f;
        }
    } else if (o->sched == 6) {                /* 余弦退火重启：T_0=step_size, T_mult=gamma */
        int T0 = o->step_size > 0 ? o->step_size : 10;
        float Tmult = o->gamma > 1.0f ? o->gamma : 2.0f;
        int t = o->t;
        while (t >= T0) { t -= T0; T0 = (int)(T0 * Tmult); }
        lr = o->lr0 * 0.5f * (1.0f + cosf(3.14159265f * (float)t / (float)T0));
        if (lr < 1e-8f) lr = 1e-8f;
    } else if (o->sched == 7) {                /* 一步衰减：在 step_size 处乘以 gamma */
        if (o->t >= o->step_size) lr = o->lr0 * o->gamma;
    }
    return lr;
}

/* Muon 核心：对 2D 动量矩阵做 Newton–Schulz 正交化（5 次迭代逼近奇异值符号）。
 * 递推：X0 = M/||M||_F；X_{k+1} = a·X_k + (b·A + c·A²)·X_k，A = X_k·X_kᵀ
 * 系数 (a,b,c)=(3.4445,-4.7750,2.0315) 为 5 阶多项式对 sign 的逼近。
 * 数学上 X→U·sign(Σ)·Vᵀ；对满秩方阵即正交矩阵（行正交）。M 不被修改；
 * 结果写入 out（长度 rows*cols）。 */
void q_muon_orthogonalize(const float *M, int rows, int cols, float *out) {
    int rc = rows * cols;
    float fro = 0.0f;
    for (int i = 0; i < rc; i++) fro += M[i] * M[i];
    fro = sqrtf(fro) + 1e-7f;
    int Xs[2] = {rows, cols}, As[2] = {rows, rows};
    Tensor *X  = tensor_create(2, Xs);
    Tensor *A  = tensor_create(2, As);
    Tensor *AA = tensor_create(2, As);
    Tensor *B  = tensor_create(2, As);
    Tensor *AX = tensor_zeros(2, Xs);
    for (int i = 0; i < rc; i++) X->data[i] = M[i] / fro;
    const float a = 3.4445f, b = -4.7750f, c = 2.0315f;
    for (int it = 0; it < 5; it++) {
        q_gemm(X, 0, X, 1, 1.0f, 0.0f, A);     /* A = X·Xᵀ */
        q_gemm(A, 0, A, 0, 1.0f, 0.0f, AA);     /* AA = A² */
        for (int i = 0; i < rows * rows; i++) B->data[i] = b * A->data[i] + c * AA->data[i];
        q_gemm(B, 0, X, 0, 1.0f, 0.0f, AX);     /* AX = B·X */
        for (int i = 0; i < rc; i++) X->data[i] = a * X->data[i] + AX->data[i];
    }
    for (int i = 0; i < rc; i++) out[i] = X->data[i];
    tensor_free(X); tensor_free(A); tensor_free(AA); tensor_free(B); tensor_free(AX);
}

/* Schedule-Free（Defazio et al. 2024，NeurIPS）：梯度在评估点 y 计算。
 * 每步流程：optim_sf_eval_begin（参数←y，保存 z 快照）→ forward/backward → optim_step。 */
void optim_sf_eval_begin(Optimizer *o) {
    if (o->kind != OPT_SCHEDULEFREE) return;
    for (int i = 0; i < o->n; i++) {
        float *w = o->params[i]->data->data;
        int sz = o->params[i]->data->size, off = o->off[i];
        memcpy(o->sf_zsnap + off, w, (size_t)sz * sizeof(float));
        memcpy(w, o->sf_y + off, (size_t)sz * sizeof(float));
    }
}

/* 恢复迭代点 z（验证/快照基于评估点 y 之后切回，供下一训练步使用） */
void optim_sf_restore_z(Optimizer *o) {
    if (o->kind != OPT_SCHEDULEFREE) return;
    for (int i = 0; i < o->n; i++) {
        float *w = o->params[i]->data->data;
        int sz = o->params[i]->data->size, off = o->off[i];
        memcpy(w, o->sf_zsnap + off, (size_t)sz * sizeof(float));
    }
}

void optim_step(Optimizer *o) {
    if (!o) return;                       /* v8：NULL 安全（库内其他算子同标准） */ 
    o->t++;
    float lr = optim_cur_lr(o);
    /* H18（交接版 v8.2.0-opt 残留）：参数级并行不可取。
     * Muon 分支内部用共享 scratch（o->tmp / NS 用的全局 gemm work space），多参数
     * 并发进入即互相覆写，梯度→更新轨迹产生非确定分叉（表现为 V5 偶发失败/
     * 多次运行结果 ULP 级抖动）。正确做法：外层遍历参数**串行**，并行度下沉到
     * 单参数内部的元素级 `omp parallel for simd`（每参数各算各的，无共享写）。 */
    for (int i = 0; i < o->n; i++) {
        Var *p = o->params[i];
        if (!p->grad) continue;
        int sz = p->data->size;
        float *w = p->data->data, *g = p->grad->data;
        int off = o->off[i];

        if (o->kind == OPT_LION) {                 /* 符号动量：update=sign(β1·m+(1-β1)·g)，m 用 β2 更新 */
            #pragma omp simd
            for (int j = 0; j < sz; j++) {
                int idx = off + j;
                float prev_m = o->m[idx];
                float cc = o->beta1 * prev_m + (1.0f - o->beta1) * g[j];
                float upd = (cc > 0.0f) ? 1.0f : ((cc < 0.0f) ? -1.0f : 0.0f);
                o->m[idx] = o->beta2 * prev_m + (1.0f - o->beta2) * g[j];
                w[j] -= lr * (upd + o->wd * w[j]); /* 解耦权重衰减 */
            }
            continue;
        }
        if (o->kind == OPT_MUON) {                 /* 2D 权重做 NS 正交化更新；1D 回退 SGD */
            if (p->data->ndim == 2) {
                int rows = p->data->shape[0], cols = p->data->shape[1];
                for (int j = 0; j < sz; j++)
                    o->m[off + j] = o->beta1 * o->m[off + j] + (1.0f - o->beta1) * g[j];
                int ns_ok = 1;
                if (sz > o->tmpcap) {                            /* B81：realloc 失败此前既泄漏旧块、
                     *   又把 tmpcap 抬到 sz（此后更小参数不再重试分配），最终把 NULL 交给
                     *   正交化函数 → 空指针写。现：失败则本参数退化为普通动量步（可诊断、不崩）。 */
                    float *nt = (float *)realloc(o->tmp, (size_t)sz * sizeof(float));
                    if (nt) { o->tmp = nt; o->tmpcap = sz; }
                    else { fprintf(stderr, "quanta[ERROR]: Muon scratch 分配失败 sz=%d，该参数退化为动量步\n", sz); ns_ok = 0; }
                }
                if (ns_ok) {
                    q_muon_orthogonalize(&o->m[off], rows, cols, o->tmp);
                    for (int j = 0; j < sz; j++) w[j] -= lr * (o->tmp[j] + o->wd * w[j]);
                } else {
                    for (int j = 0; j < sz; j++) w[j] -= lr * (o->m[off + j] + o->wd * w[j]);
                }
            } else {
                for (int j = 0; j < sz; j++) w[j] -= lr * (g[j] + o->wd * w[j]);
            }
            continue;
        }

        /* Schedule-Free Adam（梯度于评估点 y）：z 从快照更新并写回，y 插值推进 */
        if (o->kind == OPT_SCHEDULEFREE) {
            float bc1 = 1.0f - (float)pow((double)o->beta1, (double)o->t);
            float bc2 = 1.0f - (float)pow((double)o->beta2, (double)o->t);
            #pragma omp simd
            for (int j = 0; j < sz; j++) {
                int idx = off + j;
                float g2 = g[j];
                o->m[idx] = o->beta1 * o->m[idx] + (1.0f - o->beta1) * g2;
                o->v[idx] = o->beta2 * o->v[idx] + (1.0f - o->beta2) * g2 * g2;
                float mhat = o->m[idx] / bc1;
                float vhat = o->v[idx] / bc2;
                float z0 = o->sf_zsnap[idx];
                float z_new = z0 - lr * (mhat / (sqrtf(vhat) + o->eps) + o->wd * z0);
                w[j] = z_new;
                o->sf_y[idx] = (1.0f - o->beta1) * z_new + o->beta1 * o->sf_y[idx];
            }
            continue;
        }

        /* 经典一阶：SGD / Momentum / RMSProp / Adam / AdamW */
        /* AdEMAMix（Pagliardini et al. 2024, ICLR 2025）：快 EMA(m,β1) + 慢 EMA(n,α) 混合，
         * 让「几十万步前的梯度」仍贡献更新方向；更新 = (mhat + mix·nhat)/sqrt(vhat)。 */
        if (o->kind == OPT_ADEMAMIX) {
            float bc1 = 1.0f - (float)pow((double)o->beta1, (double)o->t);
            float bc2 = 1.0f - (float)pow((double)o->beta2, (double)o->t);
            float bca = 1.0f - (float)pow((double)o->alpha, (double)o->t);
            #pragma omp simd
            for (int j = 0; j < sz; j++) {
                int idx = off + j;
                float g2 = g[j];
                o->m[idx]     = o->beta1 * o->m[idx]     + (1.0f - o->beta1) * g2;
                o->n_ema[idx] = o->alpha * o->n_ema[idx] + (1.0f - o->alpha) * g2;
                o->v[idx]     = o->beta2 * o->v[idx]     + (1.0f - o->beta2) * g2 * g2;
                float mhat  = o->m[idx] / bc1;
                float nhat  = o->n_ema[idx] / bca;
                float vhat  = o->v[idx] / bc2;
                float upd = (mhat + o->mix * nhat) / (sqrtf(vhat) + o->eps);
                w[j] -= lr * (upd + o->wd * w[j]);      /* 解耦权重衰减 */
            }
            continue;
        }

        /* Adam 偏差校正的 pow 与 t 相关、与元素无关 → 提到循环外（每元素重复 pow 是浪费） */
        int is_adam = (o->kind == OPT_ADAM || o->kind == OPT_ADAMW);
        float bc1 = 0.0f, bc2 = 0.0f;
        if (is_adam) {
            bc1 = 1.0f - (float)pow((double)o->beta1, (double)o->t);
            bc2 = 1.0f - (float)pow((double)o->beta2, (double)o->t);
        }
        for (int j = 0; j < sz; j++) {
            float grad = g[j];
            int idx = off + j;
            if (o->kind == OPT_SGD) {
                if (o->beta1 != 0.0f) {            /* 带动量 */
                    o->m[idx] = o->beta1 * o->m[idx] + grad;
                    w[j] -= lr * o->m[idx];
                } else {
                    w[j] -= lr * grad;
                }
            } else if (o->kind == OPT_MOMENTUM) {
                o->m[idx] = o->beta1 * o->m[idx] + grad;
                w[j] -= lr * o->m[idx];
            } else if (o->kind == OPT_RMSPROP) {
                o->v[idx] = o->beta2 * o->v[idx] + (1.0f - o->beta2) * grad * grad;
                w[j] -= lr * grad / (sqrtf(o->v[idx]) + o->eps);
            } else if (o->kind == OPT_ADAGRAD) {
                /* Adagrad: v += g^2, update = g / (sqrt(v) + eps) */
                o->v[idx] += grad * grad;
                w[j] -= lr * grad / (sqrtf(o->v[idx]) + o->eps);
            } else if (o->kind == OPT_ADADELTA) {
                /* Adadelta: v = ρv + (1-ρ)g²; Δx = sqrt(accΔ+eps)/sqrt(v+eps)*g; accΔ = ρaccΔ+(1-ρ)Δx² */
                o->v[idx] = o->beta2 * o->v[idx] + (1.0f - o->beta2) * grad * grad;
                float delta = sqrtf(o->m[idx] + o->eps) / sqrtf(o->v[idx] + o->eps) * grad;
                o->m[idx] = o->beta2 * o->m[idx] + (1.0f - o->beta2) * delta * delta;
                w[j] -= delta;
            } else if (o->kind == OPT_ADAMAX) {
                /* Adamax: m = β1m+(1-β1)g; u = max(β2u, |g|); update = m/(1-β1^t) / (u+eps) */
                o->m[idx] = o->beta1 * o->m[idx] + (1.0f - o->beta1) * grad;
                o->v[idx] = fmaxf(o->beta2 * o->v[idx], fabsf(grad));
                float mhat = o->m[idx] / (1.0f - (float)pow((double)o->beta1, (double)o->t));
                w[j] -= lr * mhat / (o->v[idx] + o->eps);
            } else if (o->kind == OPT_NADAM) {
                /* NAdam: 融入 Nesterov 动量的 Adam */
                o->m[idx] = o->beta1 * o->m[idx] + (1.0f - o->beta1) * grad;
                o->v[idx] = o->beta2 * o->v[idx] + (1.0f - o->beta2) * grad * grad;
                float mhat = (o->beta1 * o->m[idx] / (1.0f - (float)pow((double)o->beta1, (double)o->t)) + (1.0f - o->beta1) * grad / (1.0f - (float)pow((double)o->beta1, (double)o->t)));
                float vhat = o->v[idx] / (1.0f - (float)pow((double)o->beta2, (double)o->t));
                w[j] -= lr * mhat / (sqrtf(vhat) + o->eps);
            } else if (o->kind == OPT_AMSGRAD) {
                /* AMSGrad: v = β2v+(1-β2)g²; vhat = max(vhat_prev, v); update = m/(1-β1^t)/(sqrt(vhat)+eps) */
                o->m[idx] = o->beta1 * o->m[idx] + (1.0f - o->beta1) * grad;
                float v_new = o->beta2 * o->v[idx] + (1.0f - o->beta2) * grad * grad;
                o->v[idx] = fmaxf(o->v[idx], v_new); /* v 存 vhat */
                float mhat = o->m[idx] / (1.0f - (float)pow((double)o->beta1, (double)o->t));
                w[j] -= lr * mhat / (sqrtf(o->v[idx]) + o->eps);
            } else if (o->kind == OPT_RADAM) {
                /* RAdam: 修正 Adam 早期方差的 Rectified Adam */
                o->m[idx] = o->beta1 * o->m[idx] + (1.0f - o->beta1) * grad;
                o->v[idx] = o->beta2 * o->v[idx] + (1.0f - o->beta2) * grad * grad;
                float rho_inf = 2.0f / (1.0f - o->beta2) - 1.0f;
                float rho_t = rho_inf - 2.0f * o->t * (float)pow((double)o->beta2, (double)o->t) / (1.0f - (float)pow((double)o->beta2, (double)o->t));
                float mhat = o->m[idx] / (1.0f - (float)pow((double)o->beta1, (double)o->t));
                if (rho_t > 4.0f) {
                    float vhat = o->v[idx] / (1.0f - (float)pow((double)o->beta2, (double)o->t));
                    float r = sqrtf((rho_t - 4.0f) * (rho_t - 2.0f) * rho_inf / ((rho_inf - 4.0f) * (rho_inf - 2.0f) * rho_t));
                    w[j] -= lr * r * mhat / (sqrtf(vhat) + o->eps);
                } else {
                    w[j] -= lr * mhat; /* 方差不可用时退化为 SGD with momentum */
                }
            } else { /* ADAM / ADAMW */
                #pragma omp simd
                for (int jj = j; jj < sz; jj++) {
                    float g2 = g[jj];
                    int i2 = off + jj;
                    o->m[i2] = o->beta1 * o->m[i2] + (1.0f - o->beta1) * g2;
                    o->v[i2] = o->beta2 * o->v[i2] + (1.0f - o->beta2) * g2 * g2;
                    float mhat = o->m[i2] / bc1;
                    float vhat = o->v[i2] / bc2;
                    float upd = mhat / (sqrtf(vhat) + o->eps);
                    if (o->kind == OPT_ADAMW) {    /* 解耦权重衰减 */
                        w[jj] -= lr * (upd + o->wd * w[jj]);
                    } else {
                        upd += o->wd * w[jj];      /* L2 权重衰减 */
                        w[jj] -= lr * upd;
                    }
                }
                break;
            }
        }
    }
}

void optim_free(Optimizer *o) {
    free(o->off); free(o->m); free(o->v); free(o->n_ema);
    free(o->sf_y); free(o->sf_zsnap); free(o->tmp); free(o);
}


/* ===================== EMA 模型平均（v8.1 新增） ===================== */

EMATracker *ema_create(Var **params, int n, float decay) {
    if (!params || n <= 0) return NULL;
    for (int i = 0; i < n; i++)
        if (!params[i] || !params[i]->data) { fprintf(stderr, "quanta[ERROR]: ema_create 参数 #%d 无效\n", i); return NULL; }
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
