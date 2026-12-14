#include "q_train.h"
#include "q_loss.h"
#include "q_autograd.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

static int param_total(Model *m) {
    int s = 0; for (int i = 0; i < m->nparams; i++) s += m->params[i]->data->size; return s;
}

Trainer *trainer_new(Model *m, Optimizer *o, LossFn loss,
                     float *X, int n, int xdim, float *Y, int ydim,
                     int batch_size, int max_epoch) {
    if (!m || !o || !X || !Y || n <= 0 || xdim <= 0 || ydim <= 0 || batch_size <= 0 || max_epoch <= 0) {
        fprintf(stderr, "quanta[ERROR]: trainer_new 参数非法（m/o/X/Y 为空或尺寸<=0）\n");
        return NULL;                              /* M105：旧写法把非法输入变成后续空指针解引用 */
    }
    Trainer *t = (Trainer *)calloc(1, sizeof(Trainer));
    if (!t) return NULL;
    t->model = m; t->opt = o; t->loss_fn = loss;
    t->X = X; t->n = n; t->xdim = xdim; t->Y = Y; t->ydim = ydim;
    t->batch_size = batch_size > 0 ? batch_size : n;
    t->max_epoch = max_epoch;
    t->patience = 0; t->val_frac = 0.0f; t->has_val = 0;
    t->rng = rng_create(0x1234u);
    t->xb = tensor_create(2, (int[2]){t->batch_size, xdim});
    t->yb = tensor_create(2, (int[2]){t->batch_size, ydim});
    t->Lx = var_input(t->xb); t->Ly = var_input(t->yb);
    t->best_val = 1e30f; t->best_epoch = -1;
    t->snap_n = param_total(m);
    t->snap = (float *)calloc(1, sizeof(float) * (t->snap_n > 0 ? t->snap_n : 1));
    t->loss_kind = -1; t->loss_delta = 0.0f; t->loss_tau = 0.5f;
    t->grad_clip = 0.0f;
    t->ckpt_mode = 0; t->ckpt_segments = 0;
    t->ckpt_boundaries = NULL; t->ckpt_nboundaries = 0;
    t->auto_batch = 0; t->orig_batch_size = batch_size;
    t->batch_cooldown = 0; t->batch_cooldown_max = 10;
    t->graph_offload = 0;
    return t;
}

Trainer *trainer_new_kind(Model *m, Optimizer *o, int kind, float delta, float tau,
                          float *X, int n, int xdim, float *Y, int ydim,
                          int batch_size, int max_epoch) {
    Trainer *t = trainer_new(m, o, NULL, X, n, xdim, Y, ydim, batch_size, max_epoch);
    t->loss_kind = kind; t->loss_delta = delta; t->loss_tau = tau;
    return t;
}

void trainer_set_rng(Trainer *t, unsigned long long seed) { t->rng = rng_create(seed); }
void trainer_set_val(Trainer *t, float *Xv, int nv, int vydim, float val_frac, int patience) {
    t->Xv = Xv; t->nv = nv; t->vydim = vydim; t->has_val = 1;
    t->val_frac = val_frac; t->patience = patience;
}
void trainer_set_intrain_val(Trainer *t, float val_frac, int patience) {
    t->has_val = 1; t->val_frac = val_frac; t->patience = patience; t->Xv = NULL; t->nv = 0;
}
void trainer_set_clip(Trainer *t, float max_norm) { t->grad_clip = max_norm; }

/* ===================== 梯度检查点 ===================== */

void trainer_set_gradient_checkpointing(Trainer *t, int mode, int segments) {
    if (!t) return;
    if (mode < 0) mode = 0;
    if (mode > 2) mode = 2;
    t->ckpt_mode = mode;
    t->ckpt_segments = (segments > 0) ? segments : 1;
}

/* ===================== 自动 batch 缩放 ===================== */

void trainer_set_auto_batch(Trainer *t, int enabled) {
    if (!t) return;
    t->auto_batch = enabled ? 1 : 0;
    if (enabled) {
        t->orig_batch_size = t->batch_size;
        t->batch_cooldown = 0;
    }
}

/* ===================== 自动图换出 ===================== */

void trainer_set_graph_offload(Trainer *t, int enabled) {
    if (!t) return;
    t->graph_offload = enabled ? 1 : 0;
}

/* 全局梯度范数裁剪：norm = sqrt(Σ_i ||g_i||²)；若 > max_norm 则整体缩放。
 * 防止 GLA 等含数据相关归一化的模型在训练早期梯度爆炸。 */
static void trainer_clip_grads(Trainer *t) {
    if (t->grad_clip <= 0.0f) return;
    double ss = 0.0;
    for (int i = 0; i < t->model->nparams; i++) {
        Tensor *g = t->model->params[i]->grad;
        if (!g) continue;
        for (int j = 0; j < g->size; j++) { float v = g->data[j]; ss += (double)v * v; }
    }
    float norm = (float)sqrt(ss);
    if (norm > t->grad_clip && norm > 0.0f) {
        float scale = t->grad_clip / norm;
        for (int i = 0; i < t->model->nparams; i++) {
            Tensor *g = t->model->params[i]->grad;
            if (!g) continue;
            for (int j = 0; j < g->size; j++) g->data[j] *= scale;
        }
    }
}

static void copy_row(float *dst, const float *src, int cols) { memcpy(dst, src, sizeof(float) * cols); }

/* 在给定数据上求平均损失（不更新参数，仅前向+反向清零） */
static Var *apply_loss(Trainer *t, Var *pred, Var *target) {
    if (t->loss_fn) return t->loss_fn(pred, target);
    switch (t->loss_kind) {
        case QLOSS_MAE:      return q_mae(pred, target);
        case QLOSS_BCE:      return q_bce_logits(pred, target);
        case QLOSS_CE:       return q_ce_logits(pred, target, 1);
        case QLOSS_HUBER:    return q_huber_loss(pred, target, t->loss_delta);
        case QLOSS_QUANTILE: return q_quantile_loss(pred, target, t->loss_tau);
        case QLOSS_LOGCOSH:  return q_log_cosh(pred, target);
        case QLOSS_SHARPE:   return q_sharpe(pred);
        case QLOSS_MSE:
        default:             return q_mse(pred, target);
    }
}
static float eval_loss(Trainer *t, const float *X, const float *Y, int n) {
    if (n == 0) return 0.0f;
    int bs = t->batch_size;
    float total = 0.0f; int nb = 0;
    for (int s = 0; s < n; s += bs) {
        int cur = (n - s < bs) ? (n - s) : bs;
        for (int i = 0; i < cur; i++) {
            copy_row(t->xb->data + i * t->xdim, X + (s + i) * t->xdim, t->xdim);
            copy_row(t->yb->data + i * t->ydim, Y + (s + i) * t->ydim, t->ydim);
        }
        /* 不足 batch 时裁剪 yb 长度不影响（pred 形状由模型决定，这里仅取前 cur 个样本） */
        Var *pred = model_forward(t->model, t->Lx);
        Var *loss = apply_loss(t, pred, t->Ly);
        if (!loss) {
            fprintf(stderr, "quanta[ERROR]: 验证集 loss 计算失败（pred 与 target 形状不匹配？）\n");
            return 0.0f;
        }
        total += loss->data->data[0]; nb++;
        var_clear_graph(loss);
    }
    return total / (float)nb;
}

/* ===================== 梯度检查点：分段前向/反向 ===================== */

static int ckpt_num_segments(Trainer *t) {
    int nlayers = t->model->nlayers;
    int n_seg;
    if (t->ckpt_mode == 2) n_seg = nlayers;           /* 激进：每层一段 */
    else if (t->ckpt_mode == 1) n_seg = t->ckpt_segments;
    else n_seg = 0;
    if (n_seg > nlayers) n_seg = nlayers;
    if (n_seg < 1) n_seg = 1;
    return n_seg;
}

/* 分段前向：按段跑模型，每段结束后 drop 内部激活数据，仅保留段边界。
 * 返回最终预测 Var；*out_boundaries 返回段边界数据张量副本数组，调用方负责释放。
 * 边界数量 = n_segments + 1（输入 x 不算，段间边界 + 最终输出）。 */
static Var *ckpt_forward(Trainer *t, Var *x, Tensor ***out_boundaries, int *out_nb) {
    Model *m = t->model;
    int nlayers = m->nlayers;
    int n_seg = ckpt_num_segments(t);
    int seg_size = (nlayers + n_seg - 1) / n_seg;  /* 向上取整 */

    Tensor **boundaries = (Tensor **)calloc((size_t)(n_seg + 1), sizeof(Tensor *));
    int nb = 0;
    Var *y = x;

    for (int seg = 0; seg < n_seg; seg++) {
        int start = seg * seg_size;
        int end = (start + seg_size < nlayers) ? (start + seg_size) : nlayers;
        if (start >= nlayers) break;

        VarCapture cap = var_capture_begin();

        /* 跑该段所有层 */
        for (int i = start; i < end; i++) {
            y = m->layers[i]->forward(m->layers[i], y);
        }

        /* 收集该段创建的新 Var */
        Var **new_vars = NULL; int n_new = 0;
        var_capture_collect(cap, &new_vars, &n_new);

        /* 除输出 y 外，其余都是内部激活 → 释放数据 */
        for (int i = 0; i < n_new; i++) {
            Var *v = new_vars[i];
            if (v == y) continue;  /* 跳过输出边界 */
            if (v->data && v->data->data && v->data->owns_data) {
                q_mem_release(v->data->data);
                v->data->data = NULL;
            }
        }
        free(new_vars);

        /* 保存边界数据的副本（与原图生命周期解耦） */
        Tensor *bnd = tensor_create(y->data->ndim, y->data->shape);
        tensor_copy(bnd, y->data);
        boundaries[nb++] = bnd;
    }

    *out_boundaries = boundaries;
    *out_nb = nb;
    return y;
}

/* 释放边界数组 */
static void ckpt_free_boundaries(Tensor **boundaries, int nb) {
    if (!boundaries) return;
    for (int i = 0; i < nb; i++) {
        if (boundaries[i]) tensor_free(boundaries[i]);
    }
    free(boundaries);
}

/* 在独立小图上计算损失值和 dL/dpred，避免与模型大图混合。
 * 返回损失标量；*out_grad 返回输出梯度张量（调用方负责释放）。 */
static float compute_loss_and_grad(Trainer *t, Var *pred, Tensor **out_grad) {
    /* 用 pred 的数据建一个新的叶子 Var（共享数据，需梯度） */
    Var *pred_copy = var_leaf(pred->data, 1);
    pred_copy->persistent = 1;  /* 手动管理生命周期 */

    Var *loss = apply_loss(t, pred_copy, t->Ly);
    float lv = loss->data->data[0];

    var_backward(loss);  /* 计算 pred_copy.grad = dL/dpred */

    /* 复制梯度张量 */
    Tensor *grad = tensor_create(pred_copy->grad->ndim, pred_copy->grad->shape);
    tensor_copy(grad, pred_copy->grad);

    /* 清理小图 */
    var_clear_graph(loss);
    if (pred_copy->grad) tensor_free(pred_copy->grad);
    var_free(pred_copy);

    *out_grad = grad;
    return lv;
}

/* 分段反向：从最后一段到第一段，逐段重算并反向传播。
 * boundaries 是段边界数据张量数组（每段输出，共 n_seg 个）。
 * out_grad 是最终输出的梯度（dL/dpred）。
 * 参数梯度会累积到模型参数中（不清零）。 */
static void ckpt_backward(Trainer *t, Tensor **boundaries, int nb, Tensor *out_grad) {
    (void)nb;
    Model *m = t->model;
    int nlayers = m->nlayers;
    int n_seg = ckpt_num_segments(t);
    int seg_size = (nlayers + n_seg - 1) / n_seg;

    Tensor *cur_grad = out_grad;  /* 当前段的输出梯度 */

    /* 从最后一段开始反向处理 */
    for (int seg = n_seg - 1; seg >= 0; seg--) {
        int start = seg * seg_size;
        int end = (start + seg_size < nlayers) ? (start + seg_size) : nlayers;
        if (start >= nlayers) continue;

        /* 输入边界数据：第 seg 段的输入 = 第 seg-1 段的输出
         * 若 seg==0，输入是 x，但 x 是 Lx（持久，有数据有梯度）。
         * boundaries[seg] 是第 seg 段的输出。
         * 所以第 seg 段的输入边界是：
         *   seg == 0: x (t->Lx->data)
         *   seg > 0:  boundaries[seg-1]
         */
        Tensor *in_data = (seg == 0) ? t->Lx->data : boundaries[seg - 1];

        /* 创建输入 Var（叶子，需梯度，持久化以免被 var_clear_graph 清掉） */
        Var *in_var = var_leaf(in_data, 1);
        in_var->persistent = 1;

        /* 重算该段前向 */
        Var *y = in_var;
        for (int i = start; i < end; i++) {
            y = m->layers[i]->forward(m->layers[i], y);
        }

        /* 反向传播（不清零已有梯度，参数梯度跨段累加） */
        var_backward_with_grad(y, cur_grad);

        /* 保存输入梯度供前一段使用 */
        Tensor *next_grad = NULL;
        if (seg > 0) {
            next_grad = tensor_create(in_var->grad->ndim, in_var->grad->shape);
            tensor_copy(next_grad, in_var->grad);
        }

        /* 清理当前段的临时梯度（若非初始 out_grad） */
        if (cur_grad != out_grad) {
            tensor_free(cur_grad);
            cur_grad = NULL;
        }
        cur_grad = next_grad;

        /* 清理该段的非持久节点（中间 Var） */
        var_clear_graph(y);
        /* 手动释放持久的输入 Var 及其梯度 */
        if (in_var->grad) { tensor_free(in_var->grad); in_var->grad = NULL; }
        var_free(in_var);
    }

    /* 释放最后一个 cur_grad（若存在且不是 out_grad） */
    if (cur_grad && cur_grad != out_grad) {
        tensor_free(cur_grad);
    }
}

/* ===================== 自动 batch 缩放 ===================== */

/* 调整 batch size：重建 xb/yb/Lx/Ly */
static void trainer_resize_batch(Trainer *t, int new_bs) {
    if (new_bs < 1) new_bs = 1;
    if (new_bs == t->batch_size) return;

    var_free(t->Lx); var_free(t->Ly);
    tensor_free(t->xb); tensor_free(t->yb);

    t->xb = tensor_create(2, (int[2]){new_bs, t->xdim});
    t->yb = tensor_create(2, (int[2]){new_bs, t->ydim});
    t->Lx = var_input(t->xb);
    t->Ly = var_input(t->yb);
    t->batch_size = new_bs;
}

/* 压力驱动 batch 调整：返回 1 表示 batch 变了 */
static int trainer_adjust_batch(Trainer *t, int verbose) {
    if (!t->auto_batch) return 0;
    if (t->batch_cooldown > 0) { t->batch_cooldown--; return 0; }

    double p = q_mem_pressure();
    int changed = 0;

    if (p > 0.9 && t->batch_size > 1) {
        int new_bs = t->batch_size / 2;
        if (new_bs < 1) new_bs = 1;
        if (verbose) printf("  [mem] pressure=%.2f > 0.9, batch %d -> %d\n",
                            p, t->batch_size, new_bs);
        trainer_resize_batch(t, new_bs);
        t->batch_cooldown = t->batch_cooldown_max;
        changed = 1;
    } else if (p < 0.5 && t->batch_size < t->orig_batch_size) {
        int new_bs = t->batch_size * 2;
        if (new_bs > t->orig_batch_size) new_bs = t->orig_batch_size;
        /* 只在确认放得下时才放大 */
        long long bytes_per_sample = (long long)t->xdim * sizeof(float) +
                                      (long long)t->ydim * sizeof(float);
        int safe_bs = q_mem_fit_batch(bytes_per_sample * 10, new_bs);  /* ×10 留余量 */
        if (safe_bs >= new_bs) {
            if (verbose) printf("  [mem] pressure=%.2f < 0.5, batch %d -> %d\n",
                                p, t->batch_size, new_bs);
            trainer_resize_batch(t, new_bs);
            t->batch_cooldown = t->batch_cooldown_max;
            changed = 1;
        }
    }
    return changed;
}

float trainer_run(Trainer *t, int verbose) {
    int n = t->n;
    int *idx = (int *)calloc(1, sizeof(int) * n);
    for (int i = 0; i < n; i++) idx[i] = i;
    int since_best = 0;

    /* 自动 batch 缩放：训练前用 q_mem_fit_batch 计算安全 batch size */
    if (t->auto_batch) {
        long long bytes_per_sample = (long long)t->xdim * sizeof(float) +
                                      (long long)t->ydim * sizeof(float);
        int safe_bs = q_mem_fit_batch(bytes_per_sample * 50, t->batch_size);  /* ×50 估算激活内存 */
        if (safe_bs < t->batch_size) {
            if (verbose) printf("  [mem] fit_batch: %d -> %d (safe start)\n",
                                t->batch_size, safe_bs);
            trainer_resize_batch(t, safe_bs);
        }
        t->orig_batch_size = t->batch_size < t->orig_batch_size ? t->orig_batch_size : t->batch_size;
    }

    int bs = t->batch_size;

    for (int ep = 0; ep < t->max_epoch; ep++) {
        /* shuffle */
        for (int i = n - 1; i > 0; i--) {
            int j = (int)(rng_uniform(&t->rng) * (i + 1));
            int tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
        }
        float train_sum = 0.0f; int nb = 0;
        int s = 0;
        while (s < n) {
            int cur = (n - s < bs) ? (n - s) : bs;
            for (int i = 0; i < cur; i++) {
                int r = idx[s + i];
                copy_row(t->xb->data + i * t->xdim, t->X + r * t->xdim, t->xdim);
                copy_row(t->yb->data + i * t->ydim, t->Y + r * t->ydim, t->ydim);
            }
            optim_sf_eval_begin(t->opt);

            float lv;
            if (t->ckpt_mode > 0) {
                /* ===== 梯度检查点路径 ===== */
                Tensor **boundaries = NULL; int nbnd = 0;
                /* 分段前向：逐段 drop 内部激活 */
                Var *pred = ckpt_forward(t, t->Lx, &boundaries, &nbnd);
                /* 在独立小图上计算损失和 dL/dpred */
                Tensor *out_grad = NULL;
                lv = compute_loss_and_grad(t, pred, &out_grad);
                /* 清理前向图（内部 Var 壳 + 输出 Var） */
                var_clear_graph(pred);
                /* 分段反向：逐段重算 + 反向，参数梯度累积 */
                ckpt_backward(t, boundaries, nbnd, out_grad);
                /* 清理 */
                tensor_free(out_grad);
                ckpt_free_boundaries(boundaries, nbnd);
            } else {
                /* ===== 普通前向/反向路径 ===== */
                Var *pred = model_forward(t->model, t->Lx);
                Var *loss = apply_loss(t, pred, t->Ly);
                if (!loss) {
                    fprintf(stderr, "quanta[ERROR]: loss 计算失败（pred 与 target 形状不匹配？）"
                                    " epoch=%d step=%d\n", ep, s);
                    return t->last_train;
                }
                lv = loss->data->data[0];
                /* 自动图换出：压力超阈值时把大激活 mmap 化 */
                if (t->graph_offload) {
                    q_graph_offload_if_needed(loss, 0.85, 1024 * 1024);
                }
                var_backward(loss);
                /* 反向完成后、清图前，释放换出资源 */
                if (t->graph_offload) {
                    q_offload_cleanup();
                }
                var_clear_graph(loss);
            }

            trainer_clip_grads(t);
            optim_step(t->opt);
            model_zero_grad(t->model);
            train_sum += lv; nb++;
            s += cur;

            /* 自动 batch 缩放：每步后检查压力 */
            if (t->auto_batch) {
                if (trainer_adjust_batch(t, verbose)) {
                    bs = t->batch_size;
                }
            }
        }
        t->last_train = train_sum / (float)nb;

        float val = t->last_train;
        /* Schedule-Free：验证/快照须基于评估点 y（z 在最优附近震荡，y 平滑） */
        optim_sf_eval_begin(t->opt);
        if (t->has_val) {
            if (t->Xv) val = eval_loss(t, t->Xv, NULL, t->nv);  /* 外部验证集 */
            else {
                /* 训练集内切分：取后 val_frac 比例作为验证（仅评估，不重排） */
                int vn = (int)(n * t->val_frac);
                int start = n - vn;
                val = eval_loss(t, t->X + start * t->xdim, t->Y + start * t->ydim, vn);
            }
        }
        if (verbose)
            printf("  epoch %3d  train=%.5f  val=%.5f%s\n", ep, t->last_train, val,
                   t->has_val ? "" : "  (no val)");

        if (val != val) {                        /* S119（审计 A14）：旧写法把 NaN 验证损失静默
                                                  *   折叠成「无改善」，走完 patience 后早停并返回
                                                  *   上一个健康的 best_val ⇒ 用户以为正常收敛。 */
            fprintf(stderr, "quanta[ERROR]: 第 %d 轮验证损失为 NaN，训练已发散：提前停止\n", ep);
            break;
        }
        if (val < t->best_val - 1e-6f) {
            t->best_val = val; t->best_epoch = ep; since_best = 0;
            /* 快照参数（此时参数为评估点 y——SF 的正确快照对象） */
            int off = 0;
            for (int i = 0; i < t->model->nparams; i++) {
                int sz = t->model->params[i]->data->size;
                memcpy(t->snap + off, t->model->params[i]->data->data, sizeof(float) * sz);
                off += sz;
            }
        } else {
            since_best++;
            if (t->patience > 0 && since_best >= t->patience) {
                if (verbose) printf("  early-stop at epoch %d (best val=%.5f @%d)\n", ep, t->best_val, t->best_epoch);
                optim_sf_restore_z(t->opt);
                break;
            }
        }
        optim_sf_restore_z(t->opt);   /* 切回迭代点 z 供下一 epoch 训练（非 SF no-op） */
    }
    free(idx);
    return t->has_val ? t->best_val : t->last_train;
}

/* 恢复最优验证快照到模型参数（Schedule-Free 下即评估点 y 的参数；无快照时 no-op） */
void trainer_restore_best(Trainer *t) {
    if (t->best_epoch < 0) return;
    int off = 0;
    for (int i = 0; i < t->model->nparams; i++) {
        int sz = t->model->params[i]->data->size;
        memcpy(t->model->params[i]->data->data, t->snap + off, sizeof(float) * sz);
        off += sz;
    }
}

void trainer_free(Trainer *t) {
    tensor_free(t->xb); tensor_free(t->yb);
    /* Lx/Ly 是持久输入节点：必须由本训练器负责从全局 Var 链表摘除并释放结构体，
     * 否则其底层张量（xb/yb）已被释放却仍残留在 g_var_head，导致后续模型
     * var_clear_graph 遍历到悬空 Var —— 跨模型 UAF（表现为后续子测试 NaN）。 */
    var_free(t->Lx); var_free(t->Ly);
    free(t->snap); free(t);
}

/* ============================================================
 * 在线 / 增量学习
 * ============================================================ */
OnlineLearner *online_new(Model *m, Optimizer *o, LossFn loss, int xdim, int ydim) {
    OnlineLearner *ol = (OnlineLearner *)calloc(1, sizeof(OnlineLearner));
    ol->m = m; ol->opt = o; ol->loss = loss; ol->xdim = xdim; ol->ydim = ydim;
    ol->xb = tensor_create(2, (int[2]){1, xdim});
    ol->yb = tensor_create(2, (int[2]){1, ydim});
    ol->Lx = var_input(ol->xb); ol->Ly = var_input(ol->yb);
    return ol;
}
void online_step(OnlineLearner *ol, const float *x, const float *y) {
    memcpy(ol->xb->data, x, sizeof(float) * ol->xdim);
    memcpy(ol->yb->data, y, sizeof(float) * ol->ydim);
    optim_sf_eval_begin(ol->opt);        /* Schedule-Free 评估点切换（其余 no-op） */
    Var *pred = model_forward(ol->m, ol->Lx);
    Var *loss = ol->loss(pred, ol->Ly);
    var_backward(loss);
    optim_step(ol->opt);
    model_zero_grad(ol->m);
    var_clear_graph(loss);
}
float online_predict(OnlineLearner *ol, const float *x) {
    memcpy(ol->xb->data, x, sizeof(float) * ol->xdim);
    Var *pred = model_forward(ol->m, ol->Lx);
    float v = pred->data->data[0];
    var_clear_graph(pred);
    return v;
}
void online_free(OnlineLearner *ol) {
    tensor_free(ol->xb); tensor_free(ol->yb);
    var_free(ol->Lx); var_free(ol->Ly);
    free(ol);
}
