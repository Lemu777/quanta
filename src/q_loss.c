#include "q_loss.h"
#include "q_ops.h"
#include <math.h>
#include <stddef.h>   /* NULL（C83 的 q_mean_all 需要） */

/* 所有损失降维取 batch 均值；数值稳定优先（避免 log(0)、exp 溢出）。 */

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
}

Var *q_mse(Var *pred, Var *target) {
    Var *e = q_sub(pred, target);
    return q_mean_all(q_pow_scalar(e, 2.0f));                       /* C83 */
}

Var *q_mae(Var *pred, Var *target) {
    Var *e = q_sub(pred, target);
    return q_mean_all(q_abs(e));                                    /* C83 */
}

Var *q_bce_logits(Var *pred, Var *target) {
    /* 稳定式：max(p,0) - p*t - log(sigmoid(|p|)) */
    Var *a   = q_abs(pred);
    Var *t1  = q_relu(pred);                                /* = max(p,0) */
    Var *t2  = q_mul(pred, target);
    Var *t3  = q_neg(q_log(q_sigmoid(a)));                  /* -log(sigmoid(|p|)) */
    Var *tmp = q_add(q_sub(t1, t2), t3);
    return q_mean_all(tmp);                                         /* C83 */
}

Var *q_ce_logits(Var *logits, Var *target, int dim) {
    Var *ls   = q_log_softmax(logits, dim);
    Var *prod = q_mul(target, ls);
    return q_neg(q_mean_all(prod));                                 /* C83 */
}

Var *q_huber_loss(Var *pred, Var *target, float delta) {
    Var *h = q_huber(pred, target, delta);
    return q_mean_all(h);                                             /* C83 */
}

Var *q_quantile_loss(Var *pred, Var *target, float tau) {
    /* pinball：0.5*|e| + 0.5*(2τ-1)*e,  e = target - pred */
    Var *e   = q_sub(target, pred);
    Var *ab  = q_mul_scalar(q_abs(e), 0.5f);
    Var *sl  = q_mul_scalar(e, 0.5f * (2.0f * tau - 1.0f));
    return q_mean_all(q_add(ab, sl));                               /* C83 */
}

Var *q_log_cosh(Var *pred, Var *target) {
    /* 用原子算子 log(cosh)（分段稳定，大残差不溢出；旧式 exp(e)+exp(-e) 在 e≈100 得 inf） */
    Var *e = q_sub(pred, target);
    return q_mean_all(q_log_cosh_elem(e));                          /* C83 */
}

Var *q_sharpe(Var *returns) {
    /* Sharpe = mean(r) / (std(r)+eps)；returns 形状 [N]（或任意，沿第 0 维取均值） */
    Var *m   = q_mean(returns, (int[1]){0}, 1);
    Var *var = q_mean(q_pow_scalar(q_sub(returns, m), 2.0f), (int[1]){0}, 1);
    Var *std = q_sqrt(q_add_scalar(var, 1e-8f));
    return q_div(m, std);
}

/* ===================== R136-R145: 金融风险指标族 ===================== */
/* Sortino = mean(r-mar) / 下行偏差；下行偏差 = sqrt(mean(min(r-mar,0)^2)) */
Var *q_sortino(Var *returns, float mar) {
    Var *excess = q_add_scalar(returns, -mar);
    Var *m = q_mean(excess, (int[1]){0}, 1);
    /* 下行：只保留 excess < 0 的部分 */
    Var *zeros = q_mul_scalar(returns, 0.0f);
    Var *neg_mask = q_neg(excess); /* excess<0 时为正 */
    Var *downside = q_where(neg_mask, excess, zeros); /* excess<0 → excess, else 0 */
    Var *dd_var = q_mean(q_pow_scalar(downside, 2.0f), (int[1]){0}, 1);
    Var *dd = q_sqrt(q_add_scalar(dd_var, 1e-8f));
    return q_div(m, dd);
}
/* Calmar = 年化收益 / 最大回撤；用可微近似（回撤序列的 softmax 加权最大值） */
Var *q_calmar(Var *returns, float ann_factor) {
    Var *ann_ret = q_mul_scalar(q_mean(returns, (int[1]){0}, 1), ann_factor);
    /* 累计收益序列 */
    /* 简化：用 drawdown 算子的最大值近似（可微用 logsumexp） */
    Var *dd = q_drawdown(returns, 0);
    /* softmax 加权最大值（温度参数控制尖锐度） */
    float temp = 10.0f;
    Var *scaled = q_mul_scalar(dd, temp);
    Var *max_approx = q_div(q_sum(q_mul(dd, q_softmax(scaled, 0)), (int[1]){0}, 1),
                            q_sum(q_softmax(scaled, 0), (int[1]){0}, 1));
    return q_div(ann_ret, q_add_scalar(max_approx, 1e-8f));
}
/* 信息比率 = mean(r-b) / std(r-b) */
Var *q_information_ratio(Var *returns, Var *benchmark) {
    Var *active = q_sub(returns, benchmark);
    Var *m = q_mean(active, (int[1]){0}, 1);
    Var *var = q_mean(q_pow_scalar(q_sub(active, m), 2.0f), (int[1]){0}, 1);
    Var *te = q_sqrt(q_add_scalar(var, 1e-8f));
    return q_div(m, te);
}
/* 波动率 = std(r) */
Var *q_volatility(Var *returns) {
    Var *m = q_mean(returns, (int[1]){0}, 1);
    Var *var = q_mean(q_pow_scalar(q_sub(returns, m), 2.0f), (int[1]){0}, 1);
    return q_sqrt(q_add_scalar(var, 1e-8f));
}
/* 下行偏差 = sqrt(mean(min(r-mar, 0)^2)) */
Var *q_downside_deviation(Var *returns, float mar) {
    Var *excess = q_add_scalar(returns, -mar);
    Var *zeros = q_mul_scalar(returns, 0.0f);
    Var *neg_mask = q_neg(excess);
    Var *downside = q_where(neg_mask, excess, zeros);
    Var *dd_var = q_mean(q_pow_scalar(downside, 2.0f), (int[1]){0}, 1);
    return q_sqrt(q_add_scalar(dd_var, 1e-8f));
}
/* 跟踪误差 = std(r - b) */
Var *q_tracking_error(Var *returns, Var *benchmark) {
    Var *active = q_sub(returns, benchmark);
    Var *m = q_mean(active, (int[1]){0}, 1);
    Var *var = q_mean(q_pow_scalar(q_sub(active, m), 2.0f), (int[1]){0}, 1);
    return q_sqrt(q_add_scalar(var, 1e-8f));
}
/* beta = cov(r, b) / var(b) */
Var *q_beta(Var *returns, Var *benchmark) {
    Var *mr = q_mean(returns, (int[1]){0}, 1);
    Var *mb = q_mean(benchmark, (int[1]){0}, 1);
    Var *er = q_sub(returns, mr);
    Var *eb = q_sub(benchmark, mb);
    Var *cov = q_mean(q_mul(er, eb), (int[1]){0}, 1);
    Var *varb = q_mean(q_pow_scalar(eb, 2.0f), (int[1]){0}, 1);
    return q_div(cov, q_add_scalar(varb, 1e-8f));
}
/* Jensen alpha = mean(r) - rf - beta * (mean(b) - rf) */
Var *q_alpha(Var *returns, Var *benchmark, float rf) {
    Var *mr = q_mean(returns, (int[1]){0}, 1);
    Var *mb = q_mean(benchmark, (int[1]){0}, 1);
    Var *beta = q_beta(returns, benchmark);
    Var *premium = q_sub(mb, q_add_scalar(q_mul_scalar(returns, 0.0f), -rf)); /* = mb - rf */
    Var *expected = q_add_scalar(q_mul(beta, premium), rf);
    return q_sub(mr, expected);
}
/* 最大回撤损失（可微近似：softmax 加权回撤最大值） */
Var *q_max_drawdown_loss(Var *returns) {
    Var *dd = q_drawdown(returns, 0);
    float temp = 10.0f;
    Var *scaled = q_mul_scalar(dd, temp);
    Var *w = q_softmax(scaled, 0);
    return q_sum(q_mul(dd, w), (int[1]){0}, 1);
}
/* 命中率（可微近似：sigmoid 软计数 sign(pred-target)） */
Var *q_hit_ratio(Var *pred, Var *target) {
    /* 可微近似：用 sigmoid(pred*target) 近似方向正确率（适用于二分类 ±1） */
    Var *agreement = q_sigmoid(q_mul(pred, target));
    return q_mean_all(agreement);                                   /* C83 */
}

/* ===================== R191-R200: 更多损失函数 ===================== */
/* Focal loss: -alpha * (1-p_t)^gamma * log(p_t)，p_t = 正类概率 */
Var *q_focal_loss(Var *logits, Var *target, float gamma, float alpha) {
    Var *p = q_sigmoid(logits);
    Var *p_t = q_add(q_mul(target, p), q_mul(q_sub_scalar(target, 1.0f), q_sub_scalar(p, 1.0f))); /* target*p + (1-target)*(1-p) */
    Var *log_p_t = q_log(q_add_scalar(p_t, 1e-8f));
    Var *focal_weight = q_pow_scalar(q_sub_scalar(p_t, 1.0f), gamma); /* (1-p_t)^gamma */
    Var *loss = q_mul_scalar(q_mul(focal_weight, log_p_t), -alpha);
    /* S120（审计 D5 + 实测确认）：C83 那轮改了 8 处、focal 这处漏了 ——
     *   复合字面量长度 < naxes ⇒ ndim>=3 时越界读栈槽，再把垃圾当轴号交给 q_mean。 */
    return q_mean_all(loss);
}
/* Dice loss: 1 - 2*|X∩Y| / (|X|+|Y|+smooth) */
Var *q_dice_loss(Var *pred, Var *target, float smooth) {
    Var *inter = q_sum(q_mul(pred, target), (int[1]){0}, 1);
    Var *sum_p = q_sum(pred, (int[1]){0}, 1);
    Var *sum_t = q_sum(target, (int[1]){0}, 1);
    Var *dice = q_div(q_add_scalar(q_mul_scalar(inter, 2.0f), smooth),
                      q_add_scalar(q_add(sum_p, sum_t), smooth));
    return q_sub_scalar(dice, 1.0f); /* 1 - dice，取负训练 */
}
/* Triplet loss: max(0, ||a-p||² - ||a-n||² + margin) */
Var *q_triplet_loss(Var *anchor, Var *positive, Var *negative, float margin) {
    Var *dp = q_sum(q_pow_scalar(q_sub(anchor, positive), 2.0f), (int[1]){1}, 1);
    Var *dn = q_sum(q_pow_scalar(q_sub(anchor, negative), 2.0f), (int[1]){1}, 1);
    Var *loss = q_relu(q_add_scalar(q_sub(dp, dn), margin));
    return q_mean(loss, (int[1]){0}, 1);
}
/* Contrastive loss: y*||x1-x2||² + (1-y)*max(0, margin-||x1-x2||)² */
Var *q_contrastive_loss(Var *x1, Var *x2, Var *label, float margin) {
    Var *dist = q_sqrt(q_add_scalar(q_sum(q_pow_scalar(q_sub(x1, x2), 2.0f), (int[1]){1}, 1), 1e-8f));
    Var *loss_pos = q_mul(label, q_pow_scalar(dist, 2.0f));
    Var *loss_neg = q_mul(q_sub_scalar(label, 1.0f), q_pow_scalar(q_relu(q_sub_scalar(dist, -margin)), 2.0f));
    return q_mean(q_add(loss_pos, loss_neg), (int[1]){0}, 1);
}
/* KL divergence: KL(P||Q) = sum(P * (log(P) - log(Q)))，log_p = log(P) */
Var *q_kl_divergence(Var *log_p, Var *q) {
    Var *p = q_exp(log_p);
    Var *log_q = q_log(q_add_scalar(q, 1e-8f));
    Var *kl = q_sum(q_mul(p, q_sub(log_p, log_q)), (int[1]){log_p->data->ndim - 1}, 1);
    return q_mean(kl, (int[1]){0}, 1);
}
/* Cosine similarity loss: 1 - cosine(x,y) */
Var *q_cosine_similarity_loss(Var *x, Var *y) {
    Var *dot = q_sum(q_mul(x, y), (int[1]){x->data->ndim - 1}, 1);
    Var *nx = q_sqrt(q_add_scalar(q_sum(q_pow_scalar(x, 2.0f), (int[1]){x->data->ndim - 1}, 1), 1e-8f));
    Var *ny = q_sqrt(q_add_scalar(q_sum(q_pow_scalar(y, 2.0f), (int[1]){y->data->ndim - 1}, 1), 1e-8f));
    Var *cos = q_div(dot, q_add_scalar(q_mul(nx, ny), 1e-8f));
    return q_sub_scalar(q_mean(cos, (int[1]){0}, 1), 1.0f); /* 1 - cos */
}
/* Label smoothing cross entropy */
Var *q_label_smoothing_ce(Var *logits, Var *target, float smoothing) {
    int C = logits->data->shape[logits->data->ndim - 1];
    Var *ones = q_add_scalar(q_mul_scalar(logits, 0.0f), 1.0f);
    Var *smooth_target = q_add(q_mul_scalar(target, 1.0f - smoothing),
                               q_mul_scalar(ones, smoothing / C));
    return q_ce_logits(logits, smooth_target, logits->data->ndim - 1);
}
/* Margin ranking loss: max(0, -y*(x1-x2) + margin)，y=1 表示 x1>x2 */
Var *q_margin_ranking_loss(Var *x1, Var *x2, Var *y, float margin) {
    Var *diff = q_sub(x1, x2);
    Var *loss = q_relu(q_add_scalar(q_mul(q_neg(y), diff), margin));
    return q_mean(loss, (int[1]){0}, 1);
}
