#ifndef Q_LOSS_H
#define Q_LOSS_H

#include "q_autograd.h"

/* 可微损失：全部返回标量 Var，便于接入 autograd 做端到端训练。
 * 约定：降维取 batch 均值（q_mean），pred/target 形状需可广播。 */

/* 命名损失种类（供 Trainer / Python ctypes 以整数选择，避免函数指针） */
typedef enum {
    QLOSS_MSE, QLOSS_MAE, QLOSS_BCE, QLOSS_CE,
    QLOSS_HUBER, QLOSS_QUANTILE, QLOSS_LOGCOSH, QLOSS_SHARPE
} QLossKind;

Var *q_mse(Var *pred, Var *target);                 /* 均方误差 */
Var *q_mae(Var *pred, Var *target);                 /* 平均绝对误差 */
Var *q_bce_logits(Var *pred, Var *target);          /* 二分类（sigmoid 稳定） */
Var *q_ce_logits(Var *logits, Var *target, int dim);/* 多分类，target 为 one-hot/soft */
Var *q_huber_loss(Var *pred, Var *target, float delta); /* Huber（稳健回归） */
Var *q_quantile_loss(Var *pred, Var *target, float tau); /* 分位数（pinball）回归 */
Var *q_log_cosh(Var *pred, Var *target);            /* log-cosh（平滑稳健回归） */
Var *q_sharpe(Var *returns);                        /* 可微夏普比率（越大越好，训练取 neg） */
/* R136-R145: 金融风险指标损失函数族 */
Var *q_sortino(Var *returns, float mar);            /* Sortino 比率（mean(r-mar)/下行偏差） */
Var *q_calmar(Var *returns, float ann_factor);      /* Calmar 比率（年化收益/最大回撤） */
Var *q_information_ratio(Var *returns, Var *benchmark); /* 信息比率（超额收益/跟踪误差） */
Var *q_volatility(Var *returns);                    /* 波动率（std） */
Var *q_downside_deviation(Var *returns, float mar); /* 下行偏差（只考虑低于 mar 的收益） */
Var *q_tracking_error(Var *returns, Var *benchmark);/* 跟踪误差（主动收益的 std） */
Var *q_beta(Var *returns, Var *benchmark);          /* 组合 beta = cov(r,b)/var(b) */
Var *q_alpha(Var *returns, Var *benchmark, float rf); /* Jensen alpha */
Var *q_max_drawdown_loss(Var *returns);             /* 最大回撤损失（可微近似，越小越好） */
Var *q_hit_ratio(Var *pred, Var *target);           /* 命中率（可微近似，sigmoid 软计数） */
/* R191-R200: 更多损失函数 */
Var *q_focal_loss(Var *logits, Var *target, float gamma, float alpha);  /* Focal loss（类别不平衡） */
Var *q_dice_loss(Var *pred, Var *target, float smooth);                /* Dice loss（分割/重叠） */
Var *q_triplet_loss(Var *anchor, Var *positive, Var *negative, float margin); /* Triplet loss */
Var *q_contrastive_loss(Var *x1, Var *x2, Var *label, float margin);  /* Contrastive loss */
Var *q_kl_divergence(Var *log_p, Var *q);                             /* KL(P||Q)，log_p=log(P) */
Var *q_cosine_similarity_loss(Var *x, Var *y);                         /* 1 - cosine(x,y) */
Var *q_label_smoothing_ce(Var *logits, Var *target, float smoothing);  /* 标签平滑交叉熵 */
Var *q_margin_ranking_loss(Var *x1, Var *x2, Var *y, float margin);    /* Margin ranking loss */

#endif
