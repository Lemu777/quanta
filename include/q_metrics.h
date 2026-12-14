#ifndef Q_METRICS_H
#define Q_METRICS_H
/* ============================================================================
 * q_metrics.h — 评估指标（不可微，用于模型评估）
 * 覆盖：分类/回归/排序/金融 各类指标，纯 C 零依赖
 * ========================================================================== */
#include <stddef.h>

/* ---- 分类指标 ---- */
float metric_accuracy(const float *pred, const float *target, int n, float threshold);
float metric_precision(const float *pred, const float *target, int n, float threshold);
float metric_recall(const float *pred, const float *target, int n, float threshold);
float metric_f1(const float *pred, const float *target, int n, float threshold);
float metric_auc(const float *pred, const float *target, int n);  /* AUC（梯形近似） */
void  metric_confusion_matrix(const float *pred, const float *target, int n,
                              float threshold, int *tp, int *fp, int *tn, int *fn);

/* ---- 回归指标 ---- */
float metric_mse(const float *pred, const float *target, int n);
float metric_rmse(const float *pred, const float *target, int n);
float metric_mae(const float *pred, const float *target, int n);
float metric_r2(const float *pred, const float *target, int n);
float metric_mape(const float *pred, const float *target, int n);  /* 平均绝对百分比误差 */

/* ---- 排序指标（选股/推荐） ---- */
float metric_rank_ic(const float *pred, const float *target, int n);  /* Spearman 秩相关 */
float metric_pearson_ic(const float *pred, const float *target, int n); /* Pearson 相关 */
float metric_topk_hit(const float *pred, const float *target, int n, int k); /* Top-K 命中率 */
float metric_topk_return(const float *pred, const float *returns, int n, int k); /* Top-K 平均收益 */

/* ---- 金融绩效指标 ---- */
float metric_cagr(float *equity, int T, float ann_factor);  /* 复合年化增长率 */
float metric_volatility(float *returns, int T, float ann_factor); /* 年化波动率 */
float metric_sharpe_ratio(float *returns, int T, float rf, float ann_factor); /* 夏普比率 */
float metric_sortino_ratio(float *returns, int T, float rf, float ann_factor); /* Sortino */
float metric_max_drawdown(float *equity, int T, int *dd_start, int *dd_end); /* 最大回撤 */
float metric_calmar_ratio(float *equity, int T, float ann_factor); /* Calmar */
float metric_win_rate(float *returns, int T);  /* 胜率 */
float metric_profit_factor(float *returns, int T); /* 盈亏比 */
float metric_ulcer_index(float *equity, int T);  /* Ulcer 指数 */

#endif
