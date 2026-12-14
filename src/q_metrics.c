#include "q_metrics.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ===================== 分类指标 ===================== */
void metric_confusion_matrix(const float *pred, const float *target, int n,
                              float threshold, int *tp, int *fp, int *tn, int *fn) {
    *tp = *fp = *tn = *fn = 0;
    for (int i = 0; i < n; i++) {
        int p = pred[i] >= threshold ? 1 : 0;
        int t = target[i] >= 0.5f ? 1 : 0;
        if (p && t) (*tp)++;
        else if (p && !t) (*fp)++;
        else if (!p && !t) (*tn)++;
        else (*fn)++;
    }
}
float metric_accuracy(const float *pred, const float *target, int n, float threshold) {
    int tp, fp, tn, fn;
    metric_confusion_matrix(pred, target, n, threshold, &tp, &fp, &tn, &fn);
    return (float)(tp + tn) / (n > 0 ? n : 1);
}
float metric_precision(const float *pred, const float *target, int n, float threshold) {
    int tp, fp, tn, fn;
    metric_confusion_matrix(pred, target, n, threshold, &tp, &fp, &tn, &fn);
    return (float)tp / ((tp + fp) > 0 ? (tp + fp) : 1);
}
float metric_recall(const float *pred, const float *target, int n, float threshold) {
    int tp, fp, tn, fn;
    metric_confusion_matrix(pred, target, n, threshold, &tp, &fp, &tn, &fn);
    return (float)tp / ((tp + fn) > 0 ? (tp + fn) : 1);
}
float metric_f1(const float *pred, const float *target, int n, float threshold) {
    float p = metric_precision(pred, target, n, threshold);
    float r = metric_recall(pred, target, n, threshold);
    return (p + r) > 0 ? 2 * p * r / (p + r) : 0;
}
/* AUC: 梯形法近似 ROC 曲线下面积 */
float metric_auc(const float *pred, const float *target, int n) {
    /* 按 pred 降序排列，计算 TPR/FPR */
    int *idx = (int *)malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) idx[i] = i;
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            if (pred[idx[j]] > pred[idx[i]]) { int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    int pos = 0, neg = 0;
    for (int i = 0; i < n; i++) { if (target[i] >= 0.5f) pos++; else neg++; }
    float auc = 0, tp = 0, fp = 0, prev_tp = 0, prev_fp = 0;
    for (int i = 0; i < n; i++) {
        if (target[idx[i]] >= 0.5f) tp++; else fp++;
        if (i == n - 1 || pred[idx[i]] != pred[idx[i+1]]) {
            float fpr1 = prev_fp / (neg > 0 ? neg : 1), fpr2 = fp / (neg > 0 ? neg : 1);
            float tpr1 = prev_tp / (pos > 0 ? pos : 1), tpr2 = tp / (pos > 0 ? pos : 1);
            auc += (fpr2 - fpr1) * (tpr1 + tpr2) / 2;
            prev_tp = tp; prev_fp = fp;
        }
    }
    free(idx);
    return auc;
}

/* ===================== 回归指标 ===================== */
float metric_mse(const float *pred, const float *target, int n) {
    float sum = 0;
    for (int i = 0; i < n; i++) { float d = pred[i] - target[i]; sum += d * d; }
    return sum / (n > 0 ? n : 1);
}
float metric_rmse(const float *pred, const float *target, int n) {
    return sqrtf(metric_mse(pred, target, n));
}
float metric_mae(const float *pred, const float *target, int n) {
    float sum = 0;
    for (int i = 0; i < n; i++) sum += fabsf(pred[i] - target[i]);
    return sum / (n > 0 ? n : 1);
}
float metric_r2(const float *pred, const float *target, int n) {
    float mean = 0;
    for (int i = 0; i < n; i++) mean += target[i];
    mean /= (n > 0 ? n : 1);
    float ss_res = 0, ss_tot = 0;
    for (int i = 0; i < n; i++) {
        float d = pred[i] - target[i]; ss_res += d * d;
        float t = target[i] - mean; ss_tot += t * t;
    }
    return ss_tot > 0 ? 1.0f - ss_res / ss_tot : 0;
}
float metric_mape(const float *pred, const float *target, int n) {
    float sum = 0; int cnt = 0;
    for (int i = 0; i < n; i++) {
        if (fabsf(target[i]) > 1e-8f) { sum += fabsf((pred[i] - target[i]) / target[i]); cnt++; }
    }
    return sum / (cnt > 0 ? cnt : 1) * 100.0f;
}

/* ===================== 排序指标 ===================== */
static void rank_data(const float *x, int n, float *ranks) {
    int *idx = (int *)malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) idx[i] = i;
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            if (x[idx[j]] < x[idx[i]]) { int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    for (int i = 0; i < n; ) {
        int j = i + 1;
        while (j < n && x[idx[j]] == x[idx[i]]) j++;
        float avg = (i + j - 1) / 2.0f + 1;
        for (int k = i; k < j; k++) ranks[idx[k]] = avg;
        i = j;
    }
    free(idx);
}
float metric_rank_ic(const float *pred, const float *target, int n) {
    float *rp = (float *)malloc(n * sizeof(float));
    float *rt = (float *)malloc(n * sizeof(float));
    rank_data(pred, n, rp); rank_data(target, n, rt);
    float mean_p = 0, mean_t = 0;
    for (int i = 0; i < n; i++) { mean_p += rp[i]; mean_t += rt[i]; }
    mean_p /= n; mean_t /= n;
    float num = 0, den_p = 0, den_t = 0;
    for (int i = 0; i < n; i++) {
        num += (rp[i] - mean_p) * (rt[i] - mean_t);
        den_p += (rp[i] - mean_p) * (rp[i] - mean_p);
        den_t += (rt[i] - mean_t) * (rt[i] - mean_t);
    }
    float ic = (den_p > 0 && den_t > 0) ? num / sqrtf(den_p * den_t) : 0;
    free(rp); free(rt);
    return ic;
}
float metric_pearson_ic(const float *pred, const float *target, int n) {
    float mean_p = 0, mean_t = 0;
    for (int i = 0; i < n; i++) { mean_p += pred[i]; mean_t += target[i]; }
    mean_p /= n; mean_t /= n;
    float num = 0, den_p = 0, den_t = 0;
    for (int i = 0; i < n; i++) {
        num += (pred[i] - mean_p) * (target[i] - mean_t);
        den_p += (pred[i] - mean_p) * (pred[i] - mean_p);
        den_t += (target[i] - mean_t) * (target[i] - mean_t);
    }
    return (den_p > 0 && den_t > 0) ? num / sqrtf(den_p * den_t) : 0;
}
float metric_topk_hit(const float *pred, const float *target, int n, int k) {
    int *idx = (int *)malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) idx[i] = i;
    for (int i = 0; i < k && i < n; i++)
        for (int j = i + 1; j < n; j++)
            if (pred[idx[j]] > pred[idx[i]]) { int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    int hit = 0;
    for (int i = 0; i < k && i < n; i++) if (target[idx[i]] >= 0.5f) hit++;
    free(idx);
    return (float)hit / (k > 0 ? k : 1);
}
float metric_topk_return(const float *pred, const float *returns, int n, int k) {
    int *idx = (int *)malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) idx[i] = i;
    for (int i = 0; i < k && i < n; i++)
        for (int j = i + 1; j < n; j++)
            if (pred[idx[j]] > pred[idx[i]]) { int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    float sum = 0;
    for (int i = 0; i < k && i < n; i++) sum += returns[idx[i]];
    free(idx);
    return sum / (k > 0 ? k : 1);
}

/* ===================== 金融绩效指标 ===================== */
float metric_cagr(float *equity, int T, float ann_factor) {
    if (T < 2 || equity[0] <= 0) return 0;
    float years = T / ann_factor;
    return powf(equity[T-1] / equity[0], 1.0f / (years > 0 ? years : 1)) - 1.0f;
}
float metric_volatility(float *returns, int T, float ann_factor) {
    float mean = 0;
    for (int i = 0; i < T; i++) mean += returns[i];
    mean /= T;
    float var = 0;
    for (int i = 0; i < T; i++) { float d = returns[i] - mean; var += d * d; }
    var /= (T > 1 ? T - 1 : 1);
    return sqrtf(var) * sqrtf(ann_factor);
}
float metric_sharpe_ratio(float *returns, int T, float rf, float ann_factor) {
    float mean = 0;
    for (int i = 0; i < T; i++) mean += returns[i];
    mean /= T;
    float std = metric_volatility(returns, T, 1.0f) / sqrtf(ann_factor);
    return std > 0 ? (mean - rf / ann_factor) / std * sqrtf(ann_factor) : 0;
}
float metric_sortino_ratio(float *returns, int T, float rf, float ann_factor) {
    float mean = 0;
    for (int i = 0; i < T; i++) mean += returns[i];
    mean /= T;
    float downside = 0; int cnt = 0;
    for (int i = 0; i < T; i++) {
        if (returns[i] < rf / ann_factor) { float d = returns[i] - rf / ann_factor; downside += d * d; cnt++; }
    }
    float dd = sqrtf(downside / (cnt > 0 ? cnt : 1)) * sqrtf(ann_factor);
    return dd > 0 ? (mean * ann_factor - rf) / dd : 0;
}
float metric_max_drawdown(float *equity, int T, int *dd_start, int *dd_end) {
    float peak = equity[0], maxdd = 0;
    int peak_idx = 0;
    for (int i = 0; i < T; i++) {
        if (equity[i] > peak) { peak = equity[i]; peak_idx = i; }
        float dd = (peak - equity[i]) / peak;
        if (dd > maxdd) { maxdd = dd; if (dd_start) *dd_start = peak_idx; if (dd_end) *dd_end = i; }
    }
    return maxdd;
}
float metric_calmar_ratio(float *equity, int T, float ann_factor) {
    float cagr = metric_cagr(equity, T, ann_factor);
    float mdd = metric_max_drawdown(equity, T, NULL, NULL);
    return mdd > 0 ? cagr / mdd : 0;
}
float metric_win_rate(float *returns, int T) {
    int win = 0;
    for (int i = 0; i < T; i++) if (returns[i] > 0) win++;
    return (float)win / (T > 0 ? T : 1);
}
float metric_profit_factor(float *returns, int T) {
    float gain = 0, loss = 0;
    for (int i = 0; i < T; i++) { if (returns[i] > 0) gain += returns[i]; else loss -= returns[i]; }
    return loss > 0 ? gain / loss : (gain > 0 ? 1e9f : 0);
}
float metric_ulcer_index(float *equity, int T) {
    float peak = equity[0], sum = 0;
    for (int i = 0; i < T; i++) {
        if (equity[i] > peak) peak = equity[i];
        float dd = (peak - equity[i]) / peak * 100;
        sum += dd * dd;
    }
    return sqrtf(sum / (T > 0 ? T : 1));
}
