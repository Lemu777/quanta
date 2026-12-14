#include "q_quant.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ============================================================
 * 特征工程：严格因果（只用 t 及以前），预热期填 0
 * ============================================================ */

int quant_feature_dim(int A) { return (A > 1) ? 7 : 6; }

void quant_log_returns(const float *price, int T, float *out) {
    if (T <= 0) return;
    out[0] = 0.0f;
    for (int t = 1; t < T; t++) {
        float p0 = price[t - 1], p1 = price[t];
        out[t] = (p0 > 0.0f && p1 > 0.0f) ? logf(p1 / p0) : 0.0f;
    }
}

int quant_features(const float *price, int T, int A, float *feat) {
    /* v8 修复（自研发现 F2）：
     *   头文件承诺 price 为 [T*A] 行主序（多资产），旧实现却按 price + a*T 读取
     *   = [A,T] 资产主序 —— 对 A>1 是**混叠序列**；且各资产的 f0..f5 用 `=` 写入
     *   同一行，前面资产被后面资产覆盖，等价于「只输出最后一个资产的特征」。
     *   现按声明的 [T,A] 逐资产抽取列序列，算完聚合：
     *     f0..f5 = 各资产同位特征的截面均值（可单资产退化 = 精确值）
     *     f6     = 同 t 截面 log-return z-score（多资产才有意义）
     *   注：输出是每时刻一行的共享特征。需要逐资产特征矩阵的场景，请对每列
     *   单独调用（A=1），或使用组合回测引擎的多资产输入。 */
    if (T <= 0 || A <= 0) return quant_feature_dim(A > 0 ? A : 1);
    int F = quant_feature_dim(A);
    const int W = 20;   /* 滚动窗口 */
    const int K = 5;    /* 动量周期 */
    const size_t TSA = (size_t)T * (size_t)A;

    for (int t = 0; t < T; t++)
        for (int f = 0; f < F; f++) feat[(size_t)t * F + f] = 0.0f;

    /* 逐资产列抽取（行主序 [T,A]：col(t) = price[t*A + a]） */
    float *P   = (float *)malloc(sizeof(float) * (size_t)T);       /* 当前资产价格列 */
    float *lr  = (float *)calloc(1, sizeof(float) * (size_t)T);
    float *ema12 = (float *)calloc(1, sizeof(float) * (size_t)T);
    float *ema26 = (float *)calloc(1, sizeof(float) * (size_t)T);
    float *macd  = (float *)calloc(1, sizeof(float) * (size_t)T);
    float *sig   = (float *)calloc(1, sizeof(float) * (size_t)T);
    float *acc   = (float *)calloc(1, sizeof(float) * (size_t)T * 6); /* f0..f5 累加 */
    /* 截面通道需要每资产每 t 的 log-return；存 A*T（T 行主序） */
    float *lra   = (float *)calloc(1, sizeof(float) * TSA);

    const float a12 = 2.0f / (12.0f + 1.0f), a26 = 2.0f / (26.0f + 1.0f), a9 = 2.0f / (9.0f + 1.0f);
    for (int a = 0; a < A; a++) {
        for (int t = 0; t < T; t++) P[t] = price[(size_t)t * A + a];
        quant_log_returns(P, T, lr);
        for (long t = 0; t < T; t++) lra[(size_t)t * A + a] = lr[t];

        for (int t = 0; t < T; t++) {
            if (t == 0) { ema12[t] = P[t]; ema26[t] = P[t]; }
            else { ema12[t] = a12 * P[t] + (1 - a12) * ema12[t - 1];
                   ema26[t] = a26 * P[t] + (1 - a26) * ema26[t - 1]; }
        }
        for (int t = 0; t < T; t++) macd[t] = ema12[t] - ema26[t];
        for (int t = 0; t < T; t++) {
            if (t == 0) sig[t] = macd[t];
            else sig[t] = a9 * macd[t] + (1 - a9) * sig[t - 1];
        }

        for (int t = 0; t < T; t++) {
            float *row = acc + (size_t)t * 6;
            /* f0: 对数收益 */
            row[0] += lr[t];
            /* f1/f2: log-ret 滚动 z-score / 滚动波动率 */
            if (t >= W - 1) {
                float m = 0; for (int i = t - W + 1; i <= t; i++) m += lr[i]; m /= W;
                float v = 0; for (int i = t - W + 1; i <= t; i++) { float d = lr[i] - m; v += d * d; } v /= W;
                row[1] += (v > 1e-12f) ? (lr[t] - m) / sqrtf(v) : 0.0f;
                row[2] += sqrtf(v);
            }
            /* f3: RSI */
            if (t >= W) {
                float up = 0, dn = 0;
                for (int i = t - W + 1; i <= t; i++) { if (lr[i] > 0) up += lr[i]; else dn -= lr[i]; }
                float rs = (dn > 1e-12f) ? up / dn : 1e6f;
                row[3] += 1.0f - 1.0f / (1.0f + rs);
            }
            /* f4: MACD 动量 */
            if (t > 0) row[4] += (P[t] > 1e-9f) ? (macd[t] - sig[t]) / P[t] : 0.0f;
            /* f5: K 周期动量 */
            if (t >= K) row[5] += (P[t - K] > 0) ? P[t] / P[t - K] - 1.0f : 0.0f;
        }
    }
    for (int t = 0; t < T; t++) {
        for (int f = 0; f < 6 && f < F; f++) feat[(size_t)t * F + f] = acc[(size_t)t * 6 + f] / (float)A;
    }
    /* f6: 截面 z-score（同 t 跨资产 log-return） */
    if (A > 1 && F > 6) {
        for (int t = 0; t < T; t++) {
            float m = 0; for (int a = 0; a < A; a++) m += lra[(size_t)t * A + a]; m /= A;
            float v = 0; for (int a = 0; a < A; a++) { float d = lra[(size_t)t * A + a] - m; v += d * d; } v /= A;
            float sd = sqrtf(v);
            /* 输出为共享通道：取末资产截面偏离是任意选择；改用「首资产」偏离并文档化 */
            feat[(size_t)t * F + 6] = (sd > 1e-12f) ? (lra[(size_t)t * A + 0] - m) / sd : 0.0f;
        }
    }
    free(P); free(lr); free(ema12); free(ema26); free(macd); free(sig); free(acc); free(lra);
    return F;
}

/* ============================================================
 * walk-forward 切分
 * ============================================================ */
int walk_forward_splits(int N, int train_len, int test_len, int step, WFold *out, int max_folds) {
    if (train_len <= 0 || test_len <= 0 || N < train_len + test_len) return 0;
    if (step <= 0) step = test_len;     /* 默认紧贴前进 */
    int n = 0, s = 0;
    while (s + train_len + test_len <= N && n < max_folds) {
        out[n].tr_start = s;
        out[n].tr_end   = s + train_len;
        out[n].te_start = s + train_len;
        out[n].te_end   = s + train_len + test_len;
        n++;
        s += step;
    }
    return n;
}

/* ============================================================
 * 含成本回测
 * ============================================================ */
static float ema_mean(const float *x, int T) {
    float m = 0; for (int i = 0; i < T; i++) m += x[i]; return T ? m / T : 0;
}
static float ema_std(const float *x, int T, float mean) {
    if (T < 2) return 0;
    float v = 0; for (int i = 0; i < T; i++) { float d = x[i] - mean; v += d * d; } return sqrtf(v / (T - 1));
}

float metric_sharpe(const float *ret, int T, float ann_factor) {
    if (T < 2) return 0;
    float m = ema_mean(ret + 1, T - 1);          /* ret[0] 视为 0（期初） */
    float s = ema_std(ret + 1, T - 1, m);
    float sh = (s > 1e-12f) ? m / s : 0;
    if (ann_factor > 0) sh *= sqrtf(ann_factor);
    return sh;
}

BacktestResult backtest(const float *price, const float *signal, int T, BacktestCfg cfg, float ann_factor) {
    BacktestResult r;
    memset(&r, 0, sizeof(r));
    if (T <= 1) return r;
    r.T = T;
    r.equity = (float *)calloc(1, sizeof(float) * T);
    r.ret    = (float *)calloc(1, sizeof(float) * T);
    r.equity[0] = 1.0f; r.ret[0] = 0.0f;
    int lag = cfg.lag < 1 ? 1 : cfg.lag;
    float prev_pos = 0.0f, pos = 0.0f;
    float cost_rate = cfg.fee + cfg.slippage;
    r.n_trades = 0;
    float run_max = 1.0f, maxdd = 0.0f;
    int trades = 0;
    for (int t = 1; t < T; t++) {
        /* 仓位：用 t-lag 时刻信号（严格滞后，杜绝未来函数） */
        pos = (t - lag >= 0) ? signal[t - lag] : 0.0f;
        if (pos > 1.0f) pos = 1.0f;
        if (pos < -1.0f) pos = -1.0f;
        float p0 = price[t - 1], p1 = price[t];
        float ret_raw = (p0 > 0) ? (p1 - p0) / p0 : 0.0f;
        float strat = pos * ret_raw;                 /* 策略毛收益 */
        float tc = (fabsf(pos - prev_pos) * cost_rate);  /* 换手成本 */
        float net = strat - tc;
        if (fabsf(pos - prev_pos) > 1e-6f) trades++;
        r.ret[t] = net;
        r.equity[t] = r.equity[t - 1] * (1.0f + net);
        if (r.equity[t] > run_max) run_max = r.equity[t];
        float dd = (run_max > 0) ? (run_max - r.equity[t]) / run_max : 0;
        if (dd > maxdd) maxdd = dd;
        prev_pos = pos;
    }
    r.n_trades = trades;
    r.total_return = r.equity[T - 1] / r.equity[0] - 1.0f;
    float m = ema_mean(r.ret + 1, T - 1);
    float s = ema_std(r.ret + 1, T - 1, m);
    r.sharpe = (s > 1e-12f) ? m / s : 0;
    /* Sortino：下行标准差 */
    float dsum = 0, dcount = 0;
    for (int t = 1; t < T; t++) if (r.ret[t] < 0) { dsum += r.ret[t] * r.ret[t]; dcount++; }
    float dstd = (dcount > 0) ? sqrtf(dsum / dcount) : 0;
    r.sortino = (dstd > 1e-12f) ? m / dstd : 0;
    if (ann_factor > 0) { r.sharpe *= sqrtf(ann_factor); r.sortino *= sqrtf(ann_factor); }
    r.maxdd = maxdd;
    r.ann_return = (ann_factor > 0 && T > 1) ? (float)pow((double)r.equity[T - 1], (double)ann_factor / (T - 1)) - 1.0f : r.total_return;
    return r;
}

void backtest_free(BacktestResult *r) {
    if (!r) return;
    free(r->equity); free(r->ret);
    r->equity = NULL; r->ret = NULL; r->T = 0;
}

/* ============================================================
 * 更多业绩指标工具函数
 * ============================================================ */

float bt_metric_sortino(const float *ret, int T, float ann_factor, float mar) {
    if (T < 2) return 0;
    float m = 0;
    for (int i = 1; i < T; i++) m += ret[i];
    m /= (T - 1);
    float dsum = 0, dcount = 0;
    for (int i = 1; i < T; i++) {
        float excess = ret[i] - mar;
        if (excess < 0) { dsum += excess * excess; dcount++; }
    }
    float dstd = (dcount > 0) ? sqrtf(dsum / dcount) : 0;
    float sortino = (dstd > 1e-12f) ? (m - mar) / dstd : 0;
    if (ann_factor > 0) sortino *= sqrtf(ann_factor);
    return sortino;
}

float bt_metric_max_drawdown(const float *equity, int T, int *start_idx, int *end_idx) {
    if (T < 1) return 0;
    float peak = equity[0];
    int peak_idx = 0;
    float maxdd = 0;
    int dd_start = 0, dd_end = 0;
    for (int t = 1; t < T; t++) {
        if (equity[t] > peak) {
            peak = equity[t];
            peak_idx = t;
        }
        float dd = (peak > 0) ? (peak - equity[t]) / peak : 0;
        if (dd > maxdd) {
            maxdd = dd;
            dd_start = peak_idx;
            dd_end = t;
        }
    }
    if (start_idx) *start_idx = dd_start;
    if (end_idx) *end_idx = dd_end;
    return maxdd;
}

float bt_metric_win_rate(const float *ret, int T) {
    if (T < 2) return 0;
    int wins = 0, total = 0;
    for (int i = 1; i < T; i++) {
        total++;
        if (ret[i] > 0) wins++;
    }
    return total > 0 ? (float)wins / total : 0;
}

float bt_metric_profit_loss_ratio(const float *ret, int T) {
    if (T < 2) return 0;
    float sum_win = 0, sum_loss = 0;
    int n_win = 0, n_loss = 0;
    for (int i = 1; i < T; i++) {
        if (ret[i] > 0) { sum_win += ret[i]; n_win++; }
        else if (ret[i] < 0) { sum_loss += -ret[i]; n_loss++; }
    }
    float avg_win = n_win > 0 ? sum_win / n_win : 0;
    float avg_loss = n_loss > 0 ? sum_loss / n_loss : 0;
    return avg_loss > 1e-12f ? avg_win / avg_loss : (avg_win > 0 ? 1e6f : 0);
}

float bt_metric_calmar(float ann_return, float maxdd) {
    if (maxdd < 1e-12f) return ann_return > 0 ? 1e6f : 0;
    return ann_return / maxdd;
}

/* ============================================================
 * 多资产组合回测引擎
 * 严格因果：t 时刻信号用于 t+1 成交
 * prices: [n_assets, n_days] 行主序
 * signals: [n_assets, n_days] 行主序
 * ============================================================ */
PortfolioBacktestResult portfolio_backtest(const float *prices, const float *signals,
                                           int n_assets, int n_days,
                                           PortfolioBacktestCfg cfg, float ann_factor) {
    PortfolioBacktestResult r;
    memset(&r, 0, sizeof(r));
    if (n_assets < 1 || n_days < 2) return r;
    r.n_assets = n_assets;
    r.n_days = n_days;

    /* 分配内存 */
    r.equity   = (float *)calloc(n_days, sizeof(float));
    r.ret      = (float *)calloc(n_days, sizeof(float));
    r.holdings = (float *)calloc((size_t)n_assets * n_days, sizeof(float));
    r.turnover = (float *)calloc(n_days, sizeof(float));
    r.asset_ret = (float *)calloc((size_t)n_assets * n_days, sizeof(float));
    r.equity[0] = 1.0f;

    int lag = cfg.lag < 1 ? 1 : cfg.lag;
    float cost_rate = cfg.fee + cfg.slippage;

    /* 预计算各资产日收益率 */
    for (int a = 0; a < n_assets; a++) {
        r.asset_ret[a * n_days + 0] = 0.0f;
        for (int t = 1; t < n_days; t++) {
            float p0 = prices[a * n_days + t - 1];
            float p1 = prices[a * n_days + t];
            r.asset_ret[a * n_days + t] = (p0 > 1e-12f) ? (p1 - p0) / p0 : 0.0f;
        }
    }

    /* 主回测循环 */
    float *prev_weights = (float *)calloc(n_assets, sizeof(float));
    float *target_weights = (float *)calloc(n_assets, sizeof(float));
    float *actual_ret = (float *)calloc(n_assets, sizeof(float));

    for (int t = 1; t < n_days; t++) {
        /* 获取目标权重（滞后 lag 步的信号，严格因果） */
        for (int a = 0; a < n_assets; a++) {
            if (t - lag >= 0) {
                target_weights[a] = signals[a * n_days + (t - lag)];
            } else {
                target_weights[a] = 0.0f;
            }
            /* 仅做多约束 */
            if (cfg.long_only && target_weights[a] < 0) target_weights[a] = 0.0f;
        }

        /* 涨跌停限制：如果某资产涨停（收益 >= price_limit）则无法买入，
         * 如果跌停（收益 <= -price_limit）则无法卖出 */
        if (cfg.price_limit > 0) {
            for (int a = 0; a < n_assets; a++) {
                float ar = r.asset_ret[a * n_days + t];
                if (ar >= cfg.price_limit) {
                    /* 涨停：不能加仓，只能减仓或持有 */
                    if (target_weights[a] > prev_weights[a])
                        target_weights[a] = prev_weights[a];
                } else if (ar <= -cfg.price_limit) {
                    /* 跌停：不能减仓，只能加仓或持有 */
                    if (target_weights[a] < prev_weights[a])
                        target_weights[a] = prev_weights[a];
                }
            }
        }

        /* 计算换手率（按权重变化绝对值之和） */
        float todays_turnover = 0;
        for (int a = 0; a < n_assets; a++) {
            todays_turnover += fabsf(target_weights[a] - prev_weights[a]);
        }
        r.turnover[t] = todays_turnover;

        /* 各资产实际收益 = 权重 * 资产收益 */
        float gross_ret = 0;
        for (int a = 0; a < n_assets; a++) {
            actual_ret[a] = target_weights[a] * r.asset_ret[a * n_days + t];
            gross_ret += actual_ret[a];
        }

        /* 交易成本 = 换手率 * 成本率（按交易额） */
        float tc = todays_turnover * cost_rate;
        float net_ret = gross_ret - tc;

        r.ret[t] = net_ret;
        r.equity[t] = r.equity[t - 1] * (1.0f + net_ret);

        /* 记录持仓 */
        for (int a = 0; a < n_assets; a++) {
            r.holdings[a * n_days + t] = target_weights[a];
        }

        /* 更新前一期权重（注意：权重随价格变化会漂移，这里做近似处理
         * ——假设权重按日再平衡到目标值，这是业界标准简化） */
        memcpy(prev_weights, target_weights, n_assets * sizeof(float));
    }

    /* ---- 计算业绩指标 ---- */
    r.total_return = r.equity[n_days - 1] - 1.0f;

    /* 年化收益 */
    if (ann_factor > 0 && n_days > 1) {
        r.ann_return = (float)pow((double)r.equity[n_days - 1],
                                  (double)ann_factor / (n_days - 1)) - 1.0f;
    } else {
        r.ann_return = r.total_return;
    }

    /* 波动率（年化） */
    float m = 0;
    for (int t = 1; t < n_days; t++) m += r.ret[t];
    m /= (n_days - 1);
    float var = 0;
    for (int t = 1; t < n_days; t++) {
        float d = r.ret[t] - m;
        var += d * d;
    }
    var /= (n_days - 2 > 0 ? n_days - 2 : 1);  /* 无偏估计 */
    r.volatility = sqrtf(var);
    if (ann_factor > 0) r.volatility *= sqrtf(ann_factor);

    /* Sharpe */
    float vol_daily = sqrtf(var);
    r.sharpe = (vol_daily > 1e-12f) ? m / vol_daily : 0;
    if (ann_factor > 0) r.sharpe *= sqrtf(ann_factor);

    /* Sortino（mar=0） */
    r.sortino = bt_metric_sortino(r.ret, n_days, ann_factor, 0.0f);

    /* 最大回撤 */
    r.maxdd = bt_metric_max_drawdown(r.equity, n_days, &r.maxdd_start, &r.maxdd_end);
    r.maxdd_duration = r.maxdd_end - r.maxdd_start;

    /* Calmar */
    r.calmar = bt_metric_calmar(r.ann_return, r.maxdd);

    /* 胜率 */
    r.win_rate = bt_metric_win_rate(r.ret, n_days);

    /* 盈亏比 */
    r.profit_loss_ratio = bt_metric_profit_loss_ratio(r.ret, n_days);

    /* 换手率 */
    r.total_turnover = 0;
    for (int t = 1; t < n_days; t++) r.total_turnover += r.turnover[t];
    r.avg_daily_turnover = (n_days > 1) ? r.total_turnover / (n_days - 1) : 0;

    free(prev_weights); free(target_weights); free(actual_ret);
    return r;
}

void portfolio_backtest_free(PortfolioBacktestResult *r) {
    if (!r) return;
    free(r->equity);   r->equity = NULL;
    free(r->ret);      r->ret = NULL;
    free(r->holdings); r->holdings = NULL;
    free(r->turnover); r->turnover = NULL;
    free(r->asset_ret); r->asset_ret = NULL;
    r->n_assets = 0; r->n_days = 0;
}
