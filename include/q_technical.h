#ifndef Q_TECHNICAL_H
#define Q_TECHNICAL_H
/* ============================================================================
 * q_technical.h — 金融技术指标（纯 C，可微/不可微混合）
 * 覆盖：趋势/动量/波动率/成交量/统计 五大类，支持单资产和横截面批量
 * ========================================================================== */
#include <stddef.h>

/* 输入契约（v8 H13）：period/窗口参数必须 ≥1。tech_sma 已按契约拒绝非法参数
 * 并清零输出（可辨识）；其余函数在收紧前仍可能对 period=0 产出 NaN——[F11] 在册。 */

/* ---- 趋势指标 ---- */
/* 约定（v8 H5 补文档——此前只给名字不给口径，参照实现对不上是必然）：
 *   - 所有滚动指标在 i < period 时以「已有样本的部分窗口」计算（warmup 收缩，不出 NaN）；
 *   - tech_roc 返回**百分数** 100·(p_t/p_{t-k}-1)（TA-Lib 同款），
 *     tech_momentum 返回绝对增量 p_t - p_{t-k}；
 *   - tech_ema 以首元素 price[0] 为种子（非 SMA 预热）。                                        */
void tech_sma(const float *price, int n, int period, float *out);        /* 简单移动平均（部分窗 warmup） */
void tech_ema(const float *price, int n, int period, float *out);        /* 指数移动平均 */
void tech_wma(const float *price, int n, int period, float *out);        /* 加权移动平均 */
void tech_macd(const float *price, int n, int fast, int slow, int signal,
               float *macd_line, float *signal_line, float *histogram); /* MACD */
void tech_bollinger(const float *price, int n, int period, float k,
                    float *upper, float *middle, float *lower);         /* 布林带 */
void tech_hma(const float *price, int n, int period, float *out);        /* Hull 移动平均 */
void tech_trix(const float *price, int n, int period, float *out);       /* TRIX 三重平滑 */

/* ---- 动量指标 ---- */
void tech_rsi(const float *price, int n, int period, float *out);        /* RSI 相对强弱 */
void tech_stochastic(const float *high, const float *low, const float *close,
                     int n, int k_period, int d_period,
                     float *k_line, float *d_line);                     /* 随机指标 KDJ */
void tech_adx(const float *high, const float *low, const float *close,
              int n, int period, float *out);                            /* ADX 平均趋向 */
void tech_cci(const float *high, const float *low, const float *close,
              int n, int period, float *out);                            /* CCI 顺势指标 */
void tech_williams_r(const float *high, const float *low, const float *close,
                     int n, int period, float *out);                     /* 威廉指标 %R */
void tech_roc(const float *price, int n, int period, float *out);        /* 变动率 ROC（百分数，见文首约定） */
void tech_momentum(const float *price, int n, int period, float *out);   /* 动量 */
void tech_ppo(const float *price, int n, int fast, int slow, int signal,
              float *ppo_line, float *signal_line);                      /* 百分比价格震荡 */

/* ---- 波动率指标 ---- */
void tech_atr(const float *high, const float *low, const float *close,
              int n, int period, float *out);                            /* ATR 真实波幅 */
void tech_volatility(const float *price, int n, int period, float *out); /* 滚动波动率 */
void tech_keltner(const float *high, const float *low, const float *close,
                  int n, int period, float mult,
                  float *upper, float *middle, float *lower);           /* 肯特纳通道 */
void tech_donchian(const float *high, const float *low, int n, int period,
                   float *upper, float *lower);                          /* 唐奇安通道 */

/* ---- 成交量指标 ---- */
void tech_obv(const float *close, const float *volume, int n, float *out); /* OBV 能量潮 */
void tech_vwap(const float *high, const float *low, const float *close,
               const float *volume, int n, float *out);                  /* VWAP 成交量加权均价 */
void tech_mfi(const float *high, const float *low, const float *close,
              const float *volume, int n, int period, float *out);       /* MFI 资金流量 */
void tech_cmf(const float *high, const float *low, const float *close,
              const float *volume, int n, int period, float *out);       /* CMF 资金流 */
void tech_force_index(const float *close, const float *volume, int n, int period, float *out); /* 强力指数 */

/* ---- 统计/其他 ---- */
void tech_zscore(const float *x, int n, int period, float *out);         /* 滚动 Z-Score */
void tech_correlation(const float *x, const float *y, int n, int period, float *out); /* 滚动相关 */
void tech_beta(const float *asset_ret, const float *market_ret, int n, int period, float *out); /* 滚动 Beta */
void tech_drawdown_series(const float *equity, int n, float *out);       /* 回撤序列 */
void tech_rolling_max(const float *x, int n, int period, float *out);    /* 滚动最大值 */
void tech_rolling_min(const float *x, int n, int period, float *out);    /* 滚动最小值 */
void tech_rolling_std(const float *x, int n, int period, float *out);    /* 滚动标准差 */
void tech_rolling_sum(const float *x, int n, int period, float *out);    /* 滚动求和 */

/* ---- 批量计算函数（多资产）----
 * 输入：prices [n_assets, n_days] 行主序；输出同形状。
 * 全部严格因果，OpenMP 并行资产维度。 */
void ta_sma_batch(const float *prices, int n_assets, int n_days, int period, float *out);
void ta_ema_batch(const float *prices, int n_assets, int n_days, int period, float *out);
void ta_rsi_batch(const float *prices, int n_assets, int n_days, int period, float *out);
void ta_macd_batch(const float *prices, int n_assets, int n_days,
                   int fast, int slow, int signal,
                   float *macd_line, float *signal_line, float *histogram);
void ta_bollinger_batch(const float *prices, int n_assets, int n_days, int period, float k,
                        float *upper, float *middle, float *lower);
void ta_atr_batch(const float *high, const float *low, const float *close,
                  int n_assets, int n_days, int period, float *out);

#endif
