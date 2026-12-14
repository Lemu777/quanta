#ifndef Q_QUANT_H
#define Q_QUANT_H

#include <stddef.h>

/* ============================================================
 * 量化特优模块（Quanta 的核心卖点）
 *  - 严格因果特征：所有特征只用「当前及过去」数据，绝不引入未来函数（无泄漏）。
 *  - walk-forward 切分：滚动训练/测试窗口，杜绝信息穿越。
 *  - 含成本回测：信号滞后成交 + 滑点 + 手续费，回报可复现、可审计。
 *  - 指标：Sharpe / Sortino / MaxDD / 年化收益。
 * 设计原则：纯 C、零依赖、对沙箱 CPU 友好，可直接喂给上层 autograd 模型训练。
 * ============================================================ */

/* ---------- 特征工程（严格因果） ---------- */
/* 输入价格序列 price[T]（单资产）或 price[T*A]（多资产，行主序；price[t*A+a]=t 时刻资产 a）。
 * v8 契约明确：A>1 时输出为共享特征行 —— f0..f5 = 各资产同位特征均值，
 *              f6 = 首资产 log-return 的截面 z-score（均值/标准差跨资产）。
 * 输出特征矩阵 feat[T*F]（行主序，feat[t*F + f]）。
 * 预热期（lookback 不足）一律填 0，保证不泄漏未来。返回特征维数 F。 */
int  quant_features(const float *price, int T, int A, float *feat /* 调用方分配 T*F 空间 */);
int  quant_feature_dim(int A);                       /* 给定资产数返回 F */
void quant_log_returns(const float *price, int T, float *out);  /* out[T]，out[0]=0 */

/* ---------- walk-forward 无泄漏切分 ---------- */
typedef struct { int tr_start, tr_end, te_start, te_end; } WFold;
/* 把 [0,N) 切成若干折：训练窗 train_len，测试窗 test_len，每次前进 step（0=紧贴）。
 * 返回实际折数（不超过 max_folds）。 */
int walk_forward_splits(int N, int train_len, int test_len, int step, WFold *out, int max_folds);

/* ---------- 含成本回测引擎 ---------- */
typedef struct {
    float fee;       /* 单边手续费率，如 0.0005 */
    float slippage;  /* 相对滑点，如 0.0002 */
    int   lag;       /* 信号滞后成交步数（≥1 才严谨：用 t-lag 时刻信号在 t 成交） */
} BacktestCfg;

typedef struct {
    float *equity;   /* 权益曲线 [T]（含初始 1.0） */
    float *ret;      /* 策略逐期收益 [T]（ret[0]=0） */
    int    T;
    float  total_return;   /* equity[T-1]/equity[0] - 1 */
    float  ann_return;     /* 年化收益（按 ann_factor） */
    float  sharpe;         /* 年化 Sharpe */
    float  sortino;        /* 年化 Sortino */
    float  maxdd;          /* 最大回撤（正值的比率，如 0.12 = 12%） */
    int    n_trades;
} BacktestResult;

/* 运行回测：price[T] 为成交价；signal[T] 为模型在每根 K 线「可见信息下」给出的目标仓位
 *（取值建议裁剪到 [-1,1]）。实际成交价用 price，仓位在 signal[t-lag] 决定、t 执行。
 * ann_factor：年化因子（日线用 252，小时线用 252*6.5 等；0 表示不年化，按周期计）。 */
BacktestResult backtest(const float *price, const float *signal, int T,
                        BacktestCfg cfg, float ann_factor);
void backtest_free(BacktestResult *r);

/* 便捷指标：给定收益序列计算 Sharpe（已乘 sqrt(ann)） */
float metric_sharpe(const float *ret, int T, float ann_factor);

/* ---------- 多资产组合回测引擎 ---------- */
/* prices: [n_assets, n_days] 价格矩阵（行主序）
 * signals: [n_assets, n_days] 信号/权重矩阵（行主序，t 时刻已知，t+1 成交）
 * 支持：手续费（按交易额）、滑点、滞后成交、涨跌停限制 */
typedef struct {
    float fee;            /* 单边手续费率，如 0.0005 */
    float slippage;       /* 相对滑点，如 0.0002 */
    int   lag;            /* 信号滞后成交步数（≥1 才严谨：用 t-lag 信号在 t 成交） */
    float price_limit;    /* 涨跌停限制（如 0.1 = 10%），0 表示不限制 */
    int   long_only;      /* 1=仅做多（权重>=0），0=多空均可 */
} PortfolioBacktestCfg;

typedef struct {
    float *equity;          /* 组合净值曲线 [n_days]，初始 1.0 */
    float *ret;             /* 组合逐期收益 [n_days]，ret[0]=0 */
    float *holdings;        /* 各资产持仓变化 [n_assets, n_days]（行主序） */
    float *turnover;        /* 每日换手率 [n_days]，turnover[0]=0 */
    float *asset_ret;       /* 各资产日收益 [n_assets, n_days]（行主序） */
    int    n_assets;
    int    n_days;
    /* ---- 业绩指标 ---- */
    float  total_return;    /* 总收益 */
    float  ann_return;      /* 年化收益 */
    float  volatility;      /* 年化波动率 */
    float  sharpe;          /* 年化 Sharpe */
    float  sortino;         /* 年化 Sortino */
    float  maxdd;           /* 最大回撤（正值比率） */
    int    maxdd_start;     /* 最大回撤起始日 */
    int    maxdd_end;       /* 最大回撤结束日 */
    int    maxdd_duration;  /* 最大回撤持续期（天数） */
    float  calmar;          /* 卡玛比率（年化收益/最大回撤） */
    float  win_rate;        /* 胜率（正收益天数/总天数） */
    float  profit_loss_ratio; /* 盈亏比（平均盈利/平均亏损绝对值） */
    float  total_turnover;  /* 累计换手率 */
    float  avg_daily_turnover; /* 平均日换手率 */
} PortfolioBacktestResult;

/* 运行多资产组合回测。
 * prices: [n_assets, n_days] 价格矩阵
 * signals: [n_assets, n_days] 信号/权重矩阵（t 时刻信号用于 t+1 成交）
 * ann_factor: 年化因子（日线 252，小时线 252*6.5；0=不年化）
 * 返回结果结构体，调用方需用 portfolio_backtest_free 释放。 */
PortfolioBacktestResult portfolio_backtest(const float *prices, const float *signals,
                                           int n_assets, int n_days,
                                           PortfolioBacktestCfg cfg, float ann_factor);
void portfolio_backtest_free(PortfolioBacktestResult *r);

/* 更多业绩指标计算工具 */
float bt_metric_sortino(const float *ret, int T, float ann_factor, float mar);
float bt_metric_max_drawdown(const float *equity, int T, int *start_idx, int *end_idx);
float bt_metric_win_rate(const float *ret, int T);
float bt_metric_profit_loss_ratio(const float *ret, int T);
float bt_metric_calmar(float ann_return, float maxdd);

#endif
