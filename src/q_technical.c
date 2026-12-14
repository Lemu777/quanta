#include "q_technical.h"
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

/* ===================== 趋势指标 ===================== */
/* ===================== T37（v8.2.2 第三程）：技术指标族的异常政策统一 =====================
 * 旧写法清一色是 `分母 > 0 ? 比值 : 约定常数`。这个条件在**输入含 NaN** 时同样为 false
 * （`NaN > 0` 恒 false！），于是脏数据被洗成一个落在该指标合法值域内的数字：
 *   实测（200 点序列注入 1 个 NaN）RSI/CCI/ADX/rolling_max 的非有限元素数**全为 0**
 *   —— RSI 给 43.75、ZScore 给 0、Beta 给 1、Stoch 给 50，看起来完全正常。
 * 对量化研究这是最坏的一类错：脏数据不报错，反而 produce 出可信指标值。
 * 政策：非有限输入一律传播为 NaN；只有「分母真为 0」才用各指标自己的约定值。 */
static inline int   tnan_(float x) { return x != x; }
static inline float tdiv_(float num, float den, float conv_zero_den) {
    if (tnan_(num) || tnan_(den)) return NAN;         /* NaN 传播 */
    if (den == 0.0f) return conv_zero_den;            /* 除零：沿用各指标约定值 */
    return num / den;
}
static inline float tmax_(float a, float b) {         /* 归约：NaN 优先（与 F9/N88/T06 同族） */
    if (tnan_(a) || tnan_(b)) { return NAN; }
    return a > b ? a : b;
}
static inline float tmin_(float a, float b) {
    if (tnan_(a) || tnan_(b)) { return NAN; }
    return a < b ? a : b;
}
static inline float tclamp100_(float x) {             /* RSI/Stoch/ADX/MFI 有定义域 */
    if (tnan_(x)) return NAN;
    return x < 0.0f ? 0.0f : (x > 100.0f ? 100.0f : x);
}

void tech_sma(const float *price, int n, int period, float *out) {
    /* v8 H13 示范与契约：period<1 为非法参数——清零输出（可辨识），不造 0/0=NaN。
     * 全族统一治理已登记残缺清单 [F11]（其余函数仍是旧行为：NaN）。 */
    if (period < 1 || n < 0 || !price || !out) {
        fprintf(stderr, "quanta[ERROR]: tech_sma 非法参数 period=%d n=%d\n", period, n);
        for (int t = 0; t < (n > 0 ? n : 0); t++) out[t] = 0.0f;
        return;
    }
    for (int i = 0; i < n; i++) {
        int start = i >= period ? i - period + 1 : 0;
        int cnt = i - start + 1;
        float sum = 0;
        for (int j = start; j <= i; j++) sum += price[j];
        out[i] = sum / cnt;
    }
}
void tech_ema(const float *price, int n, int period, float *out) {
    if (period < 1) { for (int t=0;t<n;t++) out[t]=0.0f; return; }   /* v8.1 F11 */
    float alpha = 2.0f / (period + 1);
    out[0] = price[0];
    for (int i = 1; i < n; i++) out[i] = alpha * price[i] + (1 - alpha) * out[i-1];
}
void tech_wma(const float *price, int n, int period, float *out) {
    if (period < 1) { for (int t=0;t<n;t++) out[t]=0.0f; return; }   /* v8.1 F11 */
    for (int i = 0; i < n; i++) {
        int start = i >= period ? i - period + 1 : 0;
        float sum = 0, wsum = 0;
        for (int j = start; j <= i; j++) { int w = j - start + 1; sum += price[j] * w; wsum += w; }
        out[i] = sum / wsum;
    }
}
void tech_macd(const float *price, int n, int fast, int slow, int signal,
               float *macd_line, float *signal_line, float *histogram) {
    float *ema_fast = (float *)malloc(n * sizeof(float));
    float *ema_slow = (float *)malloc(n * sizeof(float));
    tech_ema(price, n, fast, ema_fast);
    tech_ema(price, n, slow, ema_slow);
    for (int i = 0; i < n; i++) macd_line[i] = ema_fast[i] - ema_slow[i];
    tech_ema(macd_line, n, signal, signal_line);
    for (int i = 0; i < n; i++) histogram[i] = macd_line[i] - signal_line[i];
    free(ema_fast); free(ema_slow);
}
void tech_bollinger(const float *price, int n, int period, float k,
                    float *upper, float *middle, float *lower) {
    tech_sma(price, n, period, middle);
    for (int i = 0; i < n; i++) {
        int start = i >= period ? i - period + 1 : 0;
        int cnt = i - start + 1;
        float var = 0;
        for (int j = start; j <= i; j++) { float d = price[j] - middle[i]; var += d * d; }
        float std = sqrtf(var / cnt);
        upper[i] = middle[i] + k * std;
        lower[i] = middle[i] - k * std;
    }
}
void tech_hma(const float *price, int n, int period, float *out) {
    /* HMA = WMA(2*WMA(n/2) - WMA(n), sqrt(n)) */
    int half = period / 2;
    int sqr = (int)sqrtf((float)period);
    float *wma_half = (float *)malloc(n * sizeof(float));
    float *wma_full = (float *)malloc(n * sizeof(float));
    float *raw = (float *)malloc(n * sizeof(float));
    tech_wma(price, n, half, wma_half);
    tech_wma(price, n, period, wma_full);
    for (int i = 0; i < n; i++) raw[i] = 2 * wma_half[i] - wma_full[i];
    tech_wma(raw, n, sqr, out);
    free(wma_half); free(wma_full); free(raw);
}
void tech_trix(const float *price, int n, int period, float *out) {
    /* TRIX = 100 * (EMA3[i] - EMA3[i-1]) / EMA3[i-1] */
    float *e1 = (float *)malloc(n * sizeof(float));
    float *e2 = (float *)malloc(n * sizeof(float));
    float *e3 = (float *)malloc(n * sizeof(float));
    tech_ema(price, n, period, e1);
    tech_ema(e1, n, period, e2);
    tech_ema(e2, n, period, e3);
    out[0] = 0;
    for (int i = 1; i < n; i++) out[i] = 100.0f * (e3[i] - e3[i-1]) / (fabsf(e3[i-1]) + 1e-12f);
    free(e1); free(e2); free(e3);
}

/* ===================== 动量指标 ===================== */
void tech_rsi(const float *price, int n, int period, float *out) {
    if (period < 1) { for (int t=0;t<n;t++) out[t]=0.0f; return; }   /* v8.1 F11 */
    float gain = 0, loss = 0;
    for (int i = 1; i <= period && i < n; i++) {
        float d = price[i] - price[i-1];
        /* T40：`if (d > 0) … else …` 对 NaN 两个分支都判 false（NaN>0 为假，
         *   于是走 else 又因 -NaN 仍是 NaN…实测被吞），脏 bar 会被静默跳过。
         *   显式让 NaN 进入两个累加器，后续 out[i] 自然传播。 */
        if (tnan_(d)) { gain = NAN; loss = NAN; }
        else if (d > 0) gain += d; else loss -= d;
    }
    float avg_gain = gain / period, avg_loss = loss / period;
    for (int i = 0; i <= period && i < n; i++) out[i] = 50.0f;   /* 暖机段：中性 */
    for (int i = period + 1; i < n; i++) {
        float d = price[i] - price[i-1];
        float g = tnan_(d) ? NAN : (d > 0 ? d : 0), l = tnan_(d) ? NAN : (d < 0 ? -d : 0);   /* T40 */
        avg_gain = (avg_gain * (period - 1) + g) / period;
        avg_loss = (avg_loss * (period - 1) + l) / period;
        /* T38（实测坐实的两处真值错）：
         *   旧式 `rs = avg_loss > 0 ? avg_gain/avg_loss : 100` 把两种完全不同的情形
         *   合并成了同一个结果 —— 单调上涨（avg_loss=0，RSI 定义 = **100**）与
         *   一根 K 线都不动（gain=loss=0，惯例 = **50/中性**），两者都算出 99.009903。
         *   现按定义分支；NaN 输入则传播（见 tdiv_/tnan_）。 */
        if (tnan_(avg_gain) || tnan_(avg_loss)) { out[i] = NAN; continue; }
        float rsi;
        if (avg_gain == 0.0f && avg_loss == 0.0f)   rsi = 50.0f;      /* 无波动：中性 */
        else if (avg_loss == 0.0f)                  rsi = 100.0f;     /* 只涨不跌 */
        else if (avg_gain == 0.0f)                  rsi = 0.0f;       /* 只跌不涨 */
        else rsi = 100.0f - 100.0f / (1.0f + avg_gain / avg_loss);
        out[i] = tclamp100_(rsi);
    }
}
void tech_stochastic(const float *high, const float *low, const float *close,
                     int n, int k_period, int d_period, float *k_line, float *d_line) {
    for (int i = 0; i < n; i++) {
        int start = i >= k_period ? i - k_period + 1 : 0;
        float hh = high[start], ll = low[start];
        for (int j = start + 1; j <= i; j++) { hh = tmax_(hh, high[j]); ll = tmin_(ll, low[j]); }  /* T37 */
        /* T41：`hh > ll` 在 hh/ll 为 NaN 时为假 ⇒ 又走回约定值 50（T37 的同一个坑，只是换了位置）。
         *   区间退化（hh==ll，停牌）交 tdiv_ 的约定值；NaN 由 tdiv_ 传播，不再由比较吞掉。 */
        k_line[i] = tclamp100_(tdiv_(100.0f * (close[i] - ll), hh - ll, 50.0f));
    }
    tech_sma(k_line, n, d_period, d_line);
}
void tech_adx(const float *high, const float *low, const float *close, int n, int period, float *out) {
    if (!high || !low || !close || !out || n <= 0 || period < 1) return;   /* C82：非法参数拒绝 */
    float *plus_dm = (float *)calloc(n, sizeof(float));
    float *minus_dm = (float *)calloc(n, sizeof(float));
    float *tr = (float *)calloc(n, sizeof(float));
    for (int i = 1; i < n; i++) {
        float up = high[i] - high[i-1], down = low[i-1] - low[i];
        /* T37：fmaxf 会**跳过 NaN**（取另一个操作数），旧写法因此把脏 bar 洗成正常 TR。 */
        float tr1 = high[i] - low[i], tr2 = fabsf(high[i] - close[i-1]), tr3 = fabsf(low[i] - close[i-1]);
        plus_dm[i]  = tnan_(up) || tnan_(down) ? NAN : ((up > down && up > 0) ? up : 0);
        minus_dm[i] = tnan_(up) || tnan_(down) ? NAN : ((down > up && down > 0) ? down : 0);
        tr[i] = tmax_(tmax_(tr1, tr2), tr3);
    }
    float atr = 0, pdm = 0, mdm = 0;
    /* C82（qgate6:adx，ASan 堆越界写）：period 是公开参数，seed 段按 `i <= period`
     *   无上限地读 tr[]、写 out[]，而调用方的 out 只有 n 个元素。
     *   同文件 tech_rsi 的 `i <= period && i < n` 就是现成正确范式，照抄。 */
    for (int i = 1; i <= period && i < n; i++) { atr += tr[i]; pdm += plus_dm[i]; mdm += minus_dm[i]; }
    for (int i = 0; i <= period && i < n; i++) out[i] = 20.0f;
    float dx_sum = 0, adx = 0.0f, adx_seed = 0.0f;
    int dx_cnt = 0, adx_valid = 0;
    for (int i = period + 1; i < n; i++) {
        atr = atr - atr / period + tr[i];
        pdm = pdm - pdm / period + plus_dm[i];
        mdm = mdm - mdm / period + minus_dm[i];
        float pdi = tdiv_(100.0f * pdm, atr, 0.0f), mdi = tdiv_(100.0f * mdm, atr, 0.0f);
        float dx = tdiv_(100.0f * fabsf(pdi - mdi), pdi + mdi, 0.0f);
        /* T39（实测：停牌后一根大阳线让 ADX 末值 = 104.277，**越出定义域 [0,100]**）：
         *   旧滚动和写的是 `dx_sum -= out[i-period]`，而被减的那格里存的是**已平滑的 ADX**
         *   不是 DX，于是和里混进了非 DX 项 ⇒ 结果可以超过 100。现改 Wilder 标准：
         *   首个 ADX 取前 period 个 DX 的均值，其后 ADX = (前一值*(period-1) + DX)/period，
         *   并对结果做定义域夹紧（NaN 传播优先，不被夹紧掩盖）。 */
        if (i >= 2 * period) {
            dx_sum += dx;
            if (adx_valid) adx = (adx * (period - 1) + dx) / period;
            else { if (dx_cnt == 0) adx_seed = 0; adx_seed += dx; dx_cnt++;
                   if (dx_cnt == period) { adx = adx_seed / period; adx_valid = 1; } }
            out[i] = adx_valid ? (tnan_(adx) ? NAN : tclamp100_(adx)) : 20.0f;
        } else { out[i] = 20.0f; }
    }
    free(plus_dm); free(minus_dm); free(tr);
}
void tech_cci(const float *high, const float *low, const float *close, int n, int period, float *out) {
    float *tp = (float *)calloc(n, sizeof(float));
    for (int i = 0; i < n; i++) tp[i] = (high[i] + low[i] + close[i]) / 3;
    float *sma_tp = (float *)malloc(n * sizeof(float));
    tech_sma(tp, n, period, sma_tp);
    for (int i = 0; i < n; i++) {
        int start = i >= period ? i - period + 1 : 0;
        int cnt = i - start + 1;
        float md = 0;
        for (int j = start; j <= i; j++) md += tnan_(tp[j]) ? NAN : fabsf(tp[j] - sma_tp[i]);   /* T37 */
        md /= cnt;
        out[i] = tdiv_(tp[i] - sma_tp[i], 0.015f * md, 0.0f);
    }
    free(tp); free(sma_tp);
}
void tech_williams_r(const float *high, const float *low, const float *close, int n, int period, float *out) {
    for (int i = 0; i < n; i++) {
        int start = i >= period ? i - period + 1 : 0;
        float hh = high[start], ll = low[start];
        for (int j = start + 1; j <= i; j++) { hh = tmax_(hh, high[j]); ll = tmin_(ll, low[j]); }   /* T37 */
        out[i] = tdiv_(-100.0f * (hh - close[i]), hh - ll, -50.0f);   /* T41：同上 */
    }
}
void tech_roc(const float *price, int n, int period, float *out) {
    if (period < 1) { for (int t=0;t<n;t++) out[t]=0.0f; return; }   /* v8.1 F11 */
    for (int i = 0; i < n; i++) {
        int prev = i >= period ? i - period : 0;
        out[i] = tdiv_(100.0f * (price[i] - price[prev]), price[prev], 0.0f);
    }
}
void tech_momentum(const float *price, int n, int period, float *out) {
    if (period < 1) { for (int t=0;t<n;t++) out[t]=0.0f; return; }   /* v8.1 F11 */
    for (int i = 0; i < n; i++) {
        int prev = i >= period ? i - period : 0;
        out[i] = price[i] - price[prev];
    }
}
void tech_ppo(const float *price, int n, int fast, int slow, int signal,
              float *ppo_line, float *signal_line) {
    float *ema_fast = (float *)malloc(n * sizeof(float));
    float *ema_slow = (float *)malloc(n * sizeof(float));
    tech_ema(price, n, fast, ema_fast);
    tech_ema(price, n, slow, ema_slow);
    for (int i = 0; i < n; i++) ppo_line[i] = tdiv_(100.0f * (ema_fast[i] - ema_slow[i]), ema_slow[i], 0.0f);   /* T37 */
    tech_ema(ppo_line, n, signal, signal_line);
    free(ema_fast); free(ema_slow);
}

/* ===================== 波动率指标 ===================== */
void tech_atr(const float *high, const float *low, const float *close, int n, int period, float *out) {
    float *tr = (float *)malloc(n * sizeof(float));
    tr[0] = high[0] - low[0];
    for (int i = 1; i < n; i++)
        tr[i] = fmaxf(fmaxf(high[i] - low[i], fabsf(high[i] - close[i-1])), fabsf(low[i] - close[i-1]));
    tech_ema(tr, n, period, out);
    free(tr);
}
void tech_volatility(const float *price, int n, int period, float *out) {
    if (period < 1) { for (int t=0;t<n;t++) out[t]=0.0f; return; }   /* v8.1 F11 */
    float *ret = (float *)malloc(n * sizeof(float));
    ret[0] = 0;
    for (int i = 1; i < n; i++) ret[i] = logf(price[i] / (price[i-1] + 1e-12f) + 1e-12f);
    for (int i = 0; i < n; i++) {
        int start = i >= period ? i - period + 1 : 0;
        int cnt = i - start + 1;
        float mean = 0;
        for (int j = start; j <= i; j++) mean += ret[j];
        mean /= cnt;
        float var = 0;
        for (int j = start; j <= i; j++) { float d = ret[j] - mean; var += d * d; }
        out[i] = sqrtf(var / cnt) * sqrtf(252.0f); /* 年化 */
    }
    free(ret);
}
void tech_keltner(const float *high, const float *low, const float *close,
                  int n, int period, float mult, float *upper, float *middle, float *lower) {
    float *tp = (float *)calloc(n, sizeof(float));
    for (int i = 0; i < n; i++) tp[i] = (high[i] + low[i] + close[i]) / 3;
    tech_ema(tp, n, period, middle);
    float *atr = (float *)malloc(n * sizeof(float));
    tech_atr(high, low, close, n, period, atr);
    for (int i = 0; i < n; i++) { upper[i] = middle[i] + mult * atr[i]; lower[i] = middle[i] - mult * atr[i]; }
    free(tp); free(atr);
}
void tech_donchian(const float *high, const float *low, int n, int period, float *upper, float *lower) {
    for (int i = 0; i < n; i++) {
        int start = i >= period ? i - period + 1 : 0;
        upper[i] = high[start]; lower[i] = low[start];
                for (int j = start + 1; j <= i; j++) { upper[i] = tmax_(upper[i], high[j]); lower[i] = tmin_(lower[i], low[j]); }   /* T37 */
    }
}

/* ===================== 成交量指标 ===================== */
void tech_obv(const float *close, const float *volume, int n, float *out) {
    out[0] = 0;
    for (int i = 1; i < n; i++) {
        if (close[i] > close[i-1]) out[i] = out[i-1] + volume[i];
        else if (close[i] < close[i-1]) out[i] = out[i-1] - volume[i];
        else out[i] = out[i-1];
    }
}
void tech_vwap(const float *high, const float *low, const float *close, const float *volume, int n, float *out) {
    float cum_pv = 0, cum_v = 0;
    for (int i = 0; i < n; i++) {
        float tp = (high[i] + low[i] + close[i]) / 3;
        cum_pv += tp * volume[i];
        cum_v += volume[i];
        out[i] = tdiv_(cum_pv, cum_v, close[i]);   /* T37 */
    }
}
void tech_mfi(const float *high, const float *low, const float *close, const float *volume, int n, int period, float *out) {
    float *tp = (float *)calloc(n, sizeof(float));
    float *mf = (float *)malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) { tp[i] = (high[i] + low[i] + close[i]) / 3; mf[i] = tp[i] * volume[i]; }
    for (int i = 0; i < n; i++) {
        int start = i >= period ? i - period + 1 : 1;
        float pos = 0, neg = 0;
        for (int j = start; j <= i; j++) {
            if (j > 0 && tp[j] > tp[j-1]) pos += mf[j];
            else if (j > 0 && tp[j] < tp[j-1]) neg += mf[j];
        }
        out[i] = tclamp100_(tdiv_(100.0f * pos, pos + neg, 50.0f));   /* T37 */
    }
    free(tp); free(mf);
}
void tech_cmf(const float *high, const float *low, const float *close, const float *volume, int n, int period, float *out) {
    for (int i = 0; i < n; i++) {
        int start = i >= period ? i - period + 1 : 0;
        float num = 0, den = 0;
        for (int j = start; j <= i; j++) {
            float range = high[j] - low[j];
            float clv = tdiv_((close[j] - low[j]) - (high[j] - close[j]), range, 0.0f);   /* T37 */
            num += clv * volume[j];
            den += volume[j];
        }
        out[i] = tdiv_(num, den, 0.0f);   /* T37 */
    }
}
void tech_force_index(const float *close, const float *volume, int n, int period, float *out) {
    float *raw = (float *)malloc(n * sizeof(float));
    raw[0] = 0;
    for (int i = 1; i < n; i++) raw[i] = (close[i] - close[i-1]) * volume[i];
    tech_ema(raw, n, period, out);
    free(raw);
}

/* ===================== 统计/其他 ===================== */
void tech_zscore(const float *x, int n, int period, float *out) {
    for (int i = 0; i < n; i++) {
        int start = i >= period ? i - period + 1 : 0;
        int cnt = i - start + 1;
        float mean = 0;
        for (int j = start; j <= i; j++) mean += x[j];
        mean /= cnt;
        float var = 0;
        for (int j = start; j <= i; j++) { float d = x[j] - mean; var += d * d; }
        float std = sqrtf(var / cnt);
        out[i] = tdiv_(x[i] - mean, std, 0.0f);   /* T40：std=NaN 时旧写法静默给 0 */
    }
}
void tech_correlation(const float *x, const float *y, int n, int period, float *out) {
    for (int i = 0; i < n; i++) {
        int start = i >= period ? i - period + 1 : 0;
        int cnt = i - start + 1;
        float mx = 0, my = 0;
        for (int j = start; j <= i; j++) { mx += x[j]; my += y[j]; }
        mx /= cnt; my /= cnt;
        float num = 0, dx = 0, dy = 0;
        for (int j = start; j <= i; j++) {
            num += (x[j] - mx) * (y[j] - my);
            dx += (x[j] - mx) * (x[j] - mx);
            dy += (y[j] - my) * (y[j] - my);
        }
        out[i] = tdiv_(num, (dx > 0 && dy > 0) ? sqrtf(dx * dy) : 0.0f, 0.0f);   /* T40 */
    }
}
void tech_beta(const float *asset_ret, const float *market_ret, int n, int period, float *out) {
    for (int i = 0; i < n; i++) {
        int start = i >= period ? i - period + 1 : 0;
        int cnt = i - start + 1;
        float ma = 0, mm = 0;
        for (int j = start; j <= i; j++) { ma += asset_ret[j]; mm += market_ret[j]; }
        ma /= cnt; mm /= cnt;
        float cov = 0, var = 0;
        for (int j = start; j <= i; j++) {
            cov += (asset_ret[j] - ma) * (market_ret[j] - mm);
            float d = market_ret[j] - mm; var += d * d;
        }
        out[i] = tdiv_(cov, var, 1.0f);   /* T37：旧写法把 NaN 洗成 Beta=1 */
    }
}
void tech_drawdown_series(const float *equity, int n, float *out) {
    float peak = equity[0];
    for (int i = 0; i < n; i++) {
        if (equity[i] > peak) peak = equity[i];
        peak = tmax_(peak, equity[i]);
        out[i] = tdiv_(peak - equity[i], peak, 0.0f);   /* T37：peak=0 或含 NaN 不再静默给数 */
    }
}
void tech_rolling_max(const float *x, int n, int period, float *out) {
    for (int i = 0; i < n; i++) {
        int start = i >= period ? i - period + 1 : 0;
        out[i] = x[start];
        for (int j = start + 1; j <= i; j++) out[i] = tmax_(out[i], x[j]);   /* T37：旧写法 NaN 被跳过 */
    }
}
void tech_rolling_min(const float *x, int n, int period, float *out) {
    for (int i = 0; i < n; i++) {
        int start = i >= period ? i - period + 1 : 0;
        out[i] = x[start];
        for (int j = start + 1; j <= i; j++) out[i] = tmin_(out[i], x[j]);   /* T37 */
    }
}
void tech_rolling_std(const float *x, int n, int period, float *out) {
    for (int i = 0; i < n; i++) {
        int start = i >= period ? i - period + 1 : 0;
        int cnt = i - start + 1;
        float mean = 0;
        for (int j = start; j <= i; j++) mean += x[j];
        mean /= cnt;
        float var = 0;
        for (int j = start; j <= i; j++) { float d = x[j] - mean; var += d * d; }
        out[i] = sqrtf(var / cnt);
    }
}
void tech_rolling_sum(const float *x, int n, int period, float *out) {
    for (int i = 0; i < n; i++) {
        int start = i >= period ? i - period + 1 : 0;
        float sum = 0;
        for (int j = start; j <= i; j++) sum += x[j];
        out[i] = sum;
    }
}

/* ===================== 批量计算函数（多资产）=====================
 * 输入：prices [n_assets, n_days] 行主序
 * 全部严格因果，OpenMP 并行资产维度 */

void ta_sma_batch(const float *prices, int n_assets, int n_days, int period, float *out) {
    #pragma omp parallel for schedule(static)
    for (int a = 0; a < n_assets; a++) {
        tech_sma(prices + (size_t)a * n_days, n_days, period, out + (size_t)a * n_days);
    }
}

void ta_ema_batch(const float *prices, int n_assets, int n_days, int period, float *out) {
    #pragma omp parallel for schedule(static)
    for (int a = 0; a < n_assets; a++) {
        tech_ema(prices + (size_t)a * n_days, n_days, period, out + (size_t)a * n_days);
    }
}

void ta_rsi_batch(const float *prices, int n_assets, int n_days, int period, float *out) {
    #pragma omp parallel for schedule(static)
    for (int a = 0; a < n_assets; a++) {
        tech_rsi(prices + (size_t)a * n_days, n_days, period, out + (size_t)a * n_days);
    }
}

void ta_macd_batch(const float *prices, int n_assets, int n_days,
                   int fast, int slow, int signal,
                   float *macd_line, float *signal_line, float *histogram) {
    #pragma omp parallel for schedule(static)
    for (int a = 0; a < n_assets; a++) {
        tech_macd(prices + (size_t)a * n_days, n_days, fast, slow, signal,
                  macd_line + (size_t)a * n_days,
                  signal_line + (size_t)a * n_days,
                  histogram + (size_t)a * n_days);
    }
}

void ta_bollinger_batch(const float *prices, int n_assets, int n_days, int period, float k,
                        float *upper, float *middle, float *lower) {
    #pragma omp parallel for schedule(static)
    for (int a = 0; a < n_assets; a++) {
        tech_bollinger(prices + (size_t)a * n_days, n_days, period, k,
                       upper + (size_t)a * n_days,
                       middle + (size_t)a * n_days,
                       lower + (size_t)a * n_days);
    }
}

void ta_atr_batch(const float *high, const float *low, const float *close,
                  int n_assets, int n_days, int period, float *out) {
    #pragma omp parallel for schedule(static)
    for (int a = 0; a < n_assets; a++) {
        tech_atr(high + (size_t)a * n_days,
                 low + (size_t)a * n_days,
                 close + (size_t)a * n_days,
                 n_days, period,
                 out + (size_t)a * n_days);
    }
}
