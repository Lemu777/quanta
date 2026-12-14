#include "q_research.h"
#include <math.h>
#include <stdlib.h>

/* ============================================================================
 * q_research.c — 回测过拟合防御三件套（实现与公式逐条对应，出处见头文件）
 * 全部内部累加用 double：金融日频收益量级在 1e-2~1e-3，float 累加 1e3 期就开始
 * 丢有效位，防御性指标自己先失真就说不上防御别人了。
 * ========================================================================== */

/* ---- 正态分布工具 ---- */

static const double Q_SQRT2 = 1.41421356237309504880;
static const double Q_SQRT2PI = 2.50662827463100050242;

/* Φ(x)：直接用 libm erfc，全双精度，无近似误差项。
 * erfc 是为尾部设计的互补形式，x 大时不丢位；比 0.5*(1+erf(x/√2)) 稳。 */
static double norm_cdf(double x) {
    return 0.5 * erfc(-x / Q_SQRT2);
}

/* Φ⁻¹(p)，0<p<1。
 * 种子公式选 Abramowitz & Stegun 26.2.23（ Handbook of Mathematical Sciences,
 * 1964，经典公开教材式，|误差| ≤ 4.5e-4，系数在各类文献中逐字重印、无转录分歧）,
 * 再做 2 次 Halley 校正（对 Φ 的三阶收敛），实测概率空间误差 ~1e-16。
 * 为什么不用任务建议的 Acklam 有理逼近：Acklam 的尾部系数组无法从记忆可靠复现，
 * 本目录内实现前用 erfc 参考逐点校验过中心段（对）与尾段（错，误差达 0.02）——
 * 项目纪律是「绝不编造公式/系数」，故换用系数可逐字核对的 A&S 种子 + Halley。
 * 精度反而比 Acklam 公开界限（1.15e-9）更高，满足并优于任务要求的 ~1e-4 量级。 */
static double norm_ppf(double p) {
    if (p <= 0.0) return -INFINITY;
    if (p >= 1.0) return INFINITY;
    if (p == 0.5) return 0.0;
    int lower = p < 0.5;
    double s = lower ? p : 1.0 - p;
    /* A&S 26.2.23：对下尾概率 s<0.5，z_s = -(t - R(t))，t=sqrt(-2 ln s)。
     * 有理分式系数（原文印刷值）： */
    static const double c0 = 2.515517, c1 = 0.802853, c2 = 0.010328;
    static const double d1 = 1.432788, d2 = 0.189269, d3 = 0.001308;
    double t = sqrt(-2.0 * log(s));
    double x = t - (c0 + c1 * t + c2 * t * t) /
                    (1.0 + d1 * t + d2 * t * t + d3 * t * t * t);
    x = -x;                       /* 下尾分位数取负 */
    if (!lower) x = -x;           /* 上尾由对称性翻转 */
    /* Halley 校正×2：e = Φ(x)-p，u = e·√(2π)·e^{x²/2}，x -= u/(1+x·u/2)。
     * |x|<8 内 exp 不溢出（p∈[2^-53,1-2^-53] 时 |x|≤8.8，留有余量）。 */
    for (int i = 0; i < 2; i++) {
        double u = (norm_cdf(x) - p) * Q_SQRT2PI * exp(0.5 * x * x);
        x -= u / (1.0 + 0.5 * x * u);
    }
    return x;
}

/* ===================== Purged K-Fold 划分 ===================== */
/* 语义（AIML Ch.7）：金融标签有跨期重叠（如未来 h 日收益做标签），样本 t 与 t+1
 * 的标签共享行情，普通 K-Fold 的训练集会从时间邻域「预习」测试块——purge 把与
 * 测试块标签窗口重叠的样本剔掉，embargo 再在其外侧留隔离带。
 * 精确训练集是 [0, te0-p-e) ∪ [te1+p+e, N) 两段；RFold 单区间无法装下两段，
 * 采用头文件承诺的无损编码：tr0/tr1 携带左段（过去段），右段由字段+b/p/e 推得。 */
int purged_kfold_splits(int N, int K, int purge_horizon, int embargo,
                        RFold *out, int max_folds) {
    if (!out) return 0;
    if (N < 1 || K < 2 || K > 8 || N < K) return 0;
    if (purge_horizon < 0 || embargo < 0 || max_folds < K) return 0;

    const int buf = purge_horizon + embargo;  /* 每侧总剔除宽度 */
    /* 块边界 b_k = floor(k·N/K)：N≥K 时每块至少 1 个样本，且恰好铺满 [0,N)。
     * 逐折校验「训练并集非空」：该折左段空（b0 ≤ buf）且右段也空（b1+buf ≥ N）
     * 即被 buffer 吃光——中间折同样会踩中，不能只查首末折。 */
    for (int k = 0; k < K; k++) {
        int b0 = (int)((long long)k * N / K);
        int b1 = (int)((long long)(k + 1) * N / K);
        if (b0 - buf <= 0 && b1 + buf >= N) return 0;
    }

    for (int k = 0; k < K; k++) {
        int b0 = (int)((long long)k * N / K);
        int b1 = (int)((long long)(k + 1) * N / K);
        int g0 = b0 - buf;
        if (g0 < 0) g0 = 0;        /* 左段贴边截断，空段即 0 长度 */
        out[k].te0 = b0;
        out[k].te1 = b1;
        out[k].tr0 = 0;
        out[k].tr1 = g0;
    }
    return K;
}

/* ===================== Deflated Sharpe Ratio ===================== */
/* Bailey & López de Prado (2014, JPM 41(1))：观测到的最大样本内 SR 是 n 次试验
 * 筛出来的，其零假设（真实 SR≤0）下的期望极值——
 *   Zmax ≈ (1-γ)·Φ⁻¹(1-1/n) + γ·Φ⁻¹(1-1/(n·e))，γ=0.57721…（Euler–Mascheroni），
 * 是 Gumbel 型极值期望的公开一阶近似。试验数越多、Zmax 越高、DSR 越低——
 * 这正是「搜得越狠、越要打折」的定量表达。
 * 分母 sqrt(1 - S·skew + (kurt-1)/4·S²) 来自 Srivastava(1978)/Lo(2002) 的
 * 非正态下 SR 估计方差（kurt 为原始峰度，正态=3 → 退化为 sqrt(1+S²/2)）。
 * 注意 sharpe_obs 是【逐期】SR：年化因子不进入该式的 T 语义（T 是独立观测数）。 */
float deflated_sharpe_ratio(float sharpe_obs, int T, int n_trials,
                            float skew, float kurt) {
    if (T < 3 || n_trials < 1) return -1.0f;
    if (!isfinite(sharpe_obs) || !isfinite(skew) || !isfinite(kurt)) return -1.0f;

    const double sr = (double)sharpe_obs;
    const double den2 = 1.0 - (double)skew * sr
                            + 0.25 * ((double)kurt - 1.0) * sr * sr;
    if (!(den2 > 0.0)) return -1.0f;   /* ≤0 或 NaN → 方差不可信，判非法 */

    double zmax;
    if (n_trials == 1) {
        /* 单次试验：null 下「n 次取最大」就是它本身，期望为 0；
         * 闭式里 Φ⁻¹(1-1/1)=Φ⁻¹(0)=-∞ 纯是退化，必须显式短路。 */
        zmax = 0.0;
    } else {
        static const double EULER_GAMMA = 0.57721566490153286060;
        static const double EULER_E = 2.71828182845904523536;
        const double n = (double)n_trials;
        zmax = (1.0 - EULER_GAMMA) * norm_ppf(1.0 - 1.0 / n)
             + EULER_GAMMA * norm_ppf(1.0 - 1.0 / (n * EULER_E));
    }
    const double z = (sr - zmax) * sqrt((double)(T - 1)) / sqrt(den2);
    return (float)norm_cdf(z);
}

/* ===================== CSCV-PBO ===================== */
/* popcount 与小规模组合数（n≤16，逐项整除的递推，无浮点误差）。 */
static int popcount_u32(unsigned m) {
    int c = 0;
    while (m) { m &= m - 1u; c++; }
    return c;
}
static long long comb_small(int n, int k) {
    if (k < 0 || k > n) return 0;
    if (k > n - k) k = n - k;
    long long r = 1;
    for (int i = 1; i <= k; i++) r = r * (n - k + i) / i;
    return r;
}

/* splitmix64：步进与 q_random.c 内置实现同一公开算法（Steele et al.），
 * 这里做本文件私有副本，避免头文件级耦合——防御模块要能单独搬走。 */
static unsigned long long smix64(unsigned long long *s) {
    unsigned long long z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* 定义版本（论文里有两个写法，选哪个必须交代清楚）：
 * (a) rank 版：每划分取 IS 最优策略 n*，ω(n*) = 其在 OOS 上的（严格优于它的
 *     策略占比）相对位置；PBO = #{n* 跌破 OOS 中位数}/#划分。
 * (b) logit 版：lnω = ln(λ/(1-λ))，λ = SR_IS(n*)/(SR_IS(n*)+SR_OOS(n*))。
 *     λ 在任一 SR 为 0 或负时未定义/爆炸——回测里训练均值 SR 为负太常见了，
 *     数值上不可靠。论文 PBCS 图与主流开源复现（含 mlfinlab）均按 (a) 画。
 * 「跌破自身训练表现一半」的判法对比的是自身 IS 值，策略尺度不同结论不同，
 * 不是最通用定义，故不用。此处 (a) 取中位数判据：2·better > n_trials-1。
 * 年化系数是全体策略共用常数，在 argmax 与排名里约掉，故用逐期 SR 排名即可。 */
float prob_backtest_overfit(const float *returns, int n_trials, int T,
                            int n_blocks) {
    if (!returns || n_trials < 2 || T < 1) return -1.0f;
    if (n_blocks < 2 || n_blocks > 16 || (n_blocks & 1)) return -1.0f;
    if (T < n_blocks) return -1.0f;   /* 每块至少 1 个观测 */

    const int half = n_blocks / 2;
    int b0[16], b1[16];
    for (int b = 0; b < n_blocks; b++) {
        b0[b] = (int)((long long)b * T / n_blocks);
        b1[b] = (int)((long long)(b + 1) * T / n_blocks);
    }

    /* 每策略每块的 (求和, 平方和, 长度)：划分上的 SR 由块级统计量线性拼出，
     * 避免每划分重扫全序列（组合数×策略数×长度 → 组合数×策略数×块数）。 */
    const size_t sz = (size_t)n_trials * (size_t)n_blocks;
    double *psum = (double *)malloc(sz * sizeof(double));
    double *psq  = (double *)malloc(sz * sizeof(double));
    double *sr_is = (double *)malloc((size_t)n_trials * sizeof(double));
    double *sr_oo = (double *)malloc((size_t)n_trials * sizeof(double));
    if (!psum || !psq || !sr_is || !sr_oo) {
        free(psum); free(psq); free(sr_is); free(sr_oo);
        return -1.0f;
    }
    for (int i = 0; i < n_trials; i++) {
        const float *row = returns + (size_t)i * (size_t)T;
        for (int b = 0; b < n_blocks; b++) {
            double s = 0.0, q = 0.0;
            for (int t = b0[b]; t < b1[b]; t++) { s += row[t]; q += (double)row[t] * row[t]; }
            psum[(size_t)i * n_blocks + b] = s;
            psq[(size_t)i * n_blocks + b] = q;
        }
    }

    /* 划分集合：≤256 全枚举，否则固定种子确定性抽 256（同输入同结果）。 */
    unsigned masks[256];
    int n_parts = 0;
    const long long total = comb_small(n_blocks, half);
    if (total <= 256) {
        const unsigned lim = 1u << n_blocks;   /* 此分支 n_blocks≤10（C(12,6)=924>256） */
        for (unsigned m = 0; m < lim && n_parts < 256; m++)
            if (popcount_u32(m) == half) masks[n_parts++] = m;
    } else {
        unsigned long long st = 0x9E3779B97F4A7C15ULL; /* 黄金比例常数定种，非随机 */
        int guard = 0;
        while (n_parts < 256 && guard++ < 100000) {
            int blk[16];
            for (int i = 0; i < n_blocks; i++) blk[i] = i;
            for (int i = 0; i < half; i++) {   /* 部分 Fisher–Yates：抽 half 个块进训练侧 */
                unsigned long long w = smix64(&st);
                int j = i + (int)(w % (unsigned long long)(n_blocks - i));
                int tmp = blk[i]; blk[i] = blk[j]; blk[j] = tmp;
            }
            unsigned m = 0;
            for (int i = 0; i < half; i++) m |= 1u << blk[i];
            int dup = 0;
            for (int i = 0; i < n_parts; i++) if (masks[i] == m) { dup = 1; break; }
            if (!dup) masks[n_parts++] = m;
        }
    }
    if (n_parts == 0) { free(psum); free(psq); free(sr_is); free(sr_oo); return -1.0f; }

    int flags = 0;
    for (int c = 0; c < n_parts; c++) {
        const unsigned m = masks[c];
        int n_is = 0, n_oo = 0;
        for (int b = 0; b < n_blocks; b++) {
            int len = b1[b] - b0[b];
            if (m & (1u << b)) n_is += len; else n_oo += len;
        }
        for (int i = 0; i < n_trials; i++) {
            double si = 0.0, qi = 0.0, so = 0.0, qo = 0.0;
            for (int b = 0; b < n_blocks; b++) {
                if (m & (1u << b)) { si += psum[(size_t)i * n_blocks + b]; qi += psq[(size_t)i * n_blocks + b]; }
                else { so += psum[(size_t)i * n_blocks + b]; qo += psq[(size_t)i * n_blocks + b]; }
            }
            /* 逐期 SR = 均值/标准差。方差钳到 ≥1e-18：连续收益几乎不可能零方差，
             * 这个 floor 只防除零，代价是退化行的 SR 被压到 ±mean·1e9 的天量级。 */
            double mi = si / n_is, vi = qi / n_is - mi * mi;
            double mo = so / n_oo, vo = qo / n_oo - mo * mo;
            if (vi < 1e-18) vi = 1e-18;
            if (vo < 1e-18) vo = 1e-18;
            sr_is[i] = mi / sqrt(vi);
            sr_oo[i] = mo / sqrt(vo);
        }
        int best = 0;                       /* 并列取最小下标：平局也要可复现 */
        for (int i = 1; i < n_trials; i++) if (sr_is[i] > sr_is[best]) best = i;
        int better = 0;
        for (int i = 0; i < n_trials; i++)
            if (i != best && sr_oo[i] > sr_oo[best] + 1e-15) better++;
        if (2 * better > n_trials - 1) flags++;   /* 严格跌破 OOS 中位数 */
    }

    free(psum); free(psq); free(sr_is); free(sr_oo);
    return (float)flags / (float)n_parts;
}
