#ifndef Q_RESEARCH_H
#define Q_RESEARCH_H
/* ============================================================================
 * q_research.h — 回测研究指标：过拟合防御（v8 新增，借鉴量化开源共同体的成熟公式）
 *
 * 为什么需要这个头文件：v7 残缺清单 [F5][F6] 点名量化主业的缺口在「回测可信度」——
 * 底座能算 Sharpe/回撤，但答不了「这个 Sharpe 是不是搜出来的假象」。本模块补齐研究
 * 概率层：样本内好 ≠ 样本外好。三件套全部来自公开发表、社区反复复现的公式：
 *   - Purged K-Fold CV + embargo：López de Prado《Advances in Financial Machine
 *     Learning》(2018) Ch.7 —— 金融标签跨期重叠，普通 K-Fold 会让训练集「预习」
 *     测试集邻域，必须剔除（purge）并加隔离带（embargo）。
 *   - Deflated Sharpe Ratio：Bailey & López de Prado, "The Sharpe Ratio Efficient
 *     Frontier", Journal of Portfolio Management 41(1), 2014 —— 多重试验下期望最大
 *     样本内 Sharpe 本身就大于零，需用其"消偏"。
 *   - CSCV-PBO（回测过拟合概率）：Bailey, Borwein, López de Prado, Zhu, "The
 *     Probability of Backtest Overfitting" (2014, JFDS 2016) —— Combination
 *     Symmetric Cross-Validation，度量「样本内最优在样本外低于中位数」的概率。
 * 纯 C 零依赖（libc + libm）。
 *
 * TODO(MinTRL)：最小真测试水平（Minimum True Level of Testing，Bailey et al. 2014
 * 同一文献体系）尚未实现——其闭式涉及对试验 Sharpe 分布的具体假设版本存在分歧，
 * 无法从记忆可靠复核公式细节，宁留 TODO 不编造。
 * ========================================================================== */
#include <stddef.h>

/* ---- Purged K-Fold 折叠描述 ----
 * 单折不可能是连续训练区（"全样本剔除测试区" 天然是左右两段），故约定无损编码：
 *   训练集 = [tr0, tr1) ∪ [te1 + purge_horizon + embargo, N)
 * 即结构体承载「测试块 [te0,te1) + 左侧训练段 [tr0,tr1)（tr0 恒为 0）」，
 * 右侧训练段起点由 te1/purge/embargo/N 直接推得，信息不丢失。
 * 头部就写清，是为了调用方不需要翻实现也能重建精确掩码。 */
typedef struct { int tr0, tr1, te0, te1; } RFold;

/* 把 [0,N) 按时间顺序均分为 K 个互不重叠的测试块（滚动向前研究的对称版）。
 * 每折训练 = 全样本剔除 [te0 - purge_horizon, te1 + purge_horizon)，再两侧各多丢
 * embargo 个观测（隔离带，防标签跨期泄漏）。
 * 合法条件：K∈[2,8]、N≥K、purge/embargo≥0、max_folds≥K、out 非空，
 * 且任一折的「全样本剔除 buffer 后」训练并集非空（buffer 太宽等于没有训练集）。
 * 成功写 K 个 RFold 并返回 K；任一校验失败返回 0（不写 out）。 */
int purged_kfold_splits(int N, int K, int purge_horizon, int embargo,
                        RFold *out, int max_folds);

/* Deflated Sharpe Ratio（Bailey–López de Prado 2014, JPM）。
 * sharpe_obs 为【逐期】（非年化）观测 Sharpe；T 为观测数；n_trials 为独立策略试验数；
 * skew 为偏度、kurt 为【原始】峰度（正态=3，非超额峰度）。
 * 返回 P[真实 Sharpe > 消偏后的临界值] ∈ [0,1]；非法输入返回 -1
 * （T<3、n_trials<1、分母根号内 ≤0、非有限值）。n_trials==1 时 Zmax 取 0
 * （单次试验的 null 期望最大值即其均值，闭式在 n=1 处退化）。 */
float deflated_sharpe_ratio(float sharpe_obs, int T, int n_trials,
                            float skew, float kurt);

/* CSCV-PBO：returns 为 n_trials × T 行主序逐期收益（每行=一个被试验过的策略）。
 * 时间轴均分 n_blocks（2..16 的偶数）块，对每半块/半块的划分：训练块上按
 * 逐期 Sharpe 选最优策略，检验它在验证块上是否跌破全体策略的 OOS 中位数。
 * PBO = 跌破的划分数 / 划分总数 ∈ [0,1]。划分总数超过 256 时用 splitmix64
 * 固定种子确定性抽样 256 个（可复现；组合全枚举在 n_blocks>12 时代价陡增）。
 * 定义版本与取舍见 q_research.c 注释（rank 版而非 logit(λ) 版的原因）。
 * 非法输入返回 -1：指针为空、n_trials<2、n_blocks 为奇数或 ∉[2,16]、T<n_blocks。 */
float prob_backtest_overfit(const float *returns, int n_trials, int T,
                            int n_blocks);

#endif
