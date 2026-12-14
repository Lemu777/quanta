# Quanta v8 — 自主发现引擎 + 开源对标迭代（百轮）

> **8.0.1 夜巡增补见 `deliverables/RELEASE_v8.0.1-夜巡增补.md`**（第二探针床 P18–P27、
> IO 反序列化栈溢出 H2、q_flatten 越界 H15 等 12 项 H 系列发现与修复）。

> 发布日期：2026-09-05
> 版本：8.0.0（MAJOR：形状非法的入参从"静默算出错值/带毒张量"改为**拒绝**；NaN 传播语义修正；构建系统改依赖跟踪。均不改数值内核语义）
> 性质：本轮不再"人肉找 bug 再修"，而是**把找 bug 本身工程化**——
> 一台可重复运行的自主发现引擎 + 一份有据可查的开源对标矩阵，跑满 130 轮。

---

## 0. 一句话

v7 修掉了已知病；v8 造出了"自动体检仪"，用它 + 开源共同体的镜子，
**又发现并根治了 14 类此前无人知晓的缺陷**（含 2 个内存踩踏级），并新增 2 个直接对标
llama.cpp/GGML 与 López de Prado 的模块。百轮全部有账：`deliverables/百轮账本.csv`。

## 1. 本轮方法：探针床（tools/qselfcheck.c）

每个探针是"针对一类缺陷的可证伪断言"，参照实现全部独立于被测内核：

| 探针 | 模式来源 | 一句话 |
|---|---|---|
| P1 | numpy/scipy 差分 | GEMM×12 形状×线程档 vs **double 标量参照** |
| P2 | PyTorch 广播合同 | 广播语义 + 不兼容必报错 |
| P3 | 代数律 | 转置对合 / relu 幂等 / sum=mean·n / gather 恒等 |
| P4 | 数值边界 | ±1e30、除零、常量行 LN——不得产生意外 NaN |
| P5/P13 | **GGML test-quantize-fns** | 量化 RMSE 界 / int8 GEMM 域值差分 |
| P6a/b | López de Prado 因果性 | 特征末点扰动不变 + [T,A] 布局合同 |
| P7 | 优化器不变式 | Lion 步长恒等 / Adam 首步有界 |
| P8 | llama.cpp cache 等价测试 | gen_step×6 ≡ 全序列前向（含 RoPE 位移一致性） |
| P9 | RNG 统计冒烟 | 均值/方差/滞后 1 相关 |
| P10 | 图模糊（seed 可重放） | 仿射+激活复合 8 联×8 seed vs double 参照 |
| P11 | **torch NaN 传播合同** | NaN 必须传染，禁止"吞成 0" |
| P12 | 视图语义 | reshape 零拷贝跟随 / 非法形状必 NULL |
| P14 | 退化形状 | 0 维元素 / 负维度 / ndim 越界——一律拒绝，不得带毒 |
| P16 | micrograd gradcheck | 池化族（重叠窗口、非整除 adaptive）解析≡数值 |
| P17 | 语法随机图 | 每 seed 40 个随机算子图（matmul/norm/pool/slice/cat/pow/pow…），四重判定：不崩溃 + 有限性 + 前向逐位复现 + 反向无炸，**ASAN 与原生双跑**|

**一轮 = 一次引擎执行（可重放的 seed）或一次发现/修复/验证闭环。**
账本 130 轮 = 27 轮人工闭环 + 100 轮种子批（20 轮全量档，每轮 ASAN+原生双跑比对）+ R128–R130（含一次把"构建产物新鲜度"变成断言的元发现）。

## 2. v8 发现清单（按杀伤力排序，全部有复现路径）

| # | 发现 | 严重度 | 修复 |
|---|---|---|---|
| **F1** | `q_layernorm/q_rmsnorm/q_group_norm` 等仿射参数传 NULL → **SEGV**（v6 号称的 NULL 防护只做了 12 个算子） | 高（崩溃） | `norm_const_like`：NULL→自持常量 Var 进图，反向零特例（对齐 llama.cpp 可选 bias/rms 无仿射的惯例） |
| **F2** | `quant_features` 头文件承诺 `[T,A]` 行主序、自己按 `[A,T]` 读；且多资产各通道逐资产**用 `=` 互相覆盖**（只剩最后一个资产的特征）；f6 的截面均值读的恰是被覆盖后的列 | **极高（量化场景静默算错一切）** | 列抽取 `t*A+a`、f0–f5 截面均值、f6 首资产截面 z-score，注释+P6b 合同锁死 |
| **F3** | （探针自纠）P1 用 5e-6 容差判 double↔float 差分——正确内核差点被错杀 | — | 容差按 √k·float-ulp 第一性推导 |
| **F7** | `q_relu(NaN)=0`：负数分支把 NaN 吞成 0 | **高（静默掩盖发散，训练变废无人知）** | `x<0?0:x` 重写；正/零/负语义逐位不变，仅 NaN 转为传播 |
| **F8** | `maximum/minimum` 一侧 NaN → 返回另一侧（静默丢毒） | 高 | torch.maximum 的 NaN 传播语义（`where` 保持 cond 非真即 False——与 torch 一致，**故意不传播**，注释） |
| **F9** | `max_pool1d` 窗口含 NaN → 静默选非 NaN 最大值 | 高 | 窗内含 NaN → 输出 NaN |
| **F10/11** | `tensor_create` 接受负 ndim/shape、0 元素、ndim>8 → `shape[-1]` 栈数组**负索引写**（内存踩踏）、"size 说谎"张量、后续 `%0` 未定义 | **极高（安全级）** | 统一拒绝 + `ndim=0` 作合法标量张量特例；q_ops 层再加 `gate_tensor_/check_dim_` 形状门（slice/tile/gather/unsqueeze/squeeze/cumsum/pool 六族入口，先归一化后使用） |
| **F12** | `q_adaptive_avg_pool1d` 反向用等宽窗口 + `1/0=inf`：任何 `T∤output_size` 的自适应池化反向错且不可复现 | 高（数值） | 反向与正向共用 `(t*T)/O` 分箱公式；gradcheck 实测 2.4e-5 |
| **F13** | （探针校准）int8 GEMM 用"逐点相对误差"被对消点绑架，误判 PASS 语义 | — | 改全局 RMS 比 |
| **F14** | `max/avg_pool` 反向仍是 `omp atomic` 浮点散播（v7 清了 7 处，漏了这族）——同配置两次反向可不等 | 中高 | 并行域改 (n,ch) slab（slab 间恒不重叠）+ slab 内 t 升序串行——求和顺序结构化 |
| **F15** | `optim_create` 对 NULL 参数/无数据 Var 直接段错误；`var_backward(NULL)` 亦然 | 中 | 入口契约：明确报错返回 NULL；step/zero_grad NULL 安全 |
| **F17** | `q_max_pool1d` 探针自身在合法拒绝（NULL）路径上二次空引用——模糊器首跑即证伪了"库有缺陷"的误判，教训：探针也要过 NULL 门 | 探针缺陷（已加固） |
| **F16** | `q_gather` 索引只回绕负数不验上界 → OOB 读；`q_slice` start/len 不验；`q_unsqueeze/squeeze/cumsum` 的 `dim` 先使用后归一 | **极高（踩踏/越界读）** | 统一形状门 + gather 全索引预校验 |
| **F18** | **构建系统无头文件依赖**：改 `q_version.h` 不触发重编——版本宏、结构体、枚举的所有头变更都会被静默吞掉（本次亲手踩中：假 8.0.0） | **高（工程性根因）** | `Makefile` 全规则接入 `gcc -MMD -MP`（同 ggml/ncnn 标准做法）；`clean` 清 `.d` |

> 另两处**流程自纠**记入账本 R017：(a) 一次脚本误删 `q_pow_scalar`，靠"函数清单 diff"当场抓获——此后凡大改 q_ops.c 必跑该 diff；
> (b) 并行 agent 重链 .so 与跑测试撞车，记为"构建互斥"纪律。

## 3. 借鉴了什么、**拒绝**了什么（节选，全文见《开源对标矩阵.md》）

借鉴：GGML 32 元素块量化 → 新模块 `q_blockquant`（离群聚簇分布 RMSE 改善 5.2×，点积误差改善 2.04×，实测在案）；
llama.cpp 的 RMSNorm 无仿射惯例 → F1 方案；torch 语义 → F7/F8；micrograd gradcheck → P16；
numpy 差分 → P1；**López de Prado** → 新模块 `q_research`（purged k-fold+embargo、DSR、CSCV-PBO：
噪声集 PBO 0.897 vs 信号集 0.000，winner's curse 量化到了）。

拒绝（同样写进矩阵）：PyTorch `use_deterministic_algorithms` 式运行模式标志——quanta 的确定性是
**结构性**的（v7 定序归约），再设一个永远返回同值的开关是伪需求，改为 D1 门禁+线程扫描提供机器证明；
GGML imatrix（需校准管线，超底座范围）；KV-cache 块量化（破坏 O(1) 追加路径，收益已证低于代价）；
ATen 式多后端派发（与零依赖定位冲突）。

## 4. 门禁与回归（v8 终态）

| 项 | 结果 |
|---|---|
| `make lib tests focused`（-Werror + **头依赖跟踪**） | 0 warning / 0 error |
| `make test`（46 用例：44 + q_research + q_blockquant） | **全绿** |
| `make gates`（v7 五件套） | **全绿**（64+31+8+32 检查点） |
| `make sweep`（全用例 × OMP1/2/4/8） | 见 §4.1（终跑） |
| 自主发现引擎 `qselfcheck` | **17/17 探针全绿 ×100 种子** |
| ASan（v7 门禁复跑，含新模块） | 全绿 |
| `python/quanta.py` 自测（版本强校验）| SELFTEST ALL PASS（8.0.0）|
| `cookbook.py` | DONE |

### 4.1 终跑（真实输出摘录）
```
$ make sweep
threads=1: ALL PASS
threads=2: ALL PASS
threads=4: ALL PASS
threads=8: ALL PASS
THREAD SWEEP: ALL PASS        # 46 用例二进制 × 4 线程档位，含 test_research / test_blockquant
$ ./tests/test_research | tail -1 && ./tests/test_blockquant | tail -1 && ./tests/test_version | head -4 | tail -3
research: 39 passed, 0 failed
QBQ ALL PASS (16 checks)
  q_version() = 8.0.0 | q_version_num() = 80000 | 宏 = 8.0.0
$ QPROFILE=full /tmp/qselfcheck（终态）→ SUMMARY|18 probes|0 failed   # 全量档复跑（ASAN+原生双一致）
```

## 5. API 变化（v7 → v8）

```c
// 1) 形状非法 = 拒绝，不再给假数字（slice/gather/tile/pool/unsqueeze/squeeze/cumsum/norm 全族）
Var *y = q_gather(x, 0, idx, n);      // idx 越界 → NULL + 明确报错（v7：OOB 读继续跑）
Var *p = q_max_pool1d(x, 3, 2);       // kernel>T → NULL（v7：T_out 钳 1 后窗内 OOB）
// 2) NaN 合同修正（对齐 torch）：relu/maximum/minimum/max_pool 传播 NaN；where 不传播
// 3) norm 族可选仿射：q_layernorm(x, NULL, NULL, D, eps) = 纯归一化（v7：段错误）
// 4) 新模块：#include "q_blockquant.h"（块量化）/ "q_research.h"（purged-CV / DSR / PBO）
// 5) 构建：make 现自动跟踪头文件依赖（.d 文件），clean 一并清除
```

Python 无新增必改点（绑定 `EXPECTED_VERSION=(8,0,0)`，加载旧库会拒载）。

## 6. 已知边界（v8 修订，详见残缺清单）

- ARM/NEON 仍未实测（沙箱无交叉工具链；**未获取**，非已验证）。
- `quant_features` 的多资产输出是"截面均值共享特征"（为消除 v7 的覆盖 bug 做的**保守**语义；
  逐资产特征矩阵请用 A=1 逐列调用或组合回测引擎入口）。
- PBO 用 rank 版定义、块组合>256 确定性抽样（研究口径已在 q_research.h 注释）。
- `q_adaptive_avg_pool1d` 现要求 `1<=output_size<=T`（torch 允许 >T，本库选择明确拒绝而非近似）。
- MaxTRL 未实现（公式依据核对不足，宁留 TODO 不编造——见 q_research.h）。

## 7. 版本历史

| 版本 | 日期 | 主要变化 |
|---|---|---|
| **v8.1.0** | 2026-09-06 | **功能扩展夜巡**：EMA 模型平均（timm ModelEmaV2 同款）、flip/crop 真实现（[F10]清偿）、tech_* 高频族非法参数守卫（[F11]部分）、DSR/块量化 Python 绑定、第三探针床 bed3（P28-P31 4 锁）、`cookbook` 端到端新增演示 |
| **v8.0.2** | 2026-09-06 | **第一性原理性能夜巡**：广播/转置/concat/pow 六项位级一致加速（最高 21×/7×/15×/9×），qbench min-of-N 基线，`test_attn` 当场抓住 ND-concat 快路径缺陷 |
| **v8.0.1** | 2026-09-06 | 夜巡：第二探针床（P18–P27）、H2 q_io 反序列化栈溢出修复、H15 q_flatten 栈越界、裸指针/维度契约族、libgomp reduction/TSan 灰区清零、轮次账本扩至 331 |
| **v8.0.0** | 2026-09-05 | 自主发现引擎（17 探针）+ 百轮账本（127 轮）；F1–F17 十七类新缺陷根治；`q_blockquant`/`q_research` 两新模块；Makefile 头依赖跟踪；NaN 传播合同对齐 torch |
| v7.0.0 | 2026-09-05 | 多线程正确性根治（B1–B6）+ 五道门禁 + sanitizer 体系 |
| v6.0.0 | 2026-08-23 | 算子融合 + NULL 防护（首版） |
