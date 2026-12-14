# Quanta · 全 A 股全历史 CPU 训练路线图（调研咨询 + 实施草案）

> 背景：用户指出「旧版 quanta 还做不到只用 CPU 训练全 A 股」是**优化 quanta 底座的关键方向**
> （与"CPU 跑大规模 Transformer 推理"并列的第二支柱）。要求：调研全方位咨询 + 想办法做到
> 在这台沙箱（32 vCPU / 123 GiB RAM / 254 GiB 盘）上只用 CPU 训练全 A 股全历史数据。

## 1. 调研结论（2026-08-19，全部实测）

### 1.1 沙箱能力（远超"训不动"假设）
| 资源 | 实测 | 对训练的意义 |
|---|---|---|
| vCPU | **32 核** AMD EPYC 9754 | OpenMP 训练可吃满 32 线程 |
| 内存 | **123 GiB**（可用 67 GiB） | 全 A 股特征矩阵可 mmap/流式驻留 |
| 磁盘 | 254 GiB 可用 | 全历史日线 + 特征缓存无忧 |
| 数据源 | akshare 1.18 / baostock 0.8.9 / tushare 1.4.24 全就位；**新浪日线实测 0.69s/只** | 全 A 股全历史可得 |

### 1.2 "旧版做不到"的根因链（已定位 4 层）
| 瓶颈 | 证据 | 修复方向 |
|---|---|---|
| **信号层**：旧版 TriModalNet 真实样本外 IC≈0 | `results_real.json`：test_oos **AUC 0.501 / IC -0.002**；真实 vs 打乱标签 AUC 只差 0.021 | 换更强且更稳的训练（QK-Norm/梯度裁剪/早停/restore-best） |
| **可复现层**：旧版 model.py 存在 ≥3 个 bug | rng 传 int 当 RandomState、ndarray 塞 `_prev` set、Tensor/ndarray 混合 matmul 崩溃 | 迁到 quanta C 底座（`q_layers`/`q_train`），C 层已过 ASAN |
| **算力层**：训练在纯 Python 手写 autograd（micrograd 式逐样本图） | `model.py` 无任何 quanta 调用；单进程解释器开销 | 下沉 quanta C GEMM（AVX2+FMA+OpenMP） |
| **规模层**：现只训 top=50；特征矩阵 GB 级 | `retrain_real.py` 默认 RETRAIN_TOP=50；`/workspace/stock_dl_quant_real/raw` 缓存为空 | mmap 特征 + 分块流式喂入 + 全 A 股票池 |

### 1.3 quanta 底座已具备的武器（R95 确认）
- `q_quant`：严格因果特征 / walk-forward 无泄漏切分 / 含成本回测（手续费+滑点+滞后成交 / Sharpe/Sortino/MaxDD）
- `q_layers`：`mha_new(_norm)` / `gqa_new` / `gla_new`（线性注意力）/ `transformer_block_new(_norm)` / `conv1d_causal` / `lstm` / `sequential`
  - **MHA/GQA/Transformer 层接受扁平 [N, T·D] 输入**（Trainer 默认喂法）→ 三模态序列可展平直喂
- `q_train`：trainer（batch 训练 / intrain-val 早停 / `restore_best` / 梯度裁剪）、online learner
- `q_nnquant`：int8 GEMM（R87–R89，算力降本）；`python/quanta.py` ctypes 已暴露 Linear/Conv1d/LSTM/激活 + Net.train + quant_features/walk_forward/backtest
- `.qmd` 模型持久化

### 1.4 R95 吞吐证据（32 线程 CPU，实测）
- **quanta C 底座训练吞吐 ≈ 2,975 samples/s**（65 万参数 MLP，10 万样本 ×3 epoch = 100.8s）
- 外推：全 A 股 ~1900 万样本（~5000 只 × 2010-2026 日线）× 3 epoch ≈ **5.3 小时**（纯 GEMM 理论，未计特征/IO/验证）
- 旧版 Python 侧：代码不可复现（3 bug），真实 top=50 训练被切分成 ≤580s 前台段才能跑完——**量级差距 ≥10×**

## 2. 实施路线（纳入棘轮，继续 500 轮）

| 轮次 | 目标 | 关键产物 | 验收 |
|---|---|---|---|
| **R95 ✅** | 训练链路诊断 + 吞吐基准 + 旧版根因链 | `bench/bench_train_throughput.py`；路线图本文档 | 证据链完整：旧版 IC≈0/3bug；quanta 2,975 samples/s |
| **R96** | 真实数据管道：全 A 股拉取缓存 + 特征集 mmap 导出 | `presets/ashare/` 新 preset：`fetch_all.py`（BaoStock 日线全池）+ `features_mmap.py`（紧凑二进制特征集） | 5000 只 × 全历史日线缓存落地；特征集可流式读取 |
| **R97** | quanta C 三模态训练链路打通（合成→真实） | `presets/ashare/train_quanta.py`：quanta 层建网 + walk-forward + 早停/restore-best + IC/AUC/回测 | top=50 真实数据样本外 IC 显著 > 旧版（目标 IC>0.02） |
| **R98** | 规模化实证：top=50 → 300 → 全 A | 三档训练基准 + 诚实边界报告 | 全 A 1900 万样本训练可行性 + 时长实测 |
| **R99+** | 信号升级：GQA/gla 长历史建模、int8 训练、成对/排序损失 | 逐轮棘轮 | 样本外 IC/回测提升，无泄漏反证 |

## 3. 诚实边界（写进交付物）
- 全 A 股**日线**全历史（2010–2026）CPU 训练可行（小时级）；**分钟级**数据（~86 亿行）超出本沙箱，不在本期范围。
- 弱有效市场下，纯价格/财报信号的样本外 IC 天花板低（旧版 IC≈0 是常态）；目标不是"跑得动"，而是"跑得动 + 信号可验证 + 无泄漏"。
- 训练时长外推基于纯 GEMM 吞吐；特征提取、验证、回测的 IO 开销将显著放大实际时长，R98 给实测值。

## 4. 已修缺陷（R95）
- `presets/trimodal_net/model.py`：`Tensor._prev` 过滤非 Tensor 子节点（ndarray 不可哈希）；`conv1d_causal` 接受裸 ndarray 输入自动包 Tensor。（第 3 个 Linear/Tensor 混合 matmul bug 仍存在——旧版整体已不可复现，迁移到 quanta 底座为根治方案，不继续修补 Python 侧。）

## 5. 落地进度（R96–R97，2026-08-19 实测）

### R96 数据管道（部分落地）
- `presets/ashare/fetch_all.py`：全 A 股日线拉取（新浪 hfq，增量缓存 + 断点续跑 + 串行节流 + 重试）
- **实际数据源状态（诚实记录）**：BaoStock login 服务器不可达；东财接口沙箱出口拦截；中证官网 `index_stock_cons` HTML 结构失效；**新浪 spot 曾返回全 5546 只后被 IP 封禁（5-60 分钟解封）**，日线接口未封（0.5s/只稳定）；**上交所官方 `stock_info_sh_name_code` 可用（1699 只沪市）**；深交所官网 SSL 失败
- 已落地：沪市 **1699 只全历史日线缓存**（后台拉取完成，`/workspace/data_ashare/raw/`）；深市待新浪 spot 解封后补齐（断点续跑自动跳过已拉沪市）
- **事故记录（诚实）**：曾误用过滤脚本把 5546 只股票池缓存覆盖为空——已通过上交所官方列表 fallback 恢复（1699 沪市）；深市列表将在 spot 解封后恢复

### R97 quanta C 训练链路（已打通，首次真实数据训练）
- `presets/ashare/train_quanta.py`：缓存日线 → 严格因果技术特征（8 维×60 窗口，收益/动量/波动/量价，零未来函数）→ 标签（未来 5 日收益方向）→ 时间 walk-forward（60/15/25）→ **quanta C 底座（Linear 堆）训练 + restore-best + IC/AUC 评估** → 模型落盘 `quanta_ashare_v1.qmd`
- 实测（40 只沪市，13.4 万训练样本，6 epoch）：训练收敛 loss 0.72→0.65；**train AUC 0.679/IC+0.30；样本外 val IC -0.003 / test IC +0.003（≈0）**
- **信号结论（诚实，非 bug）**：纯技术面 MLP 在 A 股弱有效市场下样本外 IC≈0，与旧版（test IC -0.002）互相印证——"跑得动"与"有信号"是两件事。要拿正 IC 需：① 多模态（基本面/宏观，旧版 tri-modal 结构）② 注意力/QK-Norm/GLA（quanta 已有 `_norm` 层族，待暴露到 python 封装）③ 排序/成对损失 ④ 更大池（拉取中）

### 下一步（R98–R99）
1. 深市补齐 → 全 A ~5500 只池
2. quanta python 封装暴露 `mha_new_norm`/`gqa_new`/`gla_new`/`transformer_block_new_norm` → 注意力模型训练（治 IC≈0 的关键升级）
3. 多模态特征（复用 trimodal 的 fund/macro）+ 成对/排序损失 + walk-forward 严格验证
4. 全 A 池规模基准（top=300 → 全 A）

---

## 6. 落地进度（R101–R106，2026-08-19 晚场）：CPU 大规模并行 + 注意力训练

### 底座级成果（实测）
| 轮次 | 成果 | 证据 |
|---|---|---|
| R101 | 并行扩展基准：GEMM 甜点 **4 线程**（非旧"8 封顶"），>4 线程缓存/SMT 衰减 | 2048³：4T=77.6 GFLOPs；32T=51.4 |
| R102 | **GEMM 线程自适应（FLOPs 分档 1/2/4 + 显式 num_threads）** + 库级全局封顶 8→4 | 默认环境训练 **636→6256 samples/s（9.8×）**；2048³ GEMM 外部 32T 下 51.4→79.2（+54%）；`make test`/`asan` 全绿 |
| R103 | **1.34 亿参数 Transformer CPU 训练实证**（收敛、3.3GB） | `bench/bench_train_large.c` |
| R104 | 图执行池化尝试 → 无收益 → 回退（诚实负结果） | 42.3 vs 44 GFLOPs |
| R105 | batch 扫描：固定开销占比 ~8%；修正判断：混合负载 ~64% GEMM 上限已合理 | batch=32 仅 +8% |
| R106 | 注意力层 Python 绑定（mha/gqa/gla/transformer_block）+ **特征构建 316×** + **NaN 数据质量根因修复** + 注意力模型真实 A 股训练跑通 | 380s→1.2s（全 A 3 分钟）；样本外 IC≈0（诚实） |

### 双线并进状态
- **CPU 大规模并行**：GEMM 自适应已交付（9.8×）；下一步 int8 训练 / 前缀缓存。
- **全 A 股训练**：数据管道（沪市 1699 只缓存 + 特征 316× + 质量门禁）+ 注意力训练链路全部打通；**样本外 IC≈0 是弱有效市场现实**，治信号需多模态 + 排序损失（R107 起）。
