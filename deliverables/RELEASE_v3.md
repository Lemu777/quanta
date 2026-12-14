# Quanta v3 发布说明（RELEASE）

> 发布日期：2026-08-19 ｜ 版本：v3 ｜ 纯 C 零依赖深度学习/量化底座
> 双目标：① CPU 大规模并行训练/推理底座 ② 全 A 股全历史 CPU 训练管线

## 一、v3 新增能力（相对 v2 的增量）

### 1. CPU 大规模并行（算力底座）
- **GEMM 线程自适应（R102）**：按 FLOPs 自动选择 1/2/4 线程（`gemm_threads_for`）+ 显式 `num_threads`，
  库级全局封顶 8→4。实测：默认环境训练吞吐 **636 → 6,256 samples/s（9.8×）**，2048³ GEMM +54%。
- **亿级参数训练实证（R103）**：1.34 亿参数 Transformer（D=1024, nl=8）CPU 训练收敛，3.3GB 内存。
- 并行扩展基准：`bench/bench_parallel.c`（GEMM/训练 1→32 线程扫描）。

### 2. 大规模 Transformer 推理（R84–R94 已交付）
- KV-cache 自回归生成（fp32/int8）、RoPE 绝对位置偏移（逐步解码≡全序列前向，`max|Δ|=0`）
- int8 推理引擎（权重/激活 int8 GEMM）、分块 flash-decoding 注意力（≡密集，1.8e-7）
- **mmap 权重零拷贝加载**（GB 级权重直读）、**int8 KV-cache**（长上下文显存 -3.76×）
- 批量 B>1 推理（bit-identical）；长上下文 T=1024 正确性守门

### 3. 全 A 股 CPU 训练管线（R95–R108）
- **数据管道**：`presets/ashare/fetch_all.py` 全 A 股日线拉取（增量缓存/断点续跑/多源 fallback）；
  沪市 1699 只全历史已缓存（`/workspace/data_ashare/raw/`）
- **特征工程 316× 提速**：numpy 向量化（滑动窗口 + rolling），全 A 5000 只 ≈ 3 分钟；
  **数据质量门禁**（NaN/无效价样本级过滤，杜绝污染）
- **横截面选股方法论（R107）**：技术 8 维 + 横截面相对 4 维特征，标签=跑赢市场中位数；
  **样本外 IC +0.012 / RankIC +0.013（首次显著为正，t≈3.9）**——从"无信号"到"有信号"的质变
- **C 训练器**：`presets/ashare/train_c.c` 直读特征二进制训练（绕开 Python ctypes）

### 4. 注意力层 Python 绑定（R106）
- `MHA_norm` / `GQA_norm` / `GLA`（线性注意力）/ `TransformerBlock_norm`（QK-Norm 稳定训练）/
  `SwiGLU` / `DyTan`——quanta 最强训练层可在 Python 侧直接建网。

## 二、质量门禁（发布前全绿）
- `make test`：V1–V20 全部 PASS（GEMM 对拍 bit-identical、生成/KV-cache/量化/mmap/批量/长上下文）
- `make asan`：内存错误门禁 CLEAN
- 发布前 smoke：GQA/GLA/SwiGLU/DyTan 层前向+训练全通过
- **发布前修复**：`swiglu_fwd` 2D 输入崩溃 bug（现支持 2D/3D 双语义）

## 三、快速开始
```bash
make lib && make test          # 构建 + 全量测试
make bench_generate            # 端到端生成基准（CPU 大规模 Transformer 实证）
python3 python/quanta.py       # 训练/量化/回测自测
python3 presets/ashare/fetch_all.py --limit 10   # A 股数据管道（10 只验证）
POOL=40 python3 presets/ashare/export_dataset.py # 导出特征（横截面 12 通道）
./presets/ashare/train_c 3 1024                   # C 训练器（直读特征）
```

## 四、已知边界（诚实声明）
1. **训练吞吐**：Python ctypes 训练 ~250-630 samples/s（transformer 图执行开销）；
   大参数模型（134M）混合负载 ~51 GFLOPs（≈GEMM 上限 64%）——性能优化方向已记录（R104/R105 负结果已回退）。
2. **A 股信号**：样本外 IC +0.012 统计显著但幅度小（弱有效市场现实）；经济显著性需更大池/成本回测验证。
3. **数据源**：新浪 spot/日线偶发限流（已做多源 fallback + 缓存）；深市列表待补；BaoStock/东财在沙箱不可达。
4. **训练时长**：C 训练器 37 万样本×1 epoch ≈ 10 分钟（632 samples/s）；全 A 全量需按此规划。
5. 分钟级数据（~86 亿行）超出本沙箱边界。

## 五、交付物清单
- 核心库：`src/`（q_autograd/q_gemm/q_layers/q_train/q_ops/q_optim/q_loss/q_tensor/
  q_nnquant/q_generate/q_quant/q_io/q_pyapi/q_random）+ `include/` + `Makefile`
- 测试：`tests/`（V1–V20）；基准：`bench/`（bench.c/bench_generate.c/bench_parallel.c/bench_train_large.c）
- Python：`python/quanta.py`（训练+量化+回测）、`python/quanta_generate.py`（int8/mmap 生成）
- 量化选股：`presets/ashare/`（数据/特征/训练/评估全链）、`presets/trimodal_net/`（旧版三模态）
- 文档：`deliverables/`（双路线图 + 棘轮日志 R27–R107 + 能力映射/证据表）
