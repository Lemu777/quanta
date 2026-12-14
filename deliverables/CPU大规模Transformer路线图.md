# Quanta · CPU 跑大规模 Transformer 路线图（调研 + 实施草案）

> 背景：用户指令"想办法调研，尽最大努力做到让 quanta 可以做到 CPU 跑大规模 Transformer"。
> 本文档盘点 quanta 现状、拆解"大规模"在 CPU 上的真实约束、给出分优先级、可映射到现有代码库的实施计划。
> 配套代码交付见 `src/q_generate.c`（KV-cache 自回归生成）与 `tests/test_generate.c`（正确性 + 基准）。

## 1. "大规模 Transformer on CPU"到底卡在哪

在大显存 GPU 上，"大规模"= 参数多 + 序列长。CPU 上三个硬约束按严重度排序：

| 约束 | 根因 | 量级 |
|---|---|---|
| **显存/内存带宽** | 注意力 O(N²) 显存；权重/激活吃内存；CPU 内存带宽 ~50–100 GB/s（GPU 可达 TB/s） | 决定性瓶颈 |
| **算力** | CPU 单核弱、核数有限；无 tensor-core | 10–100× 慢于 GPU |
| **并行度** | 单节点多核（OpenMP）；无 NVLink/InfiniBand 级互联 | 模型/张量并行代价极高 |

结论：**CPU 上"大规模"的正确打开方式不是和 GPU 比绝对规模，而是"在有限内存下跑尽量长的上下文 + 尽量小的每 token 成本"**。quanta 的纯 C + 零依赖 + 已有 GEMM/注意力/线性注意力底座，正好适配这一路线。

## 2. quanta 现状盘点（已具备 vs 缺口）

**已具备（直接可复用）：**
- 定义即运行 autograd、Var 全局链表管理（`q_autograd.c`）
- AVX2+FMA 分块 GEMM（`q_gemm.c`），8 线程封顶防止 SMT 争用
- FlashAttention 前向/反向（`q_ops.c`，**逐行累加、O(N·D) 显存，不物化 N×N 矩阵**）
- MHA / GQA / RoPE / QK-Norm / SwiGLU / Pre-Norm Transformer Block（`q_layers.c`）
- **GLA 门控线性注意力**（`q_layers.c`）—— 这是 CPU 长上下文的杀手锏，O(N) 计算/显存
- 多头优化器（Adam/Lion/Muon/AdEMAMix/ScheduleFree）、梯度裁剪、warmup+cosine
- 量化 IO、序列化 v2
- **R83 根因级确定性加固**：堆 `calloc` 化 + GEMM 缓冲 `memset` + 栈 `-ftrivial-auto-var-init=zero` + 测试桩喂数据修复 → `make test`×N 全绿、`make asan` 全干净

**缺口（本次方向要补的）：**
1. **无 KV-cache / 自回归生成引擎** —— "跑一个 Transformer"=生成，当前完全没有
2. **无 bf16/int8 GEMM 路径** —— 大模型的吞吐与体积瓶颈
3. **无神经网络量化**（注：`q_quant.h` 是**金融量化**，非 NN 量化，不可混用）
4. **注意力仍是精确 O(N²·D) 计算** —— 长上下文靠 GLA 线性注意力兜底，但 GLA 与 softmax 注意力未做"混合/可切换"
5. **无批处理 / 连续批处理**（continuous batching）推理服务化能力
6. **无模型/张量并行** —— 单节点多核上限，跨节点不在本路线范围

## 3. 四大支柱与具体技术

### 支柱 A：内存——让长上下文装得下（最高优先级）
- **KV-cache 生成**（本次已交付 `q_generate.c`）：自回归逐 token 解码，每层缓存历史 K,V，新 token 仅与 `[cache ++ new]` 注意力。显存从 O(N)→O(已生成长度)，且每步计算 O(1) 而非 O(N)。
- **分块/平铺注意力**：现有 `flash_attn_fwd` 已是逐行 O(N·D) 显存；可进一步加 **flash-decoding 式分块归约** 降低峰值、利于并行。
- **线性注意力（GLA）主线**：对超长上下文（>4k–8k），优先用 GLA 而非 softmax 注意力，复杂度从 O(N²·D) 降到 O(N·D²)。

### 支柱 B：算力——每 token 更便宜
- **bf16 GEMM**：AVX2 无原生 bf16 乘加，但可在 AVX512-BF16（若可用）或"fp32 内部 + bf16 存储"路径做；本机为 AVX2，先走 **fp32 计算 + 半精度权重存储** 省带宽。
- **int8 量化 GEMM**：权重 int8 + 激活 int8，AVX2 的 `vpmaddubsw` 做 8bit 点积，4× 带宽/算力收益；需对称量化 + 反量化缩放。
- **算子融合**：LayerNorm/RoPE/QK-Norm 与相邻 matmul 融合，减少中间张量往返内存。

### 支柱 C：生成引擎——"能跑起来"
- **KV-cache 自回归**（已交付）：贪心/采样解码、RoPE 绝对位置偏移、GQA KV 共享组缓存、逐层缓存管理。
- **前缀缓存（prefix cache）/ 提示复用**：相同 system prompt 复用 KV，多轮对话省算力。
- **连续批处理**（进阶）：多序列共享 batch 维度，动态拼接到最大长度，提升 CPU 利用率。

### 支柱 D：模型规模——装得下大模型
- **神经网络量化**：int8/int4 权重（区分于 `q_quant.h` 的金融量化），权重体积 4×/8× 下降。
- **内存映射权重加载**：`mmap` 大权重文件，按需分页，避免一次性载入撑爆 RSS。
- **梯度检查点**（训练侧）：用算力换显存，训练大模型时重算激活。

## 4. 分阶段实施计划（映射到代码）

| 阶段 | 目标 | 关键文件 | 验证 |
|---|---|---|---|
| **P0（已交付 · R84–R85）** | KV-cache 自回归生成 + RoPE 绝对位置偏移 + 正确性对拍（短 P=16 + 长 P=200 双重对拍，max\|Δlogits\|=0） + 吞吐基准（~16k tok/s） | `src/q_generate.c`, `include/q_generate.h`, `tests/test_generate.c` | KV-cache 输出 ≡ 全序列前向（逐位一致）；tokens/sec 基准 |
| **P1（已交付 · R87–R89）** | int8 GEMM 路径（逐通道对称量化 + 逐行/列 scale + tB 转置） + **int8 推理引擎落地**（权重预量化、激活逐行量化、KV-cache 自回归走 int8 GEMM） | `src/q_nnquant.c`, `src/q_generate.c`（int8 路径）, `tests/test_nnquant.c`（V14）, `tests/test_generate_int8.c`（V16） | int8 GEMM 与 fp32 整体相对误差 <5%；int8 引擎对数几率偏差 3%、KV-cache≡全序列 max\|Δ\|=0、贪心解码序列一致 |
| **P2** | bf16/fp16 权重存储 + fp32 计算的混合精度 GEMM | `q_gemm.c`, `q_tensor.c` | 体积减半、带宽省、数值保真 |
| **P3（已交付 · R88）** | 分块 flash-decoding 注意力（在线 softmax，峰值分数缓冲 O(C·d)） | `src/q_generate.c`（`gen_attention_chunked` + `gen_attention_ref`），`tests/test_attn_chunked.c`（V15） | 分块 ≡ 密集注意力 max\|Δ\|=1.8e-7（8 配置×6 块大小） |
| **P4（部分已交付 · R94）** | 批量 B>1 推理（bit-identical 正确、B>1 下 step≡full 不变式成立）+ 前缀缓存（待做） | `src/q_generate.c`（gen_step_int8 已支持 B>1）, `tests/test_batch.c`（V20）, `bench/bench_generate.c`（B>1 扩展） | B>1 批量≡逐序列 `max\|Δ\|=0`；诚实发现 CPU 批处理不提升聚合吞吐（内存带宽瓶颈，B=1 vs B=4 差异 <3%） |
| **R86（已交付）** | Python ctypes 封装（生成引擎 Python 可用，零额外依赖） | `python/quanta_generate.py` | Python 侧复现 KV-cache ≡ 全序列前向 max\|Δ\|<1e-2 |
| **R90（已交付）** | int8 生成引擎的 Python ctypes 闭环（`quantize_int8`/`step_int8`/`forward_full_int8`/`generate_int8` + 自测） | `python/quanta_generate.py` | Python 侧复现 int8 近似 fp32 误差 0.024、KV-cache 逐位一致 |
| **R91（已交付）** | **mmap 权重零拷贝加载**（`gen_model_save` 序列化 fp32/int8/scale + `gen_model_load_mmap` 零拷贝映射 + `gen_in_mmap` 统一释放）+ Python 侧 `save_model`/`load_model_mmap`/`get_dims` | `src/q_generate.c`, `include/q_generate.h`, `tests/test_mmap_weights.c`（V17）, `python/quanta_generate.py` | mmap 加载 byte-identical（fp32/int8/KV-cache step 与原 max\|Δ\|=0）；错误路径返回 NULL 不崩溃；ASAN 干净 |
| **R92（已交付）** | **KV-cache int8 量化**（K/V 逐 (b,h,pos) 对称量化 + 每位置 scale 存储，长上下文显存再降 ~4×；`block_run` 按 `K8!=NULL` 自动路由，fp32 路径不变） | `src/q_generate.c`, `include/q_generate.h`, `tests/test_kvcache_int8.c`（V18）, `python/quanta_generate.py` | int8-KV vs fp32-KV `max\|Δlogits\|=0.072`（相对 4.18%）；生成确定性 0/12；显存降 3.76×；fp32-KV step≡full 仍 `max\|Δ\|=0` |
| **R93（已交付）** | **长上下文实证 + 端到端生成基准**：V19（T=1024 长上下文 KV-cache 一致性守门）+ `bench/bench_generate.c`（吞吐/KV-cache 显存/权重体积/正确性守门，可复现 `make bench_generate`） | `tests/test_longctx.c`（V19）, `bench/bench_generate.c`, `Makefile` | 默认配置（D=256,H=8,dff=512,nl=6,vocab=32000,T=1024）int8 权重 13.5MB、预填充 79 tok/s、解码 47.6 tok/s（21ms）、KV-cache int8 0.63MB（省 3.56×）、守门 `max\|Δ\|=0` |
| **P5（部分已交付）** | 神经网络量化（int8/int4）+ mmap 权重加载 | int8：`q_nnquant.c`+`q_generate.c`（R87–89）；mmap：`q_generate.c`（R91）；int4：待做 | 大模型体积/吞吐基准 |

## 5. 预期收益与诚实边界

- **能做的**：在单台多核 CPU 上，用 KV-cache 跑通中小规模（几十 M–几百 M 参数、上下文数 k）Transformer 的自回归生成；用 GLA 跑更长上下文；用 int8/bf16 提吞吐。这已是"CPU 跑 Transformer"的实质能力。
- **不现实的**：和 GPU 比千亿参数、百万 token 的旗舰规模。CPU 内存带宽与算力是物理上限，本路线聚焦"够用、可复现、零依赖"。
- **最大风险**：bf16 在纯 AVX2 上收益有限（需 AVX512-BF16）；int8 需仔细处理量化误差累积；连续批处理调度复杂度高。均按"先做最小可行、再逐步加难"的棘轮节奏推进，每步双门禁（`make test` + `make asan`）守门。

## 6. 本次已落地（P0）

- `src/q_generate.c` / `include/q_generate.h`：解码器模型（Pre-Norm Transformer 栈 + LM head）、`KVCache` 逐层 K/V 缓存、`gen_step`（单步自回归，带 RoPE 绝对位置偏移、MHA、SwiGLU、KV 追加）、`gen_generate`（贪心解码）、`gen_forward_full`（无缓存全序列前向，用于对拍）。
- `tests/test_generate.c`：KV-cache 逐步解码 vs 全序列前向 **逐位一致**（正确性金标准，短上下文 P=16 与长上下文 P=200 双重对拍）；长上下文吞吐基准。
- 解码注意力直接用 `src/q_generate.c` 内的本地 `attention`（softmax，单 query 对 `[cache++new]` 全 key，无因果掩码），**未**新增 `q_ops.c` 入口——保持生成引擎与训练期 autograd 图解耦的设计意图。
