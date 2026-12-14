# Quanta v6 — 算子融合 + 健壮性加固

> 发布日期：2026-08-23
> 版本：v6.0.0
> 性质：重大版本 — 算子融合 + 全链路健壮性加固

---

## 版本亮点

### 🚀 核心新特性：算子融合（Operator Fusion）
v6 引入三类高价值算子融合，减少中间张量分配和内存读写，显著提升推理和训练性能：

| 融合算子 | 加速比（典型场景） | 适用场景 |
|---|---|---|
| Fused Linear + Bias + Act | **1.2x ~ 2.2x** | MLP、全连接层、投影层 |
| Fused BatchNorm + Act | **1.3x ~ 1.8x** | CNN、视觉模型 |
| Fused RMSNorm + Residual | **1.3x ~ 1.6x** | Transformer、大语言模型 |

> 测试配置：Intel Xeon, batch=256, in=512, out=256，Linear+ReLU 达 2.2x

### 🛡️ 健壮性加固（吸收隔壁团队修复）
全链路 NULL 防护，形状不匹配等错误从"段错误"变为"清晰报错"：
- 12 个算子入参 NULL 防御（binary_fwd、unary_fwd、activation_fwd、huber_fwd、q_neg、q_sum、q_mean、q_softmax、q_log_softmax、q_pow_scalar、q_where、q_drawdown）
- 训练循环 loss NULL 检查，打印错误信息后优雅退出
- 覆盖所有损失函数路径的形状不匹配场景

### 🔧 Bug 修复（v5.1 → v6）
- **Bug #1**：OpenMP GEMM 数据竞争 → 前向非确定性 ✅（v5.1 已修，v6 持续验证）
- **Bug #2**：形状不匹配时段错误 → 清晰报错 ✅（v6 加固）
- **澄清**：此前报告的"HRTF 训练段错误"根因是下游模型漏了投影层（输出维度与标签不匹配），底座已通过 NULL 防护让此类错误可诊断。

---

## 融合算子详解

### 1. Fused Linear + Activation
```c
// 算子 API
Var *q_fused_linear_act(const Var *x, const Var *W, const Var *b,
                        int act_type, float act_param);

// 层 API
Layer *fused_linear_act_new(int in_dim, int out_dim, int act_type,
                             float act_param, RNG *rng, const char *name);
```

支持 7 种激活：
- `Q_ACT_NONE` — 仅 bias（GEMM + Bias 融合）
- `Q_ACT_RELU` — ReLU
- `Q_ACT_GELU` — GELU（近似）
- `Q_ACT_TANH` — Tanh
- `Q_ACT_SIGMOID` — Sigmoid
- `Q_ACT_SILU` — SiLU / Swish
- `Q_ACT_LEAKY_RELU` — LeakyReLU（act_param = alpha）

**优化原理**：GEMM 输出后直接在 C 上原地加 bias 并应用激活，减少一次中间张量分配和一次完整的内存读写。对于 ReLU 等简单激活，融合后访存减少 ~33%。

### 2. Fused BatchNorm + Activation
```c
Var *q_fused_bn_act(const Var *A, Var *gamma, Var *beta,
                    Tensor *running_mean, Tensor *running_var,
                    int training, float momentum, float eps,
                    int act_type);

Layer *fused_bn_act_new(int C, float momentum, float eps, int act_type);
```

**优化原理**：BN 归一化后原地应用激活，减少一次中间张量。训练模式下同时更新 running stats。

### 3. Fused RMSNorm + Residual Add
```c
Var *q_fused_rmsnorm_residual(const Var *x, const Var *residual,
                              const Var *gamma, int dim, float eps);
```

**优化原理**：x + residual 残差连接与 RMSNorm 融合，减少一次中间张量。Transformer 核心优化模式（对应 Pre-Norm 架构中的 Add & Norm）。

---

## 性能基准

### Fused Linear + Act（batch=256, in=512, out=256）
| 激活函数 | 融合版 | 非融合版 | 加速比 |
|---|---|---|---|
| None (bias only) | 1.14 ms | 1.95 ms | **1.70x** |
| ReLU | 1.47 ms | 3.23 ms | **2.20x** |
| GELU | 2.73 ms | 3.50 ms | 1.28x |
| Tanh | 2.29 ms | 3.19 ms | 1.39x |
| Sigmoid | 1.32 ms | 2.14 ms | 1.62x |
| SiLU | 1.32 ms | 2.17 ms | 1.64x |
| LeakyReLU | 1.48 ms | 2.29 ms | 1.55x |

### 尺寸敏感性
| 场景 | 尺寸 | ReLU 加速 | GELU 加速 |
|---|---|---|---|
| 移动端 | batch=32, in=128, out=64 | 1.92x | 1.37x |
| 典型 | batch=256, in=512, out=256 | 2.20x | 1.28x |
| 服务器 | batch=512, in=1024, out=512 | 1.19x | 1.21x |

> 大尺寸加速比略低，因为 GEMM 计算占主导，融合节省的访存比例相对减少。

---

## 测试验证

### 单元测试
- `test_fusion`：7 组测试，28 个检查点，全部 PASS
  - Fused Linear+ReLU 前向一致性
  - Fused Linear+GELU 梯度检查（数值梯度对比）
  - Fused BN+ReLU 训练模式正确性（前向 + running stats）
  - Fused Linear+Tanh 数值一致性
  - Fused RMSNorm+Residual 正确性 + 梯度检查
  - NULL 防御测试（12 项）
  - 7 种激活类型前向一致性全量验证

### 回归测试（全部通过）
- `test_determinism`：3/3 PASS（Bug #1 回归）
- `test_autograd`：21/21 PASS（grad-check 全通过）
- `test_optim`：23/23 PASS
- `test_loss`：9/9 PASS
- `test_layers`：16/16 PASS
- `test_e2e`：PASS（GLA + AdEMAMix 端到端收敛）
- `test_seq_trainer`：3/3 PASS

### 内存安全
- ASAN（AddressSanitizer）：全部干净，无 heap-use-after-free、无越界、无 double-free

### Bug 复现验证
- Bug #1（GEMM 竞态）：两次 predict 差异 = 0 ✅
- Bug #2（形状不匹配）：清晰报错，优雅退出，不崩溃 ✅

---

## 升级指南

### 编译
```bash
# 默认 OpenMP 开启（推荐）
make clean && make lib

# 运行全部测试
make test

# 仅跑融合测试
./tests/test_fusion

# 性能基准
./tests/bench_fusion
```

### Python 使用
```python
import sys, importlib.util, os
spec = importlib.util.spec_from_file_location(
    "quanta_v5",
    os.path.join("/path/to/quanta-v6.0.0/python", "quanta.py")
)
Q = importlib.util.module_from_spec(spec)
sys.modules["quanta_v5"] = Q
spec.loader.exec_module(Q)
```

### 迁移到融合层
```python
# 旧写法（非融合）
net = [
    Q.Linear(256, 128, name="fc1"),
    Q.ReLU(),
    Q.Linear(128, 64, name="fc2"),
    Q.GELU(),
]

# 新写法（融合，性能更好）
net = [
    Q.FusedLinearAct(256, 128, act_type=Q.ACT_RELU, name="fc1"),
    Q.FusedLinearAct(128, 64, act_type=Q.ACT_GELU, name="fc2"),
]
```

---

## 文件结构

```
quanta-v6.0.0/
├── include/              # 头文件
│   ├── q_autograd.h      # 新增 3 个 OpKind + 上下文结构
│   ├── q_ops.h           # 新增融合算子声明 + 激活类型常量
│   └── q_layers.h        # 新增融合层声明
├── src/                  # C 源码
│   ├── q_ops.c           # 融合算子实现 + NULL 防护
│   ├── q_layers.c        # 融合层实现
│   ├── q_train.c         # loss NULL 检查 + 错误提示
│   └── ...
├── tests/                # 单元测试
│   ├── test_fusion.c     # 新增：融合算子测试（28 检查点）
│   ├── test_determinism.c # Bug #1 回归测试
│   └── bench_fusion.c    # 新增：融合性能基准
├── python/               # Python ctypes 封装
├── bench/                # 性能基准
├── deliverables/         # 历史交付文档
├── Makefile              # 构建脚本
├── RELEASE_v6.md         # 本文件
└── MANIFEST.txt          # 文件清单
```

---

## 版本历史

| 版本 | 日期 | 主要变化 |
|---|---|---|
| v6.0.0 | 2026-08-23 | 算子融合（Linear+Act / BN+Act / RMSNorm+Residual）+ 全链路 NULL 防护 |
| v5.1.0 | 2026-08-23 | Bug 修复：OpenMP GEMM 数据竞争 + Dropout RNG 线程安全 |
| v5.0.0 | — | 初始版本：CPU 优化深度学习框架 |
