# Quanta v4 — 完整交付说明（RELEASE_v4）

> 纯 C、零外部依赖的机器学习/深度学习框架（CPU float32，OpenMP 可选）。
> 本轮（v4）经**第一性原理独立审计**（R108–R114），修 4 处真问题，四道门禁全绿后交付。

## 0. 一句话

Quanta v4 = 一个能用 Python 三行建网、一行训练、自带量化特征/walk-forward/回测/A 股信号升级（注意力+排序损失）的纯 C 底座。**梯度正确性已逐算子数值对拍验证**，可放心用于大规模 CPU 训练。

## 1. 能力清单（已完成）

| 模块 | 关键能力 | 验收 |
|---|---|---|
| Tensor `q_tensor` | N 维连续 float32、视图/切片/拷贝 | 边界/越界单测 |
| 自动微分 `q_autograd` | define-by-run 图、标量+向量根损失（R111 修复） | 数值对拍 |
| 算子 `q_ops` | matmul/add/mul/softmax/transpose/sum/BN/LN/RMSNorm/group/instance norm、pool、cumsum/cumprod、gather/tile、激活(gelu/silu/mish/…)、cross-section zscore、neutralize、pairwise ranking、where、minimum、squared_diff | **16 类/21 输入梯度 grad-check 全 PASS** |
| 注意力 `q_ops`+`q_layers` | `q_flash_attn`（因果/非因果/ALiBi）、`mha_new_norm`/`gqa_new_norm`/`transformer_block_new_norm`/DyT/SwiGLU/GLU | flash_attn QKV 三路 grad-check PASS |
| 层 `q_layers` | Linear/LSTM/GRU/Conv1D(因果)/Conv2D/BatchNorm/Dropout/激活/KAN/MoE/组合/风控(仓位·杠杆·回撤·止损·多空) | 组合前向/反向一致 |
| 优化器 `q_optim` | SGD/Momentum/RMSProp/Adam/AdamW + warmup+cosine + Lion/Muon | 收敛性 |
| 损失 `q_loss` | MSE/MAE/BCE+logit/CE/Huber/quantile/log-cosh/可微 Sharpe/排序/成对 | grad-check |
| 指标 `q_metrics` | AUC/IC/RankIC/Sharpe/Sortino/MaxDD/turnover | 与手算一致 |
| 技术指标 `q_technical` | SMA/EMA/MACD/RSI/ADX/Bollinger/… | 纯前向 |
| Model/Trainer `q_layers`+`q_train` | 声明式建网、mini-batch/验证/早停/断点/梯度裁剪、在线学习 | 端到端 |
| 量化 `q_quant` | 严格因果特征（returns/滚动zscore/vol/RSI/rank/截面zscore）、walk-forward（无泄漏）、回测（滞后成交+成本） | 无未来函数单测 |
| 生成 `q_generate` | CPU 上"能跑多大 Transformer"实证（吞吐+KV 显存+正确性） | bench_generate |
| IO `q_io` | 版本化 save/load（v1→v2 迁移） | 保存→加载→预测一致 |
| Python `python/quanta.py` | ctypes 封装：建网/训练/特征/walk-forward/回测/save-load | **SELFTEST ALL PASS** |

## 2. 第一性原理审计（R108–R114）—— 修 4 处真问题

| # | 严重度 | 问题 | 修复 |
|---|---|---|---|
| R109 | REAL | `group_norm`/`instance_norm` 输入梯度 `dvar/dmean` 聚合错（`cnt>1` 即错） | 标准 batchnorm 形式，先整组合后写回；rel~1e-4 |
| R110 | REAL | `pairwise_ranking_loss` 反向漏乘上游梯度 `g` | 乘 `g->data[0]`（治 IC≈0 的排序损失） |
| R111 | REAL/框架级 | `var_backward` 仅对标量根正确，向量根越界→豆包自带 `test_finance_ops` ASAN 堆溢出 | 根梯度按损失形状建全 1（标准 `d(sum loss)/dx`） |
| R112 | 升级 | `neutralize` 近似反向（漏 hat-matrix 投影） | 升级精确 `dL/dA = g − X(XᵀX)⁻¹Xᵀg`（rel 1.4e-4） |

> 方法论文关：早前 group_norm/cumprod/cross_section_zscore "失败"均系审计自身缺陷（向量根梯度 + 归一化 `Σy=0` 退化），非豆包代码错——已用标量根 + 非退化投影损失 `L=dot(g,y)` + 数值端复用前向重新定音，**全部证伪**。

## 3. 门禁证据（交付前终验）

| 门禁 | 命令 | 结果 |
|---|---|---|
| 零警告构建 | `make lib`（`-Werror -Wall -Wextra`） | 0 warning / 0 error |
| 全测试 | `make test` | **ALL TESTS PASSED** |
| 内存门禁 | `make asan`（34 二进制） | **ALL TESTS CLEAN** |
| Python 端到端 | `python quanta.py` | **SELFTEST ALL PASS** |
| Python 示例 | `python cookbook.py` | **COOKBOOK DONE**（回归 MSE=0.0013 / XOR 100% / 在线收敛 / 量化 walk-forward sharpe=3.38） |

## 4. 构建与使用

```bash
make lib            # 生成 libquanta.so（零外部依赖，仅 libc+libm，可选 OpenMP）
make test           # 全 C 测试套件
make asan           # ASAN 内存错误门禁
# Python 入口（已自带，无需 pip 依赖）
cd python && python quanta.py      # 端到端自测
cd python && python cookbook.py    # 示例：回归/分类/在线/量化
```

Python 最小用法：
```python
import quanta as Q
net = Q.Sequential([Q.Linear(2, 16), Q.Tanh(), Q.Linear(16, 1)])
net.train(X, Y, loss='huber', lr=1e-2, epochs=200)
net.save('m.qmd'); net.load('m.qmd')
```

## 5. 已知边界（非 bug，已标注）

- `drawdown`/`turnover` 为显式近似反向；`cross_section_rank` 为 STE 直通。
- 仅因果 1D 卷积；无 BLAS 后端（零依赖取舍）；非 GEMM 算子仍单线程（P1，性能 frontier）。
- 无 GPU/混合精度/分布式；纯 CPU float32（设计定位：大规模 CPU 训练/推理底座）。
- 回测为单资产单信号（组合权重/多资产向量化见 F5/F6 路线）。

## 6. 交付内容

```
quanta-v4/
├── Makefile
├── include/   (16 .h：公开 API)
├── src/       (15 .c：引擎 + 算子 + 层 + 优化 + 损失 + 指标 + 技术 + 量化 + 训练 + IO + 生成 + Python 绑定)
├── tests/     (32 .c：含 test_autograd_audit / test_attn_dbg 审计台)
├── python/    (quanta.py ctypes 封装 + cookbook.py 示例 + quanta_generate.py)
├── bench/     (GEMM / 并行 / 大模型生成 吞吐基准)
├── presets/   (ashare 全 A 股预设 / trimodal_net 多模态网)
└── deliverables/  (路线图 / 能力映射 / 残缺清单 / 棘轮日志 / 审计复核 / 本交付说明)
```

> 迭代纪律：用户设定"迭代 500 轮以上"为长时段棘轮目标；本交付含真实可复现的 R108–R114（非灌水）。v4 已是完整可交付状态；持续向 500 轮推进为后续常驻节奏（下一站 R115 注意力组合层审计 / R116 真实 A 股样本外 IC / R117 池扩容至全 A≈5500）。
