# Quanta v1.0.0

零外部依赖（libc + libm + 可选 OpenMP）的纯 C 深度学习/机器学习底座，面向 CPU 与量化研究场景，
附 Python ctypes 封装作为 vibe-coding 入口。

**v1.0.0 是开源首版**：此前在内部经 v6→v9.4 多轮迭代，核心是四道正确性门禁
（多线程一致性 / 反向可复现 / 版本自洽 / 对抗验证）——它们保证的不是「跑得快」，
而是「多线程下这台底座算出来的数还能不能用」。历史上根治过 6 类正确性缺陷
（其中 2 类会让前向/反向结果本身就是错的），全部沉淀为常驻门禁。

---

## 30 秒上手

```bash
make -j2 lib tests        # 构建（零依赖；-Wall -Wextra -Werror）
make test                 # 43 项正确性用例
make gates                # 多线程一致性 + 反向可复现 + 版本自洽 + 对抗验证
make sweep                # 同一套二进制在 OMP 1/2/4/8 线程下全绿（CI 必配）
make focused              # 单点聚焦验证台（dbg 系列）
make pycheck              # Python 自测（含"头/库版本必须一致"检查）
make asan ubsan tsan      # 三类 sanitizer 门禁
make test OPENMP=0        # 去掉并行后语义仍自洽
# 自主发现引擎（18+ 探针：差分/代数/NaN合同/gradcheck/int8/KV/随机图）：
make engine && ./tools/qrun.sh
```

## 这个库能做什么

| 层 | 内容 |
|---|---|
| 张量/自动微分 | 任意 N 维 float32 张量（显式 stride/视图）、define-by-run 反向 |
| 算子 | 140+ 个：GEMM/卷积(1D 因果 + 2D valid)/norm/注意力/池化/广播/散播/序列化，绝大多数带反向 |
| 融合 | Linear+act、BN+act、RMSNorm+residual |
| 层与模型 | Linear/BN/Conv/LSTM/GRU/MHA/GQA/GLA/Transformer block/SwiGLU/KAN/Sequential/Model |
| 训练 | 12 类优化器（含 Lion/Muon/AdEMAMix/Schedule-Free 系）、warmup+cosine、梯度裁剪、梯度检查点、自动 batch、图换出 |
| 推理 | KV-cache 自回归生成（fp32/int8、int8 KV、mmap 零拷贝加载、长上下文） |
| 量化特优 | 严格因果特征、walk-forward、含成本回测、Sharpe/Sortino/MaxDD、截面算子、因子中性化 |
| 量化数值 | GGML Q8_0 族块量化（`q_blockquant`，误差界门禁） |
| 研究指标 | purged-kfold+embargo、Deflated Sharpe、CSCV-PBO（`q_research`） |
| 设备 | 运行期 CPUID/HWCAP 派发（AVX-512/AVX2+FMA/NEON/标量），缓存与 cgroup 自适应分块 |

## 关键 API（C）

```c
#include "q_ops.h"
/* 矩阵乘一律走形状契约校验，A@Wᵀ 用 q_matmul_t */
Var *y = q_matmul(x, W);              /* [N,K] @ [K,M] */
Var *logits = q_matmul_t(h, lm_head, 0, 1);  /* [N,D] @ [V,D]ᵀ —— LM head 的正确写法 */
Var *z = q_add(y, b);                 /* 广播 */
var_backward(loss);                   /* loss 为 NULL 时明确报错而非段错误 */
printf("%s\n", q_version());          /* "1.0.0" */
```

## Python

```python
import sys, importlib.util, os
spec = importlib.util.spec_from_file_location("quanta", "python/quanta.py")
Q = importlib.util.module_from_spec(spec); sys.modules["quanta"] = Q; spec.loader.exec_module(Q)
print(Q.version())          # (1, 0, 0)；加载到旧 .so 会直接抛 RuntimeError
```

## 目录

```
include/            22 个头文件（q_version.h 提供头/库一致性自检）
src/                22 个 .c，约 15k 行（含块量化与研究指标模块）
tests/              门禁与正确性用例（43 个）
tests/focused/      单点聚焦验证台（dbg 系列）
bench/              吞吐基准与历史数据
python/             ctypes 封装 + cookbook
repro/              历史 bug 复现材料
tools/              自主发现引擎探针床、基准与门禁工具（含审计留痕的 patch_*.py）
deliverables/       证据表、棘轮日志、已知残缺清单、路线图、免责声明
```

## 边界（务必读）

`deliverables/已知残缺清单.md` 是最新修订版，其中：
- 无 GPU / 无混合精度训练 / 无分布式；纯 CPU float32（int8 仅推理）
- `q_matmul` 系不支持批量矩阵乘（bmm）；注意力靠展平
- 归约类算子为可复现性付出额外内存（见清单 [P4]）
- **ARM/NEON 路径未实测**（无交叉工具链）——未获取 ≠ 已验证
- 量化/回测输出是工具与指标，不构成投资建议（见 `deliverables/免责声明.md`）

## License

MIT，见 [LICENSE](LICENSE)。
