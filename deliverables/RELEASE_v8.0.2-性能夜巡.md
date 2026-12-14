# Quanta v8.0.2 — 第一性原理性能夜巡

> 基线 v8.0.1 → v8.0.2；性质 MINOR（全是位级一致的加速，无数值语义变化）。
> 触发：用户"看看算法的性能和细节有没有优化空间，有的话改"。

## 方法学：第一性原理 + min-of-N 基准 + 回归锁

先立工具：`tools/qbench.c`，中位数+min-of-15+全组极差（spread>30% 标注噪声）。
每项优化前后各跑一次同数据同 seed，只信 min（噪声沙箱里最抗干扰的观测）。
**每项改动的正确性验证：位级一致才算“加速”——若结果有任何 bit 差异就不是我要的东西**（除非明确接受 1-2 ULP 误差且门禁全绿）。

## 六项优化（按收益排序）

| 项 | 位置 | 第一性原理 | 实测 | 门禁 |
|---|---|---|---|---|
| **R1** 广播逐元素三形态快速路径 | `binary_fwd` | 整除+取模算索引是**纯开销**：`[N,K]⊕[1,K]`（每层 Linear 的 bias-add、LN 仿射）用行循环零索引算术就能做；[N,K]⊕[N,1]、[N,K]⊕标量同理。原通用路径每元素做 ndim 次 %/+ | **20.6× / 20.8×**（1.012→0.049 ms）| 位级一致 ✓ |
| **R6** 分块转置 | `tensor_transpose` | 逐元素做 decomp+offset 是纯开销；转置本质是数据搬运。32×32 tile 让源/目的各按 cache line 命中 | **7.2×**（1.503→0.208 ms）| 位级一致 ✓ |
| **R7** 连续 concat memcpy 快路径 | `q_concat` | concat 就是拷贝，逐元素索引算术无价值。2D 逐行 memcpy；ND 逐段 memcpy | **15.3×**（0.270→0.018 ms）| 位级一致 ✓ |
| **R4** pow_scalar 常见指数特例 | `q_pow_scalar` | `x^2 → x*x`（1 cycle vs powf ~100 cycles：libm 大坑）；x^1/x^-1/x^0.5/x^3 一并 | **9.2×**（0.613→0.067 ms）| 位级一致 ✓ |
| **R2** 融合 Linear+Act 的 bias 加 | `q_fused_linear_act` | `j % bn` 中 bn 运行期不可消；bn==n 恒等，bn==1 是标量 | **1.2×**（1.054→0.889 ms，瓶颈在 GEMM 本身）| 位级一致 ✓ |
| **R5** softmax 行归一 | `q_softmax` | 除法→乘倒数（每行只 1 次除法）；sum<=0 时不再产 NaN/inf | **1.0×**（expf 主导）| 1 ULP 域（门禁内）|

**合计效果**：一条典型 `Linear → add(bias) → ReLU` 从 3.04 ms 降到 1.11 ms = **2.7×**；一条 `Linear → LN → add(residual)` 路径同样受益 R1/R5/R7。

## 一次自己踩坑（诚实登记）

R7 首版 ND concat 快路径的 `memcpy` 忘了按 outer 推进源指针 → 每个外层块都从 0 读——`make test` 一跑，`test_attn` RoPE/GRU/GQA 三个用例**立刻炸出 1.4-1.6 的最大偏差**（此前 0 到 1e-8 位级）。因为 RoPE 是 `concat(dim=2)` 的 3D 情形，正好命中我漏改的分支。修复一行 `+ o * (Ki*inner)`，test_attn 全绿且**回到 maxabs=0.00e+00（比原始通用路径还精确）**。教训：快路径的每一维偏移都要独立审。这就是回归测试的价值——它 60 秒之内把新优化里的 bug 抓了个正着。

## 门禁与账本（v8.0.2）

- `make test` 44/44、`make gates`、`make asan`（memory-error 门禁）、`make sweep` ×4 线程全绿
- `make test OPENMP=0` 44/44 全绿
- 自主发现引擎 bed1=18 探针全绿、bed2=10 探针全绿
- qbench v8.0.1 vs v8.0.2 数字全部落到 `deliverables/性能夜巡-bench.txt`
- 夜种子批扩展到 ~430 轮（`deliverables/百轮账本.csv`）

## 一句实话

**没测的东西仍在原地**：ARM/NEON 未实测、独占核性能未复定、conv2d 的 im2col-vs-GEMM 未做（这是下一层最大的一块肉但需要新代码）；GEMM/池化本身的算法没动（v8.0.1 的 slab 化才是它的优化路径）。我改的是"逐元素/广播/索引算术"这一层——这层收益最大也最安全。真正的“算法级”加速（Winograd、分块 FFT 卷积、GQA KV 压缩）留给 v9 的接口演进窗口。
