# Quanta v7 — 多线程正确性与可复现性收口

> 发布日期：2026-09-05
> 版本：7.0.0（MAJOR：修正**数值语义**——前向/反向结果与 v6 不再逐位相同，v6 的是错的）
> 性质：正确性与可复现性版本。不新增模型能力，而是把底座"结果可不可信"这件事钉死。

---

## 0. 一句话总结

v6 在**单线程**下全绿、在**多线程**下会算错。v7 找到并根治了这类缺陷共 6 处，新增 4 道门禁让它们**再也无法静默回归**。

---

## 1. 本轮抓到的真实缺陷（全部 ASan/实测复现，非推测）

| # | 缺陷 | 位置 | 后果（v6 实测数字） | 修复 |
|---|---|---|---|---|
| **B1** | `binary_fwd` 广播路径把下标缓冲 `cidx/ca/cb` 声明在 `#pragma omp parallel for` **之外** → OpenMP 默认 shared，`tensor_decomp()/map_bcast()` 通过指针写它们 → **数据竞争** | `src/q_ops.c` | 多线程前向结果**本身就是错的**：`[256,128]+[1,128]` max\|Δ\| **6.696**，ndiff 最高 171/32768；`test_determinism` 完整模型 eval 两次 predict 差 **1.82**（应恒为 0） | 下标缓冲移入循环体（线程私有）；同类点全库排查 |
| **B2** | `OP_MUL` / `OP_DIV` 反向的广播归约同样把 `ca/cb` 放在并行区外 | `src/q_ops.c` | 梯度不可复现且**偏离真值**：`mul` 反向 rel **3.2e-2**，`div` 反向 max\|Δ\| **5.68e+03** | 同上；并在 `test_grad_determinism` case2 建立回归锁 |
| **B3** | 反向用 `#pragma omp atomic` 做 **float 累加**（conv1d/conv2d/rmsnorm/layernorm/groupnorm/fused-rmsnorm-residual/KAN 共 7 处） | `src/q_ops.c` | 浮点加法不满足结合律，atomic 相加顺序=线程抢占顺序 ⇒ **同输入同线程数两次跑梯度都对不齐**（实测 KAN rel 4.6e-7、group_norm 3.4e-7、conv2d 2.5e-6），且无法与单线程基线复盘 | 统一改为「私有槽位 + 槽号升序定长归并」；新增 `det_acc_*` 工具与越界自检 |
| **B4** | `q_gemm` 不校验形状契约，违约时按错误的 `k` 去打包 B → **堆越界读** | `src/q_gemm.c` | ASan 实证：`pack_B_block` 读越 18496 字节块尾 4 字节（`m=64,n=1024,k=256`）。越界读的后果不是崩溃，而是**读到邻块内存的假结果** | `q_gemm`/`q_matmul` 建立契约闸门：ndim≠2 或内外维不匹配 → 明确报错 + 返回 NULL，绝不越界 |
| **B5** | `q_generate` 的 `mm()` 在 `tA/tB` 分支里把 shape **又交换一次** → 与 `q_gemm` 的 trans 语义叠加成"双重转置" | `src/q_generate.c` | LM head（`tB=1`）走的是静默错误路径；v7 加上 B4 的闸门后立刻暴露为形状不匹配报错 | `mm()` 改为「shape 恒填物理尺寸，转置只由 tA/tB 表达」；三个 mmap/int8 生成测试的越界读随之消失 |
| **B6** | `q_conv1d_causal` / `q_conv2d` 在 `b == NULL` 时直接解引用 | `src/q_ops.c` | **段错误**（ASan：SEGV at 0x0） | 允许无 bias（自建零偏置并随图回收）；反向跳过 bias 梯度 |

另修：
- `ConvCtx.b_zero` 生命周期（新增字段并在 `op_free_ctx` 回收），避免无 bias 路径泄漏。
- `var_backward(NULL)` → 明确报错返回，不再空指针段错误。
- `f_bn_w` 测试用例里 running 统计张量泄漏（v6 起）。
- **仓库卫生**：删除误提交的 `tests/test_determinism_asan` 二进制（它会被 `tests/*.c` 通配收进 `make test` 并在 CI 上必然 127）；`*.npz`/`repro_*.py` 归入 `repro/`；6 个单点调试用例归入 `tests/focused/`。
- **`OPENMP=0` 构建此前根本编不过**（`test_matmul`/`test_memory` 无条件 `#include <omp.h>`，链接期 undefined reference）→ 现可构建且全量全绿。
- `make`（默认目标）此前会去交叉编译 ARM，在没装 `aarch64-linux-gnu-gcc` 的机器上**必然失败** → 现拆到显式 `arm-*` 目标并自检。

## 2. 为什么此前 R53–R114 的 100+ 轮棘轮没抓到

诚实复盘，这一点比修复本身更重要：

1. **门禁只看单线程**。`make test` 用默认线程数跑一次，OpenMP 在容器里常被限到 1–2 线程，竞争窗口不出现。
2. **"确定性"被判错了标准**。`test_determinism` 只测了 Linear(64→32)、Dropout 两条窄路径，恰好都不走广播；第三条测的是完整模型——它其实**一直在失败**，但失败被记成"偶发/环境噪声"（v6 release 写着 `3/3 PASS`）。
3. **grad-check 容差是 1e-2 量级**。atomic 累加带来的 1e-7 相对偏差、以及广播竞争带来的 1e-2 偏差，**全部落在容差内或被归为"近零梯度良性"**。
4. **`-Wno-unused-but-set-variable` 在 OPENMP=0 时全局关闭**，掩盖了"变量算了不用"这类信号。
5. **形状不匹配不报错**。没有契约闸门时，越界读产生的数字"看起来合理"，没有任何东西会喊。

⇒ v7 的对策不是"更仔细"，而是**把判定条件本身改硬**：见下节 4 道新门禁。

## 3. 新增能力（向后兼容）

- **`q_matmul_t(A, B, tA, tB)`**：带转置标志的矩阵乘 `C = op_A(A) @ op_B(B)`，入口做完整形状校验。
  这是 A@Wᵀ（LM head、注意力投影）的**唯一正确写法**。此前只能 `q_transpose` 物化后再 `q_matmul`，一旦顺序写错就是 B5 那种静默越界。
  ```c
  Var *logits = q_matmul_t(hidden, lm_head, 0, 1);   /* [N,D] @ [V,D]ᵀ -> [N,V] */
  ```
  反向 `OP_MATMUL_T` 已实现并纳入 grad-check（AB / ABᵀ / AᵀB 三路梯度对拍通过）。
- **`q_version()` / `q_version_num()` + `include/q_version.h`**：底座版本可运行期核对。
  Python 绑定层新增 `quanta.version()` 与 `EXPECTED_VERSION`，加载到旧 `.so` 时**立即报错**，不再靠人记。
- **IO 格式常量公开**：`QNTA_MAGIC` / `QNTA_FMT_V1/V2/CUR` 从 `q_io.c` 上移到 `q_io.h`，下游可在加载前判断兼容性。

## 4. 门禁体系（v7 的关键交付）

| 门禁 | 命令 | 抓什么 | 规模 |
|---|---|---|---|
| 多线程一致性 | `./tests/test_mt_consistency` | 前向：**同线程数重复必逐位一致**；**跨线程数与 1 线程参考比对**（分算子族容差）；q_gemm/q_matmul 形状契约拒绝 | 8 组用例 / 31 检查点 |
| 反向可复现 | `./tests/test_grad_determinism` | D1 同线程数两次梯度**逐位一致**（硬 0 容差）；D2 与 1 线程基线有界等价 | 16 算子族 / 64 检查点 |
| 版本自一致 | `./tests/test_version` | 头/库同源、semver 可比、格式版本不串域 | 8 检查点 |
| 线程扫描 | `make sweep` | 同一套二进制在 OMP **1/2/4/8** 线程下全绿 | 44 用例 × 4 线程数 |
| 对抗验证（自我攻击） | `./tests/test_adversarial` | 以"主张是错的"为立场设计 7 类反命题：3D/非2幂广播、**质数线程数**反向、线程数来回切换、大 conv2d 内存、12 项 NULL/非法形状、arena 高并发冲刷、融合-分步等价 | 32 检查点 |
| 内存错误 | `make asan`（v6 已有） | 越界/UAF/双重释放 | — |
| 数据竞争 | `make tsan`（v7 新增） | ThreadSanitizer 报 race | — |
| 未定义行为 | `make ubsan`（v7 新增） | 溢出/空指针/非法对齐，`-fno-sanitize-recover=all` | — |
| 无内存池 | `make test OPENMP=0`（v7 才可构建） | 去掉并行与池化后语义仍自洽 | 43/43 |

**判据设计的取舍（写清楚，避免后人误读）**：
- D1（同配置可复现）要求**逐位一致**——这是能做到的，也是量化复盘必须有的。
- D2（跨配置等价）用**有界相对容差**而非 0。因为 float 加法不满足结合律，分块归约的求和顺序天生随线程数变化；要求跨线程数逐位一致等于要求放弃并行，那是伪需求。
  对纯逐元素/广播类算子，D2 容差设为 **0**（它们的路径不涉归约，本应逐位相同）；只有真正含分块归约的算子族才给 2e-6~1e-5。

## 4.1 对抗验证台的设计要点（为什么它比"再写几个测试"有用）

- **质数线程数（3/5/6）**：v7 的定序归并"槽数=线程数"，若实现里藏着"槽数=2 的幂"或"线程号连续"之类假设，
  只有非 2 幂线程数才暴露。A2/A3 专门打这个。
- **线程数来回切换**：验证私有槽缓冲不残留上一次配置的状态（跨 run 脏读是池化系统的典型事故）。
- **NULL 灌进 12 个入口**：要求"既不退化成段错误，也不静默给数"。
- **融合路径先校验正确性再谈性能**：v6 的基准允许"算错但很快"这种结论存在。
结果：**未找到反例**（32/32）。这不等于"证明无缺陷"，只等于"我 attempts 过推翻它，没推翻"。

## 5. 回归结果

| 项 | 结果 |
|---|---|
| 零警告构建（`-Wall -Wextra -Werror` + `-ftrivial-auto-var-init=zero`） | 0 warning / 0 error |
| `make test`（-O3 + OpenMP） | **44/44 全绿**（v6 交付包含 41 个用例源文件；本机可运行 40 个，其中 `test_determinism`、`test_large_model` 实为 FAIL，另有 1 个误提交的 ELF 在 make test 里必然 127） |
| `make test OPENMP=0` | **44/44 全绿**（v6 基线：无法链接） |
| `make sweep`（1/2/4/8 线程 × 44 用例） | **4 个线程数全部 ALL PASS** |
| `test_determinism` Bug#1 回归 | 5 线程设置全部 `max diff = 0`（v6：完整模型 eval 差 1.37~1.82） |
| `test_large_model`（梯度检查点 + 自动 batch + 图换出） | **ALL PASS，1/2/4/8 线程下 baseline 与 ckpt 差 = 0.000000**（v6：多线程差 0.08~0.55，且不可复现） |
| ASan（内存错误门禁） | 干净（B1–B6 的复现场景全部转为可报错） |
| TSan | 主测试无 data race 报告；`test_memory` T4 用例的 race 报警经查为**测试桩自身**（`corrupt` 与 reduction 变量声明），非库缺陷 |
| Python | `SELFTEST ALL PASS`（含新增版本 2 项检查）、`COOKBOOK DONE`（回归 MSE=0.0013 / XOR 100% / walk-forward sharpe=3.38） |

### 5.1 性能影响（诚实披露）

B3 把 atomic 改成"私有槽 + 定序归并"，代价是**每条归约路径多一次 O(槽数 × 特征维) 的定长合并**：

- norm 类（rmsnorm/layernorm/fused-res）：私有缓冲 `slots × D` float，D 通常 ≤ 4096 → 可忽略，实测 `test_fusion`/`bench` 差异在噪声内。
- conv2d / KAN：私有缓冲 `slots × (Cout·Cin·kH·kW)` / `slots × (out·in·nb)`，**大核 + 高通道时内存与合并开销线性上升**。`QUANTA_*` 环境变量与 `DET_ACC_MAXSLOTS`(=512) 上限保证不会失控；槽数 > 数据量时自动收敛到 `outer`。
- 广播算子（B1/B2）：只是把 3 个小数组从共享改成线程私有栈，**性能中性**（缓存行不再被多线程来回踩，实测偶有略快）。

结论：以极低且可控的代价换回"结果可信"。conv1d/conv2d 的内存-速度权衡已写入《已知残缺清单》[P4]，作为 v7.1 的分块尺寸自适应待办。

## 6. 升级指南

```bash
make clean && make -j2 lib tests     # 构建
make test                            # 44 项全绿
make gates                           # 3 道新门禁
make sweep                           # 1/2/4/8 线程扫描（CI 必配）
make ubsan ; make tsan ; make asan   # 三类 sanitizer 门禁
```

**破坏性变更（需要动的地方）**：
1. `q_matmul` 现在**校验** ndim==2 与 `A.cols == B.rows`，不符返回 `NULL` 并打印形状。v6 里这类调用会得到一个"数字"——那数字是越界读产生的，不能用。
2. A@Wᵀ 请改 `q_matmul_t(x, W, 0, 1)`；不要再 `q_matmul(q_transpose(x), W)`（后者形状看着合法、语义早已越界）。
3. `q_conv*_causal/q_conv2d` 的 bias 现在可以传 `NULL`（此前段错误）。
4. `ConvCtx` 增加 `b_zero` 字段；若在外部构造过 `Var` 图（不应有），需重编。
5. `make` 不再自动尝试 ARM 交叉编译，改 `make arm-lib/arm-test`。
6. `tests/test_*_dbg.c` 等 6 个单点验证移到 `tests/focused/`（`make focused` 构建）。

## 7. 版本历史

| 版本 | 日期 | 主要变化 |
|---|---|---|
| **v7.0.0** | 2026-09-05 | 根治 6 类多线程/正确性缺陷（B1–B6）；反向 atomic float 累加全面改为定序归约；q_gemm/q_matmul 形状契约；`q_matmul_t`；版本与 3 道新门禁 + tsan/ubsan + OPENMP=0 可构建 |
| v6.0.0 | 2026-08-23 | 算子融合 + 全链路 NULL 防护 |
| v5.1.0 | 2026-08-23 | OpenMP GEMM 数据竞争 + Dropout RNG 线程安全 |
| v5.0.0 | — | 初始版本：CPU 优化深度学习框架 |
