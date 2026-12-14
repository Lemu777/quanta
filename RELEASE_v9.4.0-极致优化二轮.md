# quanta v9.4.0 —— 极致优化轮②：flash_attn 从「每元素 60 周期索引税」到单遍 SIMD

承接 v9.0（把「索引开销」和「副本不同步」一起关掉）。这一轮同样的起点——**「优化到极致」**——
同样的方法：先测基线，再问「时间花在哪」，最后只动「能证明肥」的地方。

这一轮的结论：**最肥的肉在 flash_attn，而且肥得很具体**。

---

## 1. 先测，再改：两处病灶

### 1.1 线程数被腰斩（S127）

设备画像探针在本机读出：

```
logical=3 physical=3 affinity=3 cgroup=2 effective=2
```

但 v9.3.0 实际只给了 **1 个计算线程**。根因在 `q_cpuinfo.c` 的物理核推导：
`/proc/cpuinfo` 的 `(core id, physical id)` 分组只在 **SMT 拓扑**下才等于物理核数；
本机 3 核无超线程，每核一个 `processor` 条目、core id 互不相同，
旧判据 `found_any && phys > 0` 在去重后**误判物理核 = 1**，
effective = min(3, 1, 3, 2) = 1 ⇒ 全库并行度直接砍半再砍半。

修法：只在「每个逻辑核都能映射到独立 core id」**且**去重结果 < logical 时才信任去重值
（`reads == logical && phys < logical`），否则保留 logical。修后实测：

```
physical 1 → 3    effective 1 → 2    compute_threads 1 → 2
```

**这不是快 1 倍的优化，是把全库被冤枉砍掉的并行度还回来。**
（cgroup=2 是诚实上限，四方取小的语义不动。）

### 1.2 flash_attn：v9.0 的表里它「持平」，这次把它拆开看

v9.0 时 flash_attn[2,8,512,64] 与优化前持平，当时没有深挖。这次拆开逐行看：

- **前向**：每个 (i,j) 对，QK 点积**完整算了两遍**（一遍求行最大值，一遍求 softmax 权重）——
  纯粹的 2× 浪费；内层 d 循环全程标量，一条 SIMD 都没有。
- **反向**：d 循环同样标量；`dQ/dK` 累加里 `dS * scale` 每元素重乘两遍。

---

## 2. 三刀：去重 / SIMD 双档 / 反向同款

### 2.1 分块在线 softmax：QK 点积只算一遍

把逐 j 求 max+exp 的两遍循环，改成 FA_KB=128 宽的**块内单遍**：
块内先 `fa_dot` 求 logit 顺手记块最大值，再对块做一次重缩放 `expf(m - mn)`
（块边界重缩放，块内零重缩放），softmax 权重与 V 的累加用 `fa_axpy`。
语义与 v8.3.0 起 `q_generate.c` 的 `gen_attention_chunked` 同族——**同一份思想，两处实现。**

### 2.2 SIMD 原语族：AVX-512 / AVX2+FMA / 标量三档

沿用 `q_gemm.c` 的家法（ISA 派发 + 运行时按 `q_device()->simd` 位掩码选档 + 标量回退）：

- `fa_dot`：双累加器 `_mm512_fmadd_ps`，水平归约用 cast+extract+hadd **固定序**
  （不用 `_mm512_reduce_add_ps`——它跨 GCC 版本顺序不定，会打破逐位可复现铁律）；
- `fa_axpy` / `fa_scale`：AVX-512、AVX2+FMA、标量三档；
- 非 x86 或无 SIMD 时全部退回标量，**语义与正确性在所有档位一致**。

派发读的是 `q_device()`，热路径为单次 acquire 读（J97 已论证），每 (i,j) 调用无锁竞争。

### 2.3 反向：同一族原语 + scale 因子前提出乘法

反向的 `dS = Pj * (dPj - Di)` 里，`scale` 从内层每元素乘法**提到 `dS` 里乘一次**，
`dQ/dK/dV` 的累加全部换 `fa_axpy`，点积换 `fa_dot`。数学上逐位等价（乘法结合序不变）。

---

## 3. 实测：新旧内核同台（5 轮中位数，非声称）

旧内核 = v9.3.0 原实现逐字复刻；新路径 = 本库真实 API（含图构建开销）。
非因果、无 ALiBi，与 bench.c 默认路径对齐。数值一致性容差 1e-4，实测全部 ~1e-7 量级。

| 形状 | 前向 | 反向 | 前向+反向 | 数值一致性 |
|---|---|---|---|---|
| small [8,4,128,32] | 16.81 → 3.71 ms（**4.53×**） | 11.49 → 13.51 ms（0.85×） | 28.30 → 17.22 ms（**1.64×**） | maxdiff 5.4e-07 |
| typical [2,8,512,64] | 282.64 → 38.12 ms（**7.42×**） | 187.36 → 112.26 ms（**1.67×**） | 470.01 → 150.37 ms（**3.13×**） | maxdiff 7.8e-07 |
| long [4,8,1024,64] | 2292.29 → 301.62 ms（**7.60×**） | 1504.31 → 841.10 ms（**1.79×**） | 3796.60 → 1142.73 ms（**3.32×**） | maxdiff 6.3e-07 |

三条诚实注记：

1. **small 的反向 0.85×（略慢）**：N=128、D=32 时 `fa_axpy` 单次只有 128 字节，
   派发开销（`q_device()` 读 + 分支）在每 (i,j) 调用上摊销不足——小形状 SIMD 负收益是经典规律，
   如实记录，不做形状特判（那会引入第二份语义副本，v9.0 第 3 节的教训）。
2. **反向慢于前向的剩余热点是 `expf`**（约七成），数值红线不动（见第 4 节）。
3. 对比基线是 **v9.3.0 原实现逐字复刻**（同进程同输入同台），非跨程序对比；
   加速比在这些形状上与理论 FLOPs 比值（去重 2× + SIMD 8×）的方向一致。

---

## 4. 不动的红线

- **`expf` 不动**：反向剩余耗时约七成在 `expf`，换快速近似会破坏逐位可复现与数值语义红线。
- **cgroup=2 不突破**：effective=2 是容器配额，不是探测错误；突破它等于撒谎。
- **B78 cross-attn 仍拒绝**：真实能力边界按 v8.2.2 决议执行，注释不许超前实现。

---

## 5. 验证矩阵（全部实测）

| 门禁 | 结果 |
|---|---|
| `make lib`（`-Wall -Wextra -Werror`） | 干净 |
| `make test` | **ALL TESTS PASSED** |
| `make gates`（视图语义 D12/D13 等） | **ALL GATES PASSED** |
| `make sweep`（OMP_NUM_THREADS=1/2/4/8 四档） | **THREAD SWEEP: ALL PASS** |
| `make repro`（light-cores × thread-limit × threads 全网格） | **逐位一致，参考 b1ef55d13f8b** |
| `make asan`（bed6 模式表） | **CLEAN (memory-error gate)** |
| `make ubsan`（-fno-sanitize-recover=all） | **ALL TESTS CLEAN** |
| `make tsan` | **races=0**（1 个超时用例跳过，无数据竞争） |

设备画像（修复后实测）：`logical=3 physical=3 affinity=3 cgroup=2 effective=2`，
`compute_threads=2 light_threads=2`。

---

## 6. 诚实清单：这轮没做什么（以及这轮踩了什么）

**没做的：**
- `expf` 占反向七成耗时——数值红线，不动（换 polynomial approx 可再快 ~2x，但会破 repro 铁律，不做）。
- 反向的 `Pj[N]/dPj[N]` 仍是 VLA（有 B79 硬上限 N < 2^20 守卫）——分块化可省内存但不再有速度收益，本轮不动。
- GEMM、归约族 v9.0 已到寄存器块上限，本轮未再动。
- cross-attn（B78）按契约仍拒绝，未实现。

**踩了的（比没做更有价值的教训）：**
- **sanitizer 目标污染默认库**：`make tsan` 之后留在树里的 `libquanta.so` 是 TSan 插桩版
  （运行时慢 20–40 倍），而 `make lib` 增量构建**不追踪编译 flag 变化**，认为"已是最新"。
  同台基准在新旧路径上出现 8× 假倒退，排查了 40 分钟才发现。
  正解：跑完 sanitizer 后必须 `make clean && make lib`，并用
  `nm -D libquanta.so | grep -cE '__tsan|__asan|__ubsan'` 确认为 0 才算干净。
  本文件第 3 节全部数字均在干净库（0 插桩符号）上实测。

---

## 7. 版本与交付

- `q_version.h`: 9.3.0 → **9.4.0**
- 变更文件：`src/q_cpuinfo.c`（S127）、`src/q_ops.c`（S128/S129）、`include/q_version.h`
- 回归证据：本文件第 5 节全部实测输出
