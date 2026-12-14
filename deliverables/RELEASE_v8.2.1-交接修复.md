# quanta v8.2.1 —— 交接修复版（承接 v8.2.0-opt）

承接自 `quanta-v8.2.0-opt.zip`（同事迭代 8.2.0 优化线的交接包）。本轮**只做正确性**，
不改任何性能路径与公共 API。所有结论都有可复跑证据（命令见 §4）。

## 1. 交接体检结论（不采信自评，全部实测）
| 检查 | 结果 |
|---|---|
| `make -j2 lib`（`-Wall -Wextra -Werror`） | 干净，0 warning |
| `make test` / `make gates` | ALL PASS（修复后复跑仍 ALL PASS） |
| `make sweep`（1/2/4/8 线程） | 首轮出现 **V5 FAILED(1)** → 追出 H18（见 §2.5） |
| 三床自探针（bed1/2/3，28 探针） | 全 PASS |
| TSan / ASan（新床 bed4/bed5） | ASan 0 error；TSan 只剩 libgomp 栈槽假阳性（原树同样存在，非堆竞争） |

## 2. 本轮修复（6 项）

### H20 `q_conv2d`(valid) 反向 —— 同事口头交接的唯一遗留项
三重问题（同一处代码）：
1. **数据竞争**：`collapse(2)` 的 `(n,oc)` 对按 `pair_id*nslots/npairs` 静态除映射取私有槽，
   不同 `(n,oc)` 可落进**同一槽**，对 `pw[wi]`/`pb[oc]`/`dA->data[ai]` 做**非原子 float `+=`**。
   → `dA` 下标不含 `oc`（`ai` 只用 `n,ic,hh+kh,ww+kw`），所以同一 `n` 的不同 `oc` **必然共址**。
2. **求和顺序随线程数变**：`nslots = omp_get_max_threads()` ⇒ 同 seed 下 T=1 与 T≥2 梯度分叉
   （实测 `dA` 哈希 T=1 `-19.61732126` vs T≥2 `-19.61732481`）。
3. **读/写 stride 混用**：`Ad[ai]` 用 `dA` 的 stride 去读 `A`，`wi` 同时充当「W 读取下标」与
   「dW 槽下标」——只要 A/W 非连续（当前创建路径产生不了，属 latent）就读错位置。

**修法**（照 Conv1D 已验证范式，不发明新设计）：并行域改为**连续 n 区间块 blk**；
`pw`/`pb` 每块私有槽（块数 = `min(q_num_light_threads(), N)`，与运行时线程调度无关）；
`dA` 因每元素只属唯一块 ⇒ **独占直写共享数组**（不需要私有副本）；读 `Ad`/`Wv` 一律用
其来源张量 stride，写 `dA`/`dW` 用规范下标。OOM 时退化为单块串行直写，语义不变。

### H21 `q_group_norm` 反向 —— 同一对 pair→slot 缺陷（本轮新发现）
`sl_g[grp*Cg+ci] += dgamma`：同 `grp` 不同 `n` 的两个 pair 撞同一槽即并发写；实测
**gamma/beta 梯度随线程数在 ULP 级分叉**（T=1 `9.692788208` → T≥2 `9.692788446`），
修复后 T=1/2/4/8 逐位一致。

### H22 `q_kan` 反向 —— 同款（`wg[kk] += gl*b[kk]` 不含 `n`）
本轮用例规模下未显形，但撞槽条件成立（同 `o` 不同 `n` 映到同槽）。随 H21 一并改造。

### H23 `q_group_norm` 的 `dA` **解析式数学错**（gradcheck 实锤，非线程问题）
旧实现把 `dvar`/`dmean`（应为**整组** `ci×s` 的量）按单通道累加后立即使用，
`dgamma`/`dbeta` 正确而 `dA` 系统性偏 **1%~5%**（个别元素中心差分对拍偏差 **27.6%**）。
改为两趟：先跨整组累加 `dvar/dmean`，再逐元素写回 `dA`。
修后 `dA` 相对误差 6.4e-4（float 精度台阶），`dgamma/dbeta` 不变。

### H18（回迁）`optim_step` 参数级并行 —— 交接树未含此前的修复
`src/q_optim.c` 仍是 `#pragma omp parallel for schedule(static,1) for (i < o->n)`；
Muon 分支内部使用共享 scratch（`o->tmp` + NS 的 GEMM 工作区）⇒ 多参数并发进入互相覆写，
训练轨迹不可复现（`make sweep` 首轮 V5 偶发失败即此症状）。
改回：外层参数循环**串行**，并行度留在单参数元素级 `omp simd`。
验证：同一 Muon 轨迹 24 次（T=1/2/4 各 8 次）输出**唯一值** `-0.0470075682`。

### H24 `DetAcc` 槽数按运行时线程数分配 → 跨硬件不可复现（本轮追加）
`det_acc_begin()` 用 `slots = omp_get_max_threads()`，而 `det_acc_slot()` 以**线程号**取槽，
归并又按槽号升序 ⇒「行→槽」的分区随 `OMP_NUM_THREADS` 变 ⇒ **同一份权重在 8 核与 64 核
机器上梯度末位不同**（实测 layernorm `dbeta`：T=1 `-0.6586099046` vs T≥2 `-0.6586097854`）。
修法：槽数改硬件口径 `q_num_light_threads()`（只被 `QUANTA_*_THREADS` 显式覆盖），
并在 3 个调用点（RMSNorm 独立反向 / FusedRMSNorm+Residual 反向 / LayerNorm 反向）的并行域上
写死 `num_threads(nslots)` ⇒ 分区只由 `(nslots, outer_rows)` 决定。
验证：`bed5 hash` 在 T=1/2/4/8 下 md5 **完全相同**；gradcheck 仍 `bed5: OK`；
`test_grad_determinism`/`gates`/`sweep` 全绿；ASan 0 error。

## 3. 新增门禁（棘轮：每个修过的 bug 都有一把锁）
- `tools/qselfcheck4.c`（bed4）
  - `gc`：conv2d / group_norm / KAN 的**中心差分 gradcheck**（double 聚合前向重算）
  - 默认：三族算子反传梯度的**跨线程数哈希**，`tools/qrun.sh` 比对 T=1/2/4/8 必须逐位一致
- `tools/qselfcheck5.c`（bed5）：**补齐审计盲区**的主干算子 gradcheck ——
  `batchnorm1d(train)` / `layernorm` / `rmsnorm` / `softmax` / `log_softmax` /
  `conv1d_causal` / `flash_attn`(causal=0/1)；此前 `test_autograd_audit` 完全没有覆盖它们。
  并对这些算子加装**跨线程数逐位一致**锁（`bed5 hash` + qrun 比对 T=1/2/4/8）。
  第二轮再纳入 3 个融合热路径（`fused_rmsnorm_residual` / `fused_bn_act(GELU)` /
  `fused_linear_act(SiLU)`），非退化 `dim` 下全部 `maxREL <= 2.5e-3`。
- `make engine` 建 bed4+bed5，`tools/qrun.sh` 串跑五床。

本轮 bed5 首跑全部 `maxREL ≤ 3.1e-4`（layernorm 逐位为 0）⇒ 除 group_norm 外该族梯度正确。

## 4. 复跑方式
```sh
make -j2 lib tests engine && make test && make gates && make sweep
./tools/qrun.sh                     # 五床 + conv/gn/kan 跨线程哈希
./.build/bin/bed4 gc                # 三族算子 gradcheck
./.build/bin/bed5                   # 主干算子 gradcheck
OMP_NUM_THREADS=4 ./.build/bin/bed4 # 打印梯度哈希（跨 T 比对）
```

## 5. 已知遗留（本轮未做，诚实记账）
- ~~**D2**~~ → **本轮已修（H24）**：DetAcc 全族现已跨线程数/跨硬件逐位可复现，`bed5 hash` 锁已入 qrun。
- **探针即量具（三次自纠，全部记入 R637/R639）**：
  1. bed4 `gW[80]` 越界踩到相邻静态数组 → 误报「KAN dX 错 46%」（真值 4.4e-5，库正确）；
  2. KAN `grid` 契约是 `[in,ng]`（每特征一份节点），只填一份会读未初始化节点 → 同类误报；
  3. bed5 曾给 `q_rmsnorm/q_layernorm` 传 `dim=1`（该族 `dim` 是**每组元素数**，不是轴号）
     ⇒ 归一化退化成 `x/|x|` 符号函数，把中心差分截断误差读成「rmsnorm 梯度错 3.9%」；
     改 `dim=7` 后 maxREL 2.5e-4 正常，**库无 bug**（记入残缺清单 D6）。
  另：eps 是量具关键参数——1e-3 在大曲率行截断误差大、1e-4 又被 float32 前向舍入吃掉
  （rel 反升到 0.118）；bed5 最终与 `test_autograd_audit` 同口径（eps=1e-3 +
  分母 `|num|+|an|+1e-3` + 容差 3e-2）。
- 交接包 `tools/` 含 73MB 历史 bench 产物与旧补丁脚本，本包只保留 `*.c/*.py/*.sh/README`。
