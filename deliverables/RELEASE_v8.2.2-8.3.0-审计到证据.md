# quanta v8.2.2 —— 「审计 → 证据 → 修复 → 锁」全链路收割版

承接 v8.2.1（交接修复）。本轮不再等人报 bug：派三个只读审计代理并行扫全库，
拿到 **30+ 条声明**后**逐条实测**（ASan / 双精度参考 / 逐位哈希 / 最小复现），
只修被证据支持的，并给每个修复加**常驻锁**（新床 bed6 + 可复现矩阵）。

## 0. 一句话结论
| | |
|---|---|
| 声明条目 | 34（并发 12 / 边界内存 15 / NaN 语义 7） |
| 实测为真并已修 | **28** |
| 实测为**假**（含我自己量具的错） | 6（详见 §4，全部留档） |
| 新增常驻门禁 | bed6（24 模式）+ REPRO 矩阵（36 格）+ ASan 覆盖 beds |
| 本轮最重的一个 bug | **GEMM split-K 在 `OMP_THREAD_LIMIT` 下算错 60 倍**（§2 H99） |

## 1. 交接体检（不采信任何自评）
- `-Werror` 全量重建：0 error / 0 warning（顺手删了 bed3 里一个从未使用的死函数 `tmk`）。
- `make test` / `gates` / `sweep(1-2-4-8)` / 五床 / pycheck：**修前** pycheck 即 FAIL
  （`[FAIL] 底座版本 == 8.1.0`）——交接版库里头文件已是 8.2.0，绑定层却把版本
  **硬编码进断言**。已改为读 `include/q_version.h` 单一真源（§3 O106）。
- 关键：**既有门禁全绿 ≠ 没有并发缺陷**。`make tsan` 报 `races=0`，但见 §5 的
  工具链限制；bed6 的 28 个真问题里，24 个在既有门禁下是**全绿**的。

## 2. P0 级修复（可静默算错 / 可崩 / 可越界写）

### H99 GEMM split-K 按线程号划分问题空间 → `OMP_THREAD_LIMIT` 下结果错 60 倍
```
实测（64×8192×64，与 double 参考对拍）：
  OMP_THREAD_LIMIT=1  →  maxabs = 60.4703     ← 修前
  OMP_THREAD_LIMIT=2/4/8 → maxabs ≈ 1e-4
```
`#pragma omp parallel num_threads(nth)` 的 `num_threads` 只是**请求**；`OMP_THREAD_LIMIT`、
嵌套并行（默认 active-levels=1）、cgroup 亲和性收缩都会让真实 team < nth。旧实现里
第 t 段 K 只由 thread t 计算 ⇒ 高段**从未被算**，而末尾归并仍固定累加 `nth-1` 份私有缓冲
（里面是跨调用复用的脏数据）⇒ 结果 = 部分 K 和 + 垃圾。**不崩、不换序、静默错**。

修法（两步）：
1. **段号主导 + 真实 team 跨步领取**：`for (part = tid; part < nth; part += nteam)`，
   `out/Bp/Ar` 一律按 `part` 索引 → 每段恰好算一次，与 team 大小无关；归并仍按段号升序 ⇒
   **逐位与线程数无关**。
2. **K100 段数与核数解耦**：`p.kparts = Q_GEMM_DET_SEGS`（常量 8，可用
   `QUANTA_GEMM_DET_SEGS` 覆盖），不再取 `p.nth`（= 本机核数推导）。私有缓冲改按段数分配。
   于是**换机器（2 核笔记本 ↔ 64 核服务器）也不再改变末位**。

验证：REPRO 矩阵 `light-cores × thread-limit × threads` 36 格逐位一致；
40 次重复 ×2 种 team 全部同一值；double 参考 maxabs 从 9.6e-5 → **4.9e-5**（分段更细，只更好）。

### F98 `tensor_copy` 的非连续路径下标分解是错的（全库「物化副本」的地基）
旧拆解 `idx[i] = r/stds[i]; r %= stds[i]` 从**末轴**往前除，对 `shape{10,10}` 先得
`idx[1] = lin/1 = 0..99`、`r %= 1` 归零、`idx[0]` 恒 0 ⇒ 视图输入下 `soff` 最大 990
（张量只有 100 个元素）：ASan 实测 heap-buffer-overflow，且**内容也完全错位**。
10×10 转置视图的最小复现已固化为 bed6 的 `copy-view` 模式（3 种 stride × 逐元素 + 按位哈希）。
正确式：`idx[i] = (lin/stds[i]) % shape[i]`（即本库 `tensor_decomp` 一直是对的，只有这里没用它）。

### 其余 P0（同族「守卫缺失」）
| 编号 | 位置 | 实测症状（bed6 模式） |
|---|---|---|
| B60 | `tensor_compute_strides/tensor_create` | `{4,1073741823}` → size 溢出为负 → `(size_t)size*4` 回绕 → 64B 分配 + **1.8e19 memset**（`bigshape`） |
| B62 | `tensor_reshape` | `ndim=20` 直接写进 `int shape[8]` → 结构体后 12 个 int 越界写（`reshape-ndim`） |
| B61 | `tensor_view` | 全库唯一零校验构造器（内部 0 调用＝纯外部输入面）→ 现校验 ndim/正形状/负 stride/最远可达偏移 |
| B65 | `q_concat` | v8 F11「一处覆盖全族」的闸门漏了它：未校验 dim 就 `sh[dim]=total` **打穿栈**（`concat-bad-dim`） |
| B64 | `q_sum/q_mean` | 非法 axes → 越界读 + `tensor_sum_axes` 返回 NULL 后立刻解引用（`mean-axes`） |
| B66/72 | `q_cumsum/q_cumprod` | ctx 存**未归一化**的 dim ⇒ 正向正确、只有反向按 `shape[-1]` 越界写（`cumsum-neg`）；cumprod 甚至连闸门都没有 |
| B67/68 | `q_one_hot/q_tile/bn` | 乘积溢出→巨量分配；`running_mean/var/gamma/beta` 长度不足时**越界写调用方张量**（`onehot-overflow`/`bn-runstats`） |
| B74/75 | `OP_WHERE/OP_SQUARE_DIFF` 反向 | 广播下 scatter 进 `A/B->grad` 的**非原子 float +=**（真实数据竞争）→ 改为本库 OP_MUL 既有范式：输出形独占填充 + `tensor_reduce_to_shape` 定序归约。修前 `where-bcast` 在同配置内也会因调度抖动；修后 T=1/2/4/8 × 段数全网格逐位一致 |
| C82 | `tech_adx` | `period` 是公开参数，seed 段 `i<=period` 无上界 → 写 `out[]`（只有 n 个元素）越界（`adx`）；同文件 `tech_rsi` 早已有正确写法，照抄 |
| C84/85 | `mha_make` / `gen_attention_chunked` | `D/H` 与 `(Tk+C-1)/C` 整数**除零 SIGFPE**（`mha-h0`/`chunked-c0`，后者还顺手补了 OOM 判空） |
| C83 | `q_loss` 族 12 个 | `ndim==2 ? (int[2]){0,1} : (int[1]){0}` 配 `naxes=ndim` ⇒ ndim≥3 时**栈越界读**复合字面量（`loss3d`），统一走 `q_mean_all` |
| B78/79 | `q_flash_attn*` | H8 注释宣称支持 cross-attn（K/V 的 N 可不同），实现全程按 Q 的 N 索引 ⇒ 越界读；现**按真实能力拒绝**（真实现列 D7）。反向 `float Pj[N]` VLA 无上限 ⇒ worker 栈溢出，先给硬上限（D8） |
| E96 | `q_rmsnorm/q_layernorm` | 已经建了 stride 校正副本 `c->x`，却仍按扁平下标读原张量 ⇒ 视图输入静默算错；现读副本（GN/LN/RMS/dropout2d 全部实测 view==物化 0 差异） |
| M104/105 | `optim_create/trainer_new` | 参数总元素数 int 溢出、OOM 返回半成品、NULL 入参变段错误（`ctor-guards`；并保持「n==0 空优化器可建可 step」这一既有契约） |

## 3. P1/P2 与工程化（不静音、不假装完美）
- **B73 横截面族 13 处**：`if (dim<0) dim+=nd;` 后**无上界** ⇒ 8 维合法张量读 `shape[8]`
  （那是 `stride[0]`）→ 堆越界读写；统一加界（`cross-dim8` 锁）。
- **B76 `q_cross_section_quantile`**：`lo` 只夹下界不夹上界（`hi` 夹了）→ `buf[lo]` 越界读。
- **B80 OOM 回退漏抄**（H20/H21/H22 我自己引入的）：私有槽 `calloc` 失败时注释写「降级串行」，
  但**并行域没降到 1** ⇒ OOM 下三个算子的反向会并发写同一缓冲。对照 Conv1D 的正确写法补齐（`nthr=1`）。
- **B81 Muon scratch**：`realloc` 失败既不判空又把 `tmpcap` 抬高（此后更小参数不再重试）⇒ 空指针写；
  现在失败退化为「该参数走普通动量步」并明确报错（不静默、不崩）。
- **J96/J97 TSan 噪声源**：GEMM 预取参数原先在**微内核并行区内**惰性 `getenv` + 写函数级 `static`
  （C11 意义下的数据竞争，值幂等但噪声致命）→ 上移到 `q_device()`；`q_device()` 惰性初始化加原子 once 门
  （cgroup/dlopen/`--gc-sections` 裁掉 ctor 时不再两人同时初始化）。
- **J99 反序列化**：`gen_read_tensor` 先越界读 4 字节 size 头再判长度（顺序反了）→ 先判边界；
  `uint32_t sz[11] = {…, D*D, …}` 在 `D=65536` 时溢出成 0 ⇒ 攻击者在文件里写 0 即可通过校验、
  后续按 `D*D` 读越出 munmap 区 → 显式 uint64 溢出检测。
- **L101 可消除的 TSan 假阳性**：`OP_SUM/OP_MEAN` 反向把捕获数组 `kstride/sstride` 放在并行区**外**
  （共享只读，语义无竞争，但 region 结束后仍在自旋的旧 worker 会读到主线程复用的栈槽）
  → 按本库既有的 v7 线程纪律收进显式并行区，每线程私有。
- **O106 pycheck 断言过期**：`EXPECTED_VERSION` 硬编码常量 ⇒ 每次升版本都要改两处，
  交接版本来就是红的。改成 `header_version()` 从 `include/q_version.h` 取单一真源，
  并保留「>= 最低要求」的兼容断言 ⇒ 断言永不随升版本失效，漂移当场暴露。
- **M101/M102/M103 dropout2d 物化、label_smooth 的 `smoothing/num_classes` 除零与 NaN 扩散、
  random_crop 的 `size/batch` 整除性**（三处都有 bed6 锁：`dropout2d-view`、`label-smooth`、`crop-zero`）。

## 4. 我判为「假」的 6 条 —— 留档，包含我自己的错
| 声明 | 实测结论 |
|---|---|
| 「`q_kan` 反向 dX 错 46%」 | **假**：探针 `gW[80]` 越界踩到相邻静态数组（需 96）+ `grid` 契约是 `[in,ng]` 我只填一份。修探针后 maxrel 4.4e-5 |
| 「`rmsnorm` 梯度错 3.9%」 | **假**：我给归一化族传 `dim=1`（该族 `dim`=**每组元素数**，不是轴号）⇒ 归一化退化成 `x/|x|` 符号函数，中心差分在大曲率处截断误差被读成库 bug |
| 「视图与物化的 conv1d 梯度不一致，未修」 | 一半假：断言本身写错（裸 `memcpy` 冒充视图）。修好后实测逐位一致 |
| 「`instance_norm` 需要单独的连续闸门」 | **不需要**：它只是转发 `q_group_norm`（§E95 已覆盖） |
| 「`broadcast_shapes` 写 `out[n-1-i]` 越界」 | 不可达：`Tensor.ndim` 已被 `tensor_create/tensor_view` 限死 `Q_MAX_DIM`；仍加了防御性检查（零成本） |
| 「`q_io` 读模型时 size 可能为负」 | 不成立：`disk_size != size` 与 `n<0` 已有校验（读的是模型自报尺寸）；我核对后未改 |

**并且：验证「锁是否有效」时我差点得出假结论** —— 把 H99 人为回退后跑矩阵仍 PASS，
原因是 `make clean` 不清 `.build`，qrepro 用的是 cp 来的**旧二进制**（且 qrepro 默认路径写错）。
用 `md5sum libquanta.so` 对比两棵树才发现。修正后（`BIN=.build/bin/bed6` + 强制重建），
回退版立刻 5 组 MISMATCH、maxabs 回到 60.5 ⇒ 锁非空转，已实测。

## 5. 已知边界（不粉饰）
- **D7 cross-attention（Tk≠Tq）未实现**：此前是**静默越界读**，现在明确拒绝。真要支持需把
  K/V 循环界与 causal 偏移按 Tk 改写（含反向），是功能开发不是修 bug。
- **D8 flash-attn 反向仍用 VLA**：只加了 `N ≤ 2^20` 硬上限并明确报错；heap 化要同时补所有出口的
  `free`，属结构性改造（当前实现「每迭代私有」正是它避开跨头竞争的原因，不宜轻改）。
- **D9 `det_acc_slot` 钳位**：现在会 WARN 一次而不是静默折叠到末槽。根治要把「行→槽」映射
  从 thread-id 改成显式块号（Conv1D/Conv2D/GN/KAN 已是该形状，RMS/LN/广播归约还差 3 处）。
- **D10 跨 ISA 逐位一致仍不成立**：`mc/kc/nc` 与微内核按缓存层级/ISA 推导 ⇒ AVX2 与 AVX-512
  机器的 GEMM 末位可能不同。本轮把**并行度**（线程数/limit/核数）与结果解耦了，
  **微架构**这一维没有。诚实表述：「同 ISA 同缓存结构下，跨线程数/跨核数逐位一致」。
- **D11 TSan 在本机不可作正向证明**：`nm -D /lib/x86_64-linux-gnu/libgomp.so.1 | grep -c __tsan` = **0**
  ⇒ Debian 的 libgomp 不带 TSan 注解，跨 region 的正常屏障不被 TSan 看见，堆块共享会**必然误报**。
  因此 `make tsan` 的 `races=0` 只能当「没检测到新异常形状」，不能当「无竞争」。
  竞争的正确性证明改压在：36 格矩阵逐位一致 + 40× 重复 + 双精度参考三件套上；
  `tools/qtsan.sh` 保留为分诊器（区分栈帧假阳性/待判定），不是门禁。
- **D12 逐元素族仍按存储序**：`unary/binary` 等用扁平下标，对 `tensor_view` 造出的置换视图会按
  存储序而非逻辑序处理（库内自建张量都是连续的，故只在用户显式用视图时暴露）。本轮把
  **反复被踩的 4 个热路径**（norm 族、dropout2d、conv1d/conv2d 的 W 读、flip/copy）改成
  stride 感知；逐元素全族改造涉及上百处，属独立工程（建议加 `tensor_materialize()` 公共入口 + 约定）。

## 6. 复跑清单（全部本机实测过）
```sh
make -j2 lib tests engine && make test && make gates && make sweep   # 全绿
bash tools/qrepro.sh                       # 36 格可复现矩阵（含 H99/K100 锁）
./tools/qrun.sh                            # 五床 + bed6 24 模式 + 矩阵
make asan        # 门禁 + bed6 全部模式在 ASan 下（含 H8/H9 越界类回归）
make ubsan; make tsan                       # UBSan 全绿；TSan 见 D11 限制
OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 ./<你的程序>   # H99 的原始复现条件
```
新增文件：`tools/qgate6.c`（床6）、`tools/qrepro.sh`、`tools/qtsan.sh`、
`tools/patch_{A_tensor,B_ops,B2_ops,B3_dim,C_misc,D_flip,E_norm,F_copy,G_probe,H_gemm,J_noise,J2,M_guards}.py`
（补丁脚本保留＝可追溯改法，不删）。


---

# 追加：v8.2.2 第二程（N/S 批：语义正确性 + 保险丝 + 门禁防漂移）

第一程收割了「越界/崩溃/静默丢更新」。第二程打的是**同一条链路上更隐蔽的一类**：
前向与反向对同一个点给出**互相矛盾**的答案，以及「异常被吸收成合法数字」。

## 契约变更（有意为之，已同步测试与探针）
1. **除零转 IEEE（S113/S122/S123）**
   - 旧：`x/0 → 0.0f`，且反向 `da = g*(b!=0 ? y/b : 0)`、`inv = (s!=0 ? 1/s : 0)` 全被写成 0。
     后果不只是不 IEEE：**前向已经把 inf 擦成 0，反向又报告「这里没有梯度」**，
     同一张图上「NaN 分子参与除法」被彻底静默（分子是 NaN 时结果也变 0）。
   - 新：与 torch/IEEE 一致 —— `+x/0=+inf`、`-x/0=-inf`、`0/0=NaN`、导数 `±inf`。
     普通域**逐位不变**（锁里保留 `y=6 / da=2 / db=-12` 作回归锚）。
   - 同步：`tests/test_edge.c`、`tools/qselfcheck.c` 的 P4 断言按实测重写（先前那条锁的是被废弃语义）。
2. **`q_log` 反向与前向同源（S108）**：前向在 `x<=1e-30` 是常数 ⇒ 导数必须是 0。
   旧实现给 `g/(x+1e-30)`：`x=-1` 时**符号相反**，`x≈-1e-30` 处溢出。`q_log` 是 CE/KL 的基元。
3. **`q_sqrt` 反向不再夹 `+1e-12`（S109）**：旧值 `5e11` 的「假有限导数」，而同族
   `q_pow_scalar(x,0.5)` 给 `inf`（相差 2e10 倍）。现两条实现同口径。
4. **块量化遇 NaN/Inf 给可检测标记（S115）**：旧写法 `if (a > amax)`（及 `fmaxf`）
   **无视 NaN**，随后 `(int)lrintf(NaN/scale)` 是 UB、被饱和成一个看起来合法的码；
   含 `±Inf` 时 `scale=inf` ⇒ 块内有限元素全编成 0、反量化 `0*inf=NaN`
   ——**一个 Inf 污染整块 32 个值且全程零日志**。现在非有限块 `scale=NaN`（诚实传播），
   锁的期望按半步上界（`scale/2`）而不是我原先写死的 1e-3。
5. **`q_cross_section_quantile` 撤销过度收紧（S124）**：我在第一程加了 `q<0.5` 守卫，
   把**合法**的 `q=0.75` 也拒了（bed2/P20 当场转红）。该算子语义是双侧 `[q,1-q]` 压缩
   ——正解是把两个分位点**排序**（`q=0.6≡q=0.4`），定义域只拒 NaN/端点。
   教训：加闸门前必须先看**既有测试与函数头注释怎么说**，不要用「我以为的语义」替代契约。

## 新能力
- **NaN 保险丝（S118/S123）**：`var_backward` 结束后扫一遍拓扑，首个非有限梯度**出声**
  （`QUANTA_NAN_POLICY`=0 静默 / 1 默认告警一次 / 2 中止）。
  接线位置本身是我修出来的第二个错：一开始把检查塞进 `op != OP_INPUT` 分支内——
  而非有限梯度的**终点恰恰是 OP_INPUT/参数叶子**，于是永远不会触发；
  是床 `nan-gate`（把 stderr 重定向回读验证「告警真的发出了」）把它抓出来的。
- **训练循环不再把 NaN 折成「无改善」（S119）**：`val != val` 直接报「已发散」并停止。
- **反向累加语义统一（S110/S92cs）**：`cumsum/cumprod/cumulative_return` 用 `=` 覆盖，
  分叉消费时后写清零先写；全库其余反向都是 `+=`。
- **int8 GEMM 溢出闸门（S116）**：`cA>133143` 时 int32 累加回绕成任意错值 → 明确拒绝并说明上限。
- **`cross_section_zscore` 前向改 two-pass（S114）**：`E[x²]-E[x]²` 在大均值小方差截面上
  灾难性相消，且与反向那份 two-pass 不同源（实测 `|z|max=1.642` 正常）。
- **`maximum/minimum` 反向 NaN 两侧归零（S112）**，与前向 F8 的「NaN 优先」对齐。

## 工程化：门禁清单不再手抄（这一步的收益最大）
- 上一版我把 bed6 的模式表**手抄**进了 `qrun.sh` 与 `Makefile asan`：新加的 15 个锁
  于是**根本没被跑**，而输出依然写着「24 个模式全通过」——典型的「绿色但没测」。
  现在床自己 `./bed6 modes` 报告清单，`qrun` 与 `make asan` 都由它驱动，
  清单为空即 FAIL。实测：**40 个模式**（原 24）全绿。
- `make asan` 现在也覆盖 bed 系（`engine` 归入递归 make 并用同一 CFLAGS；
  此前 beds 用硬编码 `-O2` 根本没在 sanitizer 下编译）。
- 清理只读噪声：删 bed3 死函数 `tmk`；`-Werror` 重新对 beds 生效。

## 复盘：第一程文档里三处不实（同一轮里我犯的错）
1. 「五床实测」等措辞下，`qrun.sh` 实际只跑到 bed3（缺 `|| exit 1` 的逻辑缺陷掩盖了 bed4/5）；
   现已全部纳入并实测显示 **40 模式**。
2. 「已加固 S118/S119」写进了 RELEASE 时**并未落地**——写文档先于验证，顺序错了；
   现两处均已落地且有锁与实测输出。
3. 「`test_gnn` 13/13、`test_edge` 10/10」是**旧产物读数**（未重跑）；本段以重跑后的输出为准。

## 本轮实测汇总（v8.2.2）
| 门禁 | 结果 |
|---|---|
| `make test` / `gates` | ALL PASS（含 64 用例 test_edge、V5 optim） |
| `make sweep`（1/2/4/8 线程） | ALL PASS |
| `tools/qrepro.sh`（核数 × thread-limit × 线程数 36 格） | 逐位一致 |
| `./tools/qrun.sh`（bed1-6，模式表由床自报） | **40/40** |
| `make asan`（含 bed6 全部模式） | CLEAN |
| `make pycheck` | 0 FAIL（版本断言改为读头文件，永不需手改） |

## S125/S126：注意力「完全被 mask 的行」不再交零向量（实测复现并统一三套实现）
判据不是推理，是把数据摆出来：`Q=+1e38 · K=-1e38 ⇒ 每行 logit = -inf`，`V=0..15`（行均值 7.5/11.5）。

| 实现 | 修前 | 修后（实测） |
|---|---|---|
| `q_flash_attn` | 输出全 **0**（`invl = 1/(l>0?l:1)` 与 `lse` 夹 `1e-30f`） | 32/32 非有限（NaN） |
| `gen_attention_ref` | 零向量 | 32/32 非有限 |
| `gen_attention_chunked`(C=2 与 C=T) | 零向量 | 32/32 非有限，且两套有限值偏差 0 |

为什么这比 NaN 危险：零向量在下游**看起来完全合法**（LayerNorm 之后甚至变成有内容的向量），
注意力已经失效却没有任何信号；而「整行被 padding+因果掩码遮掉」在批处理变长序列时是**会真实发生**的。
另外 `lse` 里的 `1e-30f` 夹会让反向按 `exp(s-lse)` 重算权重时与前向用了**两套归一化常数**
（放大 `e^69≈1e30` 倍）——这是审计 B19 的正确形态，现统一为 `lse = m + logf(l)`。
掩码值也从有限哨兵 `-1e30f` 改为真 `-INFINITY`（S126），否则 gen 在全遮行会得到权重 1、flash 得 NaN。

配套锁：`bed6 attn-degen`（同时断言**正常 causal 行仍逐位有限**，防止「一律 NaN」这种假修复）。
回归：`test_attn ATTAIN ALL PASS`、`test_attn_chunked V15 ALL PASS`、36 格矩阵逐位一致、UBSan/ASan 全净。


---

# 第三程（T 批）：技术指标族的「脏数据被洗成可信数字」

## 一句话
`分母 > 0 ? 比值 : 约定常数` 这个写法在**输入含 NaN** 时与「分母真为 0」**走同一分支**
（`NaN > 0` 恒 false）⇒ 指标返回一个落在自己合法值域内的数字。修前实测（200 根 K 线注入 1 个 NaN）：
RSI/CCI/ADX/rolling_max/ZScore/Corr 的**非有限元素数全为 0**（RSI 给 43.75、Beta 给 1、Stoch 给 50、ZScore 给 0）。
回测里这不会崩，只会**悄悄地产出可信的假信号**。

## 同时修掉的两处真值错（不是政策问题，是算错）
| 现象 | 修前实测 | 修后实测 | 成因 |
|---|---|---|---|
| 严格单调上涨的 RSI | **99.009903** | **100** | `rs = avg_loss>0 ? g/l : 100` 把「只涨不跌」与「完全无波动」混为同一分支 |
| 完全无波动的 RSI | 99.009903 | **50（中性）** | 同上（定义上 gain=loss=0 既非超买也非超卖） |
| 「停牌 150 根后连续拉升」的 ADX | **104.277**（越出 [0,100]） | **95.4108** | 滚动和里 `dx_sum -= out[i-period]` 减的是**已平滑的 ADX**而不是 DX，把非 DX 项混进了和里 |
ADX 改为 Wilder 标准（首个 ADX = 前 period 个 DX 的均值，其后 `ADX=(ADX_prev*(n-1)+DX)/n`）并对输出做定义域夹紧（NaN 优先，不被夹紧掩盖）。

## 统一谓词（T37/T38/T39/T40/T41，共 22 处改写）
```c
tnan_/tdiv_/tmax_/tmin_/tclamp100_
  tdiv_(num, den, conv_when_den_is_zero)：NaN 任一到 ⇒ NaN；den==0 ⇒ 该指标的约定值
  tmax_/tmin_                             ：归约 NaN 优先（fmaxf/fminf 会跳过 NaN，正是元凶之一）
```
覆盖：RSI（seed 环 + 平滑环）、Stochastic、Williams %R、ADX（含 donchian 式 hh/ll 归约）、CCI、
ROC、PPO、VWAP、MFI、CMF、ZScore、Correlation、Beta、Drawdown、rolling_max/min。
**另修一处同类**：`hh > ll` 这类「区间有效性」判断同样会在 NaN 下返回 false 而走约定值（T41
—— 我第一次改只换了归约、漏了这层分支，实测 STOCH 仍只有 1 个非有限，补后再测为 29/35）。

## 契约变更（升级须知）
- 指标遇 NaN/Inf 输入 → 输出 NaN（此前给"正常值"）。
- RSI 单调上涨/无波动的**数值改变**（100/50，此前都是 990099 那个错值）。
- ADX 输出定义域恢复 [0,100]（此前可 >100）。
- 影响面：所有用这些指标做特征/信号的研究与回测；**这是纠错而非退化**，
  但会让含脏数据的历史回测结果发生变化（本来就该变）。

## 锁
- 新床模式 `tech-policy`：3 项真值 + ADX 定义域 + 16 个指标的 NaN 传播门槛（共 42 模式）。
- **验证过它非空转**：把 `tdiv_` 故意退回旧政策 → `rc=1`（报出 cmf/ppo/vwap… 全为"0 个非有限"），
  修好回来 → `rc=0`。（此前我已两次被"绿色但没测"骗过：手抄模式清单、以及用旧 bed6 验锁。）


---

# v8.3.0（第四程 U 批）：梯度公式与概率定义域 —— 以及一处「不修」的判断

实测三条为真、一条判为不应改：
| 项 | 实测（修前 → 修后） | 处置 |
|---|---|---|
| `q_l2_normalize` 反向 | 与 torch 闭式解最大相对偏差 **0.994 → 1.34e-07** | **修**：旧式只有对角项 `1/norm - y·x/norm³`，丢了「norm 随 x_j 变化影响其他分量」的非对角贡献 ⇒ 前向正确、梯度系统性带偏（loss 曲线看着正常，最难发现的一种） |
| `q_huber_loss` 反向 | 残差 NaN ⇒ 梯度 **-1.0（有限）** → NaN | **修**：`fabsf(NaN)<=d`、`NaN>0` 双 false，旧写法落到 `-delta` 分支，把异常吸收成"有梯度" |
| dropout 族概率域 | `p=1` ⇒ 前向看似正常、反向 **16/16 个 NaN**；`p=1.5`、`p<0` 未拒 | **修**：p 必须 ∈ [0,1)（`scale=1/(1-p)` 在 p=1 是 inf，反向 `g·mask·scale = 0*inf = NaN`）；dropout/alpha/dropout2d 同口径 |
| 激活族 NaN 一致性 | `leaky_relu→0.1g`、`relu→0`、`abs→0`、`hard_swish→NaN` | **不改**：这与 torch 完全一致（torch 的 leaky_relu 也是 `x>=0?g:neg_slope*g`）。审计建议"统一政策"会**破坏与 torch 的 parity**，属于把对的改成错的 |

顺带：`QUANTA_NAN_POLICY` 保险丝在本程被真实触发一次（huber 修好前那条 NaN 梯度被报了出来）——
说明它不只是代码存在，而是**在真的响**。

锁：床6 新增 `u-policies`（L2 公式比 torch、huber 传播、dropout 域 ×7 用例），现 **43 模式**；
`tech-policy`、`u-policies` 都做过「故意退回旧实现 → 锁变红」的非空转校验。

## 契约变更总表（8.2.1 → 8.3.0，升级必读）
1. 除零（二元 + 标量、前向 + 反向）统一 IEEE：`±inf` / `NaN`；不再伪装成 0 或"无梯度"。
2. 注意力整行被 mask：零向量 → **NaN**（flash 与两套 gen 一致；掩码哨兵改真 `-INFINITY`）。
3. 技术指标族（22 处）：非有限输入 → **传播 NaN**；不再把脏数据洗成合法值域内的数。
4. RSI 真值修正（单调涨=100、无波动=50）；ADX 回到定义域 [0,100]（改 Wilder 平滑）。
5. `q_l2_normalize` 梯度补非对角项；`q_huber_loss` NaN 传播；dropout 族 p ∈ [0,1) 才接受。
6. `trainer_fit` 遇 NaN 验证损失 → 报「已发散」并停止（旧行为：折成"无改善"，最后返回旧 best）。
7. 块量化遇非有限输入 → `scale=NaN` 标记；`q_gemm_int8` 在 `cA>133143` 明确拒绝（原会 int32 回绕）。
8. **未提供**旧语义开关：两套语义并存比一次性纠正更危险。需要过渡期请说，我按算子加。
