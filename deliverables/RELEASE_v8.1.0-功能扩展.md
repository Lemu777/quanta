# Quanta v8.1.0 — 功能扩展夜巡（MINOR，向后兼容）

> 基线 v8.0.2 → v8.1.0。这一轮做的是"真正有增量"的新能力，不是再修 bug。
> 每一项都有：C 实现 + 探针/门禁 + Python 绑定 + cookbook 可跑示例。

## 六项新能力

### 1. EMA 模型平均（`q_optim.h` + Python `EmaModel`）
**借鉴**：timm 的 `ModelEmaV2` / PyTorch `.swa_utils.AveragedModel`。
**为什么值得**：SGD/Adam 在最优附近震荡；EMA 是参数轨迹的低通滤波（SWA 的离散特例），
**代价只有两份参数内存和每步一次 FMA**，在多数任务上持平或小赚验证误差。
```c
EMATracker *e = ema_create(m->params, m->nparams, 0.999f);
for (each step) { backward(); optim_step(o); ema_update(e, m->params, m->nparams); }
ema_copy_to(e, m->params, m->nparams);  /* 验证/部署用影子 */
... eval ...
ema_restore(e, m->params, m->nparams);  /* 继续训练还原 */
```
Python：
```python
e = Q.EmaModel(net, decay=0.995)
for batch: ...net.train_step(); e.update(net)
e.apply(net); predictions = net.predict(X); e.restore(net)
```
探针：`bed3/p29`（数学性质：影子独立、bias correction、copy/restore 往返），`p31`（端到端）。

### 2. 数据增强**真实现**（`q_random_flip` / `q_random_crop`）
v7-v8.0 一直标着"数据增强"的实现是**恒等占位**（两个分支都原样返回）——这是残缺清单 [F10]。
v8.1 换成真算法：
- `q_random_flip(A, dim, prob, rng)`：逐样本沿 `dim` 以概率 `prob` 镜像（`rng=NULL` 安全返回 NULL）
- `q_random_crop(A, crop_shape, rng)`：逐样本随机偏移裁剪
- **语义**：返回**叶子** Var（不参与反向图）——这符合 `torchvision.transforms` 的用法：
  增强在数据管线里做，不在 autograd 里。若需可微几何变换，另立 API，不能靠 STE 蒙。
探针：`bed3/p28`（prob=0 恒等 / prob=1 全翻逐元素对拍 / prob=0.5 统计显著）。

### 3. tech_* 全族非法参数守卫（[F11] 大部分清偿）
- `tech_sma`（示范）与 `tech_ema/wma/rsi/roc/momentum/volatility` 6 个高频函数现在对 `period<1`
  **明确返回可辨识的全 0**（不再产 NaN，因为下游若做 `if isnan` 太容易漏检）。
- 头文件已钉死契约。剩余（多输出 macd/bollinger/stochastic 和冷门指标）继续在册。

### 4. Deflated Sharpe / 块量化 Python 化
量化研究最重要的两把"防自欺尺"——DSR（多重检验下真实 Sharpe 的概率）与 q_blockquant（块量化误差）——
v8.0 只有 C。v8.1 起 Python：
```python
Q.deflated_sharpe(2.0, T=252, n_trials=100)  # → 6.07e-07  (SR=2 撑不起 100 次挑选)
Q.qbq_roundtrip_rmse(x)                        # → 0.0215   （±8 动态范围、块=32）
```
cookbook 里现在有**完整演示**：`n_trials=1 → 1.0`；`30 → 0.25`；`100 → 6e-7`——同一 SR、同一 T、
不同实验次数下的判决差异。这是给"回测好看"的量化研究员的一记耳光。

### 5. 第三探针床 bed3（`tools/qselfcheck3.c`）
新能力的**回归锁**：P28 flip/crop、P29 EMA、P30 tech 守卫、P31 端到端训练+EMA。
`make engine` 现在产出三床，`./tools/qrun.sh` 连跑（bed1 18 + bed2 10 + bed3 4 = 32 探针）。

### 6. 版本推进 8.0.2 → **8.1.0**（MINOR：只加不改，全部向后兼容）

## 夜巡自己的错误（诚实登记）

1. **P29 探针首版**被我写崩过：`ema_free(e)` 被误复制成两次 → double-free SEGV。修复。
2. **Python 绑定加载顺序**：ema_argtypes 依赖 `optim_create.argtypes`，但 optim_create 在文件里绑得更晚。
   发现后先解耦到 `c_void_p` 数组类型再修。
3. **ctypes 强类型**：`POINTER(POINTER(_Var))` 与 `POINTER(c_void_p)` 内存布局同但 ctypes 严格类型拒绝。
   用 `ctypes.cast` 转换（合法，加注释）。
4. **cookbook 用了 `astype("f32")`**——numpy 只认 float32。这类"我熟悉 C 就以为熟 Python"的错，脚本一跑就现。

每一步都在**新功能上立刻踩到**，这是加代码应有的心理预期：新代码的 bug 密度**远高于**成熟代码。
上面 1-3 都是**新代码自己的 bug**，不是库内核算错。测试与探针在提交前把它们全清了。

## 门禁终态（v8.1.0）
见 `deliverables/百轮账本.csv` 与本次夜巡的 `/tmp/v81_batt.log`（sweep、asan、
openmp=0、bed3-asan、final tests）。若电池有任一 FAIL，本文件相应段落会被划掉，
而不是留到早上。
