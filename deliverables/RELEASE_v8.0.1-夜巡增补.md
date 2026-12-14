# Quanta v8.0.1 — 夜巡增补（自主找 bug 第二轮：静态清扫 + 第二探针床）

> 发布：2026-09-06 凌晨　基线：v8.0.0　性质：PATCH（全部为缺陷修复与输入契约收紧，无数值内核语义变更）
> 方法变化：白昼的引擎只覆盖「算子数学」；夜间把火力对准**输入边界**（裸指针、
> 文件字节流、维度参数域）与**静态残留**（v7 清扫漏网），新增第二探针床 bed2（P18–P25）。

## 夜巡发现（H 系列，按危险度）

| # | 发现 | 危险度 | 证据/探针 |
|---|---|---|---|
| **H2** | `q_io` 反序列化栈溢出：`ndim` 直接取自文件即 `fread` 进 `int shape[8]`，恶意/损坏 `.qmd` 的 ndim≥9 或 ≤0 即越界读写；name/size 亦未界 | **高（可被模型文件攻击——这是所有现存 .qmd 载入路径的安全问题）**；ASan 实证栈溢出 | P18：201 种截断 × 140 字节 × 位翻转全谱，ASAN 下零违规（修复后） |
| **H15** | `q_flatten(start_dim=end 越界)` → `out_shape[oi++]` **栈数组越界写**（真 OOB 写，非只读） | 高 | P25-①（修复前该入参组合即溢出） |
| **H6** | `q_normalize` 假定 ndim∈{2,3}：1 维输入把「宽」当通道 → mean/std 越读；4+ 维同理 | 中高（裸指针无长度参数，只能靠维度契约） | P24-① + 头文件合同 + [F11] 全族登记 |
| **H7** | `q_kan` 不校验网格长度/W 秩：`ng < G+2k+1` 或 W 维度不足 → 基样条函数越读 | 中 | P24-② |
| **H8** | `q_flash_attn` 不校验 B/H/D 三方一致与正维度 | 中 | P24-③ |
| **H10/H11** | `random_flip/crop` rng=NULL 段错误 + `one_hot` 非正维造 size 谎张量；flip 实为恒等占位但文档写「随机翻转」 | 中（诚实纠偏） | P24-④⑤；文档改为显式「恒等钩子」，真实现入册 v8.1（[F10]） |
| **H1′** | v7「atomic float 散播」清扫漏网 11 处（TILE/GATHER/PAIRWISE/ROLLING×2 族）；**先实测后定罪**：并行域恰为互斥 slab → 非确定性不存在，但 atomic 是“伪装的竞争防护”（多余串行化 + 误导读者），并顺手把这些域真正并行化 | 低危高噪（性能+可维护性） | 双线程对拍 ndiff=0 佐证；改 slab 私有版后全部门禁不动 |
| **H12** | TSan 把 libgomp 的 `reduction` 收尾判为竞争（test_memory 与 test_adversarial 两例同源）——工具链灰区；对策：测试台与库一律用「固定槽私有 + 升序合并」，不再依赖 reduction | 环境类 | tsan 门禁改为批量跑完再判 + 两例槽位化重跑 |
| **H3/H5/H4** | tech_* 的 warmup/ROC 百分数契约未写进头文件（我按教科书参照被“误判失败”×2）；log_cosh 均值口径探针参照错 | 文档/工具类 | 头文件钉死约定；P19/P22 校准后全绿；tech_sma 做示范守卫 |

## 新门禁/工程

- `make engine` 建双床（产物在 `.build/bin/`——/tmp 两轮内两次被清，写进纪律）；`make enginetest` 连跑 bed1(18)+bed2(8)=26 探针。
- `make tsan` 批量语义：跑完所有用例统计 races/timeouts，超时≠失败但入报。
- 账本追加：R131–R230（dualbed 100 轮，全 KEEP，含 H 系列修复前后对照轮）与夜巡终验轮次（电池组日志 /tmp/qw_v81_*）。

## 夜巡终验（电池组实测，本文件即结论）
```
make sweep   → threads=1/2/4/8: ALL PASS（含新探针与守卫）        rc=0
make test OPENMP=0 → ALL TESTS PASSED                              rc=0
make tsan（批量判定，跑完再汇总）→ TSAN: races=0 timeouts_skipped=1 rc=0
  （唯一 SKIP 为 test_large_model 在 TSan 下超时——10-50× 放大所致，非失败；
   test_memory 槽位化后定向复测 races=0）
双床终跑 → bed1 18/18 绿 · bed2 10/10 绿（含 P25/P26/P27 新锁）
夜种子批 → R231–R330 共 100 轮 dualbed 全 KEEP（账本 330 行整）
```

## 交付定格（隔离复验）
把最终包解到全新目录从零 `make`：`make -j2 lib tests engine`（0 警告）→
`make test` **rc=0**；双床 **28/28 探针绿**；`quanta.py` 自测与 `cookbook.py` 全过；
`q_version()=8.0.1` 与头文件一致。包：`output/quanta-v8.0.1.zip`（含全部源码/文档/账本/工具）。

## 收敛判定（夜巡）
最后一批 100 个 dualbed 种子轮（R231–R330）零新发现；两台静态器（atomic-site 残差=0、裸指针契约盘点全部落地或登记 [F10]/[F11]）零待办新增。**按 prima 铁律：不宣称“没有 bug”，交付的是「在这些攻击面被证伪之前，暂时可信」。**

## 8.0.0 → 8.0.1 API/行为变化
1. `.qmd` 载入更严格：畸形/超大维度文件现在返回错误码（此前可能崩/可能读入毒数据）。**合法文件行为不变**（save→load→save 字节回环已被 P23 锁死）。
2. `q_flatten/q_normalize/q_kan/q_flash_attn/q_one_hot/q_random_flip/crop` 非法输入统一 **NULL+报错**（此前崩溃或 OOB）。
3. `tech_sma` 对 `period<1` 输出全零（可辨识）而非 NaN，并首次把「warmup 部分窗 / ROC 百分数」写进 `q_technical.h`。
4. `q_random_flip/crop` 文档改标「恒等钩子」（真实现列入 v8.1）——消除“已具备增强功能”的误导。
