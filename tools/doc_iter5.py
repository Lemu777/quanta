import io
B = "/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/"

# ---- release doc ----
p = B + "deliverables/RELEASE_v8.2.1-交接修复.md"
s = io.open(p, encoding="utf-8").read()
a1 = "  并对这些算子加装**跨线程数逐位一致**锁（`bed5 hash` + qrun 比对 T=1/2/4/8）。"
a2 = a1 + ("\n  第二轮再纳入 3 个融合热路径（`fused_rmsnorm_residual` / `fused_bn_act(GELU)` /\n"
           "  `fused_linear_act(SiLU)`），非退化 `dim` 下全部 `maxREL <= 2.5e-3`。")
assert s.count(a1) == 1
s = s.replace(a1, a2)

old = ("- **探针即量具**：本轮曾把 bed4 自身两处缺陷（`gW[80]` 越界踩相邻静态数组、KAN `grid` 需按\n"
       "  `[in,ng]` 逐特征填充）误读成「库里 KAN dX 错 46%」。教训写进账本：**对拍异常先怀疑量具**。")
new = ("- **探针即量具（三次自纠，全部记入 R637/R639）**：\n"
       "  1. bed4 `gW[80]` 越界踩到相邻静态数组 → 误报「KAN dX 错 46%」（真值 4.4e-5，库正确）；\n"
       "  2. KAN `grid` 契约是 `[in,ng]`（每特征一份节点），只填一份会读未初始化节点 → 同类误报；\n"
       "  3. bed5 曾给 `q_rmsnorm/q_layernorm` 传 `dim=1`（该族 `dim` 是**每组元素数**，不是轴号）\n"
       "     ⇒ 归一化退化成 `x/|x|` 符号函数，把中心差分截断误差读成「rmsnorm 梯度错 3.9%」；\n"
       "     改 `dim=7` 后 maxREL 2.5e-4 正常，**库无 bug**（记入残缺清单 D6）。\n"
       "  另：eps 是量具关键参数——1e-3 在大曲率行截断误差大、1e-4 又被 float32 前向舍入吃掉\n"
       "  （rel 反升到 0.118）；bed5 最终与 `test_autograd_audit` 同口径（eps=1e-3 +\n"
       "  分母 `|num|+|an|+1e-3` + 容差 3e-2）。")
assert s.count(old) == 1
s = s.replace(old, new)
io.open(p, "w", encoding="utf-8").write(s)

# ---- 已知残缺清单 ----
p = B + "deliverables/已知残缺清单.md"
s = io.open(p, encoding="utf-8").read()
anchor = "- **探针即量具**"
anchor2 = "- **D3｜"
i = s.index(anchor2)
add = ("- **D6｜归一化族的 `dim` 不是「轴号」而是每组元素数**：`q_rmsnorm/q_layernorm/"
       "q_fused_rmsnorm_residual` 的第 3 参 `dim` 内部按 `outer = size / dim` 分组，而\n"
       "  `q_softmax/q_transpose` 系的 `dim` 是轴号——同名字段两种语义，跨族复用极易传错\n"
       "  （本轮 bed5 即用 `dim=1` 把归一化退化成符号函数，造出假 bug）。建议改名 `group_size`\n"
       "  或在头文件显式注释；属 API 表述问题，非计算错误。\n")
s = s[:i] + add + s[i:]
io.open(p, "w", encoding="utf-8").write(s)

# ---- ledger ----
p = B + "deliverables/百轮账本.csv"
s = io.open(p, encoding="utf-8").read().rstrip("\n")
row = ("R639,v8.2.1-handover,bed5 扩 3 融合热路径 gradcheck + 第 3 次量具自纠(dim 语义/eps 台阶)"
       ",0,KEEP,非退化 dim 下 fused/LN/RMS maxREL<=2.5e-3;新增 D6 记录\n")
if "R639," not in s:
    s += "\n" + row
io.open(p, "w", encoding="utf-8").write(s)
print("docs+ledger updated OK")
