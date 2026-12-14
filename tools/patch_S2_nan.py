#!/usr/bin/env python3
# S2 批：S 批中 6 个锚点未命中项（全部用刚核对到的真实代码现场）
import io, sys, glob
BASE = '/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/'
bad = 0
def load(p): return io.open(BASE + p, encoding="utf-8").read()
def save(p, s): io.open(BASE + p, "w", encoding="utf-8").write(s)
B = {"o": load("src/q_ops.c"), "bl": load("src/q_blockquant.c"),
     "n": load("src/q_nnquant.c"), "l": load("src/q_loss.c")}
def rep(k, old, new, tag, cnt=1):
    global bad
    got = B[k].count(old)
    if got != cnt:
        print("MISS %-28s got=%d want=%d" % (tag, got, cnt)); bad += 1; return
    B[k] = B[k].replace(old, new); print("ok   " + tag)

# S107 BatchNorm 推理态写 ctx
rep("o", """            m = running_mean->data[ch];
            v = running_var->data[ch];
            invstd = 1.0f / sqrtf(v + eps);
        } else {""",
"""            m = running_mean->data[ch];
            v = running_var->data[ch];
            invstd = 1.0f / sqrtf(v + eps);
            /* S107（审计 B5/C10，实测确认）：旧代码只在训练分支写 c->mean/c->invstd，
             *   于是 eval 态建图后反向读到 c->invstd[ch] = 0 ⇒ dx = dy*gamma*invstd
             *   **恒为 0**（静默丢梯度），而同节点 dgamma/dbeta 非零 —— 节点内部自相矛盾。
             *   评估图里对输入求梯度（归因、嵌入正则）是常规用法，此前完全无声。 */
            c->mean->data[ch] = m;
            c->invstd->data[ch] = invstd;
        } else {""", "BN eval 写 ctx")

# S112 maximum / minimum 反向 NaN（两处同形状代码，一次改齐）
rep("o", """                if (a >= b) tmpA->data[lin] = g->data[lin];
                else         tmpB->data[lin] = g->data[lin];""",
"""                /* S112（审计 B9/C7）：前向按 F8 明确传播 NaN，但反向 (a>=b) 在 NaN 下为
                 *   false ⇒ 全部梯度给了**无辜的另一操作数**，制造 NaN 的一侧反倒是零梯度。
                 *   「前向 NaN + 反向有限且归错对象」让训练看似部分正常，最难诊断。
                 *   torch 语义：NaN 时两侧掩码皆为 false（都不给梯度）。 */
                if (a != a || b != b) { tmpA->data[lin] = 0.0f; tmpB->data[lin] = 0.0f; }
                else if (a >= b) tmpA->data[lin] = g->data[lin];
                else             tmpB->data[lin] = g->data[lin];""", "maximum/minimum 反向 NaN", 2)

# S115 块量化：非有限输入 → 可检测的 scale=NaN 标记
rep("bl", """    for (int b = 0; b < nblk; b++) {
        int lo = b * QBQ_BLOCK, hi = lo + QBQ_BLOCK;
        if (hi > bb) hi = bb;
        float amax = 0.0f;
        for (int j = lo; j < hi; j++) amax = fmaxf(amax, fabsf(x[j]));""",
"""    for (int b = 0; b < nblk; b++) {
        int lo = b * QBQ_BLOCK, hi = lo + QBQ_BLOCK;
        if (hi > bb) hi = bb;
        float amax = 0.0f;
        int nonsane = 0;
        for (int j = lo; j < hi; j++) {
            float a = fabsf(x[j]);
            if (!(a <= INFINITY)) nonsane = 1;      /* NaN：与任何值比较皆 false */
            if (a > amax) amax = a;
        }
        /* S115（审计 A11/D1）：旧写法 `amax = fmaxf(amax, fabsf(x[j]))` 对 NaN 取「另一边」，
         *   等于**无视** NaN；随后 (int)lrintf(NaN/scale) 是未定义行为，饱和后变成一个
         *   看起来合法的 int8 码。而块内含 ±Inf 时 amax=inf ⇒ scale=inf ⇒ 有限元素全编成 0，
         *   反量化 0*inf=NaN —— **一个 Inf 污染整块 32 个值**，全程零日志。
         *   现在显式侦测并把该块 scale 标成 NaN（上游可判、可测、不再静默）。 */
        if (nonsane || amax == INFINITY) {
            s_out[b] = NAN;
            for (int j = lo; j < hi; j++) q_out[j] = 0;
            continue;
        }""", "qbq 非有限标记")

# S115b nnquant：NaN 段不再退化成「假 scale=1」
rep("n", """    float amax = 0.0f;
    for (int j = 0; j < bb; j++) amax = fmaxf(amax, fabsf(x[j]));
    if (amax == 0.0f) amax = 1.0f;                 /* 全零段 */""",
"""    float amax = 0.0f;
    for (int j = 0; j < bb; j++) { float a = fabsf(x[j]); if (a > amax) amax = a; }
    if (amax != amax) amax = INFINITY;             /* S115b：NaN 段转为可判定的 inf 分支
                                                    *   （旧写法 fmaxf 会无视 NaN，得到假的 amax） */
    if (amax == 0.0f) amax = 1.0f;                 /* 全零段 */""", "nnquant NaN 段")

# S116 int8 GEMM 溢出闸门（若 S 批未命中则这里补）
rep("n", """    if (rA <= 0 || cA <= 0 || rB <= 0 || cB <= 0 || !A || !B || !C) return;
    int ok = tB ? (cA == cB) : (cA == rB);
    if (!ok) return;""",
"""    if (rA <= 0 || cA <= 0 || rB <= 0 || cB <= 0 || !A || !B || !C) return;
    int ok = tB ? (cA == cB) : (cA == rB);
    if (!ok) return;
    if ((long long)cA * 16129LL > 2147483647LL) {   /* S116（审计 D2）：int32 累加器上界为
                                                     *   127*127*cA，超限会回绕成任意错值且无日志 */
        fprintf(stderr, "quanta[ERROR]: q_gemm_int8 cA=%d 会使 int32 累加溢出（上限 133143）\\n", cA);
        return;
    }""", "int8 GEMM 溢出闸门")

# S120 focal loss 的漏网 axes
rep("l", """    return q_mean(loss, logits->data->ndim == 2 ? (int[2]){0,1} : (int[1]){0}, logits->data->ndim);""",
"""    /* S120（审计 D5 + 实测确认）：C83 那轮改了 8 处、focal 这处漏了 ——
     *   复合字面量长度 < naxes ⇒ ndim>=3 时越界读栈槽，再把垃圾当轴号交给 q_mean。 */
    return q_mean_all(loss);""", "focal loss axes")

for k, p in (("o", "src/q_ops.c"), ("bl", "src/q_blockquant.c"),
             ("n", "src/q_nnquant.c"), ("l", "src/q_loss.c")):
    save(p, B[k])
print("S2 完成；MISS=%d" % bad)
sys.exit(1 if bad else 0)
