#!/usr/bin/env python3
# S 批 v2（锚点已逐一从真实文件核对）：NaN 语义 / 静默丢梯度 / 量化污染族修复
import io, sys
import glob
BASE = sorted(glob.glob("/workspace/*/work/quanta/"))[0]
bad = 0
def load(p): return io.open(BASE + p, encoding="utf-8").read()
B = {f: load("src/" + f) for f in ("q_ops.c", "q_autograd.c", "q_train.c",
                                   "q_blockquant.c", "q_nnquant.c", "q_loss.c")}
def rep(k, old, new, tag, cnt=1):
    global bad
    got = B[k].count(old)
    if got != cnt:
        print("MISS %-34s got=%d want=%d" % (tag, got, cnt)); bad += 1; return
    B[k] = B[k].replace(old, new); print("ok   " + tag)

# ---- S107 BatchNorm 推理态也要把统计量写进 ctx（反向 dx 不再恒 0）----
rep("q_ops.c", """            invstd = 1.0f / sqrtf(v + eps);
        } else {""",
"""            invstd = 1.0f / sqrtf(v + eps);
            /* S107（第三路审计 B5/C10，已实测确认）：旧代码只有训练分支写
             *   c->mean/c->invstd，eval 态建图后做反向时读到的是初始化的 0 ⇒
             *   dx = dy*gamma*invstd **恒为 0**（静默丢梯度），而同节点 dgamma/dbeta 非零
             *   —— 节点内部自相矛盾。评估图里求输入梯度是常规用法（归因/嵌入正则）。 */
            c->mean->data[ch] = m;
            c->invstd->data[ch] = invstd;
        } else {""", "BN eval 写 ctx")

# ---- S108 log 反向与前向（夹住后为常数）同源 ----
rep("q_ops.c", """                v->prev[0]->grad->data[i] += g->data[i] / (x + 1e-30f);""",
"""                /* S108（审计 B1/C1）：前向是 logf(x > 1e-30f ? x : 1e-30f)，在 x<=1e-30
                 *   区间是**常数**（导数 0）；旧反向 g/(x+1e-30) 对 x<0 给出**符号相反**的梯度
                 *   （x=-1 → -g），x≈-1e-30 处还溢出成 ±inf。导数必须与实现出来的前向同源。 */
                v->prev[0]->grad->data[i] += (x > 1e-30f) ? g->data[i] / x : 0.0f;""",
 "log 反向同源")

# ---- S109 sqrt 反向交给 IEEE；与 q_pow_scalar(x,0.5) 对齐 ----
rep("q_ops.c", """                v->prev[0]->grad->data[i] += g->data[i] * 0.5f / (y + 1e-12f);""",
"""                /* S109（审计 B2/C2/C3）：前向 sqrtf(x) 没有任何保护（x<0 已 NaN），反向却夹
                 *   +1e-12 ⇒ x=0 给出 5e11 的假有限导数，而同一数学量的 q_pow_scalar(x,0.5)
                 *   反向给 inf（相差 2e10 倍）。统一走 IEEE：0 处导数 +inf，可被 NaN 保险丝看见。 */
                v->prev[0]->grad->data[i] += g->data[i] * 0.5f / y;""", "sqrt 反向 IEEE")

# ---- S110 cumsum / cumprod 反向改 +=（分叉消费不再覆盖丢梯度）----
rep("q_ops.c", """                        A->grad->data[idx] = acc;""",
"""                        A->grad->data[idx] += acc;   /* S110（审计 B11）：本库反向一律 +=（var_backward
                                                        *   已先 zero_grad）。这里用 = 会让同一 Var 被
                                                        *   两条路径消费时后写覆盖先写，梯度静默丢失 */""",
 "cumsum 反向 +=")
rep("q_ops.c", """                        A->grad->data[(o * D + j) * inner + i] = grad;""",
"""                        A->grad->data[(o * D + j) * inner + i] += grad;   /* S110：同 cumsum */""",
 "cumprod 反向 +=")
# cumprod 反向对 NaN 的吞没（审计 B12）
rep("q_ops.c", """                        if (fabsf(aj) > 1e-12f) {""",
"""                        /* S111（审计 B12）：旧守卫把 NaN 判成「不满足」⇒ 梯度静默 0，
                         *   于是出现「前向 NaN + 反向 0」这种把异常彻底吸收掉的组合。
                         *   现在 NaN 明确传播为 NaN 梯度。（out[k]/A[j] 在序列含 0 时的
                         *   错值需前缀/后缀两趟改造，超出本批范围，已记入残缺清单 D13。） */
                        if (aj != aj) { grad = NAN; }
                        else if (fabsf(aj) > 1e-12f) {""", "cumprod NaN 传播")

# ---- S112 maximum / minimum 反向：NaN 两侧都不给梯度（与 F8 前向对齐）----
rep("q_ops.c", """                        if (a >= b) tmpA->data[lin] = g->data[lin];
                        else        tmpB->data[lin] = g->data[lin];""",
"""                        /* S112（审计 B9/C7）：前向按 F8 明确传播 NaN，反向的 (a>=b) 在 NaN 下为
                         *   false ⇒ 全部梯度给了**无辜的另一个操作数**：制造 NaN 的一侧零梯度、
                         *   无辜一侧被推走，且「前向 NaN + 反向有限」让训练曲线看似部分正常。
                         *   torch 语义：NaN 时两侧掩码皆 false。 */
                        if (a != a || b != b) { tmpA->data[lin] = 0.0f; tmpB->data[lin] = 0.0f; }
                        else if (a >= b) tmpA->data[lin] = g->data[lin];
                        else             tmpB->data[lin] = g->data[lin];""", "maximum 反向 NaN")
rep("q_ops.c", """                        if (a <= b) tmpA->data[lin] = g->data[lin];
                        else        tmpB->data[lin] = g->data[lin];""",
"""                        if (a != a || b != b) { tmpA->data[lin] = 0.0f; tmpB->data[lin] = 0.0f; }  /* S112 */
                        else if (a <= b) tmpA->data[lin] = g->data[lin];
                        else             tmpB->data[lin] = g->data[lin];""", "minimum 反向 NaN")

# ---- S113 DIV / DIVS 交给 IEEE（不再把 inf 与 NaN 擦成 0）----
rep("q_ops.c", """case OP_DIV: r = (vb != 0.0f) ? va / vb : 0.0f; break;""",
"""case OP_DIV: r = va / vb; break;   /* S113：除零给 ±inf、0/0 给 NaN（IEEE 与 torch 口径）。
                                       旧写法一律 0.0f：既掩盖真实的 inf，又把 NaN 分子整个擦掉
                                       （下游再也看不到任何信号）。5 份广播/快路径副本一次改齐
                                       ——本文件已有「副本不同步」的教训（S1/B66）。 */""",
 "OP_DIV IEEE", 5)
rep("q_ops.c", """            case OP_DIVS: r = (s != 0.0f) ? x / s : 0.0f; break;""",
"""            case OP_DIVS: r = x / s; break;   /* S113：标量版同口径 */""", "OP_DIVS IEEE")
rep("q_ops.c", """                float inv = (c->s != 0.0f) ? 1.0f / c->s : 0.0f;""",
"""                float inv = 1.0f / c->s;   /* S113：反向同口径（s=0 ⇒ inf，不再是「前向 inf 反向 0」） */""",
 "DIVS 反向 IEEE a")
rep("q_ops.c", """            float inv = (c->s != 0.0f) ? 1.0f / c->s : 0.0f;""",
"""            float inv = 1.0f / c->s;       /* S113 */""", "DIVS 反向 IEEE b")

# ---- S114 CS 族 one-pass 方差 → two-pass（与反向同源；审计 C4）----
rep("q_ops.c", """            float mean = sum / D;
            float var = sum2 / D - mean * mean;
            float std = sqrtf(var > 0 ? var : 0) + eps;""",
"""            float mean = sum / D;
            /* S114：one-pass 的 var = E[x²]-E[x]² 在「均值 ≫ 标准差」时发生灾难性相消
             *  （金融截面 1e4±1 很常见），会与反向那份 two-pass 方差明显不一致 ⇒
             *   前向与梯度不对应，gradcheck 只在特定量级数据上炸（最难复现的一类）。
             *   改 two-pass，与反向严格同源。sum2 仍在原处累加（不影响其它使用）。 */
            float var = 0;
            for (int d2 = 0; d2 < D; d2++) {
                float dv = A->data->data[(o * D + d2) * inner + i] - mean;
                var += dv * dv;
            }
            var /= D;
            float std = sqrtf(var > 0 ? var : 0) + eps;""", "zscore two-pass")
rep("q_ops.c", """                float mean = sum / n, var = sum2 / n - mean * mean;
                if (var < 0) var = 0;""",
"""                float mean = sum / n;          /* S114：同 zscore，two-pass 与反向同源 */
                float var = 0;
                for (int d2 = 0; d2 < n; d2++) {
                    int i2 = (o * D + d2) * inner + i;
                    float dv = vbuf[i2] - mean; var += dv * dv;
                }
                var /= n;""", "robust zscore two-pass")

# ---- S115 量化：NaN/Inf 输入不再静默污染整块 ----
rep("q_blockquant.c", """        float amax = 0.0f;
        for (int j = 0; j < QBQ_BLOCK; j++) {""",
"""        int nonsane = 0;
        for (int j = 0; j < QBQ_BLOCK; j++) {
            float ai = fabsf(x[i + j]);
            if (!(ai <= INFINITY)) nonsane = 1;      /* NaN（任何比较都 false） */
        }
        /* S115（审计 A11/D1）：旧写法 `if (a > amax)` 对 NaN 恒 false ⇒ amax 由别的元素决定，
         *   随后 (int)lrintf(NaN/scale) 是 **未定义行为**、被饱和夹成一个看起来合法的 int8 码；
         *   含 ±Inf 时 amax=inf ⇒ scale=inf ⇒ 块内有限元素全编成 0，反量化 0*inf=NaN
         *   —— 一个 Inf 污染整块 32 个值，全程零日志。现在给可检测的块级标记。 */
        if (nonsane || amax == INFINITY) {
            for (int j = 0; j < QBQ_BLOCK; j++) q[i + j] = 0;
            s_out[i / QBQ_BLOCK] = NAN;              /* 明确标记「本块不可量化」 */
            continue;
        }
        float amax = 0.0f;
        for (int j = 0; j < QBQ_BLOCK; j++) {""", "qbq 非有限检测")
rep("q_nnquant.c", """        for (int k = 0; k < Q8_BLOCK; k++) { float a = fabsf(x[k]); if (a > amax) amax = a; }""",
"""        for (int k = 0; k < Q8_BLOCK; k++) { float a = fabsf(x[k]); if (a > amax) amax = a; }
        if (amax != amax) amax = INFINITY;           /* S115：NaN 段转成可判定的 inf 分支（原来会算出 scale=1 的假量化） */""",
 "nnquant NaN 段")
rep("q_nnquant.c", """    if (tB ? (cA != cB) : (cA != rB)) return;""",
"""    if (tB ? (cA != cB) : (cA != rB)) return;
    if ((long long)cA * 16129LL > 2147483647LL) {   /* S116（审计 D2）：int32 累加器上界
                                                       *   127*127*cA，超限会回绕成任意错值且无日志。 */
        fprintf(stderr, "quanta[ERROR]: q_gemm_int8 cA=%d 会使 int32 累加溢出（上限 133143）\\n", cA);
        return;
    }""", "int8 GEMM 溢出闸门")

# ---- S117/118/119 NaN 保险丝（审计 S6：全库 isnan 仅 9 处，autograd/train/optim 为 0）----
rep("q_autograd.c", """void var_backward(Var *loss) {""",
"""/* S118（第三路审计 S6，实测确认）：库内原本没有任何 NaN「保险丝」——
 *   一个非有限梯度可以穿过 5000 行反向、优化器与检查点而不产生**一条日志**，
 *   最终写进 ckpt 永久污染权重（`grep -c isnan q_autograd.c = 0` 已核实）。
 *   默认策略 1 = 首次发现即告警（完全不改数值行为，只把静默变成有声）；
 *   QUANTA_NAN_POLICY=2 = 就地停止反向（可用于 CI 严格模式）。 */
static int q_nan_policy_(void) {
    static int pv = -1;
    if (pv < 0) { const char *e = getenv("QUANTA_NAN_POLICY"); pv = (e && *e) ? atoi(e) : 1; }
    return pv;
}
static int q_nonfinite_grad_(const Var *v) {
    if (!v || !v->grad || !v->grad->data) return 0;
    const float *p = v->grad->data;
    int n = v->grad->size;
    for (int i = 0; i < n; i++) {
        float a = p[i];
        if (a != a || !(a <= 3.402823466e+38f && a >= -3.402823466e+38f)) return 1;
    }
    return 0;
}

void var_backward(Var *loss) {""", "保险丝 helper")
rep("q_autograd.c", """        if (v->op != OP_INPUT && v->grad) op_backward(v);""",
"""        if (v->op != OP_INPUT && v->grad) {
            op_backward(v);
            if (q_nan_policy_() && q_nonfinite_grad_(v)) {           /* S118 */
                fprintf(stderr, "quanta[WARN]: 节点 op=%d 出现非有限梯度（前向已产 NaN/Inf，"
                                "继续将污染权重；QUANTA_NAN_POLICY=2 可中止）\\n", (int)v->op);
                if (q_nan_policy_() >= 2) break;
            }
        }""", "保险丝接线 1")
rep("q_autograd.c", """        if (u->op != OP_INPUT && u->grad) op_backward(u);""",
"""        if (u->op != OP_INPUT && u->grad) {                          /* S118：第二条反向循环同样接保险丝 */
            op_backward(u);
            if (q_nan_policy_() && q_nonfinite_grad_(u)) {
                fprintf(stderr, "quanta[WARN]: 节点 op=%d 出现非有限梯度（QUANTA_NAN_POLICY=2 可中止）\\n",
                        (int)u->op);
                if (q_nan_policy_() >= 2) break;
            }
        }""", "保险丝接线 2")
rep("q_train.c", """        if (val < t->best_val - 1e-6f) {""",
"""        if (val != val) {                        /* S119（审计 A14）：旧写法把 NaN 验证损失静默
                                                  *   折叠成「无改善」，走完 patience 后早停并返回
                                                  *   上一个健康的 best_val ⇒ 用户以为正常收敛。 */
            fprintf(stderr, "quanta[ERROR]: 第 %d 轮验证损失为 NaN，训练已发散：提前停止\\n", ep);
            break;
        }
        if (val < t->best_val - 1e-6f) {""", "train NaN 停止")

# ---- S120/121 focal loss 的第 9 处 axes + quantile 定义域 ----
rep("q_loss.c", """    return q_mean(loss, logits->data->ndim == 2 ? (int[2]){0, 1} : (int[1]){0}, logits->data->ndim);""",
"""    /* S120（审计 D5 + 实测：本文件曾漏改一处）：复合字面量长度 < naxes ⇒ ndim>=3 时越界读栈。 */
    return q_mean_all(loss);""", "focal loss axes")
rep("q_ops.c", """Var *q_cross_section_quantile(const Var *A, int dim, float q) {""",
"""Var *q_cross_section_quantile(const Var *A, int dim, float q) {
    if (!(q >= 0.0f && q < 0.5f)) {   /* S121（审计 D4）：q 越界时 lo>hi ⇒ 输出恒为端点（有限但全是垃圾），
                                       *   反向又因「输出 != 输入」恒给 0 ⇒ 整层静默停止学习；
                                       *   q=NaN 时 (int)(q*D) 直接是 UB。 */
        fprintf(stderr, "quanta[ERROR]: q_cross_section_quantile q=%g 须落在 [0,0.5)\\n", q); return NULL;
    }""", "quantile 定义域")

for f in ("q_ops.c", "q_autograd.c", "q_train.c", "q_blockquant.c", "q_nnquant.c", "q_loss.c"):
    io.open(BASE + "src/" + f, "w", encoding="utf-8").write(B[f])
print("S 批 v2 完成；MISS=%d" % bad)
sys.exit(1 if bad else 0)
