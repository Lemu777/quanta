"""v8 night: H13(最小可证) / H15(真实栈溢出) — apply AFTER `make tsan` finishes (shared src/)."""

# ---------- H15: q_flatten —— 真 OOB 写，彻底修 ----------
p = 'src/q_ops.c'
s = open(p).read()
old = """Var *q_flatten(const Var *A, int start_dim, int end_dim) {
    int nd = A->data->ndim;
    if (start_dim < 0) start_dim += nd;
    if (end_dim < 0) end_dim += nd;"""
new = """Var *q_flatten(const Var *A, int start_dim, int end_dim) {
    /* v8 H15（真实栈溢出修复）：start_dim>nd 时下方 out_shape[oi++] 会越过
     * Q_MAX_DIM 边界写栈——先做完整边界检查，再动任何形状。 */
    if (!A || !A->data) return NULL;
    int nd = A->data->ndim;
    if (start_dim < 0) start_dim += nd;
    if (end_dim < 0) end_dim += nd;
    if (start_dim < 0 || start_dim >= nd || end_dim >= nd || start_dim > end_dim || nd < 1) {
        fprintf(stderr, "quanta[ERROR]: q_flatten 非法维域 start=%d end=%d（ndim=%d）\\n",
                start_dim, end_dim, nd);
        return NULL;
    }"""
assert s.count(old) == 1, 'flatten'
s = s.replace(old, new)
open(p, 'w').write(s)
print('H15 applied (real OOB fix)')

# ---------- H13（最小可证 + 契约）: tech_sma 示范守卫 + 头文件声明 ----------
p = 'src/q_technical.c'
s = open(p).read()
old2 = """void tech_sma(const float *price, int n, int period, float *out) {
    for (int i = 0; i < n; i++) {"""
new2 = """void tech_sma(const float *price, int n, int period, float *out) {
    /* v8 H13 示范与契约：period<1 为非法参数——清零输出（可辨识），不造 0/0=NaN。
     * 全族统一治理已登记残缺清单 [F11]（其余函数仍是旧行为：NaN）。 */
    if (period < 1 || n < 0 || !price || !out) {
        fprintf(stderr, "quanta[ERROR]: tech_sma 非法参数 period=%d n=%d\\n", period, n);
        for (int t = 0; t < (n > 0 ? n : 0); t++) out[t] = 0.0f;
        return;
    }
    for (int i = 0; i < n; i++) {"""
assert s.count(old2) == 1, 'sma'
s = s.replace(old2, new2)
if '#include <stdio.h>' not in s:
    s = s.replace('#include "q_technical.h"', '#include "q_technical.h"\n#include <stdio.h>', 1)
open(p, 'w').write(s)
print('H13 exemplar applied')

# ---------- 头文件契约 ----------
f = 'include/q_technical.h'
s = open(f).read()
if 'period 必须' not in s:
    s = s.replace('/* ---- 趋势指标 ---- */',
'''/* 输入契约（v8 H13）：period/窗口参数必须 ≥1。tech_sma 已按契约拒绝非法参数
 * 并清零输出（可辨识）；其余函数在收紧前仍可能对 period=0 产出 NaN——[F11] 在册。 */

/* ---- 趋势指标 ---- */''', 1)
open(f, 'w').write(s)
print('header contract ok')

# ---------- 探针：追加进 bed2 —— ----------
f = 'tools/qselfcheck2.c'
s = open(f).read()
probe = r'''
/* ---------------- P25 H13/H15 回归锁 ---------------- */
static void p25(void) {
    int bad = 0;
    /* flatten：start>nd 必须拒绝（H15 修复前这是栈溢出写） */
    {
        Tensor *A = tensor_create(2, (int[2]){2, 3});
        Var *v = var_input(A);
        if (q_flatten(v, 9, 9) != NULL) bad += 1;
        if (q_flatten(v, 1, 0) != NULL) bad += 10;        /* start>end 拒绝 */
        Var *okf = q_flatten(v, 0, 1);                     /* 合法：全展平 -> [6] */
        if (!okf || okf->data->ndim != 1 || okf->data->shape[0] != 6) bad += 100;
        else var_clear_graph(okf);
        Var *ok2 = q_flatten(v, 0, 0);                    /* 合并第 0 轴 -> [2,3] 原样 */
        if (!ok2) bad += 1000; else var_clear_graph(ok2);
    }
    /* tech_sma 契约：period=0 清零可辨识；period 合法时与参照一致（P19 已测，不重复） */
    {
        float x[5] = {1, 2, 3, 4, 5}, o[5];
        for (int i = 0; i < 5; i++) o[i] = 99.f;
        tech_sma(x, 5, 0, o);
        int allzero = 1; for (int i = 0; i < 5; i++) if (o[i] != 0.0f) allzero = 0;
        if (!allzero) bad += 2000;                         /* H13：不再 NaN，全零可辨识 */
    }
    report("P25-h13-h15-locks", bad == 0, "bad=%d", bad);
}

'''
mi = s.index('int main(int argc, char **argv) {')
s = s[:mi] + probe + s[mi:]
s = s.replace('''    T("p24", p24());
''', '''    T("p24", p24());
    T("p25", p25());
''', 1)
open(f, 'w').write(s)
print('P25 probe added (runs green only after this patch set applied)')
