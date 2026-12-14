#!/usr/bin/env python3
# H 批（P0）：split-K 按 tid 划分问题空间 ⇒ team 小于 kparts 时 K 段丢失 + 归并读脏 workspace。
# 复现：OMP_THREAD_LIMIT=1 下 64x8192x64 GEMM maxabs 误差 60（对照 double 参考；正常 ~1e-4）。
# 修法：段号 part 主导分片、真实 team 大小做跨步领取 —— 既保正确，又让结果与 team 大小无关。
import io, sys
BASE = "/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/"
F = BASE + "src/q_gemm.c"
s = io.open(F, encoding="utf-8").read()

old = """    const int nth = p->nth;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth)
    {
        int tid = omp_get_thread_num();
#else
    {
        int tid = 0;
#endif
        /* K 的均衡切分：前 rem 段各多拿 1，使各线程工作量差 ≤ 1 个 k */
        int base = k / nth, rem = k % nth;
        int k0   = tid * base + (tid < rem ? tid : rem);
        int kend = k0 + base + (tid < rem ? 1 : 0);
        /* tid 0 直写 C；其余写私有缓冲。两者行步长均为 n。 */
        float *out = (tid == 0) ? Cd : Acc_all + (size_t)(tid - 1) * m * n;
        float *Bp  = Bp_all + (size_t)tid * p->kc * p->nc;
        float *Ar  = Ar_all + (size_t)tid * p->mc * p->kc;
        /* 微内核是「累加」语义，而 workspace 跨调用复用会带脏数据 —— 私有缓冲必须
         * 先清零。各线程清自己那份：既并行，又让页停在本核（首次触碰）。
         * C 由调用方 memset，对应 tid 0。 */
        if (tid > 0) memset(out, 0, (size_t)m * n * sizeof(float));
        for (int jc = 0; jc < n; jc += p->nc) {
            int nc = (n - jc < p->nc) ? (n - jc) : p->nc;
            for (int pc = k0; pc < kend; pc += p->kc) {
                int kc = (kend - pc < p->kc) ? (kend - pc) : p->kc;
                pack_B_block(Bp, Bd, pc, kc, jc, nc, transB, sb0, sb1, 1);
                for (int ic = 0; ic < m; ic += p->mc) {
                    int mc = (m - ic < p->mc) ? (m - ic) : p->mc;
                    pack_A_panel(Ar, Ad, ic, mc, pc, kc, transA, sa0, sa1);
                    kern(mc, kc, nc, Ar, Bp, out + (size_t)ic * n + jc, n, nc);
                }
            }
        }
    }"""

new = """    const int nth = p->nth;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth)
    {
        const int tid   = omp_get_thread_num();
        const int nteam = omp_get_num_threads();          /* H99：真实 team 大小 */
#else
    {
        const int tid = 0, nteam = 1;
#endif
        /* H99（本批 P0，实测 OMP_THREAD_LIMIT=1 时 64x8192x64 的 maxabs 误差 = 60.5，
         * 而正常量级是 1e-4）：旧实现「按 tid 划分问题空间」——第 t 个 K 段只由
         *   thread t 计算。但 num_threads(nth) 只是**请求**：OMP_THREAD_LIMIT、
         *   嵌套并行（默认 active levels=1 ⇒ team=1）或 cgroup 亲和性收缩都会让
         *   真实 team < nth。此时 tid ∈ [nteam, nth) 的 K 段**从未被计算**，
         *   而末尾归约仍固定累加 nth-1 份私有缓冲 —— 那些槽里是跨调用复用的脏数据，
         *   于是结果 = 部分 K 和 + 垃圾，错到 O(‖C‖) 量级且静默（不崩、不换序）。
         * 修法：以**段号 part** 为分片单位，线程按 nteam 跨步领取段号：
         *   ① 每段恰好被算一次（与 team 大小无关）；
         *   ② 归并顺序仍按段号升序 ⇒ 结果与 team 大小逐位无关（跨硬件可复现）；
         *   ③ 私有打包缓冲改为按 part 索引，同段同缓冲，不再有「线程数≤段数」的隐式假设。
         */
        const int base = k / nth, rem = k % nth;
        for (int part = tid; part < nth; part += nteam) {
            int k0   = part * base + (part < rem ? part : rem);
            int kend = k0 + base + (part < rem ? 1 : 0);
            /* part 0 直写 C；其余写私有缓冲。两者行步长均为 n。 */
            float *out = (part == 0) ? Cd : Acc_all + (size_t)(part - 1) * m * n;
            float *Bp  = Bp_all + (size_t)part * p->kc * p->nc;
            float *Ar  = Ar_all + (size_t)part * p->mc * p->kc;
            /* 微内核是「累加」语义，而 workspace 跨调用复用会带脏数据 —— 私有缓冲必须先清零；
             * 每个 part 恰好被领取一次 ⇒ 清理也只一次。C 由调用方 memset，对应 part 0。 */
            if (part > 0) memset(out, 0, (size_t)m * n * sizeof(float));
            for (int jc = 0; jc < n; jc += p->nc) {
                int nc = (n - jc < p->nc) ? (n - jc) : p->nc;
                for (int pc = k0; pc < kend; pc += p->kc) {
                    int kc = (kend - pc < p->kc) ? (kend - pc) : p->kc;
                    pack_B_block(Bp, Bd, pc, kc, jc, nc, transB, sb0, sb1, 1);
                    for (int ic = 0; ic < m; ic += p->mc) {
                        int mc = (m - ic < p->mc) ? (m - ic) : p->mc;
                        pack_A_panel(Ar, Ad, ic, mc, pc, kc, transA, sa0, sa1);
                        kern(mc, kc, nc, Ar, Bp, out + (size_t)ic * n + jc, n, nc);
                    }
                }
            }
        }
    }"""
assert s.count(old) == 1, "split-K 锚点未命中"
s = s.replace(old, new)

# 归并段的注释更新 + 防「段数>缓冲数」的断言（缓冲按 nth 份分配，段号 < nth ⇒ 天然安全）
old2 = """    /* 归约：nth-1 份私有缓冲累加进 C。按 C 的行切分，各线程写不相交的行，无竞争。 */"""
new2 = """    /* 归约：nth-1 份私有缓冲累加进 C。按 C 的行切分，各线程写不相交的行，无竞争。
     * H99 之后每个私有槽都保证被写过（不再有「team 小了就没算」的形状），
     * 且此处的段号升序求和决定了结果与运行时线程数无关。 */"""
assert s.count(old2) == 1
s = s.replace(old2, new2)
io.open(F, "w", encoding="utf-8").write(s)
print("H99 已写入 src/q_gemm.c")
