#!/usr/bin/env python3
# J2：把 J 批缺的三块补齐（字段声明、PF_H 解析、q_gemm 侧改读设备字段），
#     并修正 J 批把 q_generate 的两处加固错放到 q_gemm 的问题。
import io, sys
BASE = "/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/"
bad = 0
def load(p): return io.open(BASE + p, encoding="utf-8").read()
def save(p, s): io.open(BASE + p, "w", encoding="utf-8").write(s)
B = {"h": load("include/q_cpuinfo.h"), "c": load("src/q_cpuinfo.c"),
     "g": load("src/q_gemm.c"), "n": load("src/q_generate.c")}
def rep(k, old, new, tag):
    global bad
    if B[k].count(old) != 1:
        print("MISS %-38s got=%d" % (tag, B[k].count(old))); bad += 1; return
    B[k] = B[k].replace(old, new); print("ok   " + tag)

rep("h", "    int gemm_mc, gemm_kc, gemm_nc; /* 分块（由缓存推导） */",
          "    int gemm_mc, gemm_kc, gemm_nc; /* 分块（由缓存推导） */\n"
          "    int gemm_pf, gemm_pf_h;        /* J96：GEMM 预取距离/层级（原先在微内核并行区内惰性 getenv） */",
    "header: gemm_pf 字段")
_c = B["c"].split("\n")
_done = False
for _i, _l in enumerate(_c):
    if "QUANTA_GEMM_PF" in _l and "getenv" in _l:
        # J 批留下的是一个跨 3 行的注释，必须整块替换，否则注释尾巴会打断语法
        assert "d->gemm_pf = atoi(e)" in _l, _l
        assert "内的惰性解析" in _c[_i + 1] and "上移到此处" in _c[_i + 2], "PF 注释尾巴不符"
        _c[_i:_i + 3] = ['    d->gemm_pf = 0; d->gemm_pf_h = 1;   /* J96 默认（原先在微内核内惰性解析，现上移） */',
                         '    if ((e = getenv("QUANTA_GEMM_PF")) && *e) { int v = atoi(e); d->gemm_pf = v > 0 ? v : 0; }']
        _done = True
        break
assert _done, "cpuinfo PF 行未找到"
B["c"] = "\n".join(_c); print("ok   cpuinfo: PF 默认+非负（含跨行注释整块替换）")
rep("c", "    if ((e = getenv(\"QUANTA_SMALL_OP_THRESHOLD\")) && *e) {",
    """    if ((e = getenv("QUANTA_GEMM_PF_H")) && *e) { int v = atoi(e); d->gemm_pf_h = (v >= 0 && v <= 2) ? v : 1; }
    if ((e = getenv("QUANTA_SMALL_OP_THRESHOLD")) && *e) {""",
    "cpuinfo: PF_H 解析")
rep("g", """static int gemm_pf_dist(void) {
    static int d = -1;
    if (d < 0) {
        const char *e = getenv("QUANTA_GEMM_PF");
        d = (e && *e) ? atoi(e) : 0;
        if (d < 0) d = 0;
    }
    return d;
}
static int gemm_pf_hint(void) {
    static int h = -1;
    if (h < 0) {
        const char *e = getenv("QUANTA_GEMM_PF_H");
        h = (e && *e) ? atoi(e) : 1;
    }
    return h;
}""",
"""/* J96（A 审计 P2-2）：这两个函数原本「首次调用时惰性解析 env 并写进函数级 static」，
 * 而它们被微内核在 **并行 team 内** 调用 ⇒ 每线程无同步地读写同一 static ——
 * TSan 一定会报。值本身是幂等的（数值无害），但它是把 TSan 变成可用门禁的最大噪声源：
 * 噪声不清，真实竞争的报告会淹没在几十个假报里。现在解析上移到 q_device()（ctor 内
 * 一次完成），热路径只读已初始化好的全局字段。 */
static inline int gemm_pf_dist(void) { return q_device()->gemm_pf; }
static inline int gemm_pf_hint(void) { return q_device()->gemm_pf_h; }""",
    "q_gemm: pf 读设备字段")
rep("n", """    uint32_t s; memcpy(&s, *pp, 4); *pp += 4;
    if (s != want) return -1;""",
    """    if (*pp + 4 > end) return -1;   /* J99：先判「读得动 size 头」，再做长度一致性 ——
                                     *   旧顺序在文件尾部截断时会先越界读 4 字节。 */
    uint32_t s; memcpy(&s, *pp, 4); *pp += 4;
    if (s != want) return -1;""", "generate: size 头边界")
rep("n", """        uint32_t sz[11] = {D, D, D*D, D*D, D*D, D*D, D, D, D*dff, D*dff, dff*D};""",
    """        /* J99-2：尺寸乘积在 uint32 里算，D=65536 一类输入会溢出成 0 ⇒ 文件里写 0
         *   就能通过「want 一致」校验，而后续按 D*D 读会越出 mmap 区。显式测溢出。 */
        uint64_t dd64 = (uint64_t)(uint32_t)D * (uint64_t)(uint32_t)D;
        uint64_t df64 = (uint64_t)(uint32_t)D * (uint64_t)(uint32_t)dff;
        if (dd64 > 0xFFFFFFFFull || df64 > 0xFFFFFFFFull) {
            fprintf(stderr, "quanta[ERROR]: gen 权重尺寸溢出（D=%u dff=%u）\\n", D, dff);
            munmap(base, (size_t)st.st_size); close(fd); return -1;
        }
        uint32_t sz[11] = {D, D, (uint32_t)dd64, (uint32_t)dd64, (uint32_t)dd64, (uint32_t)dd64,
                           D, D, (uint32_t)df64, (uint32_t)df64, (uint32_t)df64};""",
    "generate: 尺寸溢出检测")
for k, p in (("h","include/q_cpuinfo.h"),("c","src/q_cpuinfo.c"),("g","src/q_gemm.c"),("n","src/q_generate.c")):
    save(p, B[k])
print("J2 完成；MISS=%d" % bad)
sys.exit(1 if bad else 0)
