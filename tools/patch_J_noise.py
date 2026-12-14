#!/usr/bin/env python3
# J 批：TSan 噪声清理（使并发门禁可用）+ 反序列化边界加固（损坏/恶意模型文件）
import io, sys
BASE = "/workspace/3ae63754-5e9b-40bc-a26f-2a7f62e97428/work/quanta/"
bad = 0
def load(p): return io.open(BASE + p, encoding="utf-8").read()
def save(p, s): io.open(BASE + p, "w", encoding="utf-8").write(s)
B = {"g": load("src/q_gemm.c"), "c": load("src/q_cpuinfo.c"),
     "o": load("src/q_ops.c"), "i": load("src/q_io.c")}
def rep(k, old, new, tag, cnt=1):
    global bad
    got = B[k].count(old)
    if got != cnt:
        print("MISS %-34s got=%d" % (tag, got)); bad += 1; return
    B[k] = B[k].replace(old, new); print("ok   " + tag)

# ---- J95 GEMM 运行期参数不再在并行区内惰性 getenv+解析（A 审计 P2-2） ----
rep("g", """static inline int gemm_pf_dist(void) {           /* 分块间预取距离（字节）；0=关 */
    static int d = -1;
    if (d < 0) { const char *e = getenv("QUANTA_GEMM_PF"); d = (e && *e) ? atoi(e) : 0; }
    return d;
}""",
"""static inline int gemm_pf_dist(void) {           /* 分块间预取距离（字节）；0=关 */
    /* J95（A 审计 P2-2）：这里原本是「函数内 static + 首次 getenv 惰性解析」，
     *   而本函数在 micro kernel 的并行 team 内被每线程调用 ⇒ 对同一 static 变量
     *   做无同步读改写，是 C11 意义下的数据竞争。数值上幂等（写同一个值），
     *   但它是 TSan 门禁的固定噪声源：不清掉它，真实竞争会被淹在这批噪声里。
     *   改为读 q_device()（在 ctor 里一次性解析，见 q_cpuinfo.c J96）。 */
    return q_device()->gemm_pf;
}""", "gemm_pf_dist 去惰性 static")

# ---- J96 q_device() 的 env 解析集中化 + 一次性初始化原子门 ----
rep("c", """    if ((e = getenv("QUANTA_SMALL_OP_THRESHOLD")) && *e) {""",
"""    if ((e = getenv("QUANTA_GEMM_PF")) && *e) d->gemm_pf = atoi(e);          /* J96：从并行区
                                                                                   内的惰性解析
                                                                                   上移到此处 */
    if ((e = getenv("QUANTA_SMALL_OP_THRESHOLD")) && *e) {""", "gemm_pf 集中解析")
rep("c", """const QDeviceInfo *q_device(void) {
    if (!g_dev_ready) q_device_init();
    return &g_dev;
}""",
"""const QDeviceInfo *q_device(void) {
    /* J97（A 审计 P2-3）：正常路径由 ctor 先置好 g_dev_ready；但静态链接顺序被裁
     *   （--gc-sections）或 dlopen 场景下，可能出现多个线程同时进入惰性初始化，
     *   而 q_device_init 里有 omp_set_num_threads/getenv/解析 /proc —— 并发跑一次
     *   就是「两人同时改同一个全局结构体」。改成原子 once 门：只有抢到标志的那个线程
     *   做初始化，其余线程自旋等待（一次性的，不在热路径上）。 */
    if (!__atomic_load_n(&g_dev_ready, __ATOMIC_ACQUIRE)) {
        static int claim = 0;
        if (!__atomic_test_and_set(&claim, __ATOMIC_ACQ_REL)) {
            q_device_init();
            __atomic_store_n(&g_dev_ready, 1, __ATOMIC_RELEASE);
        } else {
            while (!__atomic_load_n(&g_dev_ready, __ATOMIC_ACQUIRE)) { /* 等一次性初始化完成 */ }
        }
    }
    return &g_dev;
}""", "q_device 原子 once")
rep("c", """    d->gemm_kc_q = 0;   /* 默认跟随 AVX-512 kernel */""",
"""    d->gemm_pf = 0;     /* J96：GEMM 预取距离，env 覆盖在此解析 */
    d->gemm_kc_q = 0;   /* 默认跟随 AVX-512 kernel */""", "gemm_pf 默认值")

# ---- J98 det_acc_slot 静默钳位改为显式告警（A 审计 P2-4） ----
rep("o", """#ifdef _OPENMP
    int t = omp_get_thread_num();
    if (t < 0 || t >= d->nslots) t = d->nslots - 1;
#else""",
"""#ifdef _OPENMP
    int t = omp_get_thread_num();
    /* J98：越界钳到最后一槽会把「并行域大于槽数」的配置错误**静默折叠成竞争**
     * （两个线程同一槽做非原子 += —— 正是 H21/H22 的形状）。当前三个调用点都写了
     * num_threads(nslots) 所以打不到；但一旦命中必须说出来，而不是假装没事。 */
    if (t < 0 || t >= d->nslots) {
        static int warned = 0;
        if (!warned) { warned = 1;
            fprintf(stderr, "quanta[WARN]: det_acc_slot 线程号 %d 越出槽数 %d"
                            "（并行域 > 槽数，将退化到末槽并可能竞争）\\n", t, d->nslots); }
        t = d->nslots - 1;
    }
#else""", "det_acc_slot 告警")

# ---- J99 反序列化边界（B 审计 P1-4 / P1-22） ----
rep("g", """static int gen_read_tensor(const uint8_t **pp, uint32_t want, int esz, void **out,
                           const uint8_t *end) {
    uint32_t s; memcpy(&s, *pp, 4); *pp += 4;
    if (s != want) return -1;""",
"""static int gen_read_tensor(const uint8_t **pp, uint32_t want, int esz, void **out,
                           const uint8_t *end) {
    /* J99：尾部截断的文件会先越界读 4 字节的 size 头，再做「够不够」的判断——
     *   顺序反了：长度校验必须发生在读之前。 */
    if (!pp || !*pp || *pp + 4 > end) return -1;
    uint32_t s; memcpy(&s, *pp, 4); *pp += 4;
    if (s != want) return -1;""", "gen_read_tensor 头部边界")
rep("g", """        uint32_t sz[11] = {D, D, D*D, D*D, D*D, D*D, D, D, D*dff, D*dff, dff*D};""",
"""        /* J99-2：D*dff 等在 uint32 里算，D=65536 一类输入会溢出成 0 ⇒ 「文件里写 0
         *   即可通过长度校验」，随后按 D*D 读会指向 munmap 之外。这里显式检测溢出并拒绝。 */
        uint64_t dd = (uint64_t)D * (uint64_t)D, df = (uint64_t)D * (uint64_t)dff;
        if (dd > 0xFFFFFFFFull || df > 0xFFFFFFFFull) { fprintf(stderr, "quanta[ERROR]: gen 权重尺寸溢出（D=%d dff=%d）\\n", D, dff); munmap(base, st.st_size); close(fd); return -1; }
        uint32_t sz[11] = {D, D, (uint32_t)dd, (uint32_t)dd, (uint32_t)dd, (uint32_t)dd,
                           D, D, (uint32_t)df, (uint32_t)df, (uint32_t)df};""", "gen 尺寸溢出检测")
rep("i", """        int size = 0;
        if (fread(&size, sizeof(int), 1, f) != 1) { err = 1; break; }""",
"""        int size = 0;
        if (fread(&size, sizeof(int), 1, f) != 1) { err = 1; break; }
        if (size < 0) { err = 1; break; }   /* J99-3：负 size 会被转成巨量 fread 长度 */""",
 "q_io 负 size")
for k, p in (("g","src/q_gemm.c"),("c","src/q_cpuinfo.c"),("o","src/q_ops.c"),("i","src/q_io.c")):
    save(p, B[k])
print("J 批完成；MISS=%d" % bad)
sys.exit(1 if bad else 0)
