/* ============================================================
 * q_gemm.c —— 跨架构自适应 SGEMM 核心（v5 R201 重写）
 *
 * v4 的三处设备耦合，本轮全部拆除：
 *   1) 无条件 #include <immintrin.h>  → ARM/RISC-V 连编译都过不去
 *   2) 硬编码 MC=128/KC=256/NC=256   → 与实际缓存层级无关的魔数
 *   3) 硬编码线程上限 4 与三段分档   → 只对某台 EPYC 容器正确
 *
 * v5 设计（第一性原理：性能参数是设备的函数）
 *   - 四路微内核 + 运行时分派：AVX-512F(4×16) / AVX2+FMA(4×8) /
 *     NEON(4×8) / 标量(通用兜底)。编译期按架构裁剪，运行期按 CPUID/HWCAP 选。
 *   - 分块 MC/KC/NC 与线程数全部取自 q_device()，由实测缓存与 cgroup 配额推导。
 *   - BLIS 式 jc→pc→ic 循环序，B 只打包当前 kc×nc 块：
 *     打包内存从 v4 的 O(k·n)（8192² 需 256MB）降为 O(kc·nc)（约 2MB），
 *     这是能在 2GB 级 ARM 单板机上跑大矩阵的前提。
 *   - 打包缓冲总量受 gemm_pack_budget 约束，超预算时自动收缩 nc→mc→线程→kc。
 *
 * 数值语义与 v4 完全一致（同样的累加顺序族，float32 累加），
 * 由 test_gemm* 与全套 grad-check 守门。
 * ============================================================ */
#include "q_gemm.h"
#include "q_tensor.h"
#include "q_cpuinfo.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>   /* QUANTA_GEMM_DEBUG=1 时打印 plan 诊断 */

/* ---------- 架构相关头文件：条件包含是跨平台的第一道门 ---------- */
#if defined(__x86_64__) || defined(__i386__)
#  include <immintrin.h>
#  define Q_GEMM_X86 1
#elif defined(__aarch64__)
#  include <arm_neon.h>
#  define Q_GEMM_NEON 1
#elif defined(__arm__) && defined(__ARM_NEON)
#  include <arm_neon.h>
#  define Q_GEMM_NEON 1
#endif

#ifdef _OPENMP
#  include <omp.h>
#else
   /* 无 OpenMP 时退化为单线程，接口保持一致（ARM 交叉工具链常无 libgomp） */
   static inline int omp_get_thread_num(void) { return 0; }
#endif

#define Q_ALIGN 64

/* ---------- 对齐分配（零初始化，消除未初始化读 UB） ---------- */
static void *q_aligned_alloc(size_t bytes) {
    void *p = NULL;
    if (bytes == 0) bytes = Q_ALIGN;
    if (posix_memalign(&p, Q_ALIGN, bytes) != 0) return NULL;
    memset(p, 0, bytes);
    return p;
}

/* ============================================================
 * 持久 workspace（R205）
 *
 * 每次 q_gemm 都要一组打包缓冲（数百 KiB ~ 数 MiB）。逐次 posix_memalign/free
 * 的代价被严重低估：glibc 对超过 M_MMAP_THRESHOLD（默认 128KiB）的请求直接走
 * mmap，free 时 munmap 立刻撤销映射，于是**每次调用都要把整块缓冲重新缺页**，
 * 每 4KiB 一次 page fault。实测 256×256×256（缓冲约 1.8MiB）因此从 234 GFLOPS
 * 掉到 51 GFLOPS —— 缺页吃掉近八成时间；64×64×4096 亦从 245 掉到 127。
 *
 * 故缓存一块「按需增长、跨调用复用」的 workspace：页表保持有效，缺页只付一次。
 * 容量上界继承 gemm_make_plan 的 gemm_pack_budget 约束，不会无限膨胀。
 * q_gemm 目前无嵌套/并发调用，但它是公开接口，故用一个原子占用标志兜底：
 * 抢不到 workspace 的调用退化为临时分配，语义完全一致。
 * 进程退出时由 destructor 归还，不给 LeakSanitizer 留残留。
 *
 * 复用带来一条新纪律：workspace 内容跨调用是脏的。Bp/Ar 被打包全量覆盖（微内核
 * 读到的每个元素都由 pack_* 写过），无需清零；而 split-K 的私有累加缓冲 Acc 是
 * 「累加」语义，必须显式清零 —— 见 gemm_split_k。
 * ============================================================ */
static float  *g_gemm_ws = NULL;
static size_t  g_gemm_ws_bytes = 0;
static int     g_gemm_ws_busy = 0;

static size_t q_ws_round(size_t bytes) {   /* 让各子缓冲起点保持 64B 对齐 */
    return (bytes + Q_ALIGN - 1) & ~(size_t)(Q_ALIGN - 1);
}

/* 取一块至少 bytes 的缓冲。*temp=1 表示这是临时分配，调用方负责 free。 */
static float *gemm_ws_get(size_t bytes, int *temp) {
    if (__atomic_exchange_n(&g_gemm_ws_busy, 1, __ATOMIC_ACQ_REL) == 0) {
        if (g_gemm_ws_bytes < bytes) {
            free(g_gemm_ws);
            g_gemm_ws = (float *)q_aligned_alloc(bytes);
            g_gemm_ws_bytes = g_gemm_ws ? bytes : 0;
        }
        if (g_gemm_ws) { *temp = 0; return g_gemm_ws; }
        __atomic_store_n(&g_gemm_ws_busy, 0, __ATOMIC_RELEASE);   /* 增长失败，让出标志 */
    }
    *temp = 1;
    return (float *)q_aligned_alloc(bytes);
}

static void gemm_ws_put(float *ws, int temp) {
    if (temp) free(ws);
    else __atomic_store_n(&g_gemm_ws_busy, 0, __ATOMIC_RELEASE);
}

__attribute__((destructor))
static void gemm_ws_fini(void) {
    free(g_gemm_ws);
    g_gemm_ws = NULL;
    g_gemm_ws_bytes = 0;
}

/* ============================================================
 * 打包
 * ============================================================ */

/* ============================================================
 * v9(P2) 打包的缓存友好化：小片转置 / 整行直拷
 *
 * 朴素打包 `Bp[p*nc + j] = Bd[j*sb0 + p]` 的外层是 p、内层是 j：
 * 每次 j+1 都跨 sb0（B 的行距，1024 列时 = 4KB），内层扫一遍就摸 nc 条互不相干的
 * 缓存行；而同一行里 16 个连续的 p 值（正好一条缓存行）要等下一轮 j 循环才被用到，
 * 那时早已被驱逐 —— 等于**每元素一次缓存缺失**，且是标量 gather（无法向量化）。
 *
 * 实测（AMD EPYC Zen5 / AVX-512 / 4 线程）：512×1024×1024 的 NT 形态打包吃掉
 * 约 2.3ms：NT 5.283ms vs NN 3.001ms（NN 的打包是整行直拷，两侧都连续）。
 * 1024³ 方阵更明显：NN 5.894 / NT 7.087 / TN 7.958 / TT 9.572 ms。
 * 而训练反向的 dX=dY@Wᵀ 与 dW=dYᵀ@X **全部**是含转置的形态 —— 这条路径是热点。
 *
 * 修法（纯数据搬运，零数值风险，输出逐位不变）：
 *   - 转置类：按 T×T 小片搬运。一次把 T 个连续的 r（1~4 条缓存行）整行读进寄存器块，
 *     转置后按行整片写出。读写两侧都 100% 用满缓存行。
 *   - 直拷类：整行 memcpy（编译器会展开成对齐的 SIMD 搬）。
 *   - 两个方向都不连续（视图的罕见形态）：退回原标量循环，正确性不受影响。
 * ============================================================ */

/* dst[r*ldd + c] = src[r*lds + c]：两侧都沿 c 连续 → 整行 memcpy */
static void q_pack_rowcopy(float *dst, int ldd, const float *src, int lds,
                           int nr, int nc) {
    for (int r = 0; r < nr; r++)
        memcpy(dst + (size_t)r * ldd, src + (size_t)r * lds, (size_t)nc * sizeof(float));
}

/* A 面板 [mc×kc] → Ar，行主序，行步长 kc */
static void pack_A_panel(float *Ar, const float *Ad, int ic, int mc, int pc, int kc,
                         int transA, int sa0, int sa1) {
    if (transA) {
        /* Ar[i*kc + p] = Ad[(pc+p)*sa0 + (ic+i)*sa1] */
        if (sa1 == 1)                 /* p 方向连续 → 转置类 */
            q_transpose_2d(Ad + (size_t)pc * sa0 + ic, sa0, Ar, kc, mc, kc);
        else if (sa0 == 1)            /* i 方向连续 → 逐行直拷 */
            for (int i = 0; i < mc; i++)
                memcpy(Ar + (size_t)i * kc, Ad + (size_t)pc + (size_t)(ic + i) * sa1,
                       (size_t)kc * sizeof(float));
        else
            for (int i = 0; i < mc; i++) {
                float *ar = Ar + (size_t)i * kc;
                for (int p = 0; p < kc; p++) ar[p] = Ad[(size_t)(pc + p) * sa0 + (size_t)(ic + i) * sa1];
            }
    } else {
        /* Ar[i*kc + p] = Ad[(ic+i)*sa0 + (pc+p)*sa1] */
        if (sa1 == 1)                 /* p 方向连续 → 整行直拷（最常见：fwd y=x@W） */
            q_pack_rowcopy(Ar, kc, Ad + (size_t)ic * sa0 + pc, sa0, mc, kc);
        else if (sa0 == 1)
            q_transpose_2d(Ad + ic + (size_t)pc * sa1, sa1, Ar, kc, mc, kc);
        else
            for (int i = 0; i < mc; i++) {
                float *ar = Ar + (size_t)i * kc;
                for (int p = 0; p < kc; p++) ar[p] = Ad[(size_t)(ic + i) * sa0 + (size_t)(pc + p) * sa1];
            }
    }
}

/* B 块 [kc×nc] → Bp，行主序，行步长 nc。
 * 只打包当前 (pc, jc) 块，这是把打包内存从 O(k·n) 降到 O(kc·nc) 的关键。
 *
 * 注意：pack_B_block 不再内部使用 OpenMP——它通常在已并行的 GEMM 外层循环内被调用
 * （gemm_blis_contig 的 ic 维 parallel、gemm_split_k 的 K 段 parallel 等）。
 * 内层嵌套 parallel 存在两个问题：
 *   1) 默认 OMP_NESTED=0 时退化为串行，等于白设；
 *   2) 若 OMP_NESTED/OMP_MAX_ACTIVE_LEVELS 被用户环境打开，多线程会并发写入
 *      共享的 Bp 缓冲区 → 数据竞争 → 非确定性结果（Bug #1）。
 * B 块打包是纯访存操作，计算量远低于微内核，串行打包完全不会成为瓶颈。 */
static void pack_B_block(float *Bp, const float *Bd, int pc, int kc, int jc, int nc,
                         int transB, int sb0, int sb1, int nth) {
    (void)nth;
    if (transB) {
        /* Bp[p*nc + j] = Bd[(jc+j)*sb0 + (pc+p)*sb1] */
        if (sb1 == 1)                 /* p 方向连续 → 转置类（最常见：bwd dX=dY@Wᵀ） */
            q_transpose_2d(Bd + (size_t)jc * sb0 + pc, sb0, Bp, nc, kc, nc);
        else if (sb0 == 1)
            q_pack_rowcopy(Bp, nc, Bd + jc + (size_t)pc * sb1, sb1, kc, nc);
        else
            for (int p = 0; p < kc; p++) {
                float *br = Bp + (size_t)p * nc;
                for (int j = 0; j < nc; j++) br[j] = Bd[(size_t)(jc + j) * sb0 + (size_t)(pc + p) * sb1];
            }
    } else {
        /* Bp[p*nc + j] = Bd[(pc+p)*sb0 + (jc+j)*sb1] */
        if (sb1 == 1)                 /* j 方向连续 → 整行直拷（NN 快路径） */
            q_pack_rowcopy(Bp, nc, Bd + (size_t)pc * sb0 + jc, sb0, kc, nc);
        else if (sb0 == 1)
            q_transpose_2d(Bd + pc + (size_t)jc * sb1, sb1, Bp, nc, kc, nc);
        else
            for (int p = 0; p < kc; p++) {
                float *br = Bp + (size_t)p * nc;
                for (int j = 0; j < nc; j++) br[j] = Bd[(size_t)(pc + p) * sb0 + (size_t)(jc + j) * sb1];
            }
    }
}

/* ============================================================
 * 微内核族
 *   统一签名：dst[mc×nc] += Ar[mc×kc] · Bp[kc×nc]
 *   Ar 行步长 kc；Bp 行步长 bstride；dst 行步长 ldc，列必须连续。
 * ============================================================ */
typedef void (*micro_t)(int, int, int, const float *, const float *, float *, int, int);

/* 运行时选择 AVX-512 寄存器块 MR（QUANTA_GEMM_MR，默认 16）；一次性解析缓存。
 * 同时供 gemm_make_plan 把 mc 对齐到所选 MR，消除行尾开销。非 x86 架构返回 4
 * （与 NEON/AVX2 4×8 微内核对齐）。 */
static int gemm_kernel_mr(void) {
    static int mr = 0;
    if (mr == 0) {
#if defined(Q_GEMM_X86)
        const char *e = getenv("QUANTA_GEMM_MR");
        int v = (e && *e) ? atoi(e) : 16;
        mr = (v == 8 || v == 12 || v == 16 || v == 20 || v == 24) ? v : 16;
#else
        mr = 4;
#endif
    }
    return mr;
}

/* ---------- 软件预取（v8.2 性能内核增强）----------
 * GEMM 微内核 k 环里 B 面板按 bstride(=nc, 约 16KB/行) 大跨步访问，是 L2/L3 缺失主来源。
 * 用 _mm_prefetch 把「未来若干 k 步」的 B 行提前搬近，隐藏缺失延迟。纯提示、不改计算、
 * 零数值风险；QUANTA_GEMM_PF 控制前瞻距离(0=关闭，默认 8)，QUANTA_GEMM_PF_H 选提示层级
 * (0=T0/L1, 1=T1/L2 默认, 2=T2/L3)。一次解析、静态缓存，热路径近乎零开销。 */
/* J96（A 审计 P2-2）：这两个函数原本「首次调用时惰性解析 env 并写进函数级 static」，
 * 而它们被微内核在 **并行 team 内** 调用 ⇒ 每线程无同步地读写同一 static ——
 * TSan 一定会报。值本身是幂等的（数值无害），但它是把 TSan 变成可用门禁的最大噪声源：
 * 噪声不清，真实竞争的报告会淹没在几十个假报里。现在解析上移到 q_device()（ctor 内
 * 一次完成），热路径只读已初始化好的全局字段。 */
static inline int gemm_pf_dist(void) { return q_device()->gemm_pf; }
static inline int gemm_pf_hint(void) { return q_device()->gemm_pf_h; }
static inline void gemm_pf(const void *p) {
    int h = gemm_pf_hint();
    if (h == 0)      _mm_prefetch((const char *)p, _MM_HINT_T0);
    else if (h == 1) _mm_prefetch((const char *)p, _MM_HINT_T1);
    else             _mm_prefetch((const char *)p, _MM_HINT_T2);
}

/* ---------- 标量：正确性基准，任意架构可用 ---------- */
static void gemm_micro_scalar(int mc, int kc, int nc, const float *Ar, const float *Bp,
                              float *dst, int ldc, int bstride) {
    for (int i = 0; i < mc; i++) {
        const float *ar = Ar + (size_t)i * kc;
        float *dr = dst + (size_t)i * ldc;
        for (int p = 0; p < kc; p++) {
            float a = ar[p];
            if (a == 0.0f) continue;
            const float *br = Bp + (size_t)p * bstride;
            for (int j = 0; j < nc; j++) dr[j] += a * br[j];
        }
    }
}

#if defined(Q_GEMM_X86)
/* ---------- AVX-512F 16×16 寄存器块（v8.2 性能内核）----------
 * 第一性原理：FMA 是 GEMM 的算力瓶颈，而 FMA 是「流水线 + 多发射」单元——
 * 单条累加链受延迟束缚，必须同时让「足够多条独立累加链」在飞行中才能喂满端口。
 * 原 4×16 内核只用 4 个 zmm 累加器（算术强度 4:1），在 2×FMA/周期、延迟≈3cy
 * 的核上仅能摊到约一半 FMA 吞吐。本内核放大到 16 个 zmm 累加器
 * （16 行 × 16 列，占用 16+1=17 ≤ 32 个 zmm），每个 k 步的 1 次 B 载入被 16 行
 * 复用 → 算术强度 16:1，且 16 条独立 FMA 链足以掩盖延迟、喂满双 FMA 端口。
 * 这是 BLIS/OpenBLAS 的标准「寄存器块」技法，与设备分块/调度完全解耦，
 * 因此 gemm_mr 维持 4 不变（仅影响网格对齐，不影响内核本身），改动面最小化。
 * 列尾（nc%16 个剩余列）与行尾（mc%16 个剩余行）走标量回退，保证任意尺寸正确。 */
__attribute__((target("avx512f")))
static void gemm_micro_avx512_16(int mc, int kc, int nc, const float *Ar, const float *Bp,
                              float *dst, int ldc, int bstride) {
    int i = 0;
    const int PF = gemm_pf_dist();
    for (; i + 16 <= mc; i += 16) {
        const float *a0  = Ar + (size_t)(i+0 )*kc, *a1  = Ar + (size_t)(i+1 )*kc,
                     *a2  = Ar + (size_t)(i+2 )*kc, *a3  = Ar + (size_t)(i+3 )*kc,
                     *a4  = Ar + (size_t)(i+4 )*kc, *a5  = Ar + (size_t)(i+5 )*kc,
                     *a6  = Ar + (size_t)(i+6 )*kc, *a7  = Ar + (size_t)(i+7 )*kc,
                     *a8  = Ar + (size_t)(i+8 )*kc, *a9  = Ar + (size_t)(i+9 )*kc,
                     *a10 = Ar + (size_t)(i+10)*kc, *a11 = Ar + (size_t)(i+11)*kc,
                     *a12 = Ar + (size_t)(i+12)*kc, *a13 = Ar + (size_t)(i+13)*kc,
                     *a14 = Ar + (size_t)(i+14)*kc, *a15 = Ar + (size_t)(i+15)*kc;
        int j = 0;
        for (; j + 16 <= nc; j += 16) {
            float *d0  = dst + (size_t)(i+0 )*ldc + j, *d1  = dst + (size_t)(i+1 )*ldc + j,
                  *d2  = dst + (size_t)(i+2 )*ldc + j, *d3  = dst + (size_t)(i+3 )*ldc + j,
                  *d4  = dst + (size_t)(i+4 )*ldc + j, *d5  = dst + (size_t)(i+5 )*ldc + j,
                  *d6  = dst + (size_t)(i+6 )*ldc + j, *d7  = dst + (size_t)(i+7 )*ldc + j,
                  *d8  = dst + (size_t)(i+8 )*ldc + j, *d9  = dst + (size_t)(i+9 )*ldc + j,
                  *d10 = dst + (size_t)(i+10)*ldc + j, *d11 = dst + (size_t)(i+11)*ldc + j,
                  *d12 = dst + (size_t)(i+12)*ldc + j, *d13 = dst + (size_t)(i+13)*ldc + j,
                  *d14 = dst + (size_t)(i+14)*ldc + j, *d15 = dst + (size_t)(i+15)*ldc + j;
            __m512 c0  = _mm512_loadu_ps(d0 ),
                   c1  = _mm512_loadu_ps(d1 ),
                   c2  = _mm512_loadu_ps(d2 ),
                   c3  = _mm512_loadu_ps(d3 ),
                   c4  = _mm512_loadu_ps(d4 ),
                   c5  = _mm512_loadu_ps(d5 ),
                   c6  = _mm512_loadu_ps(d6 ),
                   c7  = _mm512_loadu_ps(d7 ),
                   c8  = _mm512_loadu_ps(d8 ),
                   c9  = _mm512_loadu_ps(d9 ),
                   c10 = _mm512_loadu_ps(d10),
                   c11 = _mm512_loadu_ps(d11),
                   c12 = _mm512_loadu_ps(d12),
                   c13 = _mm512_loadu_ps(d13),
                   c14 = _mm512_loadu_ps(d14),
                   c15 = _mm512_loadu_ps(d15);
            for (int p = 0; p < kc; p++) {
                __m512 b = _mm512_loadu_ps(Bp + (size_t)p * bstride + j);
                if (PF > 0 && p + PF < kc)
                    gemm_pf(Bp + (size_t)(p + PF) * bstride + j);
                c0  = _mm512_fmadd_ps(_mm512_set1_ps(a0 [p]), b, c0 );
                c1  = _mm512_fmadd_ps(_mm512_set1_ps(a1 [p]), b, c1 );
                c2  = _mm512_fmadd_ps(_mm512_set1_ps(a2 [p]), b, c2 );
                c3  = _mm512_fmadd_ps(_mm512_set1_ps(a3 [p]), b, c3 );
                c4  = _mm512_fmadd_ps(_mm512_set1_ps(a4 [p]), b, c4 );
                c5  = _mm512_fmadd_ps(_mm512_set1_ps(a5 [p]), b, c5 );
                c6  = _mm512_fmadd_ps(_mm512_set1_ps(a6 [p]), b, c6 );
                c7  = _mm512_fmadd_ps(_mm512_set1_ps(a7 [p]), b, c7 );
                c8  = _mm512_fmadd_ps(_mm512_set1_ps(a8 [p]), b, c8 );
                c9  = _mm512_fmadd_ps(_mm512_set1_ps(a9 [p]), b, c9 );
                c10 = _mm512_fmadd_ps(_mm512_set1_ps(a10[p]), b, c10);
                c11 = _mm512_fmadd_ps(_mm512_set1_ps(a11[p]), b, c11);
                c12 = _mm512_fmadd_ps(_mm512_set1_ps(a12[p]), b, c12);
                c13 = _mm512_fmadd_ps(_mm512_set1_ps(a13[p]), b, c13);
                c14 = _mm512_fmadd_ps(_mm512_set1_ps(a14[p]), b, c14);
                c15 = _mm512_fmadd_ps(_mm512_set1_ps(a15[p]), b, c15);
            }
            _mm512_storeu_ps(d0 , c0 ); _mm512_storeu_ps(d1 , c1 );
            _mm512_storeu_ps(d2 , c2 ); _mm512_storeu_ps(d3 , c3 );
            _mm512_storeu_ps(d4 , c4 ); _mm512_storeu_ps(d5 , c5 );
            _mm512_storeu_ps(d6 , c6 ); _mm512_storeu_ps(d7 , c7 );
            _mm512_storeu_ps(d8 , c8 ); _mm512_storeu_ps(d9 , c9 );
            _mm512_storeu_ps(d10, c10); _mm512_storeu_ps(d11, c11);
            _mm512_storeu_ps(d12, c12); _mm512_storeu_ps(d13, c13);
            _mm512_storeu_ps(d14, c14); _mm512_storeu_ps(d15, c15);
        }
        for (; j < nc; j++) {   /* 列尾：标量 16 行 */
            float s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0,
                  s8=0,s9=0,s10=0,s11=0,s12=0,s13=0,s14=0,s15=0;
            for (int p = 0; p < kc; p++) {
                float b = Bp[(size_t)p * bstride + j];
                s0 +=a0 [p]*b; s1 +=a1 [p]*b; s2 +=a2 [p]*b; s3 +=a3 [p]*b;
                s4 +=a4 [p]*b; s5 +=a5 [p]*b; s6 +=a6 [p]*b; s7 +=a7 [p]*b;
                s8 +=a8 [p]*b; s9 +=a9 [p]*b; s10+=a10[p]*b; s11+=a11[p]*b;
                s12+=a12[p]*b; s13+=a13[p]*b; s14+=a14[p]*b; s15+=a15[p]*b;
            }
            dst[(size_t)(i+0 )*ldc + j] += s0 ; dst[(size_t)(i+1 )*ldc + j] += s1 ;
            dst[(size_t)(i+2 )*ldc + j] += s2 ; dst[(size_t)(i+3 )*ldc + j] += s3 ;
            dst[(size_t)(i+4 )*ldc + j] += s4 ; dst[(size_t)(i+5 )*ldc + j] += s5 ;
            dst[(size_t)(i+6 )*ldc + j] += s6 ; dst[(size_t)(i+7 )*ldc + j] += s7 ;
            dst[(size_t)(i+8 )*ldc + j] += s8 ; dst[(size_t)(i+9 )*ldc + j] += s9 ;
            dst[(size_t)(i+10)*ldc + j] += s10; dst[(size_t)(i+11)*ldc + j] += s11;
            dst[(size_t)(i+12)*ldc + j] += s12; dst[(size_t)(i+13)*ldc + j] += s13;
            dst[(size_t)(i+14)*ldc + j] += s14; dst[(size_t)(i+15)*ldc + j] += s15;
        }
    }
    for (; i < mc; i++) {       /* 行尾（mc%16）：单行 16 宽 SIMD + 标量尾 */
        const float *ar = Ar + (size_t)i * kc;
        int j = 0;
        for (; j + 16 <= nc; j += 16) {
            float *dr = dst + (size_t)i * ldc + j;
            __m512 acc = _mm512_loadu_ps(dr);
            for (int p = 0; p < kc; p++)
                acc = _mm512_fmadd_ps(_mm512_set1_ps(ar[p]),
                                      _mm512_loadu_ps(Bp + (size_t)p * bstride + j), acc);
            _mm512_storeu_ps(dr, acc);
        }
        for (; j < nc; j++) {
            float s = 0;
            for (int p = 0; p < kc; p++) s += ar[p] * Bp[(size_t)p * bstride + j];
            dst[(size_t)i * ldc + j] += s;
        }
    }
}

/* ---------- AVX-512F 寄存器块微内核族（MR=8/12/16/20/24 × NR=16）----------
 * 第一性原理：FMA 是 GEMM 算力瓶颈，而 FMA 受「延迟」束缚——单条累加链每 ~4cy
 * 才能发射一次新 FMA。要喂满 2×FMA/cy 的双端口，须让「足够多独立累加链」同时在飞行。
 * 原 4×16 内核仅 4 条 zmm 链 → 仅 ~1 FMA/cy（半峰）；放大 MR 行数到 8~24 即有
 * 8~24 条独立链，掩盖延迟、喂满双端口。NR 固定 16（一个 zmm 宽）。
 * 列尾（nc%16）与行尾（mc%MR）走标量回退，任意尺寸正确。
 * QUANTA_GEMM_MR 运行时选 MR（默认 16），并在 gemm_make_plan 中把 mc 对齐到所选 MR，
 * 消除行尾开销。这是 BLIS/OpenBLAS 标准「寄存器块」技法，与设备分块/调度完全解耦。 */
#define Q_AVX512_MICRO(MR) \
__attribute__((target("avx512f"))) \
static void gemm_micro_avx512_##MR(int mc, int kc, int nc, const float *Ar, const float *Bp, \
                                   float *dst, int ldc, int bstride) { \
    int i = 0; \
    const int PF = gemm_pf_dist(); \
    for (; i + MR <= mc; i += MR) { \
        const float *a[MR]; \
        for (int r = 0; r < MR; r++) a[r] = Ar + (size_t)(i + r) * kc; \
        int j = 0; \
        for (; j + 16 <= nc; j += 16) { \
            __m512 c[MR]; \
            for (int r = 0; r < MR; r++) c[r] = _mm512_loadu_ps(dst + (size_t)(i + r) * ldc + j); \
            for (int p = 0; p < kc; p++) { \
                __m512 b = _mm512_loadu_ps(Bp + (size_t)p * bstride + j); \
                if (PF > 0 && p + PF < kc) \
                    gemm_pf(Bp + (size_t)(p + PF) * bstride + j); \
                for (int r = 0; r < MR; r++) c[r] = _mm512_fmadd_ps(_mm512_set1_ps(a[r][p]), b, c[r]); \
            } \
            for (int r = 0; r < MR; r++) _mm512_storeu_ps(dst + (size_t)(i + r) * ldc + j, c[r]); \
        } \
        for (; j < nc; j++) { \
            float s[MR]; for (int r = 0; r < MR; r++) s[r] = 0.0f; \
            for (int p = 0; p < kc; p++) { float bv = Bp[(size_t)p * bstride + j]; \
                for (int r = 0; r < MR; r++) s[r] += a[r][p] * bv; } \
            for (int r = 0; r < MR; r++) dst[(size_t)(i + r) * ldc + j] += s[r]; \
        } \
    } \
    for (; i < mc; i++) { \
        const float *ar = Ar + (size_t)i * kc; \
        int j = 0; \
        for (; j + 16 <= nc; j += 16) { \
            float *dr = dst + (size_t)i * ldc + j; \
            __m512 acc = _mm512_loadu_ps(dr); \
            for (int p = 0; p < kc; p++) \
                acc = _mm512_fmadd_ps(_mm512_set1_ps(ar[p]), _mm512_loadu_ps(Bp + (size_t)p * bstride + j), acc); \
            _mm512_storeu_ps(dr, acc); \
        } \
        for (; j < nc; j++) { float s = 0; for (int p = 0; p < kc; p++) s += ar[p] * Bp[(size_t)p * bstride + j]; \
            dst[(size_t)i * ldc + j] += s; } \
    } \
}
Q_AVX512_MICRO(8)
Q_AVX512_MICRO(12)
Q_AVX512_MICRO(20)
Q_AVX512_MICRO(24)

/* ---------- AVX2+FMA 4×8（与 v4 等价，作为无 AVX-512 机器的主力） ---------- */
__attribute__((target("avx2,fma")))
static void gemm_micro_avx2(int mc, int kc, int nc, const float *Ar, const float *Bp,
                            float *dst, int ldc, int bstride) {
    int i = 0;
    for (; i + 4 <= mc; i += 4) {
        const float *ar0 = Ar + (size_t)(i+0)*kc;
        const float *ar1 = Ar + (size_t)(i+1)*kc;
        const float *ar2 = Ar + (size_t)(i+2)*kc;
        const float *ar3 = Ar + (size_t)(i+3)*kc;
        int j = 0;
        for (; j + 8 <= nc; j += 8) {
            float *d0 = dst + (size_t)(i+0)*ldc + j;
            float *d1 = dst + (size_t)(i+1)*ldc + j;
            float *d2 = dst + (size_t)(i+2)*ldc + j;
            float *d3 = dst + (size_t)(i+3)*ldc + j;
            __m256 c0 = _mm256_loadu_ps(d0);
            __m256 c1 = _mm256_loadu_ps(d1);
            __m256 c2 = _mm256_loadu_ps(d2);
            __m256 c3 = _mm256_loadu_ps(d3);
            for (int p = 0; p < kc; p++) {
                __m256 b = _mm256_loadu_ps(Bp + (size_t)p * bstride + j);
                c0 = _mm256_fmadd_ps(_mm256_set1_ps(ar0[p]), b, c0);
                c1 = _mm256_fmadd_ps(_mm256_set1_ps(ar1[p]), b, c1);
                c2 = _mm256_fmadd_ps(_mm256_set1_ps(ar2[p]), b, c2);
                c3 = _mm256_fmadd_ps(_mm256_set1_ps(ar3[p]), b, c3);
            }
            _mm256_storeu_ps(d0, c0);
            _mm256_storeu_ps(d1, c1);
            _mm256_storeu_ps(d2, c2);
            _mm256_storeu_ps(d3, c3);
        }
        for (; j < nc; j++) {
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int p = 0; p < kc; p++) {
                float b = Bp[(size_t)p * bstride + j];
                s0 += ar0[p] * b; s1 += ar1[p] * b;
                s2 += ar2[p] * b; s3 += ar3[p] * b;
            }
            dst[(size_t)(i+0)*ldc + j] += s0;
            dst[(size_t)(i+1)*ldc + j] += s1;
            dst[(size_t)(i+2)*ldc + j] += s2;
            dst[(size_t)(i+3)*ldc + j] += s3;
        }
    }
    for (; i < mc; i++) {
        const float *ar = Ar + (size_t)i * kc;
        int j = 0;
        for (; j + 8 <= nc; j += 8) {
            float *dr = dst + (size_t)i * ldc + j;
            __m256 acc = _mm256_loadu_ps(dr);
            for (int p = 0; p < kc; p++)
                acc = _mm256_fmadd_ps(_mm256_set1_ps(ar[p]),
                                      _mm256_loadu_ps(Bp + (size_t)p * bstride + j), acc);
            _mm256_storeu_ps(dr, acc);
        }
        for (; j < nc; j++) {
            float s = 0;
            for (int p = 0; p < kc; p++) s += ar[p] * Bp[(size_t)p * bstride + j];
            dst[(size_t)i * ldc + j] += s;
        }
    }
}
#endif /* Q_GEMM_X86 */

#if defined(Q_GEMM_NEON)
/* aarch64 与 armv7+VFPv4 有真 FMA；老 armv7 退到 vmla（乘加，精度略有差异但正确） */
#if defined(__aarch64__) || defined(__ARM_FEATURE_FMA)
#  define Q_VFMA(acc, b, a) vfmaq_n_f32((acc), (b), (a))
#else
#  define Q_VFMA(acc, b, a) vmlaq_n_f32((acc), (b), (a))
#endif

/* ---------- NEON 4×8：每行 2 个 q 累加器，共 8 个（aarch64 有 32 个 v 寄存器）
 * 每个 k 步：2 次 B 载入 + 8 次标量广播 FMA → 计算/访存比 4:1，与 AVX2 同构。 */
static void gemm_micro_neon(int mc, int kc, int nc, const float *Ar, const float *Bp,
                            float *dst, int ldc, int bstride) {
    int i = 0;
    for (; i + 4 <= mc; i += 4) {
        const float *ar0 = Ar + (size_t)(i+0)*kc;
        const float *ar1 = Ar + (size_t)(i+1)*kc;
        const float *ar2 = Ar + (size_t)(i+2)*kc;
        const float *ar3 = Ar + (size_t)(i+3)*kc;
        int j = 0;
        for (; j + 8 <= nc; j += 8) {
            float *d0 = dst + (size_t)(i+0)*ldc + j;
            float *d1 = dst + (size_t)(i+1)*ldc + j;
            float *d2 = dst + (size_t)(i+2)*ldc + j;
            float *d3 = dst + (size_t)(i+3)*ldc + j;
            float32x4_t c00 = vld1q_f32(d0);
            float32x4_t c01 = vld1q_f32(d0 + 4);
            float32x4_t c10 = vld1q_f32(d1);
            float32x4_t c11 = vld1q_f32(d1 + 4);
            float32x4_t c20 = vld1q_f32(d2);
            float32x4_t c21 = vld1q_f32(d2 + 4);
            float32x4_t c30 = vld1q_f32(d3);
            float32x4_t c31 = vld1q_f32(d3 + 4);
            for (int p = 0; p < kc; p++) {
                const float *br = Bp + (size_t)p * bstride + j;
                float32x4_t vb0 = vld1q_f32(br), vb1 = vld1q_f32(br + 4);
                float a0 = ar0[p], a1 = ar1[p], a2 = ar2[p], a3 = ar3[p];
                c00 = Q_VFMA(c00, vb0, a0); c01 = Q_VFMA(c01, vb1, a0);
                c10 = Q_VFMA(c10, vb0, a1); c11 = Q_VFMA(c11, vb1, a1);
                c20 = Q_VFMA(c20, vb0, a2); c21 = Q_VFMA(c21, vb1, a2);
                c30 = Q_VFMA(c30, vb0, a3); c31 = Q_VFMA(c31, vb1, a3);
            }
            vst1q_f32(d0, c00); vst1q_f32(d0 + 4, c01);
            vst1q_f32(d1, c10); vst1q_f32(d1 + 4, c11);
            vst1q_f32(d2, c20); vst1q_f32(d2 + 4, c21);
            vst1q_f32(d3, c30); vst1q_f32(d3 + 4, c31);
        }
        for (; j < nc; j++) {
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int p = 0; p < kc; p++) {
                float b = Bp[(size_t)p * bstride + j];
                s0 += ar0[p] * b; s1 += ar1[p] * b;
                s2 += ar2[p] * b; s3 += ar3[p] * b;
            }
            dst[(size_t)(i+0)*ldc + j] += s0;
            dst[(size_t)(i+1)*ldc + j] += s1;
            dst[(size_t)(i+2)*ldc + j] += s2;
            dst[(size_t)(i+3)*ldc + j] += s3;
        }
    }
    for (; i < mc; i++) {
        const float *ar = Ar + (size_t)i * kc;
        int j = 0;
        for (; j + 4 <= nc; j += 4) {
            float *dr = dst + (size_t)i * ldc + j;
            float32x4_t acc = vld1q_f32(dr);
            for (int p = 0; p < kc; p++)
                acc = Q_VFMA(acc, vld1q_f32(Bp + (size_t)p * bstride + j), ar[p]);
            vst1q_f32(dr, acc);
        }
        for (; j < nc; j++) {
            float s = 0;
            for (int p = 0; p < kc; p++) s += ar[p] * Bp[(size_t)p * bstride + j];
            dst[(size_t)i * ldc + j] += s;
        }
    }
}
#endif /* Q_GEMM_NEON */

/* ---------- 运行时分派：编译期裁剪 + 运行期按设备能力选 ---------- */
static micro_t gemm_pick_kernel(void) {
    const QDeviceInfo *d = q_device();
#if defined(Q_GEMM_X86)
    if (d->simd & Q_SIMD_AVX512F) {
        switch (gemm_kernel_mr()) {
            case 8:  return gemm_micro_avx512_8;
            case 12: return gemm_micro_avx512_12;
            case 20: return gemm_micro_avx512_20;
            case 24: return gemm_micro_avx512_24;
            default: return gemm_micro_avx512_16;
        }
    }
    if ((d->simd & Q_SIMD_AVX2) && (d->simd & Q_SIMD_FMA)) return gemm_micro_avx2;
#elif defined(Q_GEMM_NEON)
    if (d->simd & Q_SIMD_NEON) return gemm_micro_neon;
#endif
    return gemm_micro_scalar;
}

/* ============================================================
 * 执行计划：分块与线程数，受缓存推导与内存预算双重约束
 * ============================================================ */
/* K100：split-K 的**段数**从「运行时线程数」升级为「协议常量」。
 * 旧行为 p.kparts = p.nth（= 按本机有效核数推导）⇒ 同一份权重在 2 核与 8 核机器上
 * 得到**不同的分段求和分组** ⇒ 反向梯度末位不同、实验不可跨机复盘。
 * 现在段数固定为 Q_GEMM_DET_SEGS（仍可被 QUANTA_GEMM_DET_SEGS 显式覆盖，属可复现契约的一部分），
 * 与 H99（段号主导分片 + 真实 team 跨步领取）配合后：线程数、thread-limit、核数三个维度
 * 都不再影响结果，只影响速度。 */
#define Q_GEMM_DET_SEGS 8
static int gemm_det_segs(void) {
    static int v = 0;
    if (v == 0) {
        const char *e = getenv("QUANTA_GEMM_DET_SEGS");
        v = (e && *e) ? atoi(e) : 0;
        if (v <= 0) v = Q_GEMM_DET_SEGS;
    }
    return v;
}

/* kparts > 1 表示走 split-K 路径：沿 K 维切 kparts 段，段号与线程号解耦（H99/K100）。 */
typedef struct { int mc, kc, nc, nth, kparts; } GemmPlan;

/* Split-K 触发所需的最小「每线程 K 段长度」。
 * 下界来自两笔成本：(1) 每个 K 段都要重新打包一次 B 块与 A 面板，段太短则打包
 * 成本无法摊薄；(2) 归约要多读写 nth×m×n 个 float，其相对开销 ∝ nth/k。
 * 取 64：在 AVX-512 4×16 微内核上，k=64 已能让内层 FMA 流水线填满，且归约流量
 * 占比 2×nth/k ≈ 0.12 B/FLOP，仍远低于内核的算术强度。实测 32 与 128 均劣于 64。 */
#define Q_GEMM_SPLITK_MIN_SLICE 64

static int gemm_threads_for(long long flop) {
    const QDeviceInfo *d = q_device();
    if (flop < d->gemm_parallel_flops) return 1;
    long long want = flop / d->gemm_flops_per_thread;
    if (want < 1) want = 1;
    if (want > d->compute_threads) want = d->compute_threads;
    return (int)want;
}

static int q_align_down_i(int v, int a) { return (a > 0) ? (v / a) * a : v; }

/* need_tile：通用路径需要每线程一块 [mc×nc] 暂存区 */
static GemmPlan gemm_make_plan(int m, int n, int k, int need_tile) {
    const QDeviceInfo *d = q_device();
    GemmPlan p;
    p.mc = d->gemm_mc > m ? m : d->gemm_mc;
    p.kc = d->gemm_kc > k ? k : d->gemm_kc;
    p.nc = d->gemm_nc > n ? n : d->gemm_nc;
    if (p.mc < 1) p.mc = 1;
    if (p.kc < 1) p.kc = 1;
    if (p.nc < 1) p.nc = 1;
    p.nth = gemm_threads_for(2LL * m * n * k);
    p.kparts = 1;

    /* ---- R205 Split-K 判定：(ic×jc) 网格喂不满线程时，唯一的并行来源是 K 维 ----
     * m、n 都小于一个分块时块网格退化为 1×1，无论怎么切 mc/nc 都只能靠「把分块切碎」
     * 制造伪并行度 —— 而切碎 mc 会让 A 面板远小于微内核的高效工作集（实测
     * 64×64×4096 上 mc 被切到 4，性能从 122 掉到 101 GFLOPS）。
     * 沿 K 切分则保持 mc=m、nc=n 的满尺寸面板，每线程独立累加到私有缓冲后归约。
     *
     * 触发判据全部来自「量」而非形状硬编码：
     *   1) 自然块网格数 < 线程数 —— 常规分块确实喂不满；
     *   2) 每线程 K 段 ≥ Q_GEMM_SPLITK_MIN_SLICE —— 段太短则打包与归约吃掉收益；
     *   3) 私有缓冲 + 打包缓冲 ≤ gemm_pack_budget —— 内存预算硬约束，超则不用。
     * 仅用于 fast 路径（连续 C、α=1、β=0）：通用路径已有每线程 tile，语义不同。
     * 无 OpenMP 时并行本身不存在，kparts 恒为 1。 */
#ifdef _OPENMP
    const int nseg = gemm_det_segs();          /* K100：段数与核数解耦 */
    if (!need_tile) {
        long long bi = ((long long)m + p.mc - 1) / p.mc;
        long long bj = ((long long)n + p.nc - 1) / p.nc;
        static long t_slice = -1, t_gmul = -1;   /* 运行时调优钩子（env） */
        if (t_slice < 0) {
            /* 调优参数：QUANTA_SPLITK_MIN_SLICE（每线程最小 K 段）、QUANTA_SPLITK_GRID_MULT（网格倍率） */
            const char *e1 = getenv("QUANTA_SPLITK_MIN_SLICE");
            const char *e2 = getenv("QUANTA_SPLITK_GRID_MULT");
            long v1 = (e1 && *e1) ? atol(e1) : 0, v2 = (e2 && *e2) ? atol(e2) : 0;
            t_slice = v1 > 0 ? v1 : Q_GEMM_SPLITK_MIN_SLICE;
            t_gmul  = v2 > 0 ? v2 : 1;
        }
        /* 判据按「段数」而非「线程数」评估：段数固定后，是否走 split-K 只取决于问题
         * 尺寸与内存预算，不再取决于本机核数（K100）。 */
        if (nseg > 1 && bi * bj < (long long)nseg * t_gmul && k / nseg >= t_slice) {
            long long fs = (long long)sizeof(float);
            long long bytes = (long long)nseg * p.kc * p.nc * fs   /* 每段一份 B 块 */
                            + (long long)nseg * p.mc * p.kc * fs   /* 每段一份 A 面板 */
                            + (long long)(nseg - 1) * m * n * fs;  /* 私有累加缓冲，段 0 直写 C */
            if (bytes <= d->gemm_pack_budget) p.kparts = nseg;
        }
    }
#endif
    if (p.kparts > 1) return p;   /* split-K 保持满尺寸面板，不参与网格收缩 */

    /* ---- R204 并行度保证：块网格必须喂饱线程 ----
     * q_device() 推导分块时不知道矩阵尺寸，只能给出「缓存容量上界」。但并行是在
     * ic×jc 块网格上展开的：网格数少于线程数则多余线程空转；即便相等，尾块与整块的
     * 工作量差异也会让 dynamic 调度无法均衡。实测 M=N=K=512、mc=452 时网格退化为
     * 2×1，4 线程只有 2 个有活干且负载比 452:60 ≈ 7.5:1。
     * 此处按实际 m,n 收缩分块，令网格数 ≥ 3×线程数（每线程约 3 个任务，足以抹平尾块
     * 差异）。优先切 mc —— A 面板重复打包的代价低于 B 块重复打包。 */
    if (p.nth > 1) {
        const int mr = gemm_kernel_mr();
        const int nr = d->gemm_nr > 0 ? d->gemm_nr : 8;
        static long gmul = -1;   /* 调优钩子：QUANTA_GEMM_GRID_MULT（默认 3×线程数） */
        if (gmul < 0) { const char *e = getenv("QUANTA_GEMM_GRID_MULT"); long v = (e && *e) ? atol(e) : 0; gmul = (v > 0) ? v : 3; }
        long long target = gmul * p.nth;
        for (int guard = 0; guard < 32; guard++) {
            long long bi = ((long long)m + p.mc - 1) / p.mc;
            long long bj = ((long long)n + p.nc - 1) / p.nc;
            if (bi * bj >= target) break;
            int moved = 0;
            if (p.mc > mr) {                    /* 半切 mc，保持 MR 对齐以免落入标量尾部 */
                int v = q_align_down_i(p.mc / 2, mr);
                if (v >= mr && v < p.mc) { p.mc = v; moved = 1; }
            }
            if (!moved && p.nc > nr) {
                int v = q_align_down_i(p.nc / 2, nr);
                if (v >= nr && v < p.nc) { p.nc = v; moved = 1; }
            }
            if (!moved) break;                  /* m,n 本身太小，无法再切 */
        }
    }

    /* 打包缓冲不得超过设备内存预算：依次收缩 nc → mc → 线程 → kc。
     * 收缩顺序按「对性能损害由小到大」排列：nc 影响 B 复用，mc 影响 A 复用，
     * 降线程直接损失并行度，kc 变小会显著增加 C 的重复读写。 */
    for (int guard = 0; guard < 64; guard++) {
        long long bytes = (long long)p.kc * p.nc * (long long)sizeof(float)
                        + (long long)p.nth * p.mc * p.kc * (long long)sizeof(float);
        if (need_tile) bytes += (long long)p.nth * p.mc * p.nc * (long long)sizeof(float);
        if (bytes <= d->gemm_pack_budget) break;
        if (p.nc > 16)       { p.nc /= 2; continue; }
        if (p.mc > 8)        { p.mc /= 2; continue; }
        if (p.nth > 1)       { p.nth /= 2; continue; }
        if (p.kc > 16)       { p.kc /= 2; continue; }
        break;   /* 已收缩到最小，交由分配失败路径兜底 */
    }
    return p;
}

/* ============================================================
 * 朴素回退：任意布局 / 通用 α,β / 分配失败时保证正确性
 * ============================================================ */
static void gemm_naive(const Tensor *A, int transA, const Tensor *B, int transB,
                       float alpha, float beta, Tensor *C) {
    int m = C->shape[0], n = C->shape[1];
    int k = transA ? A->shape[0] : A->shape[1];
    int sa0 = A->stride[0], sa1 = A->stride[1];
    int sb0 = B->stride[0], sb1 = B->stride[1];
    int sc0 = C->stride[0], sc1 = C->stride[1];
    const float *Ad = A->data, *Bd = B->data;
    float *Cd = C->data;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            float s = 0.0f;
            for (int p = 0; p < k; p++) {
                float a = transA ? Ad[(size_t)p * sa0 + (size_t)i * sa1]
                                 : Ad[(size_t)i * sa0 + (size_t)p * sa1];
                float b = transB ? Bd[(size_t)j * sb0 + (size_t)p * sb1]
                                 : Bd[(size_t)p * sb0 + (size_t)j * sb1];
                s += a * b;
            }
            size_t off = (size_t)i * sc0 + (size_t)j * sc1;
            Cd[off] = alpha * s + beta * Cd[off];
        }
}

/* ============================================================
 * 主力路径：连续 C、α=1、β=0
 *   循环序 jc → pc → ic（BLIS）：B 块打包一次被所有 ic 复用，
 *   ic 维并行且各线程只写自己的行块，无跨线程竞争。
 * ============================================================ */
static void gemm_blis_contig(const float *Ad, int sa0, int sa1, int transA,
                             const float *Bd, int sb0, int sb1, int transB,
                             float *Cd, int ldc, int m, int n, int k,
                             micro_t kern, const GemmPlan *p,
                             float *Bp, float *Ar_all) {
    for (int jc = 0; jc < n; jc += p->nc) {
        int nc = (n - jc < p->nc) ? (n - jc) : p->nc;
        for (int pc = 0; pc < k; pc += p->kc) {
            int kc = (k - pc < p->kc) ? (k - pc) : p->kc;
            pack_B_block(Bp, Bd, pc, kc, jc, nc, transB, sb0, sb1, p->nth);
#ifdef _OPENMP
            #pragma omp parallel num_threads(p->nth)
            {
                int tid = omp_get_thread_num();
                float *Ar = Ar_all + (size_t)tid * p->mc * p->kc;
                #pragma omp for schedule(dynamic, 1)
                for (int ic = 0; ic < m; ic += p->mc) {
                    int mc = (m - ic < p->mc) ? (m - ic) : p->mc;
                    pack_A_panel(Ar, Ad, ic, mc, pc, kc, transA, sa0, sa1);
                    kern(mc, kc, nc, Ar, Bp, Cd + (size_t)ic * ldc + jc, ldc, nc);
                }
            }
#else
            for (int ic = 0; ic < m; ic += p->mc) {
                int mc = (m - ic < p->mc) ? (m - ic) : p->mc;
                pack_A_panel(Ar_all, Ad, ic, mc, pc, kc, transA, sa0, sa1);
                kern(mc, kc, nc, Ar_all, Bp, Cd + (size_t)ic * ldc + jc, ldc, nc);
            }
#endif
        }
    }
}

/* ============================================================
 * Split-K 路径：沿 K 维并行（连续 C、α=1、β=0）
 *   线程 t 独占 K 的一段 [k0,k0+len)，用满尺寸 mc/nc 面板算出该段对整个 C 的贡献。
 *   线程 0 直接累加进 C（C 已清零），其余线程写各自的私有 m×n 缓冲，
 *   全部完成后归约 —— 省掉一份缓冲和一趟拷贝。
 *
 *   数值语义：K 被切成 nth 段分别累加再相加，等价于分段求和（类 pairwise
 *   summation），float32 舍入误差通常略优于单线程的顺序累加，不会变差。
 * ============================================================ */
static void gemm_split_k(const float *Ad, int sa0, int sa1, int transA,
                         const float *Bd, int sb0, int sb1, int transB,
                         float *Cd, int m, int n, int k,
                         micro_t kern, const GemmPlan *p,
                         float *Bp_all, float *Ar_all, float *Acc_all) {
    /* K100：段数（kparts）与线程数（nth）解耦后，本函数一律以「段数」为分片单位；
     * 真实 team 由 H99 的跨步领取机制吸收，段数 > 线程数时只是每线程多领几段。 */
    const int nth = p->kparts > 1 ? p->kparts : p->nth;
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
    }

    /* 归约：nth-1 份私有缓冲累加进 C。按 C 的行切分，各线程写不相交的行，无竞争。
     * H99 之后每个私有槽都保证被写过（不再有「team 小了就没算」的形状），
     * 且此处的段号升序求和决定了结果与运行时线程数无关。 */
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nth) schedule(static) \
            if(nth > 1 && (long long)m * n > 4096)
#endif
    for (int i = 0; i < m; i++) {
        float *cr = Cd + (size_t)i * n;
        for (int t = 0; t < nth - 1; t++) {
            const float *ar = Acc_all + (size_t)t * m * n + (size_t)i * n;
            for (int j = 0; j < n; j++) cr[j] += ar[j];
        }
    }
}

/* ============================================================
 * 通用路径：任意 stride / 任意 α,β
 *   循环序 ic → jc → pc，每块累加到线程私有 tile[mc×nc]，
 *   pc 走完后按 C 的 stride 散写一次。内存仍是 O(mc·nc)，不随 m,n 增长。
 * ============================================================ */
static void gemm_blis_general(const float *Ad, int sa0, int sa1, int transA,
                              const float *Bd, int sb0, int sb1, int transB,
                              float *Cd, int sc0, int sc1,
                              float alpha, float beta,
                              int m, int n, int k, micro_t kern, const GemmPlan *p,
                              float *Bp_all, float *Ar_all, float *Tile_all) {
    int nblk_j = (n + p->nc - 1) / p->nc;
    int nblk_i = (m + p->mc - 1) / p->mc;
    long long total = (long long)nblk_i * nblk_j;

#ifdef _OPENMP
    #pragma omp parallel num_threads(p->nth)
    {
        int tid = omp_get_thread_num();
        float *Bp   = Bp_all   + (size_t)tid * p->kc * p->nc;
        float *Ar   = Ar_all   + (size_t)tid * p->mc * p->kc;
        float *Tile = Tile_all + (size_t)tid * p->mc * p->nc;
        #pragma omp for schedule(dynamic, 1)
        for (long long blk = 0; blk < total; blk++) {
            int bi = (int)(blk / nblk_j), bj = (int)(blk % nblk_j);
            int ic = bi * p->mc, jc = bj * p->nc;
            int mc = (m - ic < p->mc) ? (m - ic) : p->mc;
            int nc = (n - jc < p->nc) ? (n - jc) : p->nc;
            memset(Tile, 0, (size_t)mc * nc * sizeof(float));
            for (int pc = 0; pc < k; pc += p->kc) {
                int kc = (k - pc < p->kc) ? (k - pc) : p->kc;
                pack_B_block(Bp, Bd, pc, kc, jc, nc, transB, sb0, sb1, 1);
                pack_A_panel(Ar, Ad, ic, mc, pc, kc, transA, sa0, sa1);
                kern(mc, kc, nc, Ar, Bp, Tile, nc, nc);
            }
            for (int i = 0; i < mc; i++)
                for (int j = 0; j < nc; j++) {
                    size_t off = (size_t)(ic + i) * sc0 + (size_t)(jc + j) * sc1;
                    Cd[off] = alpha * Tile[(size_t)i * nc + j] + beta * Cd[off];
                }
        }
    }
#else
    for (long long blk = 0; blk < total; blk++) {
        int bi = (int)(blk / nblk_j), bj = (int)(blk % nblk_j);
        int ic = bi * p->mc, jc = bj * p->nc;
        int mc = (m - ic < p->mc) ? (m - ic) : p->mc;
        int nc = (n - jc < p->nc) ? (n - jc) : p->nc;
        memset(Tile_all, 0, (size_t)mc * nc * sizeof(float));
        for (int pc = 0; pc < k; pc += p->kc) {
            int kc = (k - pc < p->kc) ? (k - pc) : p->kc;
            pack_B_block(Bp_all, Bd, pc, kc, jc, nc, transB, sb0, sb1, 1);
            pack_A_panel(Ar_all, Ad, ic, mc, pc, kc, transA, sa0, sa1);
            kern(mc, kc, nc, Ar_all, Bp_all, Tile_all, nc, nc);
        }
        for (int i = 0; i < mc; i++)
            for (int j = 0; j < nc; j++) {
                size_t off = (size_t)(ic + i) * sc0 + (size_t)(jc + j) * sc1;
                Cd[off] = alpha * Tile_all[(size_t)i * nc + j] + beta * Cd[off];
            }
    }
#endif
}

/* ============================================================
 * 主入口
 * ============================================================ */
void q_gemm(const Tensor *A, int transA,
            const Tensor *B, int transB,
            float alpha, float beta,
            Tensor *C) {
    /* ---- 契约闸门（v7）：头文件承诺 A=[m,k]/[k,m]、B=[k,n]/[n,k]、C=[m,n]。
     * 此前不校验，违约时直接按错误的 k 去打包 B → **堆越界读**（ASan 实测命中：
     * q_matmul(q_transpose(x), W) 使 k 取成 A->shape[1]=m，读越 B 尾部）。
     * 越界读的后果不是崩溃而是"读到邻块内存的假结果"，最难查，故必须在入口拦。 */
    if (!A || !B || !C) {
        fprintf(stderr, "quanta[ERROR]: q_gemm 收到空指针（A=%p B=%p C=%p）\n",
                (void *)A, (void *)B, (void *)C);
        return;
    }
    if (A->ndim != 2 || B->ndim != 2 || C->ndim != 2) {
        fprintf(stderr, "quanta[ERROR]: q_gemm 只接受 2 维张量（A=%d B=%d C=%d 维）；"
                        "请先 q_reshape 展平到 [N,K]\n", A->ndim, B->ndim, C->ndim);
        return;
    }
    {
        int m_ = C->shape[0], n_ = C->shape[1];
        int kA = transA ? A->shape[0] : A->shape[1], MA = transA ? A->shape[1] : A->shape[0];
        int KB = transB ? B->shape[1] : B->shape[0], NB = transB ? B->shape[0] : B->shape[1];
        if (MA != m_ || NB != n_ || kA != KB) {
            fprintf(stderr, "quanta[ERROR]: q_gemm 形状不匹配："
                            "A(%d,%d) transA=%d · B(%d,%d) transB=%d = C(%d,%d)"
                            "  需要 A'=[%d,%d] B'=[%d,%d] C=[%d,%d]（内维相等、行列对齐）\n",
                    A->shape[0], A->shape[1], transA, B->shape[0], B->shape[1], transB,
                    C->shape[0], C->shape[1], m_, kA, kA, n_, m_, n_);
            return;
        }
    }
    int m = C->shape[0];
    int n = C->shape[1];
    int k = transA ? A->shape[0] : A->shape[1];
    if (m <= 0 || k <= 0 || n <= 0) return;

    int sa0 = A->stride[0], sa1 = A->stride[1];
    int sb0 = B->stride[0], sb1 = B->stride[1];
    const float *Ad = A->data, *Bd = B->data;
    float *Cd = C->data;
    micro_t kern = gemm_pick_kernel();

    int contiguous = (C->stride[1] == 1 && C->stride[0] == n);
    int fast = contiguous && alpha == 1.0f && beta == 0.0f;

    GemmPlan p = gemm_make_plan(m, n, k, !fast);

    { /* 诊断：QUANTA_GEMM_DEBUG=1 时打印 plan 明细（保持零开销，默认关闭） */
        static int dbg = -1;
        if (dbg < 0) { const char *e = getenv("QUANTA_GEMM_DEBUG"); dbg = (e && e[0]=='1') ? 1 : 0; }
        if (dbg) fprintf(stderr, "[plan] m=%d n=%d k=%d fast=%d mc=%d kc=%d nc=%d nth=%d grid=%dx%d\n",
                         m, n, k, fast, p.mc, p.kc, p.nc, p.nth,
                         (m+p.mc-1)/p.mc, (n+p.nc-1)/p.nc), fprintf(stderr,"[plan] kparts=%d\n",p.kparts);
    }

    /* ---- 三条路径的缓冲需求，一次性从同一块 workspace 里切出 ----
     * 合成单块分配的额外好处：把 2~3 次 posix_memalign/free 降为 0~1 次。 */
    size_t fs = sizeof(float);
    size_t szBp, szAr, szExtra = 0;
    if (fast && p.kparts > 1) {
        szBp    = q_ws_round((size_t)p.kparts * p.kc * p.nc * fs);        /* K100：按段数分配 */
        szAr    = q_ws_round((size_t)p.kparts * p.mc * p.kc * fs);        /*（段数可 > 线程数） */
        szExtra = q_ws_round((size_t)(p.kparts - 1) * m * n * fs);        /* 私有累加缓冲 Acc */
    } else if (fast) {
        szBp = q_ws_round((size_t)p.kc * p.nc * fs);                     /* B 块被所有线程共读 */
        szAr = q_ws_round((size_t)p.nth * p.mc * p.kc * fs);
    } else {
        szBp    = q_ws_round((size_t)p.nth * p.kc * p.nc * fs);
        szAr    = q_ws_round((size_t)p.nth * p.mc * p.kc * fs);
        szExtra = q_ws_round((size_t)p.nth * p.mc * p.nc * fs);          /* 每线程 Tile */
    }

    int ws_temp = 0;
    float *ws = gemm_ws_get(szBp + szAr + szExtra, &ws_temp);
    if (!ws) {                       /* 连临时分配都失败：朴素路径保正确性 */
        gemm_naive(A, transA, B, transB, alpha, beta, C);
        return;
    }
    float *Bp    = ws;
    float *Ar    = (float *)((char *)ws + szBp);
    float *Extra = (float *)((char *)ws + szBp + szAr);

    if (fast && p.kparts > 1) {
        memset(Cd, 0, (size_t)m * n * fs);
        gemm_split_k(Ad, sa0, sa1, transA, Bd, sb0, sb1, transB,
                     Cd, m, n, k, kern, &p, Bp, Ar, Extra);
    } else if (fast) {
        memset(Cd, 0, (size_t)m * n * fs);
        gemm_blis_contig(Ad, sa0, sa1, transA, Bd, sb0, sb1, transB,
                         Cd, n, m, n, k, kern, &p, Bp, Ar);
    } else {
        gemm_blis_general(Ad, sa0, sa1, transA, Bd, sb0, sb1, transB,
                          Cd, C->stride[0], C->stride[1], alpha, beta,
                          m, n, k, kern, &p, Bp, Ar, Extra);
    }
    gemm_ws_put(ws, ws_temp);
}
