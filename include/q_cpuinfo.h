/* ============================================================
 * q_cpuinfo.h —— 设备画像与自适应参数（v5 新增，跨架构基石）
 *
 * 第一性原理：性能参数不是常量，是设备的函数。
 *   任何写死的 MC/KC/NC、线程数、SIMD 宽度都只对某一台机器正确。
 *   本模块在运行时测量设备真实约束，再由约束推导参数。
 *
 * 设计要点
 *   1) 架构与 ISA 运行时探测：x86_64 走 __builtin_cpu_supports；
 *      aarch64/arm 走 getauxval(AT_HWCAP/HWCAP2)；未知架构退标量。
 *   2) 核数取「四方取小」：sysconf 逻辑核 / 拓扑物理核 /
 *      sched_getaffinity 亲和掩码 / cgroup CPU 配额。
 *      容器里 nproc 会撒谎（本机 nproc=32 但 cgroup 只给 4 核），
 *      超订线程会让 fork-join 开销吃掉全部收益。
 *   3) 内存预算取 min(物理内存, cgroup 限额)，供分块与 workspace 上限使用。
 *   4) 缓存层级优先 sysfs 解析（glibc 的 _SC_LEVEL*_CACHE 在多数发行版返回
 *      -1，不可依赖），缺失时按架构给保守默认值。
 *   5) GEMM 分块由 BLIS 式不等式从实测缓存推导，而非魔数。
 *   6) 全部参数可被环境变量覆盖，便于用户在陌生设备上手工调优。
 *
 * 零依赖：仅用 libc + Linux sysfs；非 Linux 平台自动退到保守默认值。
 * ============================================================ */
#ifndef Q_CPUINFO_H
#define Q_CPUINFO_H

#ifdef __cplusplus
extern "C" {
#endif

/* ---------- 架构标识 ---------- */
typedef enum {
    Q_ARCH_UNKNOWN = 0,
    Q_ARCH_X86_64,
    Q_ARCH_X86_32,
    Q_ARCH_AARCH64,
    Q_ARCH_ARM32,
    Q_ARCH_RISCV64,
    Q_ARCH_PPC64,
    Q_ARCH_LOONGARCH64
} QArch;

/* ---------- SIMD 能力位掩码（运行时探测结果） ---------- */
#define Q_SIMD_NONE       0u
#define Q_SIMD_SSE2       (1u << 0)
#define Q_SIMD_AVX        (1u << 1)
#define Q_SIMD_AVX2       (1u << 2)
#define Q_SIMD_FMA        (1u << 3)
#define Q_SIMD_AVX512F    (1u << 4)
#define Q_SIMD_AVX512DQ   (1u << 5)
#define Q_SIMD_AVX512BW   (1u << 6)
#define Q_SIMD_AVX512VL   (1u << 7)
#define Q_SIMD_NEON       (1u << 8)   /* aarch64 基线 ASIMD / armv7 NEON */
#define Q_SIMD_SVE        (1u << 9)
#define Q_SIMD_SVE2       (1u << 10)
#define Q_SIMD_DOTPROD    (1u << 11)
#define Q_SIMD_FP16       (1u << 12)
#define Q_SIMD_BF16       (1u << 13)
#define Q_SIMD_RVV        (1u << 14)  /* RISC-V Vector */

/* ---------- 设备画像 ---------- */
typedef struct {
    /* 架构与指令集 */
    QArch       arch;
    const char *arch_name;
    unsigned    simd;              /* Q_SIMD_* 位掩码 */
    char        isa_best[32];      /* 选中的最优 GEMM 内核 ISA 名 */

    /* CPU 拓扑（四路测量 + 取小） */
    int logical_cores;             /* sysconf(_SC_NPROCESSORS_ONLN) */
    int physical_cores;           /* thread_siblings 去重；失败则=logical */
    int affinity_cores;           /* sched_getaffinity 掩码位数；失败则=logical */
    int cgroup_cores;             /* cgroup CPU 配额向上取整；<=0 表示无限制 */
    int effective_cores;          /* 最终可用核数 */
    int compute_threads;          /* FPU 密集（GEMM/conv）默认线程 */
    int light_threads;            /* 元素级/归约类小算子默认线程 */

    /* 缓存层级（字节；0 表示该层不存在或探测失败） */
    long l1d_bytes;
    long l2_bytes;
    long l3_bytes;
    int  cacheline_bytes;

    /* 内存预算 */
    long long phys_mem_bytes;      /* 物理内存 */
    long long cgroup_mem_bytes;    /* cgroup 限额；<=0 表示无限制 */
    long long mem_budget_bytes;    /* min(物理, cgroup) —— 分配决策依据 */

    /* GEMM 自适应参数 */
    int gemm_mr, gemm_nr;          /* 微内核寄存器块（由 ISA 决定） */
    int gemm_mc, gemm_kc, gemm_nc; /* 分块（由缓存推导） */
    int gemm_pf, gemm_pf_h;        /* J96：GEMM 预取距离/层级（原先在微内核并行区内惰性 getenv） */

    /* 并行阈值（FLOPs 均按 2*m*n*k 计） */
    int  small_op_threshold;       /* 元素级算子低于此元素数则串行 */
    long gemm_parallel_flops;      /* GEMM 低于此 FLOPs 则串行 */
    long gemm_flops_per_thread;    /* 每线程最小工作量，用于推导线程数 */

    /* GEMM 打包缓冲上限（字节）：由内存预算推导，防止小内存设备 OOM */
    long long gemm_pack_budget;

    /* 环境标记 */
    int is_container;              /* 是否检出 cgroup 限额 */
    int simd_forced_off;           /* QUANTA_NO_SIMD=1 强制标量（用于对拍） */
} QDeviceInfo;

/* 惰性单例；库加载时由 constructor 初始化一次，之后只读，天然线程安全 */
const QDeviceInfo *q_device(void);

/* 诊断输出（stdout），用于交付验证与用户排障 */
void q_device_print(void);

/* 能力查询：flag 为单个 Q_SIMD_* 位 */
int  q_device_has(unsigned flag);

/* 便捷取数（热路径可直接用，内部已缓存） */
int  q_num_compute_threads(void);
int  q_num_light_threads(void);

/* 给定元素数，返回该元素级算子应使用的线程数（1 表示串行） */
int  q_threads_for_elems(long nelem);

#ifdef __cplusplus
}
#endif
#endif /* Q_CPUINFO_H */
