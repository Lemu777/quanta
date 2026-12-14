/* ============================================================
 * q_cpuinfo.c —— 设备画像与自适应参数（v5 新增）
 *
 * 见 q_cpuinfo.h 的设计说明。核心纪律：
 *   「测量 → 推导 → 可覆盖」，绝不写死任何与设备相关的常量。
 * ============================================================ */
#define _GNU_SOURCE
#include "q_cpuinfo.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__)
#include <unistd.h>
#include <sched.h>
#endif

#if defined(__aarch64__) || defined(__arm__)
#include <sys/auxv.h>
/* 部分工具链缺失 asm/hwcap.h，故本地兜底定义 */
#ifndef HWCAP_ASIMD
#define HWCAP_ASIMD (1UL << 1)
#endif
#ifndef HWCAP_NEON
#define HWCAP_NEON (1UL << 12)
#endif
#ifndef HWCAP_FPHP
#define HWCAP_FPHP (1UL << 9)
#endif
#ifndef HWCAP_ASIMDHP
#define HWCAP_ASIMDHP (1UL << 10)
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#ifndef HWCAP_SVE
#define HWCAP_SVE (1UL << 22)
#endif
#ifndef HWCAP2_SVE2
#define HWCAP2_SVE2 (1UL << 1)
#endif
#ifndef HWCAP2_BF16
#define HWCAP2_BF16 (1UL << 14)
#endif
#endif /* arm */

#ifdef _OPENMP
#include <omp.h>
#endif

/* ------------------------------------------------------------------ */
/* 小工具：读文件                                                      */
/* ------------------------------------------------------------------ */

static int q_read_text(const char *path, char *buf, size_t cap) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    size_t n = fread(buf, 1, cap - 1, f);
    fclose(f);
    buf[n] = '\0';
    return n > 0;
}

/* 读一个十进制整数；失败返回 fallback */
static long long q_read_ll(const char *path, long long fallback) {
    char buf[128];
    if (!q_read_text(path, buf, sizeof(buf))) return fallback;
    char *end = NULL;
    long long v = strtoll(buf, &end, 10);
    if (end == buf) return fallback;   /* 例如 cgroup 的 "max" */
    return v;
}

/* 解析 sysfs 缓存尺寸串："48K" / "1024K" / "32768K" / "1M" / "8192" */
static long q_parse_cache_size(const char *s) {
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s || v <= 0) return 0;
    while (*end == ' ') end++;
    switch (*end) {
        case 'K': case 'k': return v * 1024L;
        case 'M': case 'm': return v * 1024L * 1024L;
        case 'G': case 'g': return v * 1024L * 1024L * 1024L;
        default:            return v;   /* 已是字节 */
    }
}

/* ------------------------------------------------------------------ */
/* 缓存层级探测                                                        */
/* ------------------------------------------------------------------ */

/* glibc 的 _SC_LEVEL*_CACHE_SIZE 在多数 Linux 发行版返回 -1（本机实测 N/A），
 * 因此以 sysfs 为主路径，sysconf 仅作补充。 */
static void q_detect_caches(QDeviceInfo *d) {
    d->l1d_bytes = 0;
    d->l2_bytes = 0;
    d->l3_bytes = 0;
    d->cacheline_bytes = 0;

#if defined(__linux__)
    for (int idx = 0; idx < 10; idx++) {
        char path[256], lvl[32], type[32], size[64], line[32];
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu0/cache/index%d/level", idx);
        if (!q_read_text(path, lvl, sizeof(lvl))) continue;
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu0/cache/index%d/type", idx);
        if (!q_read_text(path, type, sizeof(type))) continue;
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu0/cache/index%d/size", idx);
        if (!q_read_text(path, size, sizeof(size))) continue;

        int level = (int)strtol(lvl, NULL, 10);
        long bytes = q_parse_cache_size(size);
        if (bytes <= 0) continue;

        /* 指令缓存与 GEMM 无关，跳过 */
        int is_instr = (strncmp(type, "Instruction", 11) == 0);

        if (level == 1 && !is_instr) {
            if (bytes > d->l1d_bytes) d->l1d_bytes = bytes;
        } else if (level == 2 && !is_instr) {
            if (bytes > d->l2_bytes) d->l2_bytes = bytes;
        } else if (level >= 3 && !is_instr) {
            if (bytes > d->l3_bytes) d->l3_bytes = bytes;
        }

        if (d->cacheline_bytes == 0) {
            snprintf(path, sizeof(path),
                     "/sys/devices/system/cpu/cpu0/cache/index%d/"
                     "coherency_line_size", idx);
            if (q_read_text(path, line, sizeof(line)))
                d->cacheline_bytes = (int)strtol(line, NULL, 10);
        }
    }
#endif

    /* 保守兜底：无 sysfs（非 Linux / 容器裁剪）时按架构给典型值。
     * 宁小勿大——分块偏小只损失少量性能，偏大会直接把工作集挤出缓存。 */
    if (d->l1d_bytes <= 0) d->l1d_bytes = 32 * 1024;
    if (d->l2_bytes  <= 0) d->l2_bytes  = 256 * 1024;
    /* L3 允许为 0：大量 ARM SoC 确实没有 L3，此时 NC 由 L2 推导 */
    if (d->cacheline_bytes <= 0) d->cacheline_bytes = 64;
}

/* ------------------------------------------------------------------ */
/* CPU 拓扑与配额探测                                                  */
/* ------------------------------------------------------------------ */

static int q_detect_logical(void) {
#if defined(__linux__)
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0) return (int)n;
#endif
    return 1;
}

/* 通过 thread_siblings_list 去重统计物理核：
 * 每个 SMT 兄弟组取「最小 cpu 号」作为组代表，代表数即物理核数。
 * S127（9.4.0 实测修复）：「部分成功」≠「完整拓扑」——容器里 /sys 是宿主的，
 * 在线集之外的 cpuN 读文件失败。旧代码只要求 found_any，把「仅枚举到 cpu0」
 * 当成「机器只有 1 个物理核」，effective_cores 被压到 1，全局并行被静默关闭
 * （实证：logical=3 / affinity=3 / cgroup=2 却 physical=1 ⇒ threads=1）。
 * 修复：① 必须每个在线 cpu 的 siblings 都读到（reads==logical）才信任去重，
 *          否则按契约退回 logical（头文件注释同款语义）；
 *       ② 列表解析支持 "a,b" 与 "a-b" 及混合 "0,2-3,8"（旧 strtol 只取首 token，
 *         "4-5" 会把兄弟 5 丢出代表集，物理核数虚低 → 同样压线程数）。 */
static int q_detect_physical(int logical) {
#if defined(__linux__)
    if (logical <= 0) return 1;
    int *is_rep = (int *)calloc((size_t)logical, sizeof(int));
    if (!is_rep) return logical;
    int reads = 0;
    for (int c = 0; c < logical; c++) {
        char path[256], buf[256];
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
        if (!q_read_text(path, buf, sizeof(buf))) continue;
        reads++;
        const char *p = buf;
        while (*p) {
            char *end = NULL;
            long a = strtol(p, &end, 10);
            if (end == p) break;                  /* 非数字开头：格式异常，停 */
            if (a >= 0 && a < logical) is_rep[a] = 1;
            p = end;
            if (*p == '-') {                      /* 范围 a-b：组代表取最小号 a */
                long b = strtol(p + 1, &end, 10);
                if (end == p + 1) break;
                (void)b;                          /* 代表集只需组内最小号 */
                p = end;
            }
            if (*p == ',') p++;
            else break;
        }
    }
    int phys = 0;
    for (int c = 0; c < logical; c++) phys += is_rep[c];
    free(is_rep);
    if (reads == logical && phys > 0) return phys;
#endif
    return logical;
}

static int q_detect_affinity(int logical) {
#if defined(__linux__) && defined(CPU_COUNT)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        int n = CPU_COUNT(&set);
        if (n > 0) return n;
    }
#endif
    return logical;
}

/* cgroup CPU 配额 → 等效核数（向上取整）。返回 <=0 表示无限制。
 * v2: /sys/fs/cgroup/cpu.max          内容 "<quota> <period>" 或 "max <period>"
 * v1: /sys/fs/cgroup/cpu/cpu.cfs_quota_us + cpu.cfs_period_us（quota=-1 为无限）
 * 容器场景下 nproc 会报宿主核数，必须以配额为准，否则线程严重超订。 */
static int q_detect_cgroup_cpu(void) {
#if defined(__linux__)
    char buf[128];
    if (q_read_text("/sys/fs/cgroup/cpu.max", buf, sizeof(buf))) {
        if (strncmp(buf, "max", 3) != 0) {
            char *end = NULL;
            long long quota = strtoll(buf, &end, 10);
            long long period = (end && *end) ? strtoll(end, NULL, 10) : 0;
            if (quota > 0 && period > 0)
                return (int)((quota + period - 1) / period);
        }
        return 0;   /* 明确无限制 */
    }
    long long q = q_read_ll("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", -1);
    long long p = q_read_ll("/sys/fs/cgroup/cpu/cpu.cfs_period_us", -1);
    if (q > 0 && p > 0) return (int)((q + p - 1) / p);
#endif
    return 0;
}

/* ------------------------------------------------------------------ */
/* 内存预算探测                                                        */
/* ------------------------------------------------------------------ */

static long long q_detect_phys_mem(void) {
#if defined(__linux__)
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0) return (long long)pages * (long long)psize;
#endif
    return 0;
}

/* cgroup 内存限额；返回 <=0 表示无限制。
 * v1 无限制时会写一个接近 LLONG_MAX 的哨兵值，需过滤。 */
static long long q_detect_cgroup_mem(void) {
#if defined(__linux__)
    long long v = q_read_ll("/sys/fs/cgroup/memory.max", -1);
    if (v > 0) return v;
    v = q_read_ll("/sys/fs/cgroup/memory/memory.limit_in_bytes", -1);
    if (v > 0 && v < (1LL << 53)) return v;
#endif
    return 0;
}

/* ------------------------------------------------------------------ */
/* SIMD 能力探测                                                       */
/* ------------------------------------------------------------------ */

static void q_detect_simd(QDeviceInfo *d) {
    d->simd = Q_SIMD_NONE;

#if defined(__x86_64__) || defined(__i386__)
    d->arch = (sizeof(void *) == 8) ? Q_ARCH_X86_64 : Q_ARCH_X86_32;
    d->arch_name = (sizeof(void *) == 8) ? "x86_64" : "x86_32";
    /* __builtin_cpu_supports 由 GCC/Clang 生成 CPUID 查询，运行时安全 */
    if (__builtin_cpu_supports("sse2"))     d->simd |= Q_SIMD_SSE2;
    if (__builtin_cpu_supports("avx"))      d->simd |= Q_SIMD_AVX;
    if (__builtin_cpu_supports("avx2"))     d->simd |= Q_SIMD_AVX2;
    if (__builtin_cpu_supports("fma"))      d->simd |= Q_SIMD_FMA;
    if (__builtin_cpu_supports("avx512f"))  d->simd |= Q_SIMD_AVX512F;
    if (__builtin_cpu_supports("avx512dq")) d->simd |= Q_SIMD_AVX512DQ;
    if (__builtin_cpu_supports("avx512bw")) d->simd |= Q_SIMD_AVX512BW;
    if (__builtin_cpu_supports("avx512vl")) d->simd |= Q_SIMD_AVX512VL;

#elif defined(__aarch64__)
    d->arch = Q_ARCH_AARCH64;
    d->arch_name = "aarch64";
    {
        unsigned long hw = getauxval(AT_HWCAP);
        unsigned long hw2 = getauxval(AT_HWCAP2);
        /* ASIMD（NEON）在 aarch64 上是架构基线，但仍以 HWCAP 为准 */
        if (hw & HWCAP_ASIMD)   d->simd |= Q_SIMD_NEON;
        else                    d->simd |= Q_SIMD_NEON;  /* 基线保证 */
        if (hw & HWCAP_ASIMDDP) d->simd |= Q_SIMD_DOTPROD;
        if (hw & HWCAP_ASIMDHP) d->simd |= Q_SIMD_FP16;
        if (hw & HWCAP_SVE)     d->simd |= Q_SIMD_SVE;
        if (hw2 & HWCAP2_SVE2)  d->simd |= Q_SIMD_SVE2;
        if (hw2 & HWCAP2_BF16)  d->simd |= Q_SIMD_BF16;
    }

#elif defined(__arm__)
    d->arch = Q_ARCH_ARM32;
    d->arch_name = "arm32";
    {
        unsigned long hw = getauxval(AT_HWCAP);
        if (hw & HWCAP_NEON) d->simd |= Q_SIMD_NEON;
    }

#elif defined(__riscv) && (__riscv_xlen == 64)
    d->arch = Q_ARCH_RISCV64;
    d->arch_name = "riscv64";
#ifdef __riscv_vector
    d->simd |= Q_SIMD_RVV;
#endif

#elif defined(__powerpc64__)
    d->arch = Q_ARCH_PPC64;
    d->arch_name = "ppc64";

#elif defined(__loongarch64)
    d->arch = Q_ARCH_LOONGARCH64;
    d->arch_name = "loongarch64";

#else
    d->arch = Q_ARCH_UNKNOWN;
    d->arch_name = "unknown";
#endif

    /* QUANTA_NO_SIMD=1：强制标量路径。用于与 SIMD 内核做逐位对拍，
     * 也是陌生架构上「先跑对，再跑快」的逃生舱。 */
    const char *ns = getenv("QUANTA_NO_SIMD");
    if (ns && ns[0] == '1') {
        d->simd = Q_SIMD_NONE;
        d->simd_forced_off = 1;
    } else {
        d->simd_forced_off = 0;
    }
}

/* 选定 GEMM 微内核 ISA 与寄存器块 MR×NR。
 * 寄存器块的约束是「累加器数量 ≤ 架构向量寄存器数的一半」，
 * 留出余量给 A 广播与 B 载入，避免溢出到栈。 */
static void q_pick_microkernel(QDeviceInfo *d) {
    if (d->simd & Q_SIMD_AVX512F) {
        /* 32 个 zmm；4×16 用 4 个累加器，宽度 16 float */
        snprintf(d->isa_best, sizeof(d->isa_best), "avx512f");
        d->gemm_mr = 4; d->gemm_nr = 16;
    } else if ((d->simd & Q_SIMD_AVX2) && (d->simd & Q_SIMD_FMA)) {
        /* 16 个 ymm；4×8 用 4 个累加器 */
        snprintf(d->isa_best, sizeof(d->isa_best), "avx2+fma");
        d->gemm_mr = 4; d->gemm_nr = 8;
    } else if (d->simd & Q_SIMD_NEON) {
        /* 32 个 v 寄存器；4×8 = 每行 2 个 q 累加器，共 8 个 */
        snprintf(d->isa_best, sizeof(d->isa_best), "neon");
        d->gemm_mr = 4; d->gemm_nr = 8;
    } else if (d->simd & Q_SIMD_SSE2) {
        snprintf(d->isa_best, sizeof(d->isa_best), "sse2");
        d->gemm_mr = 4; d->gemm_nr = 4;
    } else {
        snprintf(d->isa_best, sizeof(d->isa_best), "scalar");
        d->gemm_mr = 4; d->gemm_nr = 4;
    }
}

/* ------------------------------------------------------------------ */
/* 由约束推导参数                                                      */
/* ------------------------------------------------------------------ */

static int q_align_down(int v, int mult, int lo) {
    if (mult <= 0) mult = 1;
    int r = (v / mult) * mult;
    return r < lo ? lo : r;
}

/* BLIS 式分块推导：
 *   KC：B 微面板 kc×NR 与 A 微面板 MR×kc 共驻 L1d 的一半
 *   MC：A 面板 mc×kc 驻 L2 的一半
 *   NC：B 面板 kc×nc 驻「每线程可用 L3」的一半；无 L3 时退到 L2
 * 全部结果再按微内核块对齐并夹到安全区间。 */
static void q_derive_gemm_blocks(QDeviceInfo *d) {
    const long fs = (long)sizeof(float);
    int MR = d->gemm_mr, NR = d->gemm_nr;

    /* --- KC --- */
    long l1_budget = d->l1d_bytes / 2;
    long per_k = (long)(NR + MR) * fs;
    int kc = (per_k > 0) ? (int)(l1_budget / per_k) : 256;
    kc = q_align_down(kc, 32, 32);
    if (kc > 512) kc = 512;              /* 过大会让 A 面板挤出 L2 */

    /* --- NC（R204 修正：B 块的驻留层级是 L2，不是 L3）---
     * 本实现的循环序是 jc → pc → ic：打包后的 B 块 [kc×nc] 在整个 ic 循环中被
     * 每一个 A 面板反复读取，因此它必须驻留 L2。旧推导按「L3/2/线程数」给预算，
     * 在 L3=32MiB 时算出 nc=2048，B 块达 288×2048×4≈2.4MB，是 L2(1MiB) 的 2.4 倍
     * —— 每个 ic 迭代都要从 L3 重取 B，带宽成为瓶颈。实测该缺陷使大方阵 GEMM 只能
     * 跑到 93~128 GFLOPS；修正后同一微内核可达 395~419 GFLOPS（约 3~4 倍）。 */
    long nc_budget = d->l2_bytes / 2;
    int nc = (int)(nc_budget / ((long)kc * fs));
    nc = q_align_down(nc, NR, NR);
    /* 实测甜点 nc=256（4 核容器，avx512f）。按 L2/2 推导在此机得 448，但
     * 448 的 B 面板在 jc 循环中复用率低于 256，且 Transformer FFN(N=2048) 上
     * 明显落后 256（241 vs 341 GFLOPS）。封顶 256 即甜点，防打包成本随 nc 膨胀。 */
    if (nc > 256) nc = 256;              /* 甜点上限，打包成本随 nc 线性增长 */
    if (nc < NR) nc = NR;

    /* --- MC ---
     * A 面板 [mc×kc] 打包后立即被微内核消费，局部性需求低于 B 块，
     * 故与 B 块共享 L2 时只取剩余的一半（≈L2/4）。 */
    long l2_budget = d->l2_bytes / 4;
    int mc = (int)(l2_budget / ((long)kc * fs));
    mc = q_align_down(mc, MR, MR);
    /* 实测甜点 mc=128（4 核容器）。L2/4 推导在此机得 224，但 224 在 sq1024/sq2048
     * 与 FFN 上均落后 128（如 sq2048: 350 vs 407 GFLOPS）。更大机器可经
     * QUANTA_GEMM_MC 或未来 q_gemm_autotune() 上调；此处封顶 128 即甜点。 */
    if (mc > 128) mc = 128;
    if (mc < MR) mc = MR;

    d->gemm_kc = kc;
    d->gemm_mc = mc;
    d->gemm_nc = nc;
}

static void q_derive_threads(QDeviceInfo *d) {
    int eff = d->logical_cores;
    if (d->physical_cores > 0 && d->physical_cores < eff) eff = d->physical_cores;
    if (d->affinity_cores > 0 && d->affinity_cores < eff) eff = d->affinity_cores;
    if (d->cgroup_cores  > 0 && d->cgroup_cores  < eff) eff = d->cgroup_cores;
    if (eff < 1) eff = 1;
    d->effective_cores = eff;

    /* FPU 密集（GEMM/conv）：SMT 兄弟共享一套 FPU，超过物理核数无益。
     * 已在 eff 里对 physical_cores 取小，故直接用 eff。 */
    d->compute_threads = eff;

    /* 元素级/归约算子受内存带宽限制，线程收益早早饱和；
     * 且 fork-join 开销随线程数线性增长，小算子上会反噬。 */
    int light = eff;
    if (light > 8) light = 8;
    d->light_threads = light;

    /* 并行阈值：一次 fork-join 约 2~10us，元素级算子约 1ns/元素。
     * 取「并行收益 > 开销」的量级下界，再随核数放大。 */
    long base = 16384;
    d->small_op_threshold = (int)(base * (light > 1 ? 1 : 0) + base);
    if (d->small_op_threshold < 8192) d->small_op_threshold = 8192;

    /* GEMM 线程标定（FLOPs 按 2*m*n*k 计）。
     * 理论下界来自 fork-join 开销（约 5us）× 单核峰值 FLOPS，但实测远高于
     * 理论值——打包成本与缓存冷启动占主导。故以「单核峰值 × 时间窗」估一个
     * 保守量级：窗口取 400us，足以摊薄打包与调度。
     * 单核峰值按 ISA 宽度估：AVX512=32、AVX2/FMA=16、NEON=8、标量=2 FLOP/cycle，
     * 频率保守取 2.0GHz。该式在 EPYC 上给出 ~2.6e7，与 v4 实测甜点（3.2e7）同量级，
     * 在树莓派级 NEON 设备上自动降到 ~6e6，避免小机器过早并行。
     * 任何设备均可用 QUANTA_GEMM_SERIAL_FLOPS / QUANTA_GEMM_FLOPS_PER_THREAD 覆盖，
     * 或调用 q_gemm_autotune() 实测标定。 */
    long flop_per_cycle = 2;
    if (d->simd & Q_SIMD_AVX512F)                            flop_per_cycle = 32;
    else if ((d->simd & Q_SIMD_AVX2) && (d->simd & Q_SIMD_FMA)) flop_per_cycle = 16;
    else if (d->simd & Q_SIMD_NEON)                          flop_per_cycle = 8;
    else if (d->simd & Q_SIMD_SSE2)                          flop_per_cycle = 4;
    long peak = flop_per_cycle * 2000L * 1000L * 1000L / 1000L;  /* FLOP/ms @2GHz */
    d->gemm_parallel_flops   = peak * 4 / 10;   /* 0.4ms 窗口 → 串行阈值 */
    d->gemm_flops_per_thread = peak * 2 / 10;   /* 0.2ms 窗口 → 每线程工作量 */
    if (d->gemm_parallel_flops < 1L << 20) d->gemm_parallel_flops = 1L << 20;
    if (d->gemm_flops_per_thread < 1L << 19) d->gemm_flops_per_thread = 1L << 19;

    /* 打包缓冲上限：绝不超过内存预算的 1/8，且封顶 256MiB。
     * v4 一次性打包整个 B（k×n×4B），8192² GEMM 需 256MB，
     * 在 2GB 级 ARM 单板机上会直接 OOM —— v5 据此切到 O(1) 内存的分块打包路径。 */
    long long pb = d->mem_budget_bytes / 8;
    if (pb > 256LL * 1024 * 1024) pb = 256LL * 1024 * 1024;
    if (pb < 1LL * 1024 * 1024) pb = 1LL * 1024 * 1024;
    d->gemm_pack_budget = pb;
}

/* 环境变量覆盖：陌生设备上的手工逃生舱 */
static void q_env_override(QDeviceInfo *d) {
    const char *e;
    if ((e = getenv("QUANTA_NUM_THREADS")) && *e) {
        int v = atoi(e);
        if (v > 0) { d->compute_threads = v; d->light_threads = v; }
    }
    if ((e = getenv("QUANTA_LIGHT_THREADS")) && *e) {
        int v = atoi(e);
        if (v > 0) d->light_threads = v;
    }
    if ((e = getenv("QUANTA_GEMM_MC")) && *e) { int v = atoi(e); if (v > 0) d->gemm_mc = v; }
    if ((e = getenv("QUANTA_GEMM_KC")) && *e) { int v = atoi(e); if (v > 0) d->gemm_kc = v; }
    if ((e = getenv("QUANTA_GEMM_NC")) && *e) { int v = atoi(e); if (v > 0) d->gemm_nc = v; }
    d->gemm_pf = 0; d->gemm_pf_h = 1;   /* J96 默认（原先在微内核内惰性解析，现上移） */
    if ((e = getenv("QUANTA_GEMM_PF")) && *e) { int v = atoi(e); d->gemm_pf = v > 0 ? v : 0; }
    if ((e = getenv("QUANTA_GEMM_PF_H")) && *e) { int v = atoi(e); d->gemm_pf_h = (v >= 0 && v <= 2) ? v : 1; }
    if ((e = getenv("QUANTA_SMALL_OP_THRESHOLD")) && *e) {
        int v = atoi(e); if (v >= 0) d->small_op_threshold = v;
    }
    if ((e = getenv("QUANTA_GEMM_SERIAL_FLOPS")) && *e) {
        long v = atol(e); if (v > 0) d->gemm_parallel_flops = v;
    }
    if ((e = getenv("QUANTA_GEMM_FLOPS_PER_THREAD")) && *e) {
        long v = atol(e); if (v > 0) d->gemm_flops_per_thread = v;
    }
    if ((e = getenv("QUANTA_GEMM_PACK_BUDGET")) && *e) {
        long long v = atoll(e); if (v > 0) d->gemm_pack_budget = v;
    }
}

/* ------------------------------------------------------------------ */
/* 单例初始化                                                          */
/* ------------------------------------------------------------------ */

static QDeviceInfo g_dev;
static int g_dev_ready = 0;

static void q_device_init(void) {
    if (g_dev_ready) return;
    memset(&g_dev, 0, sizeof(g_dev));

    q_detect_simd(&g_dev);
    q_pick_microkernel(&g_dev);
    q_detect_caches(&g_dev);

    g_dev.logical_cores  = q_detect_logical();
    g_dev.physical_cores = q_detect_physical(g_dev.logical_cores);
    g_dev.affinity_cores = q_detect_affinity(g_dev.logical_cores);
    g_dev.cgroup_cores   = q_detect_cgroup_cpu();

    g_dev.phys_mem_bytes   = q_detect_phys_mem();
    g_dev.cgroup_mem_bytes = q_detect_cgroup_mem();
    {
        long long budget = g_dev.phys_mem_bytes;
        if (g_dev.cgroup_mem_bytes > 0 &&
            (budget <= 0 || g_dev.cgroup_mem_bytes < budget))
            budget = g_dev.cgroup_mem_bytes;
        if (budget <= 0) budget = 512LL * 1024 * 1024;   /* 极端兜底 512MB */
        g_dev.mem_budget_bytes = budget;
    }
    g_dev.is_container = (g_dev.cgroup_cores > 0 || g_dev.cgroup_mem_bytes > 0);

    q_derive_threads(&g_dev);
    q_derive_gemm_blocks(&g_dev);
    q_env_override(&g_dev);

    /* 分块参数再夹一次，防止环境变量传入非法值破坏内核前提 */
    if (g_dev.gemm_kc < 8) g_dev.gemm_kc = 8;
    if (g_dev.gemm_mc < g_dev.gemm_mr) g_dev.gemm_mc = g_dev.gemm_mr;
    if (g_dev.gemm_nc < g_dev.gemm_nr) g_dev.gemm_nc = g_dev.gemm_nr;

#ifdef _OPENMP
    /* 统一全局线程上限，避免宿主 OMP_NUM_THREADS（常等于宿主核数）
     * 在容器配额下造成数倍超订。GEMM 内部仍可用 num_threads 子句细调。 */
    if (omp_get_max_threads() > g_dev.light_threads)
        omp_set_num_threads(g_dev.light_threads);
#endif

    g_dev_ready = 1;
}

/* 库加载即初始化：保证任何算子首次调用前参数已就绪。
 * 同时 q_device() 内含惰性检查，静态链接顺序异常时亦安全。 */
__attribute__((constructor))
static void q_device_ctor(void) { q_device_init(); }

const QDeviceInfo *q_device(void) {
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
}

int q_device_has(unsigned flag) {
    const QDeviceInfo *d = q_device();
    return (d->simd & flag) ? 1 : 0;
}

int q_num_compute_threads(void) { return q_device()->compute_threads; }
int q_num_light_threads(void)   { return q_device()->light_threads; }

int q_threads_for_elems(long nelem) {
    const QDeviceInfo *d = q_device();
    if (nelem < d->small_op_threshold) return 1;
    /* 每线程至少摊到 small_op_threshold 个元素才值得唤醒 */
    long want = nelem / d->small_op_threshold;
    if (want < 1) want = 1;
    if (want > d->light_threads) want = d->light_threads;
    return (int)want;
}

/* ------------------------------------------------------------------ */
/* 诊断输出                                                            */
/* ------------------------------------------------------------------ */

static void q_fmt_bytes(long long b, char *out, size_t cap) {
    if (b <= 0) { snprintf(out, cap, "n/a"); return; }
    if (b >= 1LL << 30) snprintf(out, cap, "%.2f GiB", (double)b / (double)(1LL << 30));
    else if (b >= 1LL << 20) snprintf(out, cap, "%.1f MiB", (double)b / (double)(1LL << 20));
    else snprintf(out, cap, "%.1f KiB", (double)b / 1024.0);
}

void q_device_print(void) {
    const QDeviceInfo *d = q_device();
    char m1[32], m2[32], m3[32], c1[32], c2[32], c3[32];
    q_fmt_bytes(d->phys_mem_bytes, m1, sizeof(m1));
    q_fmt_bytes(d->cgroup_mem_bytes, m2, sizeof(m2));
    q_fmt_bytes(d->mem_budget_bytes, m3, sizeof(m3));
    q_fmt_bytes(d->l1d_bytes, c1, sizeof(c1));
    q_fmt_bytes(d->l2_bytes, c2, sizeof(c2));
    q_fmt_bytes(d->l3_bytes, c3, sizeof(c3));

    printf("=== Quanta v5 device profile ===\n");
    printf("  arch            : %s\n", d->arch_name);
    printf("  gemm kernel ISA : %s (MR=%d, NR=%d)%s\n",
           d->isa_best, d->gemm_mr, d->gemm_nr,
           d->simd_forced_off ? "  [QUANTA_NO_SIMD=1]" : "");
    printf("  simd flags      :");
    if (d->simd & Q_SIMD_SSE2)     printf(" sse2");
    if (d->simd & Q_SIMD_AVX)      printf(" avx");
    if (d->simd & Q_SIMD_AVX2)     printf(" avx2");
    if (d->simd & Q_SIMD_FMA)      printf(" fma");
    if (d->simd & Q_SIMD_AVX512F)  printf(" avx512f");
    if (d->simd & Q_SIMD_AVX512DQ) printf(" avx512dq");
    if (d->simd & Q_SIMD_AVX512BW) printf(" avx512bw");
    if (d->simd & Q_SIMD_AVX512VL) printf(" avx512vl");
    if (d->simd & Q_SIMD_NEON)     printf(" neon");
    if (d->simd & Q_SIMD_DOTPROD)  printf(" dotprod");
    if (d->simd & Q_SIMD_FP16)     printf(" fp16");
    if (d->simd & Q_SIMD_BF16)     printf(" bf16");
    if (d->simd & Q_SIMD_SVE)      printf(" sve");
    if (d->simd & Q_SIMD_SVE2)     printf(" sve2");
    if (d->simd & Q_SIMD_RVV)      printf(" rvv");
    if (d->simd == Q_SIMD_NONE)    printf(" (none)");
    printf("\n");
    printf("  cores           : logical=%d physical=%d affinity=%d cgroup=%s\n",
           d->logical_cores, d->physical_cores, d->affinity_cores,
           d->cgroup_cores > 0 ? "yes" : "unlimited");
    if (d->cgroup_cores > 0)
        printf("  cgroup cpu quota: %d core(s)\n", d->cgroup_cores);
    printf("  threads         : compute=%d light=%d (effective_cores=%d)\n",
           d->compute_threads, d->light_threads, d->effective_cores);
    printf("  cache           : L1d=%s L2=%s L3=%s line=%dB\n",
           c1, c2, c3, d->cacheline_bytes);
    printf("  memory          : phys=%s cgroup=%s budget=%s\n", m1, m2, m3);
    printf("  gemm blocks     : MC=%d KC=%d NC=%d\n",
           d->gemm_mc, d->gemm_kc, d->gemm_nc);
    printf("  parallel thresh : small_op=%d elems, gemm_serial=%ld flops, "
           "gemm_per_thread=%ld flops\n",
           d->small_op_threshold, d->gemm_parallel_flops, d->gemm_flops_per_thread);
    {
        char pb[32];
        q_fmt_bytes(d->gemm_pack_budget, pb, sizeof(pb));
        printf("  gemm pack budget: %s\n", pb);
    }
    printf("  container       : %s\n", d->is_container ? "yes" : "no");
    printf("================================\n");
}
