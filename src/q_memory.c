/* ============================================================
 * q_memory.c —— 低内存子系统实现（v5 R205）
 * 设计说明见 include/q_memory.h。
 * 零依赖：libc + Linux syscall + GCC 原子内建。
 * ============================================================ */
#define _GNU_SOURCE
#include "q_memory.h"
#include "q_cpuinfo.h"
#include "q_autograd.h"
#include "q_ops.h"      /* op_ctx_tensors：换出/统计必须覆盖藏在 ctx 里的中间张量 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <errno.h>

#if defined(__linux__)
#  include <unistd.h>
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <sys/statfs.h>
#  define Q_HAVE_MMAP 1
#  ifndef TMPFS_MAGIC
#    define TMPFS_MAGIC 0x01021994
#  endif
#  ifndef RAMFS_MAGIC
#    define RAMFS_MAGIC 0x858458f6
#  endif
#else
#  define Q_HAVE_MMAP 0
#endif

/* ---------------- 自旋锁（零依赖，不引 pthread） ---------------- */
typedef struct { volatile int v; } QSpin;

static inline void q_cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}
static inline void q_lock(QSpin *s) {
    while (__atomic_exchange_n(&s->v, 1, __ATOMIC_ACQUIRE)) q_cpu_relax();
}
static inline void q_unlock(QSpin *s) {
    __atomic_store_n(&s->v, 0, __ATOMIC_RELEASE);
}

/* ---------------- 分配头部 ---------------- */
/* 为什么要头部：释放时需要知道块的字节数才能正确记账与入池。
 * 头部占满 64 字节，使用户指针保持 64 字节对齐（SIMD load/store 友好）。 */
#define Q_ALIGN     64u
#define Q_MEM_MAGIC 0x51554D454DULL   /* "QUMEM" */

typedef struct {
    unsigned long long magic;
    size_t bytes;       /* 用户可用字节 */
    int    from_arena;  /* 1 = 由 arena 发出（release 时入池） */
    int    _pad;
} QHdr;

_Static_assert(sizeof(QHdr) <= Q_ALIGN, "QHdr must fit in 64B");

static inline QHdr *hdr_of(void *p) {
    return (QHdr *)((char *)p - Q_ALIGN);
}
static inline int hdr_valid(const void *p) {
    if (!p) return 0;
    const QHdr *h = (const QHdr *)((const char *)p - Q_ALIGN);
    return h->magic == Q_MEM_MAGIC;
}

/* 底层 64 字节对齐分配（不记账）。返回用户指针。 */
static void *raw_alloc(size_t bytes, int zero) {
    size_t total = (size_t)Q_ALIGN + bytes;
    total = (total + Q_ALIGN - 1u) & ~((size_t)Q_ALIGN - 1u);
    void *raw = NULL;
#if defined(__linux__)
    if (posix_memalign(&raw, Q_ALIGN, total) != 0) raw = NULL;
#else
    raw = malloc(total + Q_ALIGN);
#endif
    if (!raw) return NULL;
    QHdr *h = (QHdr *)raw;
    h->magic = Q_MEM_MAGIC;
    h->bytes = bytes;
    h->from_arena = 0;
    h->_pad = 0;
    void *user = (char *)raw + Q_ALIGN;
    if (zero) memset(user, 0, bytes);
    return user;
}
static void raw_free(void *user) {
    if (!user) return;
    QHdr *h = hdr_of(user);
    h->magic = 0;
    free((void *)h);
}

/* ---------------- 一、预算治理 ---------------- */

static long long g_soft_limit = 0;                 /* 0 = 用默认 */
static long long g_tracked    = 0;                 /* 原子 */
static long long g_peak       = 0;                 /* 原子 */

static long long read_first_ll(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    long long v = -1;
    if (fscanf(f, "%lld", &v) != 1) v = -1;
    fclose(f);
    return v;
}

long long q_mem_budget_bytes(void) {
    const QDeviceInfo *d = q_device();
    long long b = d ? d->mem_budget_bytes : 0;
    if (b <= 0) b = 2LL << 30;   /* 探测失败：保守假设 2GiB */
    return b;
}

/* cgroup v2 / v1 剩余量 + /proc/meminfo MemAvailable，取小 */
long long q_mem_available_bytes(void) {
    long long avail = -1;

    /* cgroup v2 */
    long long cmax = read_first_ll("/sys/fs/cgroup/memory.max");
    long long ccur = read_first_ll("/sys/fs/cgroup/memory.current");
    if (cmax > 0 && ccur >= 0 && cmax < (1LL << 62)) {
        long long left = cmax - ccur;
        if (left < 0) left = 0;
        avail = left;
    } else {
        /* cgroup v1 */
        long long v1max = read_first_ll("/sys/fs/cgroup/memory/memory.limit_in_bytes");
        long long v1cur = read_first_ll("/sys/fs/cgroup/memory/memory.usage_in_bytes");
        if (v1max > 0 && v1cur >= 0 && v1max < (1LL << 62)) {
            long long left = v1max - v1cur;
            if (left < 0) left = 0;
            avail = left;
        }
    }

    /* /proc/meminfo MemAvailable（内核自己算的可回收总量，比 free 准） */
    FILE *f = fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            long long kb;
            if (sscanf(line, "MemAvailable: %lld kB", &kb) == 1) {
                long long ma = kb * 1024LL;
                if (avail < 0 || ma < avail) avail = ma;
                break;
            }
        }
        fclose(f);
    }
    if (avail < 0) {
        long long b = q_mem_budget_bytes();
        long long t = __atomic_load_n(&g_tracked, __ATOMIC_RELAXED);
        avail = b > t ? b - t : 0;
    }
    return avail;
}

/* 默认软限只解析一次：它在每次分配的 would_fit 路径上，
 * 每次都 getenv + q_device() 会让分配路径慢一个数量级（实测 20000 次 512KiB
 * 分配从 0.3ms 涨到 1.8ms，池化收益被自己的开销吃光）。 */
static long long g_soft_default = 0;

static long long soft_limit_default(void) {
    long long c = __atomic_load_n(&g_soft_default, __ATOMIC_RELAXED);
    if (c > 0) return c;
    const char *env = getenv("QUANTA_MEM_LIMIT");
    if (env && *env) {
        char *end = NULL;
        double val = strtod(env, &end);
        long long mul = 1;
        if (end && *end) {
            if (*end == 'k' || *end == 'K') mul = 1LL << 10;
            else if (*end == 'm' || *end == 'M') mul = 1LL << 20;
            else if (*end == 'g' || *end == 'G') mul = 1LL << 30;
        }
        long long r = (long long)(val * (double)mul);
        if (r > 0) { __atomic_store_n(&g_soft_default, r, __ATOMIC_RELAXED); return r; }
    }
    /* 默认 80%：余下 20% 给 GEMM pack 缓冲 / OpenMP 线程栈 / libc 碎片 / 页表 */
    c = (long long)((double)q_mem_budget_bytes() * 0.80);
    if (c <= 0) c = 1LL << 30;
    __atomic_store_n(&g_soft_default, c, __ATOMIC_RELAXED);
    return c;
}

long long q_mem_soft_limit(void) {
    long long s = __atomic_load_n(&g_soft_limit, __ATOMIC_RELAXED);
    return s > 0 ? s : soft_limit_default();
}
void q_mem_set_soft_limit(long long bytes) {
    __atomic_store_n(&g_soft_limit, bytes < 0 ? 0 : bytes, __ATOMIC_RELAXED);
}

long long q_mem_tracked_bytes(void) { return __atomic_load_n(&g_tracked, __ATOMIC_RELAXED); }
long long q_mem_peak_bytes(void)    { return __atomic_load_n(&g_peak, __ATOMIC_RELAXED); }
void      q_mem_reset_peak(void) {
    __atomic_store_n(&g_peak, __atomic_load_n(&g_tracked, __ATOMIC_RELAXED), __ATOMIC_RELAXED);
}

long long q_mem_rss_bytes(void) {
#if defined(__linux__)
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) return -1;
    long long total = 0, res = 0;
    int got = fscanf(f, "%lld %lld", &total, &res);
    fclose(f);
    if (got != 2) return -1;
    return res * (long long)sysconf(_SC_PAGESIZE);
#else
    return -1;
#endif
}

static void track_add(long long d) {
    long long now = __atomic_add_fetch(&g_tracked, d, __ATOMIC_RELAXED);
    if (d > 0) {
        long long pk = __atomic_load_n(&g_peak, __ATOMIC_RELAXED);
        while (now > pk) {
            if (__atomic_compare_exchange_n(&g_peak, &pk, now, 0,
                                            __ATOMIC_RELAXED, __ATOMIC_RELAXED)) break;
        }
    }
}

double q_mem_pressure(void) {
    long long lim = q_mem_soft_limit();
    long long t   = q_mem_tracked_bytes();
    double p1 = lim > 0 ? (double)t / (double)lim : 0.0;
    /* 第二个视角：系统真实可用度。别人把内存吃了我们也得知道。 */
    long long budget = q_mem_budget_bytes();
    long long avail  = q_mem_available_bytes();
    double p2 = budget > 0 ? 1.0 - (double)avail / (double)budget : 0.0;
    double p = p1 > p2 ? p1 : p2;
    if (p < 0.0) p = 0.0;
    if (p > 1.0) p = 1.0;
    return p;
}

int q_mem_would_fit(size_t nbytes) {
    long long lim = q_mem_soft_limit();
    long long t   = q_mem_tracked_bytes();
    if (t + (long long)nbytes > lim) return 0;
    /* 快路径：跟踪量还在软限一半以下时，不去问系统。
     * q_mem_available_bytes 要读 /sys/fs/cgroup + 解析 /proc/meminfo，
     * 单次约 10~20 微秒；放在每次分配上会主导整条路径的耗时。
     * 只有真的开始吃紧（>50% 软限）才付这个代价 —— 那时准确性比速度重要。 */
    if (t * 2 < lim) return 1;
    long long avail = q_mem_available_bytes();
    if ((long long)nbytes > avail) return 0;
    return 1;
}

void *q_mem_alloc(size_t nbytes) {
    if (nbytes == 0) nbytes = 1;
    if (!q_mem_would_fit(nbytes)) return NULL;
    void *p = raw_alloc(nbytes, 0);
    if (!p) return NULL;
    track_add((long long)nbytes);
    return p;
}
void *q_mem_calloc(size_t nbytes) {
    if (nbytes == 0) nbytes = 1;
    if (!q_mem_would_fit(nbytes)) return NULL;
    void *p = raw_alloc(nbytes, 1);
    if (!p) return NULL;
    track_add((long long)nbytes);
    return p;
}
void *q_mem_alloc_force(size_t nbytes) {
    if (nbytes == 0) nbytes = 1;
    void *p = raw_alloc(nbytes, 0);
    if (!p) return NULL;
    track_add((long long)nbytes);
    return p;
}
void *q_mem_calloc_force(size_t nbytes) {
    if (nbytes == 0) nbytes = 1;
    void *p = raw_alloc(nbytes, 1);
    if (!p) return NULL;
    track_add((long long)nbytes);
    return p;
}
void q_mem_free(void *p) {
    if (!p) return;
    if (!hdr_valid(p)) { /* 头部魔数不符：契约被违反，宁可泄漏也不错释放 */ return; }
    QHdr *h = hdr_of(p);
    track_add(-(long long)h->bytes);
    raw_free(p);
}
size_t q_mem_usable(const void *p) {
    if (!hdr_valid(p)) return 0;
    return ((const QHdr *)((const char *)p - Q_ALIGN))->bytes;
}

int q_mem_fit_batch(long long bytes_per_sample, int desired_batch) {
    if (bytes_per_sample <= 0) return desired_batch > 0 ? desired_batch : 1;
    if (desired_batch < 1) desired_batch = 1;
    long long lim  = q_mem_soft_limit();
    long long used = q_mem_tracked_bytes();
    long long room = lim - used;
    long long avail = q_mem_available_bytes();
    if (avail < room) room = avail;
    if (room <= 0) return 1;
    long long fit = room / bytes_per_sample;
    if (fit < 1) fit = 1;
    if (fit > desired_batch) fit = desired_batch;
    return (int)fit;
}

/* ---------------- 二、Size-class 复用池 ----------------
 * 设计取舍：用「精确字节数」而非 2 的幂做桶键。
 *   理由：训练循环里每层每步的激活形状完全重复，精确键命中率接近 100%
 *   且零内部碎片；而 2 的幂分桶平均浪费 33%，对 8GiB 预算是不可接受的税。
 *   代价是不同尺寸多时桶表可能填满 —— 此时退化为直通 malloc（正确但无加速），
 *   并在 stats 里如实计入 n_reject。 */

#define Q_BUCKETS 2048u          /* 开放寻址表容量（2 的幂） */

typedef struct {
    size_t key;        /* 块字节数；0 = 空槽 */
    void  *head;       /* 闲置块单链表；链指针存在块自身前 8 字节 */
    long long n;       /* 链上块数 */
} QBucket;

static QBucket   g_buckets[Q_BUCKETS];
static QSpin     g_arena_lk;
static long long g_arena_cap      = 0;
static long long g_pooled_bytes   = 0;
static long long g_live_bytes     = 0;
static long long g_live_peak      = 0;
static long long g_n_alloc = 0, g_n_hit = 0, g_n_miss = 0, g_n_release = 0, g_n_reject = 0;

static inline size_t bucket_hash(size_t k) {
    /* splitmix64 finalizer：尺寸多为 4096 的倍数，低位全零，必须打散 */
    uint64_t x = (uint64_t)k;
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (size_t)(x & (Q_BUCKETS - 1u));
}
/* 找到 key 的槽；create=1 时可占用空槽。找不到返回 NULL。 */
static QBucket *bucket_find(size_t key, int create) {
    size_t i = bucket_hash(key);
    for (size_t probe = 0; probe < Q_BUCKETS; probe++) {
        QBucket *b = &g_buckets[(i + probe) & (Q_BUCKETS - 1u)];
        if (b->key == key) return b;
        if (b->key == 0) {
            if (!create) return NULL;
            b->key = key; b->head = NULL; b->n = 0;
            return b;
        }
    }
    return NULL;   /* 表满 */
}

/* ASAN 下默认关池：池化把 use-after-free 变成合法复用，会让 ASAN 失明。
 * 正确性门禁的价值高于这点性能，所以构建期就决定，不给用户踩坑的机会。 */
#if defined(__SANITIZE_ADDRESS__) || defined(__has_feature_address_sanitizer__)
static int g_arena_off = 1;
#else
static int g_arena_off = -1;   /* -1 = 未决，首次使用时读环境变量 */
#endif

void q_arena_disable(int off) { __atomic_store_n(&g_arena_off, off ? 1 : 0, __ATOMIC_RELAXED); }
int  q_arena_disabled(void) {
    int v = __atomic_load_n(&g_arena_off, __ATOMIC_RELAXED);
    if (v >= 0) return v;
    const char *e = getenv("QUANTA_ARENA_OFF");
    v = (e && *e && *e != '0') ? 1 : 0;
    __atomic_store_n(&g_arena_off, v, __ATOMIC_RELAXED);
    return v;
}

static long long g_arena_cap_default = 0;
long long q_arena_cap(void) {
    long long c = __atomic_load_n(&g_arena_cap, __ATOMIC_RELAXED);
    if (c > 0) return c;
    c = __atomic_load_n(&g_arena_cap_default, __ATOMIC_RELAXED);
    if (c > 0) return c;
    const char *env = getenv("QUANTA_ARENA_CAP");
    if (env && *env) {
        long long v = atoll(env);
        if (v > 0) { __atomic_store_n(&g_arena_cap_default, v, __ATOMIC_RELAXED); return v; }
    }
    c = (long long)((double)q_mem_budget_bytes() * 0.25);
    if (c <= 0) c = 1LL << 28;
    __atomic_store_n(&g_arena_cap_default, c, __ATOMIC_RELAXED);
    return c;
}
void q_arena_set_cap(long long bytes) {
    __atomic_store_n(&g_arena_cap, bytes < 0 ? 0 : bytes, __ATOMIC_RELAXED);
}

void *q_arena_alloc(size_t nbytes) {
    if (nbytes < sizeof(void *)) nbytes = sizeof(void *);   /* 需容纳链指针 */
    if (q_arena_disabled()) return q_mem_alloc_force(nbytes);
    q_lock(&g_arena_lk);
    g_n_alloc++;
    QBucket *b = bucket_find(nbytes, 0);
    if (b && b->head) {
        void *p = b->head;
        b->head = *(void **)p;      /* 弹出链头 */
        b->n--;
        g_pooled_bytes -= (long long)nbytes;
        g_live_bytes   += (long long)nbytes;
        if (g_live_bytes > g_live_peak) g_live_peak = g_live_bytes;
        g_n_hit++;
        q_unlock(&g_arena_lk);
        QHdr *h = hdr_of(p);
        h->from_arena = 1;
        return p;                    /* 复用块：已缺页，无需再 memset */
    }
    g_n_miss++;
    q_unlock(&g_arena_lk);

    if (!q_mem_would_fit(nbytes)) {
        /* 预算吃紧：先把池里闲置的还给系统再试一次 */
        q_arena_reset();
        if (!q_mem_would_fit(nbytes)) {
            q_lock(&g_arena_lk); g_n_reject++; q_unlock(&g_arena_lk);
            return NULL;
        }
    }
    void *p = raw_alloc(nbytes, 0);
    if (!p) {
        q_lock(&g_arena_lk); g_n_reject++; q_unlock(&g_arena_lk);
        return NULL;
    }
    hdr_of(p)->from_arena = 1;
    track_add((long long)nbytes);
    q_lock(&g_arena_lk);
    g_live_bytes += (long long)nbytes;
    if (g_live_bytes > g_live_peak) g_live_peak = g_live_bytes;
    q_unlock(&g_arena_lk);
    return p;
}

void *q_arena_calloc(size_t nbytes) {
    void *p = q_arena_alloc(nbytes);
    if (p) memset(p, 0, nbytes);      /* 复用块是脏的，必须显式清零。
                                       * 仍比 calloc 快：页已驻留，memset 走
                                       * 缓存带宽（~10GB/s），而新页缺页只有 2~3GB/s。 */
    return p;
}

void q_arena_release(void *p) {
    if (!p) return;
    if (!hdr_valid(p)) return;
    QHdr *h = hdr_of(p);
    if (!h->from_arena) { q_mem_free(p); return; }   /* 非池块：直还系统 */
    size_t nbytes = h->bytes;
    long long cap = q_arena_cap();

    q_lock(&g_arena_lk);
    g_n_release++;
    g_live_bytes -= (long long)nbytes;
    if (g_live_bytes < 0) g_live_bytes = 0;
    if (g_pooled_bytes + (long long)nbytes <= cap) {
        QBucket *b = bucket_find(nbytes, 1);
        if (b) {
            *(void **)p = b->head;   /* 压入链头 */
            b->head = p;
            b->n++;
            g_pooled_bytes += (long long)nbytes;
            q_unlock(&g_arena_lk);
            return;                  /* 留在池里，不还给系统 */
        }
    }
    q_unlock(&g_arena_lk);
    /* 超池上限或桶表满：真正释放 */
    track_add(-(long long)nbytes);
    raw_free(p);
}

/* 统一释放：按块头的 from_arena 标记路由。张量析构只需调这一个函数。 */
void q_mem_release(void *p) {
    if (!p) return;
    if (!hdr_valid(p)) return;
    if (hdr_of(p)->from_arena) q_arena_release(p);
    else                       q_mem_free(p);
}

void q_arena_reset(void) {
    /* 先在锁内摘走整张表，再在锁外 free —— 避免持锁做 syscall */
    void *drain[Q_BUCKETS];
    size_t ndrain = 0;
    q_lock(&g_arena_lk);
    for (size_t i = 0; i < Q_BUCKETS; i++) {
        if (g_buckets[i].head) { drain[ndrain++] = g_buckets[i].head; }
        g_buckets[i].head = NULL;
        g_buckets[i].n = 0;
        g_buckets[i].key = 0;
    }
    long long freed_acct = g_pooled_bytes;
    g_pooled_bytes = 0;
    q_unlock(&g_arena_lk);
    (void)freed_acct;

    for (size_t i = 0; i < ndrain; i++) {
        void *p = drain[i];
        while (p) {
            void *nx = *(void **)p;
            size_t nb = hdr_valid(p) ? hdr_of(p)->bytes : 0;
            track_add(-(long long)nb);
            raw_free(p);
            p = nx;
        }
    }
}

void q_arena_stats(QArenaStats *out) {
    if (!out) return;
    q_lock(&g_arena_lk);
    out->live_bytes      = g_live_bytes;
    out->pooled_bytes    = g_pooled_bytes;
    out->peak_live_bytes = g_live_peak;
    out->n_alloc   = g_n_alloc;
    out->n_hit     = g_n_hit;
    out->n_miss    = g_n_miss;
    out->n_release = g_n_release;
    out->n_reject  = g_n_reject;
    q_unlock(&g_arena_lk);
    out->cap_bytes = q_arena_cap();
}
double q_arena_hit_rate(void) {
    QArenaStats s;
    q_arena_stats(&s);
    return s.n_alloc > 0 ? (double)s.n_hit / (double)s.n_alloc : 0.0;
}

/* ---------------- 三、张量换出（offload） ----------------
 * 关键洞察：匿名页（malloc）在内存压力下只能被 OOM killer 处理；
 * 而 MAP_SHARED 文件页是干净可回收的 —— 内核可以随时丢弃并在缺页时读回。
 * 所以「就地 mmap 化」等于把不可回收内存换成可回收内存，
 * 在不改任何算子代码的前提下，让进程从"被杀"变成"变慢"。
 *
 * 实现要点：单个可增长的后备文件 + 页对齐 bump 分配器。
 *   若每个张量各开一个文件，映射数一多 fd 就爆；单文件多偏移只占 1 个 fd。 */

static char       g_swap_dir[512] = {0};
static int        g_swap_dir_init = 0;
static int        g_swap_is_ram   = 0;   /* 1 = tmpfs/ramfs，换出无意义（会如实警告） */
static int        g_swap_fd       = -1;
static char       g_swap_path[640] = {0};
static long long  g_swap_off      = 0;   /* bump 指针（页对齐） */
static long long  g_swap_len      = 0;   /* 已 ftruncate 的长度 */
static long long  g_bytes_out     = 0;
static long long  g_bytes_out_peak = 0;
static QSpin      g_swap_lk;
static unsigned long long g_touch_clock = 0;

typedef struct {
    Tensor   *key;            /* 身份标识；cleanup 时绝不解引用（可能已被 free） */
    void     *map_ptr;        /* MMAP 模式映射基址 */
    size_t    map_len;        /* 映射长度（页对齐） */
    long long file_off;       /* 后备文件偏移 */
    size_t    bytes;          /* 有效数据字节 */
    int       ndim;
    int       shape[Q_MAX_DIM];
    QSwapMode mode;
    int       tracked;        /* 参与 LRU */
    int       state;          /* 0=空 1=占用 2=墓碑 */
    unsigned long long touch;
} QSwapEnt;

static QSwapEnt *g_ents = NULL;
static size_t    g_ents_cap = 0;      /* 2 的幂 */
static size_t    g_ents_n   = 0;      /* 占用数（含墓碑不计） */
static size_t    g_ents_used = 0;     /* 占用 + 墓碑 */
static int       g_atexit_hooked = 0;

static inline size_t ptr_hash(const void *p) {
    uint64_t x = (uint64_t)(uintptr_t)p;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return (size_t)x;
}

static void ents_rehash(size_t newcap);

/* 需持 g_swap_lk */
static QSwapEnt *ent_find(const Tensor *t, int create) {
    if (g_ents_cap == 0) {
        if (!create) return NULL;
        ents_rehash(256);
        if (g_ents_cap == 0) return NULL;
    }
    if (create && (g_ents_used + 1) * 10 >= g_ents_cap * 7) {
        ents_rehash(g_ents_cap * 2);
        if (g_ents_cap == 0) return NULL;
    }
    size_t mask = g_ents_cap - 1;
    size_t i = ptr_hash(t) & mask;
    QSwapEnt *tomb = NULL;
    for (size_t probe = 0; probe < g_ents_cap; probe++) {
        QSwapEnt *e = &g_ents[(i + probe) & mask];
        if (e->state == 1 && e->key == (Tensor *)t) return e;
        if (e->state == 2 && !tomb) tomb = e;
        if (e->state == 0) {
            if (!create) return NULL;
            QSwapEnt *slot = tomb ? tomb : e;
            if (slot->state == 0) g_ents_used++;
            memset(slot, 0, sizeof(*slot));
            slot->key = (Tensor *)t;
            slot->state = 1;
            slot->mode = Q_SWAP_NONE;
            g_ents_n++;
            return slot;
        }
    }
    return NULL;
}

static void ents_rehash(size_t newcap) {
    QSwapEnt *old = g_ents;
    size_t oldcap = g_ents_cap;
    QSwapEnt *ne = (QSwapEnt *)calloc(newcap, sizeof(QSwapEnt));
    if (!ne) return;                 /* 扩容失败：保持原表，后续 create 可能失败但不崩 */
    g_ents = ne; g_ents_cap = newcap; g_ents_n = 0; g_ents_used = 0;
    if (old) {
        size_t mask = newcap - 1;
        for (size_t j = 0; j < oldcap; j++) {
            if (old[j].state != 1) continue;
            size_t i = ptr_hash(old[j].key) & mask;
            for (size_t probe = 0; probe < newcap; probe++) {
                QSwapEnt *e = &g_ents[(i + probe) & mask];
                if (e->state == 0) { *e = old[j]; g_ents_n++; g_ents_used++; break; }
            }
        }
        free(old);
    }
}

/* 需持 g_swap_lk */
static void ent_erase(QSwapEnt *e) {
    memset(e, 0, sizeof(*e));
    e->state = 2;               /* 墓碑 */
    if (g_ents_n > 0) g_ents_n--;
}

const char *q_offload_dir(void) {
    if (!g_swap_dir_init) {
        const char *d = getenv("QUANTA_SWAP_DIR");
        if (!d || !*d) d = getenv("TMPDIR");
        if (!d || !*d) d = "/tmp";
        snprintf(g_swap_dir, sizeof(g_swap_dir), "%s", d);
        g_swap_dir_init = 1;
#if defined(__linux__)
        struct statfs sfb;
        if (statfs(g_swap_dir, &sfb) == 0) {
            unsigned long ty = (unsigned long)sfb.f_type;
            g_swap_is_ram = (ty == (unsigned long)TMPFS_MAGIC ||
                             ty == (unsigned long)RAMFS_MAGIC) ? 1 : 0;
        }
#endif
    }
    return g_swap_dir;
}

int q_offload_set_dir(const char *dir) {
    if (!dir || !*dir) return -1;
#if defined(__linux__)
    struct stat st;
    if (stat(dir, &st) != 0 || !S_ISDIR(st.st_mode)) return -1;
    if (access(dir, W_OK) != 0) return -1;
#endif
    q_offload_cleanup();
    q_lock(&g_swap_lk);
    snprintf(g_swap_dir, sizeof(g_swap_dir), "%s", dir);
    g_swap_dir_init = 1;
    g_swap_is_ram = 0;
#if defined(__linux__)
    struct statfs sfb;
    if (statfs(g_swap_dir, &sfb) == 0) {
        unsigned long ty = (unsigned long)sfb.f_type;
        g_swap_is_ram = (ty == (unsigned long)TMPFS_MAGIC ||
                         ty == (unsigned long)RAMFS_MAGIC) ? 1 : 0;
    }
#endif
    q_unlock(&g_swap_lk);
    return 0;
}

/* 换出目录是否为内存文件系统（换出到 tmpfs 不省内存，只是搬家） */
int q_offload_dir_is_ram(void) { (void)q_offload_dir(); return g_swap_is_ram; }

#if Q_HAVE_MMAP
static long long page_up(long long v) {
    long long ps = (long long)sysconf(_SC_PAGESIZE);
    return (v + ps - 1) / ps * ps;
}

/* 需持 g_swap_lk。确保后备文件已打开。 */
static int swap_file_ready(void) {
    if (g_swap_fd >= 0) return 0;
    const char *dir = q_offload_dir();
    snprintf(g_swap_path, sizeof(g_swap_path), "%s/quanta_swap_%d_XXXXXX", dir, (int)getpid());
    int fd = mkstemp(g_swap_path);
    if (fd < 0) return -1;
    /* 立刻 unlink：进程退出（含崩溃）内核自动回收磁盘，不留垃圾 */
    unlink(g_swap_path);
    g_swap_fd = fd;
    g_swap_off = 0;
    g_swap_len = 0;
    if (!g_atexit_hooked) { atexit(q_offload_cleanup); g_atexit_hooked = 1; }
    return 0;
}

/* 需持 g_swap_lk。分配一段页对齐的文件空间并把数据写进去。 */
static int swap_write(const void *src, size_t bytes, long long *out_off, size_t *out_len) {
    if (swap_file_ready() != 0) return -1;
    long long len = page_up((long long)bytes);
    long long off = g_swap_off;
    if (off + len > g_swap_len) {
        if (ftruncate(g_swap_fd, off + len) != 0) return -1;
        g_swap_len = off + len;
    }
    size_t done = 0;
    while (done < bytes) {
        ssize_t w = pwrite(g_swap_fd, (const char *)src + done, bytes - done,
                           (off_t)(off + (long long)done));
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return -1;
        }
        done += (size_t)w;
    }
    g_swap_off = off + len;
    *out_off = off;
    *out_len = (size_t)len;
    return 0;
}
#endif /* Q_HAVE_MMAP */

int q_offload_tensor(Tensor *t) {
#if !Q_HAVE_MMAP
    (void)t; return -1;
#else
    if (!t || !t->data || t->size <= 0) return -1;
    size_t bytes = (size_t)t->size * sizeof(float);
    q_lock(&g_swap_lk);
    QSwapEnt *e = ent_find(t, 1);
    if (!e) { q_unlock(&g_swap_lk); return -1; }
    if (e->mode != Q_SWAP_NONE) { q_unlock(&g_swap_lk); return 0; }  /* 已换出 */
    long long off = 0; size_t len = 0;
    if (swap_write(t->data, bytes, &off, &len) != 0) {
        if (!e->tracked) ent_erase(e);
        q_unlock(&g_swap_lk);
        return -1;
    }
    e->file_off = off; e->map_len = len; e->map_ptr = NULL;
    e->bytes = bytes; e->mode = Q_SWAP_COPY;
    e->ndim = t->ndim;
    for (int i = 0; i < t->ndim && i < Q_MAX_DIM; i++) e->shape[i] = t->shape[i];
    g_bytes_out += (long long)bytes;
    if (g_bytes_out > g_bytes_out_peak) g_bytes_out_peak = g_bytes_out;
    q_unlock(&g_swap_lk);

    /* 真正释放内存：这一步才是省内存的地方。
     * 契约：owns_data=1 的张量数据一律由 q_tensor.c 经 q_mem_calloc_force 分配，
     * 所以这里可以直接 q_mem_free。曾经这里做「读 p-64 探魔数」的自动判别，
     * 对 64MiB 张量会踩到 glibc mmap 区之前的未映射页而段错误 —— 探测本身就是 bug。 */
    if (t->owns_data) q_mem_release(t->data);
    t->data = NULL;
    return 0;
#endif
}

int q_reload_tensor(Tensor *t) {
#if !Q_HAVE_MMAP
    (void)t; return -1;
#else
    if (!t) return -1;
    q_lock(&g_swap_lk);
    QSwapEnt *e = ent_find(t, 0);
    if (!e || e->mode != Q_SWAP_COPY) { q_unlock(&g_swap_lk); return -1; }
    long long off = e->file_off;
    size_t bytes = e->bytes;
    q_unlock(&g_swap_lk);

    void *mem = q_mem_alloc(bytes);
    if (!mem) mem = malloc(bytes);        /* 超软限也要给一次机会：换回失败=数据丢失 */
    if (!mem) return -1;
    size_t done = 0;
    while (done < bytes) {
        ssize_t r = pread(g_swap_fd, (char *)mem + done, bytes - done,
                          (off_t)(off + (long long)done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            q_mem_free(mem);
            return -1;
        }
        done += (size_t)r;
    }
    t->data = (float *)mem;
    t->owns_data = 1;

    q_lock(&g_swap_lk);
    e = ent_find(t, 0);
    if (e) {
        g_bytes_out -= (long long)e->bytes;
        if (g_bytes_out < 0) g_bytes_out = 0;
        e->mode = Q_SWAP_NONE;
        e->touch = ++g_touch_clock;
        if (!e->tracked) ent_erase(e);
    }
    q_unlock(&g_swap_lk);
    return 0;
#endif
}

int q_mmap_tensor(Tensor *t) {
#if !Q_HAVE_MMAP
    (void)t; return -1;
#else
    if (!t || !t->data || t->size <= 0) return -1;
    size_t bytes = (size_t)t->size * sizeof(float);
    long long ps = (long long)sysconf(_SC_PAGESIZE);
    if ((long long)bytes < ps) return -1;      /* 不足一页：映射开销大于收益 */

    q_lock(&g_swap_lk);
    QSwapEnt *e = ent_find(t, 1);
    if (!e) { q_unlock(&g_swap_lk); return -1; }
    if (e->mode != Q_SWAP_NONE) { q_unlock(&g_swap_lk); return 0; }
    long long off = 0; size_t len = 0;
    if (swap_write(t->data, bytes, &off, &len) != 0) {
        if (!e->tracked) ent_erase(e);
        q_unlock(&g_swap_lk);
        return -1;
    }
    void *m = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, g_swap_fd, (off_t)off);
    if (m == MAP_FAILED) {
        if (!e->tracked) ent_erase(e);
        q_unlock(&g_swap_lk);
        return -1;
    }
    e->file_off = off; e->map_ptr = m; e->map_len = len;
    e->bytes = bytes; e->mode = Q_SWAP_MMAP;
    e->ndim = t->ndim;
    for (int i = 0; i < t->ndim && i < Q_MAX_DIM; i++) e->shape[i] = t->shape[i];
    g_bytes_out += (long long)bytes;
    if (g_bytes_out > g_bytes_out_peak) g_bytes_out_peak = g_bytes_out;
    q_unlock(&g_swap_lk);

    /* 释放匿名内存，指针改指文件映射：地址变了但语义完全不变 */
    float *old = t->data;
    int owned = t->owns_data;
    t->data = (float *)m;
    t->owns_data = 0;              /* 析构不再 free；映射由本模块回收 */
    if (owned) q_mem_release(old);
    /* 告诉内核这块是顺序访问、可随时回收：反向只读一遍，不必留在 RSS 里 */
    madvise(m, len, MADV_SEQUENTIAL);
    return 0;
#endif
}

int q_unmap_tensor(Tensor *t) {
#if !Q_HAVE_MMAP
    (void)t; return -1;
#else
    if (!t) return -1;
    q_lock(&g_swap_lk);
    QSwapEnt *e = ent_find(t, 0);
    if (!e || e->mode != Q_SWAP_MMAP || !e->map_ptr) { q_unlock(&g_swap_lk); return -1; }
    void *m = e->map_ptr; size_t len = e->map_len, bytes = e->bytes;
    q_unlock(&g_swap_lk);

    void *mem = q_mem_alloc(bytes);
    if (!mem) mem = malloc(bytes);
    if (!mem) return -1;
    memcpy(mem, m, bytes);
    t->data = (float *)mem;
    t->owns_data = 1;
    munmap(m, len);

    q_lock(&g_swap_lk);
    e = ent_find(t, 0);
    if (e) {
        g_bytes_out -= (long long)e->bytes;
        if (g_bytes_out < 0) g_bytes_out = 0;
        e->mode = Q_SWAP_NONE; e->map_ptr = NULL;
        e->touch = ++g_touch_clock;
        if (!e->tracked) ent_erase(e);
    }
    q_unlock(&g_swap_lk);
    return 0;
#endif
}

QSwapMode q_swap_mode_of(const Tensor *t) {
    if (!t) return Q_SWAP_NONE;
    q_lock(&g_swap_lk);
    QSwapEnt *e = ent_find(t, 0);
    QSwapMode m = e ? e->mode : Q_SWAP_NONE;
    q_unlock(&g_swap_lk);
    return m;
}
long long q_offload_bytes_out(void) {
    q_lock(&g_swap_lk); long long v = g_bytes_out; q_unlock(&g_swap_lk); return v;
}
long long q_offload_peak_bytes_out(void) {
    q_lock(&g_swap_lk); long long v = g_bytes_out_peak; q_unlock(&g_swap_lk); return v;
}

void q_offload_forget(Tensor *t) {
    if (!t) return;
#if Q_HAVE_MMAP
    q_lock(&g_swap_lk);
    QSwapEnt *e = ent_find(t, 0);
    if (e) {
        if (e->mode == Q_SWAP_MMAP && e->map_ptr) munmap(e->map_ptr, e->map_len);
        if (e->mode != Q_SWAP_NONE) {
            g_bytes_out -= (long long)e->bytes;
            if (g_bytes_out < 0) g_bytes_out = 0;
        }
        ent_erase(e);
    }
    q_unlock(&g_swap_lk);
#endif
}

void q_offload_cleanup(void) {
#if Q_HAVE_MMAP
    q_lock(&g_swap_lk);
    for (size_t i = 0; i < g_ents_cap; i++) {
        QSwapEnt *e = &g_ents[i];
        if (e->state != 1) continue;
        if (e->mode == Q_SWAP_MMAP && e->map_ptr) munmap(e->map_ptr, e->map_len);
        memset(e, 0, sizeof(*e));
    }
    g_ents_n = 0; g_ents_used = 0;
    if (g_ents) { free(g_ents); g_ents = NULL; g_ents_cap = 0; }
    if (g_swap_fd >= 0) {
        if (ftruncate(g_swap_fd, 0) != 0) { /* 尽力而为 */ }
        close(g_swap_fd);
        g_swap_fd = -1;
    }
    g_swap_off = 0; g_swap_len = 0; g_bytes_out = 0;
    q_unlock(&g_swap_lk);
#endif
}

/* --- LRU --- */
void q_offload_track(Tensor *t) {
    if (!t) return;
    q_lock(&g_swap_lk);
    QSwapEnt *e = ent_find(t, 1);
    if (e) { e->tracked = 1; e->touch = ++g_touch_clock; }
    q_unlock(&g_swap_lk);
}
void q_offload_touch(Tensor *t) {
    if (!t) return;
    q_lock(&g_swap_lk);
    QSwapEnt *e = ent_find(t, 0);
    if (e) e->touch = ++g_touch_clock;
    q_unlock(&g_swap_lk);
}
void q_offload_untrack(Tensor *t) {
    if (!t) return;
    q_lock(&g_swap_lk);
    QSwapEnt *e = ent_find(t, 0);
    if (e) {
        e->tracked = 0;
        if (e->mode == Q_SWAP_NONE) ent_erase(e);
    }
    q_unlock(&g_swap_lk);
}

long long q_offload_evict(long long want_bytes, QSwapMode mode) {
    if (want_bytes <= 0) return 0;
    if (mode != Q_SWAP_COPY && mode != Q_SWAP_MMAP) mode = Q_SWAP_MMAP;
    long long freed = 0;
    while (freed < want_bytes) {
        /* 选最久未访问、当前在内存中的被跟踪张量 */
        Tensor *victim = NULL;
        unsigned long long best = ~0ULL;
        q_lock(&g_swap_lk);
        for (size_t i = 0; i < g_ents_cap; i++) {
            QSwapEnt *e = &g_ents[i];
            if (e->state != 1 || !e->tracked) continue;
            if (e->mode != Q_SWAP_NONE) continue;
            if (e->touch < best) { best = e->touch; victim = e->key; }
        }
        q_unlock(&g_swap_lk);
        if (!victim) break;
        long long sz = (long long)victim->size * (long long)sizeof(float);
        int rc = (mode == Q_SWAP_COPY) ? q_offload_tensor(victim) : q_mmap_tensor(victim);
        if (rc != 0) {
            /* 换不出去（比如太小/失败）：临时置为最新以免死循环 */
            q_lock(&g_swap_lk);
            QSwapEnt *e = ent_find(victim, 0);
            if (e) e->touch = ++g_touch_clock;
            q_unlock(&g_swap_lk);
            /* 若所有候选都换不出，下一轮 victim 仍会被选到 —— 用计数保护 */
            static int fail_guard = 0;
            if (++fail_guard > 64) { fail_guard = 0; break; }
            continue;
        }
        freed += sz;
    }
    return freed;
}

long long q_offload_relieve(double high_water, QSwapMode mode) {
    if (high_water <= 0.0 || high_water >= 1.0) high_water = 0.85;
    double p = q_mem_pressure();
    if (p <= high_water) return 0;
    long long lim = q_mem_soft_limit();
    long long target = (long long)((p - high_water) * (double)lim);
    if (target < (1LL << 20)) target = 1LL << 20;
    return q_offload_evict(target, mode);
}

/* ---------------- 四、计算图激活换出 ---------------- */
/* 从 root 出发沿 prev 遍历本图（不用全局链表：那会误伤其他图/参数）。
 * 用局部 visited 哈希集，不复用 Var.visit —— 那是 autograd 拓扑的字段，
 * 借用会破坏并发/嵌套 backward 的正确性。 */

typedef struct { const void **slot; size_t cap, n; } PtrSet;
static int pset_init(PtrSet *s, size_t cap) {
    size_t c = 64; while (c < cap * 2) c <<= 1;
    s->slot = (const void **)calloc(c, sizeof(void *));
    if (!s->slot) return -1;
    s->cap = c; s->n = 0; return 0;
}
static int pset_add(PtrSet *s, const void *p) {   /* 1=新加入 0=已存在 */
    if (s->n * 10 >= s->cap * 7) {
        size_t nc = s->cap * 2;
        const void **ns = (const void **)calloc(nc, sizeof(void *));
        if (ns) {
            for (size_t i = 0; i < s->cap; i++) {
                if (!s->slot[i]) continue;
                size_t j = ptr_hash(s->slot[i]) & (nc - 1);
                while (ns[j]) j = (j + 1) & (nc - 1);
                ns[j] = s->slot[i];
            }
            free(s->slot); s->slot = ns; s->cap = nc;
        }
    }
    size_t m = s->cap - 1, i = ptr_hash(p) & m;
    while (s->slot[i]) { if (s->slot[i] == p) return 0; i = (i + 1) & m; }
    s->slot[i] = p; s->n++; return 1;
}
static void pset_free(PtrSet *s) { free(s->slot); s->slot = NULL; s->cap = s->n = 0; }

/* 遍历图，对每个节点调用 fn。返回累计值。 */
static long long graph_walk(struct Var *root,
                            long long (*fn)(struct Var *, long long),
                            long long arg) {
    if (!root) return 0;
    PtrSet seen;
    if (pset_init(&seen, 256) != 0) return 0;
    size_t cap = 256, sp = 0;
    struct Var **stack = (struct Var **)calloc(cap, sizeof(struct Var *));
    if (!stack) { pset_free(&seen); return 0; }
    stack[sp++] = root;
    pset_add(&seen, root);
    long long acc = 0;
    while (sp > 0) {
        struct Var *v = stack[--sp];
        if (v != root) acc += fn(v, arg);
        for (int i = 0; i < v->nprev; i++) {
            struct Var *p = v->prev[i];
            if (!p) continue;
            if (!pset_add(&seen, p)) continue;
            if (sp >= cap) {
                cap *= 2;
                struct Var **ns = (struct Var **)realloc(stack, cap * sizeof(struct Var *));
                if (!ns) { free(stack); pset_free(&seen); return acc; }
                stack = ns;
            }
            stack[sp++] = p;
        }
    }
    free(stack);
    pset_free(&seen);
    return acc;
}

static long long act_count(struct Var *v, long long arg) {
    (void)arg;
    if (v->persistent) return 0;                  /* 参数/输入不算激活 */
    long long n = 0;
    if (v->data && v->data->owns_data) n += (long long)v->data->size * 4;
    Tensor *cts[8];
    int nc = op_ctx_tensors(v, cts, 8);
    for (int i = 0; i < nc; i++)
        if (cts[i] && cts[i]->data && cts[i]->owns_data)
            n += (long long)cts[i]->size * 4;
    return n;
}

long long q_graph_activation_bytes(struct Var *root) {
    return graph_walk(root, act_count, 0);
}

static long long act_offload(struct Var *v, long long min_bytes) {
    if (v->persistent) return 0;
    long long done = 0;
    if (v->data && v->data->owns_data &&
        (long long)v->data->size * 4 >= min_bytes) {
        if (q_mmap_tensor(v->data) == 0) done += (long long)v->data->size * 4;
    }
    /* ctx 里的中间张量（RMSNorm/LayerNorm 存的 x 副本、FlashAttn 的 LSE、
     * Dropout 掩码……）常常比 data 更占内存，必须一起换出。 */
    Tensor *cts[8];
    int nc = op_ctx_tensors(v, cts, 8);
    for (int i = 0; i < nc; i++) {
        Tensor *t = cts[i];
        if (t && t->owns_data && (long long)t->size * 4 >= min_bytes) {
            if (q_mmap_tensor(t) == 0) done += (long long)t->size * 4;
        }
    }
    return done;
}

long long q_graph_offload(struct Var *root, long long min_bytes) {
    if (min_bytes <= 0) min_bytes = 1LL << 20;    /* 默认只换 ≥1MiB 的大块 */
    long long ps = (long long)
#if defined(__linux__)
        sysconf(_SC_PAGESIZE);
#else
        4096;
#endif
    if (min_bytes < ps) min_bytes = ps;
    return graph_walk(root, act_offload, min_bytes);
}

long long q_graph_offload_if_needed(struct Var *root, double high_water,
                                    long long min_bytes) {
    if (high_water <= 0.0 || high_water >= 1.0) high_water = 0.75;
    if (q_mem_pressure() <= high_water) return 0;
    return q_graph_offload(root, min_bytes);
}

/* ---------------- 五、诊断 ---------------- */
static void fmt_bytes(long long b, char *out, size_t n) {
    const char *u[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    int i = 0; double v = (double)b;
    while (v >= 1024.0 && i < 4) { v /= 1024.0; i++; }
    snprintf(out, n, "%.2f %s", v, u[i]);
}

void q_mem_report(void) {
    char a[32], b[32], c[32], d[32], e[32], f[32];
    QArenaStats s;
    q_arena_stats(&s);
    fmt_bytes(q_mem_budget_bytes(), a, sizeof(a));
    fmt_bytes(q_mem_soft_limit(),   b, sizeof(b));
    fmt_bytes(q_mem_tracked_bytes(),c, sizeof(c));
    fmt_bytes(q_mem_peak_bytes(),   d, sizeof(d));
    fmt_bytes(q_mem_available_bytes(), e, sizeof(e));
    fmt_bytes(q_mem_rss_bytes(),    f, sizeof(f));
    printf("========== Quanta 内存全景 ==========\n");
    printf("硬预算 min(物理,cgroup) : %s\n", a);
    printf("软限 (拒绝分配阈值)     : %s\n", b);
    printf("跟踪中 / 历史峰值       : %s / %s\n", c, d);
    printf("系统实时可用            : %s\n", e);
    printf("进程 RSS                : %s\n", f);
    printf("内存压力                : %.1f%%\n", q_mem_pressure() * 100.0);
    fmt_bytes(s.live_bytes, a, sizeof(a));
    fmt_bytes(s.pooled_bytes, b, sizeof(b));
    fmt_bytes(s.cap_bytes, c, sizeof(c));
    fmt_bytes(s.peak_live_bytes, d, sizeof(d));
    printf("--- 复用池 ---\n");
    printf("在用 / 池内闲置 / 上限  : %s / %s / %s\n", a, b, c);
    printf("在用峰值                : %s\n", d);
    printf("alloc %lld  命中 %lld (%.1f%%)  未命中 %lld  归还 %lld  拒绝 %lld\n",
           s.n_alloc, s.n_hit, s.n_alloc ? 100.0 * (double)s.n_hit / (double)s.n_alloc : 0.0,
           s.n_miss, s.n_release, s.n_reject);
    fmt_bytes(q_offload_bytes_out(), a, sizeof(a));
    fmt_bytes(q_offload_peak_bytes_out(), b, sizeof(b));
    printf("--- 换出 ---\n");
    printf("目录 %s%s\n", q_offload_dir(),
           q_offload_dir_is_ram() ? "  [警告: 内存文件系统, 换出不省内存]" : "");
    printf("在盘 / 峰值             : %s / %s\n", a, b);
    printf("=====================================\n");
}
