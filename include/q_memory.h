/* ============================================================
 * q_memory.h —— 低内存子系统（v5 R205 新增）
 *
 * 解决的真实问题：纯 CPU 训练/推理的第一堵墙不是算力，是内存。
 *   激活值 O(batch × seq × hidden × layers) 会先于 FLOPs 打爆预算，
 *   而容器里 malloc 失败往往表现为 OOM killer 直接 SIGKILL，
 *   进程连"优雅降级"的机会都没有。
 *
 * 第一性原理（本模块的四条支柱）：
 *   1) 预算必须可知：min(物理内存, cgroup 限额, 实时 MemAvailable)。
 *      不可知的预算无法治理，只能赌。
 *   2) 分配必须可拒绝：越界前返回 NULL，把"崩溃"换成"降级"。
 *      q_mem_try_* 系列在超软限时拒绝，调用方可缩 batch / 走换出路径。
 *   3) 释放不等于归还：中间激活尺寸高度重复（同一层每步同形状），
 *      按 size-class 复用池把 malloc/free/缺页开销摊成近零。
 *   4) 匿名页不可回收，文件页可回收：这是"内存不够也能跑"的关键。
 *      malloc 出来的匿名页在压力下只能被 OOM killer 杀；
 *      而 mmap(MAP_SHARED, fd) 的干净文件页内核可以直接丢弃回收。
 *      把大激活就地换成文件映射 → 同样的地址、同样的读写语义，
 *      但内核获得了"内存紧张时把它踢出去"的权力，进程不再被杀。
 *
 * 零依赖：仅 libc + Linux syscall（mmap/madvise/pwrite）+ GCC 原子内建。
 *         非 Linux 平台自动退化为"仅统计 + 池"，换出功能返回不支持。
 * 线程安全：全部 API 可在 OpenMP 并行区内调用（内部自旋锁 + 原子计数）。
 * ============================================================ */
#ifndef Q_MEMORY_H
#define Q_MEMORY_H

#include <stddef.h>
#include "q_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

struct Var;   /* 前向声明，避免强制包含 q_autograd.h */

/* ===================== 一、内存预算治理器 ===================== */

/* 硬预算 = min(物理内存, cgroup memory.max)。进程绝不该越过这条线。 */
long long q_mem_budget_bytes(void);

/* 实时可用字节：min(cgroup 剩余, /proc/meminfo MemAvailable)。
 * 会随系统其他进程波动，用于动态决策（是否换出 / 缩 batch）。 */
long long q_mem_available_bytes(void);

/* 软限：默认 = 硬预算 × 0.80。跟踪分配总量超过它时 q_mem_try_alloc 拒绝。
 * 留 20% 余量给：GEMM pack 缓冲、OpenMP 栈、libc 碎片、内核 page table。 */
long long q_mem_soft_limit(void);
void      q_mem_set_soft_limit(long long bytes);   /* 0 = 恢复默认 */

/* 本框架经跟踪 API 当前持有的字节数 / 历史峰值 */
long long q_mem_tracked_bytes(void);
long long q_mem_peak_bytes(void);
void      q_mem_reset_peak(void);

/* 进程实际 RSS（读 /proc/self/statm）——用于验证换出是否真的降了物理占用 */
long long q_mem_rss_bytes(void);

/* 内存压力 0.0(空闲) ~ 1.0(触限)。= tracked / soft_limit，再与真实可用度取大。 */
double q_mem_pressure(void);

/* 跟踪型分配：正常返回指针；超软限或 malloc 失败返回 NULL（绝不 abort）。
 * q_mem_alloc  —— 不清零，64 字节对齐（SIMD 友好）
 * q_mem_calloc —— 清零
 * 释放必须用 q_mem_free（含头部记账，不能用 free）。 */
void *q_mem_alloc(size_t nbytes);
void *q_mem_calloc(size_t nbytes);
/* 强制版：仍然记账，但不做软限拒绝（malloc 真失败时才返回 NULL）。
 * 供框架内部的「不可失败路径」使用 —— 例如 tensor_create：让它半途返回 NULL
 * 会把 OOM 变成遍布全库的空指针解引用，比 OOM 本身更糟。
 * 预算约束因此上移到策略层（q_mem_fit_batch / 压力驱动换出），
 * 那里失败是可以优雅处理的。 */
void *q_mem_alloc_force(size_t nbytes);
void *q_mem_calloc_force(size_t nbytes);
/* 释放。**契约**：p 必须来自本模块的 q_mem_* / q_arena_alloc，
 * 传入普通 malloc 指针是未定义行为（会读到非法头部）。 */
void  q_mem_free(void *p);
size_t q_mem_usable(const void *p);      /* 查询该块可用字节（同上契约） */

/* 纯预检查：若现在申请 nbytes 是否会超软限（不实际分配）。1=放得下 */
int q_mem_would_fit(size_t nbytes);

/* 自适应 batch：给定"每样本字节数"与期望 batch，返回在当前预算下安全的最大 batch
 * （至少返回 1；返回 1 仍不够时说明单样本都放不下，调用方应改用换出/检查点）。
 * 这是"内存不够也能跑"最省事的一招：先缩 batch，再考虑换出。 */
int q_mem_fit_batch(long long bytes_per_sample, int desired_batch);

/* ===================== 二、Size-class 复用池（arena） ===================== */
/* 为什么需要：训练循环里每步创建/销毁的中间激活形状完全重复。
 * glibc malloc 对大块（>128KiB）走 mmap，每次都要 munmap + 重新缺页清零，
 * 单次 4MiB 分配的缺页成本可达数百微秒。池化后直接复用已缺页的内存。 */

void *q_arena_alloc(size_t nbytes);    /* 失败返回 NULL；内容未初始化 */
void *q_arena_calloc(size_t nbytes);   /* 同上但清零（复用块必须显式 memset） */
void  q_arena_release(void *p);        /* 归还到池（不真正 free） */
void  q_arena_reset(void);             /* 真正释放池内所有闲置块 */
void  q_arena_set_cap(long long bytes);/* 池内闲置块上限；默认 = 硬预算 × 0.25 */
long long q_arena_cap(void);

typedef struct {
    long long live_bytes;        /* 已发出未归还 */
    long long pooled_bytes;      /* 池内闲置待复用 */
    long long cap_bytes;
    long long peak_live_bytes;
    long long n_alloc, n_hit, n_miss, n_release, n_reject;
} QArenaStats;
void   q_arena_stats(QArenaStats *out);
double q_arena_hit_rate(void);        /* n_hit / n_alloc */
/* 关闭/开启池化（1=关闭，直通跟踪分配器）。ASAN 构建下默认关闭：
 * 池化会让「释放后使用」变成合法的池内复用，直接屠掉 ASAN 的检测能力。 */
void   q_arena_disable(int off);
int    q_arena_disabled(void);

/* 统一释放入口：按块头标记自动路由到 q_arena_release 或 q_mem_free。
 * 张量析构走这里，因此张量数据既可来自池也可来自直分配，上层无需关心。 */
void  q_mem_release(void *p);

/* ===================== 三、张量换出（offload） ===================== */

typedef enum {
    Q_SWAP_NONE = 0,
    Q_SWAP_COPY = 1,   /* 拷到文件后 free 内存：RSS 降为 0，访问前必须 q_reload_tensor */
    Q_SWAP_MMAP = 2    /* 拷到文件后就地 mmap：指针继续可读写，页变为可回收文件页 */
} QSwapMode;

/* 换出临时目录；默认取 $QUANTA_SWAP_DIR，否则 $TMPDIR，否则 /tmp。
 * 返回 0 成功。目录不可写时换出 API 会失败但不崩。 */
int         q_offload_set_dir(const char *dir);
const char *q_offload_dir(void);
/* 换出目录是否位于内存文件系统（tmpfs/ramfs）。1=是 —— 此时换出只是搬家，
 * 不会降低物理内存占用。诚实暴露该事实，避免用户以为省了内存。 */
int         q_offload_dir_is_ram(void);

/* 模式一：拷贝换出。t->data 写入磁盘并释放，t->data 置 NULL。
 * 返回 0 成功；-1 失败（此时张量保持原样，可安全继续用）。 */
int q_offload_tensor(Tensor *t);
/* 换回：重新分配并从磁盘读回，恢复 t->data。返回 0 成功。 */
int q_reload_tensor(Tensor *t);

/* 模式二：就地 mmap 化。调用后 t->data 指向文件映射，读写语义不变，
 * 但 owns_data 被置 0（析构不再 free），映射由本模块在
 * q_unmap_tensor / q_offload_cleanup 时统一 munmap。
 * 这是最有价值的一招：无需改任何算子代码，激活值即刻变成可回收内存。 */
int q_mmap_tensor(Tensor *t);
/* 把 mmap 化的张量搬回匿名内存（恢复 owns_data=1）。返回 0 成功。 */
int q_unmap_tensor(Tensor *t);

QSwapMode q_swap_mode_of(const Tensor *t);   /* 查询张量当前换出状态 */
long long q_offload_bytes_out(void);         /* 当前在盘上的总字节 */
long long q_offload_peak_bytes_out(void);
/* 忘记某张量的换出记录（释放文件/映射）。张量将不再可换回。 */
void q_offload_forget(Tensor *t);
/* 释放本模块持有的全部换出资源（munmap + unlink）。已注册 atexit，
 * 但在 var_clear_graph 之前显式调用更干净。 */
void q_offload_cleanup(void);

/* --- LRU 自动换出 --- */
void      q_offload_track(Tensor *t);   /* 登记为"可被自动换出" */
void      q_offload_touch(Tensor *t);   /* 标记刚被访问（更新 LRU 时间戳） */
void      q_offload_untrack(Tensor *t);
/* 换出最久未访问的张量直到累计释放 want_bytes（或无可换出者）。
 * 返回实际换出字节数。mode 决定用 COPY 还是 MMAP。 */
long long q_offload_evict(long long want_bytes, QSwapMode mode);
/* 压力驱动：若 q_mem_pressure() > high_water(如 0.85)，自动换出到压力回落。 */
long long q_offload_relieve(double high_water, QSwapMode mode);

/* ===================== 四、计算图激活换出 ===================== */
/* 前向结束、反向开始之前调用：把图中所有"非持久中间节点"的 data 张量里
 * 大于 min_bytes 的就地 mmap 化。反向照常读取（内核按需换页），
 * 峰值 RSS 显著下降而结果逐位不变。返回换出字节数。
 * 注意：必须在 var_clear_graph 之前调用 q_offload_cleanup()。 */
long long q_graph_offload(struct Var *root, long long min_bytes);
/* 统计图中非持久中间激活总字节（用于判断该不该换出） */
long long q_graph_activation_bytes(struct Var *root);
/* 压力驱动版：只在压力超阈值时才换出，否则原样返回 0（零开销路径） */
long long q_graph_offload_if_needed(struct Var *root, double high_water,
                                    long long min_bytes);

/* ===================== 五、诊断 ===================== */
void q_mem_report(void);      /* 打印预算 / 跟踪 / RSS / 池 / 换出全景 */

/* ===================== 六、P3 梯度检查点 ===================== */
/* 独立模块，详见 q_ckpt.h。此处引入以使用户只需 include "q_memory.h"。 */
#include "q_ckpt.h"

#ifdef __cplusplus
}
#endif
#endif /* Q_MEMORY_H */
