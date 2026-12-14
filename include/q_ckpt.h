/* ============================================================
 * q_ckpt.h —— P3 梯度检查点基础设施（v5 R205 新增）
 *
 * 标准梯度检查点 = 前向只留区域「边界」张量，丢弃区域内部所有中间激活；
 * 反向到该区域时，用存下的输入重跑一次前向，重建中间激活再继续反向。
 * 内存 O(sqrt(n))，代价是多一次前向（约 +33% 计算量）。
 *
 * 本模块只提供「区域标记 + 输入保管 + 重算调度」的数据结构与 API，
 * 不改动 q_ops.c —— 真正生效还需在 q_ops.c/q_autograd.c 插两处钩子。
 * 当前 API 已可独立使用（手工调用重算回调）。
 *
 * 零依赖：仅 libc + q_memory.h 的换出 API。
 * 线程安全：全局统计用原子计数，区域对象由调用方负责单线程访问。
 * ============================================================ */
#ifndef Q_CKPT_H
#define Q_CKPT_H

#include <stddef.h>
#include "q_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

struct Var;   /* 前向声明，避免强制包含 q_autograd.h */

/* ===================== 梯度检查点区域 ===================== */

typedef struct QCkptRegion QCkptRegion;

/* 重算回调：给定区域入口 Var（前向时登记的 inputs），重跑该段前向并返回出口 Var。
 * 实现方应保证与首次前向「数值一致」（同一 dropout mask / RNG 状态）。 */
typedef struct Var *(*QCkptForwardFn)(struct Var **inputs, int ninputs, void *user);

/* 开一个检查点区域。tag 仅用于诊断；fn/user 为反向时重算所用的前向闭包。 */
QCkptRegion *q_ckpt_begin(const char *tag, QCkptForwardFn fn, void *user);

/* 登记区域入口张量（必须在区域外、反向时仍存活；通常是上一层输出与参数）。 */
int q_ckpt_add_input(QCkptRegion *r, struct Var *v);

/* 登记区域内部产生的中间节点（这些是 drop 的对象）。 */
int q_ckpt_add_interior(QCkptRegion *r, struct Var *v);

/* 关闭区域，登记出口 Var。 */
void q_ckpt_end(QCkptRegion *r, struct Var *output);

/* 丢弃模式 */
typedef enum {
    Q_CKPT_DROP_FREE    = 0,   /* 直接释放内部激活数据，反向需重算 */
    Q_CKPT_DROP_OFFLOAD = 1    /* 换出到磁盘，反向只需换回（省内存不省算力） */
} QCkptDropMode;

/* 丢弃区域内部激活以省内存：把 interior 节点的 data 释放（mode=FREE）
 * 或换出到磁盘（mode=OFFLOAD）。返回释放的字节数。 */
long long q_ckpt_drop(QCkptRegion *r, QCkptDropMode mode);

/* 反向前调用：若已 drop 则用 fn 重跑前向恢复中间激活。0=成功，
 * -1=未注册 fn（此时调用方必须自己保证激活还在）。 */
int q_ckpt_recompute(QCkptRegion *r);

/* 区域是否处于「已丢弃、待重算」状态。 */
int q_ckpt_is_dropped(const QCkptRegion *r);

/* 释放区域记录（不动 Var 本身）。 */
void q_ckpt_free(QCkptRegion *r);

/* ===================== 统计 ===================== */

typedef struct {
    long long n_regions;        /* 存活区域数 */
    long long n_drops;          /* 累计 drop 次数 */
    long long n_recomputes;     /* 累计重算次数 */
    long long bytes_saved;      /* 累计因 drop 省下的字节 */
} QCkptStats;

void q_ckpt_stats(QCkptStats *out);

#ifdef __cplusplus
}
#endif
#endif /* Q_CKPT_H */
