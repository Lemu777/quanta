/* ============================================================
 * q_ckpt.c —— P3 梯度检查点基础设施实现
 * 设计说明见 include/q_ckpt.h。
 * 零依赖：libc + q_memory 换出 API + GCC 原子内建。
 * ============================================================ */
#define _GNU_SOURCE
#include "q_ckpt.h"
#include "q_memory.h"
#include "q_autograd.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- 区域结构体 ---------------- */

struct QCkptRegion {
    char   tag[32];
    QCkptForwardFn fn;
    void  *user;
    struct Var **inputs;   int n_in,  cap_in;
    struct Var **interior; int n_int, cap_int;
    struct Var   *output;
    int    dropped;
    QCkptDropMode mode;
    long long saved_bytes;
};

/* ---------------- 全局统计（原子） ---------------- */

static long long g_ck_regions   = 0;
static long long g_ck_drops     = 0;
static long long g_ck_recomp    = 0;
static long long g_ck_saved     = 0;

/* ---------------- 内部工具 ---------------- */

static int q_ck_push(struct Var ***arr, int *n, int *cap, struct Var *v) {
    if (!v) return -1;
    if (*n >= *cap) {
        int nc = (*cap > 0) ? *cap * 2 : 8;
        struct Var **na = (struct Var **)realloc(*arr, sizeof(struct Var *) * (size_t)nc);
        if (!na) return -1;
        *arr = na; *cap = nc;
    }
    (*arr)[(*n)++] = v;
    return 0;
}

/* ===================== 公开 API ===================== */

QCkptRegion *q_ckpt_begin(const char *tag, QCkptForwardFn fn, void *user) {
    QCkptRegion *r = (QCkptRegion *)calloc(1, sizeof(QCkptRegion));
    if (!r) return NULL;
    if (tag && *tag) {
        size_t n = strlen(tag);
        if (n >= sizeof(r->tag)) n = sizeof(r->tag) - 1;
        memcpy(r->tag, tag, n);
        r->tag[n] = '\0';
    }
    r->fn = fn;
    r->user = user;
    __atomic_add_fetch(&g_ck_regions, 1, __ATOMIC_RELAXED);
    return r;
}

int q_ckpt_add_input(QCkptRegion *r, struct Var *v) {
    if (!r) return -1;
    return q_ck_push(&r->inputs, &r->n_in, &r->cap_in, v);
}

int q_ckpt_add_interior(QCkptRegion *r, struct Var *v) {
    if (!r) return -1;
    return q_ck_push(&r->interior, &r->n_int, &r->cap_int, v);
}

void q_ckpt_end(QCkptRegion *r, struct Var *output) {
    if (!r) return;
    r->output = output;
}

long long q_ckpt_drop(QCkptRegion *r, QCkptDropMode mode) {
    if (!r || r->dropped) return 0;
    long long freed = 0;
    for (int i = 0; i < r->n_int; i++) {
        struct Var *v = r->interior[i];
        if (!v || !v->data) continue;
        Tensor *t = v->data;
        if (!t->data || t->size <= 0 || !t->owns_data) continue;
        size_t n = (size_t)t->size * sizeof(float);
        if (mode == Q_CKPT_DROP_OFFLOAD) {
            if (q_offload_tensor(t) == 0) freed += (long long)n;
        } else {
            /* FREE 模式：只释放数据缓冲，保留 Tensor 壳（shape/stride 仍有效），
             * 以便重算时按原形状重建。data=NULL 后 tensor_free 依然安全。 */
            q_mem_release(t->data);
            t->data = NULL;
            freed += (long long)n;
        }
    }
    r->dropped = 1;
    r->mode = mode;
    r->saved_bytes = freed;
    __atomic_add_fetch(&g_ck_drops, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_ck_saved, freed, __ATOMIC_RELAXED);
    return freed;
}

int q_ckpt_recompute(QCkptRegion *r) {
    if (!r) return -1;
    if (!r->dropped) return 0;
    if (r->mode == Q_CKPT_DROP_OFFLOAD) {
        /* 换出模式无需重算，换回即可（省磁盘换算力）。 */
        for (int i = 0; i < r->n_int; i++) {
            struct Var *v = r->interior[i];
            if (v && v->data && q_swap_mode_of(v->data) != Q_SWAP_NONE) {
                if (q_reload_tensor(v->data) != 0) return -1;
            }
        }
        r->dropped = 0;
        __atomic_add_fetch(&g_ck_recomp, 1, __ATOMIC_RELAXED);
        return 0;
    }
    if (!r->fn) return -1;              /* FREE 模式必须有重算闭包 */
    struct Var *out = r->fn(r->inputs, r->n_in, r->user);
    if (!out) return -1;
    r->output = out;
    r->dropped = 0;
    __atomic_add_fetch(&g_ck_recomp, 1, __ATOMIC_RELAXED);
    return 0;
}

int q_ckpt_is_dropped(const QCkptRegion *r) {
    return r ? r->dropped : 0;
}

void q_ckpt_free(QCkptRegion *r) {
    if (!r) return;
    free(r->inputs);
    free(r->interior);
    free(r);
    long long n = __atomic_load_n(&g_ck_regions, __ATOMIC_RELAXED);
    if (n > 0) __atomic_sub_fetch(&g_ck_regions, 1, __ATOMIC_RELAXED);
}

void q_ckpt_stats(QCkptStats *out) {
    if (!out) return;
    out->n_regions    = __atomic_load_n(&g_ck_regions, __ATOMIC_RELAXED);
    out->n_drops      = __atomic_load_n(&g_ck_drops, __ATOMIC_RELAXED);
    out->n_recomputes = __atomic_load_n(&g_ck_recomp, __ATOMIC_RELAXED);
    out->bytes_saved  = __atomic_load_n(&g_ck_saved, __ATOMIC_RELAXED);
}
