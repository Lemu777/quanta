#include "q_autograd.h"
#include "q_ops.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* 全局链表：便于 var_clear_graph 枚举所有节点 */
static Var *g_var_head = NULL;

static Var *var_alloc(void) {
    Var *v = (Var *)calloc(1, sizeof(Var));
    v->next = g_var_head;
    g_var_head = v;
    return v;
}

Var *var_leaf(Tensor *t, int requires_grad) {
    if (!t) { fprintf(stderr, "quanta[ERROR]: var_leaf 收到 NULL 张量\n"); return NULL; }  /* v8：NULL 张量不建毒节点 */
    Var *v = var_alloc();
    v->data = t;
    v->grad = NULL;
    v->requires_grad = requires_grad;
    v->is_leaf = 1;
    v->persistent = 1;
    v->op = OP_INPUT;
    v->ctx = NULL;
    v->prev = NULL;
    v->nprev = 0;
    v->name = NULL;
    return v;
}

Var *var_param(Tensor *t, const char *name) {
    Var *v = var_leaf(t, 1);
    if (name) { v->name = strdup(name); }
    return v;
}

Var *var_input(Tensor *t) { return var_leaf(t, 0); }
/* 常量节点（如 LSTM/GRU 隐状态初值、RoPE 旋转表）随图生命周期：
 * persistent=0 → 由 var_clear_graph 统一回收其 Tensor（owns_data=1 时释放）。
 * 原实现 persistent=1 使每次 forward 新建的常量 Tensor 永不释放（内存泄漏）。 */
Var *var_const(Tensor *t) { Var *v = var_leaf(t, 0); v->is_leaf = 1; v->persistent = 0; return v; }

/* 拓扑时间戳：O(1) 查色（E2 修复）。每次收集递增 stamp；节点 visit==stamp 即已访问，
 * tstate 区分「在栈(1)/完成(2)」。原实现为动态数组线性查色，图大时 O(n²) 退化。 */
static unsigned g_topo_stamp = 0;

/* 收集从 root 出发的反向后序（root 最后入列） */
static Var **topo_collect(Var *root, int *nout) {
    g_topo_stamp++;
    if (g_topo_stamp == 0) {            /* 回绕：全链表清零后重来 */
        for (Var *p = g_var_head; p; p = p->next) p->visit = 0;
        g_topo_stamp = 1;
    }
    int cap = 64, n = 0;
    Var **topo = (Var **)calloc(1, sizeof(Var *) * cap);
    typedef struct { Var *node; int ci; } Frame;
    Frame *frames = (Frame *)calloc(1, sizeof(Frame) * cap);
    int fsp = 0;
    frames[fsp].node = root; frames[fsp].ci = 0; fsp++;

    while (fsp > 0) {
        Frame *f = &frames[fsp - 1];
        Var *u = f->node;
        int c = (u->visit == g_topo_stamp) ? (u->tstate == 2 ? 2 : 1) : 0;
        if (c == 2) { fsp--; continue; }        /* 已完成 */
        if (f->ci == 0) { u->visit = g_topo_stamp; u->tstate = 1; }  /* 标记在栈 */
        if (f->ci < u->nprev) {
            Var *p = u->prev[f->ci];
            f->ci++;
            int pc = (p->visit == g_topo_stamp) ? (p->tstate == 2 ? 2 : 1) : 0;
            if (pc != 2) {
                if (fsp >= cap) { cap *= 2; frames = (Frame *)realloc(frames, sizeof(Frame) * cap); }
                frames[fsp].node = p; frames[fsp].ci = 0; fsp++;
            }
        } else {
            u->tstate = 2;                      /* 完成：入 topo */
            if (n >= cap) { cap *= 2; topo = (Var **)realloc(topo, sizeof(Var *) * cap); }
            topo[n++] = u;
            fsp--;
        }
    }
    free(frames);
    *nout = n;
    return topo;
}

/* S118（第三路审计 S6，实测确认）：库内原本没有任何 NaN「保险丝」——
 *   一个非有限梯度可以穿过 5000 行反向、优化器与检查点而不产生**一条日志**，
 *   最终写进 ckpt 永久污染权重（`grep -c isnan q_autograd.c = 0` 已核实）。
 *   默认策略 1 = 首次发现即告警（完全不改数值行为，只把静默变成有声）；
 *   QUANTA_NAN_POLICY=2 = 就地停止反向（可用于 CI 严格模式）。 */
static int q_nan_policy_(void) {
    static int pv = -1;
    if (pv < 0) { const char *e = getenv("QUANTA_NAN_POLICY"); pv = (e && *e) ? atoi(e) : 1; }
    return pv;
}
static int q_nonfinite_grad_(const Var *v) {
    if (!v || !v->grad || !v->grad->data) return 0;
    const float *p = v->grad->data;
    int n = v->grad->size;
    for (int i = 0; i < n; i++) {
        float a = p[i];
        if (a != a || !(a <= 3.402823466e+38f && a >= -3.402823466e+38f)) return 1;
    }
    return 0;
}

void var_backward(Var *loss) {
    /* v7 防御：loss 为 NULL（上游算子因入参非法返回 NULL）时报错返回，
     * 不再解引用空指针造成段错误 —— 让"哪一步坏了"以可读错误形式暴露。 */
    if (!loss || !loss->data) {
        fprintf(stderr, "quanta[ERROR]: var_backward 收到空 loss（上游算子返回 NULL 的连锁结果）\n");
        return;
    }
    int n = 0;
    Var **topo;
    /* 反向前先清零图中所有 grad，避免跨建图累加（Why：叶子梯度跨 step 持久，
     * 不清零会与上一次反向的结果叠加，导致梯度完全失真） */
    var_zero_grad(loss);
    topo = topo_collect(loss, &n);
    /* loss.grad = 1（按损失形状建全 1 张量，等价于求 d(sum(loss))/dx）。
     * 注意：必须匹配 loss->data 形状，否则向量损失下游客算子用完整输出下标
     * 访问 [1] 根梯度会越界（堆溢出）。标量损失退化为单元素 1。 */
    if (!loss->grad) {
        loss->grad = tensor_create(loss->data->ndim, loss->data->shape);
    }
    tensor_fill(loss->grad, 1.0f);
    /* 逆序：loss 先处理，向 prev 传播 */
    for (int i = n - 1; i >= 0; i--) {
        Var *v = topo[i];
        if (v->op != OP_INPUT && v->grad) op_backward(v);
    }
    /* S123（重做保险丝接线位置）：非有限梯度的**终点**恰恰是 OP_INPUT / 参数叶子的 grad
     *   ——而 OP_INPUT 在本循环里被 `op != OP_INPUT` 跳过，所以把检查挂在反向步之后
     *   永远不会触发（第一次实测就是这样：床6 nan-gate 拿不到任何输出）。
     *   改为反向完成后对**整张图**扫一遍：报告首个出现非有限梯度的节点（op 类型 + 是否可训练），
     *   这样「除零/溢出/NaN 传染」在训练现场就有声音，而不是无声地写进 checkpoint。 */
    if (q_nan_policy_()) {
        for (int i2 = 0; i2 < n; i2++) {
            Var *v2 = topo[i2];
            if (!q_nonfinite_grad_(v2)) continue;
            int trainable = (v2->op == OP_INPUT);
            fprintf(stderr, "quanta[WARN]: 反向后检测到非有限梯度 @ op=%d (%s)，"
                            "前向已产 NaN/Inf，继续训练会污染权重；QUANTA_NAN_POLICY=2 可中止\n",
                    (int)v2->op, trainable ? "可训练输入" : "中间节点");
            if (q_nan_policy_() >= 2) break;
            break;                              /* 一次反向只报一条，避免刷屏 */
        }
    }
    free(topo);
}

/* 带初始梯度的反向：不清零已有梯度（参数梯度跨段累加），
 * 用 init_grad 作为根节点 v 的上游梯度。用于分段检查点反向。 */
void var_backward_with_grad(Var *v, Tensor *init_grad) {
    if (!v || !v->data || !init_grad) {
        fprintf(stderr, "quanta[ERROR]: var_backward_with_grad 参数为空\n");
        return;
    }
    int n = 0;
    Var **topo = topo_collect(v, &n);
    /* 设置根节点的初始梯度 */
    if (!v->grad) {
        v->grad = tensor_create(v->data->ndim, v->data->shape);
    }
    tensor_copy(v->grad, init_grad);
    /* 逆序反向传播 */
    for (int i = n - 1; i >= 0; i--) {
        Var *u = topo[i];
        if (u->op != OP_INPUT && u->grad) {                          /* S118：第二条反向循环同样接保险丝 */
            op_backward(u);
            if (q_nan_policy_() && q_nonfinite_grad_(u)) {
                fprintf(stderr, "quanta[WARN]: 节点 op=%d 出现非有限梯度（QUANTA_NAN_POLICY=2 可中止）\n",
                        (int)u->op);
                if (q_nan_policy_() >= 2) break;
            }
        }
    }
    free(topo);
}

void var_zero_grad(Var *loss) {
    int n = 0;
    Var **topo = topo_collect(loss, &n);
    for (int i = 0; i < n; i++) {
        Var *v = topo[i];
        if (v->grad) { tensor_fill(v->grad, 0.0f); }
    }
    free(topo);
}

void var_clear_graph(Var *root) {
    (void)root;
    /* 单次遍历全局链表：非持久节点（中间量）释放其 data/grad/ctx/prev/结构体，
     * 持久节点（参数/输入）重新串成新链表。任何持久节点都不指向非持久节点，故安全。 */
    Var *newhead = NULL, *cur = g_var_head;
    while (cur) {
        Var *nx = cur->next;
        if (cur->persistent) {
            cur->next = newhead;
            newhead = cur;
        } else {
            if (cur->data) tensor_free(cur->data);
            if (cur->grad) tensor_free(cur->grad);
            op_free_ctx(cur);
            if (cur->prev) free(cur->prev);
            free(cur);
        }
        cur = nx;
    }
    g_var_head = newhead;
}

float var_data_at(Var *v, int i) { return tensor_get1d(v->data, i); }
void var_set_grad_to_one(Var *v) {
    if (!v->grad) { int sh[1] = {1}; v->grad = tensor_create(1, sh); }
    tensor_fill(v->grad, 1.0f);
}

void var_free(Var *v) {
    if (!v) return;
    /* 从全局链表摘除，避免后续 var_clear_graph 误访已释放内存 */
    if (g_var_head == v) {
        g_var_head = v->next;
    } else {
        Var *p = g_var_head;
        while (p && p->next != v) p = p->next;
        if (p) p->next = v->next;
    }
    if (v->name) free(v->name);
    if (v->prev) free(v->prev);
    free(v);
}

Var *var_node(Tensor *data, OpKind op, void *ctx, Var **prev, int nprev) {
    Var *v = var_alloc();
    v->data = data;
    v->grad = NULL;
    v->requires_grad = 1;
    v->is_leaf = 0;
    v->persistent = 0;
    v->op = op;
    v->ctx = ctx;
    v->prev = (Var **)calloc(1, sizeof(Var *) * (nprev > 0 ? nprev : 1));
    for (int i = 0; i < nprev; i++) v->prev[i] = prev[i];
    v->nprev = nprev;
    v->name = NULL;
    return v;
}

/* 调试：全局 Var 链表节点数（用于检测跨模型泄漏） */
int q_dbg_var_count(void) {
    int n = 0; for (Var *p = g_var_head; p; p = p->next) n++; return n;
}
int q_dbg_var_count_persistent(void) {
    int n = 0; for (Var *p = g_var_head; p; p = p->next) if (p->persistent) n++; return n;
}

/* ===================== Var 捕获（梯度检查点用） ===================== */

VarCapture var_capture_begin(void) {
    VarCapture c;
    c.head = g_var_head;
    return c;
}

int var_capture_collect(VarCapture cap, Var ***out_arr, int *out_n) {
    int n = 0;
    for (Var *p = g_var_head; p && p != cap.head; p = p->next) n++;
    if (n == 0) { *out_arr = NULL; *out_n = 0; return 0; }
    Var **arr = (Var **)calloc(1, sizeof(Var *) * (size_t)n);
    if (!arr) return -1;
    int i = 0;
    for (Var *p = g_var_head; p && p != cap.head; p = p->next) arr[i++] = p;
    *out_arr = arr;
    *out_n = n;
    return 0;
}
