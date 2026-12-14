#ifndef Q_TRAIN_H
#define Q_TRAIN_H

#include "q_layers.h"
#include "q_optim.h"
#include "q_memory.h"

/* 声明式训练器：把 Model + Optimizer + 损失函数 + 数据（行主序 float 数组）串成
 * 一个最小训练循环。自动 mini-batch、shuffle、验证集切分、早停、最佳权重快照。
 * 设计目标：vibe-coding 风格 —— 几行就能跑通一个训练任务。 */

typedef Var *(*LossFn)(Var *pred, Var *target);

typedef struct {
    Model     *model;
    Optimizer *opt;
    LossFn     loss_fn;
    /* 训练数据（行主序） */
    float *X; int n, xdim;
    float *Y; int ydim;
    /* 验证数据（可选） */
    float *Xv; int nv, vydim;
    int    has_val;
    /* 配置 */
    int   batch_size, max_epoch, patience;
    float val_frac;          /* 若训练集内切分验证则用之 */
    RNG    rng;
    /* 复用持久批次张量（避免每 batch 建图泄漏） */
    Tensor *xb, *yb;
    Var    *Lx, *Ly;
    /* 训练产出 */
    float best_val, last_train;
    int   best_epoch;
    float *snap;             /* 最佳参数快照（连续内存，长度 = 所有参数 size 之和） */
    int    snap_n;
    /* 命名损失（ctypes 友好：避免函数指针） */
    int    loss_kind;        /* -1=使用 loss_fn（默认）；否则见 QLossKind */
    float  loss_delta;      /* HUBER 用 */
    float  loss_tau;        /* QUANTILE 用 */
    float  grad_clip;       /* 全局梯度范数裁剪上限（0=不裁剪） */
    /* ---- 梯度检查点（P3） ---- */
    int    ckpt_mode;       /* 0=关闭, 1=按段, 2=激进(每层) */
    int    ckpt_segments;   /* mode=1 时段数 */
    Tensor **ckpt_boundaries; /* 段边界数据张量（每步重建，段输入 + 最终输出） */
    int     ckpt_nboundaries;
    /* ---- 自动 batch 缩放 ---- */
    int    auto_batch;      /* 是否启用压力驱动的自动 batch 缩放 */
    int    orig_batch_size; /* 原始 batch size（恢复上限） */
    int    batch_cooldown;  /* 冷却步数（防止震荡） */
    int    batch_cooldown_max; /* 冷却最大步数 */
    /* ---- 自动图换出 ---- */
    int    graph_offload;   /* 是否启用压力驱动的图激活换出 */
} Trainer;

Trainer *trainer_new(Model *m, Optimizer *o, LossFn loss,
                     float *X, int n, int xdim, float *Y, int ydim,
                     int batch_size, int max_epoch);
/* 命名损失构造函数（ctypes 友好）：kind 见 QLossKind；delta→HUBER，tau→QUANTILE */
Trainer *trainer_new_kind(Model *m, Optimizer *o, int kind, float delta, float tau,
                          float *X, int n, int xdim, float *Y, int ydim,
                          int batch_size, int max_epoch);
void trainer_set_rng(Trainer *t, unsigned long long seed);
void trainer_set_val(Trainer *t, float *Xv, int nv, int vydim, float val_frac, int patience);
void trainer_set_intrain_val(Trainer *t, float val_frac, int patience);  /* 从训练集按比例切验证 */
void trainer_set_clip(Trainer *t, float max_norm);   /* 全局梯度范数裁剪（0=关闭） */
/* 梯度检查点：mode=0 关闭, 1=按段(segments 指定段数), 2=激进(每层) */
void trainer_set_gradient_checkpointing(Trainer *t, int mode, int segments);
/* 压力驱动自动 batch 缩放：内存压力高时自动减半，低时尝试恢复 */
void trainer_set_auto_batch(Trainer *t, int enabled);
/* 自动图换出：前向后若压力超阈值则把大激活 mmap 化 */
void trainer_set_graph_offload(Trainer *t, int enabled);
/* 运行训练；verbose>0 打印每轮损失。返回最优验证损失（无验证则返最后训练损失） */
float trainer_run(Trainer *t, int verbose);
void trainer_restore_best(Trainer *t);   /* 恢复最优验证快照到模型参数 */
void trainer_free(Trainer *t);

/* ============================================================
 * 在线 / 增量学习（S11）
 * 适合流式行情：逐样本（或迷你批）持续更新，复用持久张量避免每步建图泄漏。
 * ============================================================ */
typedef struct {
    Model     *m;
    Optimizer *opt;
    LossFn     loss;
    Tensor    *xb, *yb;     /* 复用的持久批次张量 */
    Var       *Lx, *Ly;
    int        xdim, ydim;
} OnlineLearner;

OnlineLearner *online_new(Model *m, Optimizer *o, LossFn loss, int xdim, int ydim);
/* 用一条样本（x[xdim], y[ydim]）做一步更新：前向->反向->step->清零->清图 */
void online_step(OnlineLearner *ol, const float *x, const float *y);
/* 推理：返回标量预测（不清零、不更新） */
float online_predict(OnlineLearner *ol, const float *x);
void online_free(OnlineLearner *ol);

#endif
