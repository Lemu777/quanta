#ifndef Q_LAYERS_H
#define Q_LAYERS_H

#include "q_autograd.h"
#include "q_random.h"

/*
 * 声明式、低配置的分层封装，全部建立在 q_autograd 之上。
 * 每个 Layer 拥有自己的参数 Var（persistent, requires_grad=1），
 * 并暴露 forward(Layer*, x) -> Var*。Model 负责把各层参数汇总成扁平列表，
 * 供优化器与序列化使用。这是 vibe-coding 风格 API 的底座：
 *   先 new 出若干层，model_init 串起来，model_forward 跑前向。
 */

typedef struct Layer {
    const char  *type;
    Var        **params;     /* 该层拥有的参数 Var（顺序：W, b ...） */
    int          nparams;
    int          training;   /* dropout / batchnorm 据此切换前向 */
    Var *(*forward)(struct Layer *L, Var *x);
    void  (*free_fn)(struct Layer *L);
    void        *priv;
} Layer;

/* ---- 各层构造器 ---- */
Layer *linear_new   (int in_dim, int out_dim, RNG *rng, const char *name);
Layer *dropout_new  (float p);                       /* training 下按概率丢弃 */
Layer *batchnorm1d_new(int C, float momentum, float eps);  /* 2D [N,C] */
Layer *conv1d_causal_new(int in_ch, int out_ch, int kernel, RNG *rng);
Layer *conv2d_new       (int in_ch, int out_ch, int kH, int kW, RNG *rng);  /* valid 2D 卷积 [N,Cin,H,W] */ /* 因果1D, stride=1, 等长 */
Layer *lstm_new     (int input_dim, int hidden_dim, RNG *rng);          /* 序列 [N,T,F] -> [N,T,H] */
Layer *act_relu_new(void); Layer *act_tanh_new(void); Layer *act_sigmoid_new(void);  /* 激活层（无参数） */
Layer *act_mish_new(void); Layer *act_hardswish_new(void);
/* R146-R153: 新激活层 */
Layer *act_silu_new(void); Layer *act_gelu_new(void);
Layer *act_leaky_relu_new(void); Layer *act_elu_new(void);
Layer *act_softplus_new(void); Layer *act_selu_new(void);
Layer *act_hard_sigmoid_new(void); Layer *act_softsign_new(void);
/* R161-R170: 金融组合与风控层 */
Layer *portfolio_softmax_new(int n_assets);           /* 组合权重层（softmax 归一化） */
Layer *position_clamp_new(float max_pos);             /* 仓位裁剪层（[-max,max]） */
Layer *risk_parity_new(int n_assets);                 /* 风险平价权重层（逆波动率） */
Layer *stop_loss_layer_new(float threshold);          /* 止损层（收益低于阈值清仓） */
Layer *leverage_layer_new(float max_leverage);        /* 杠杆控制层（总仓位限制） */
Layer *drawdown_control_new(float max_dd);            /* 回撤控制层（回撤超限降仓） */
Layer *long_short_layer_new(void);                    /* 多空层（正多头/负空头，零和约束） */

/* ---- 现代注意力与序列层 ---- */
Var   *q_rope(const Var *x, float base);                                /* 旋转位置编码 x[*,T,D] */
Layer *mha_new          (int D, int H, RNG *rng, int use_rope, float base, int causal); /* 多头注意力 x[B,T,D] */
Layer *mha_new_norm     (int D, int H, RNG *rng, int use_rope, float base, int causal); /* +QK-Norm（Q/K 逐头 RMSNorm） */
Layer *gqa_new          (int D, int H, int G, RNG *rng, int use_rope, float base, int causal, int qk_norm); /* 分组查询注意力（H|G 整除，KV 共享）；qk_norm=1 启用逐头 QK-Norm */
Layer *gqa_new_norm     (int D, int H, int G, RNG *rng, int use_rope, float base, int causal); /* +QK-Norm（Q/K 逐头 RMSNorm，稳定训练） */
Layer *dytan_new        (int D);                /* Dynamic Tanh：y=α⊙tanh(x·β)，α 逐通道可学习 */
Layer *swiglu_ffn_new   (int D, int dff, RNG *rng);                     /* SwiGLU 前馈 */
Layer *transformer_block_new(int D, int H, int dff, RNG *rng, int use_rope, float base, int causal); /* Pre-Norm 块（内部 MHA 无 QK-Norm） */
Layer *transformer_block_new_norm(int D, int H, int dff, RNG *rng, int use_rope, float base, int causal); /* +QK-Norm（稳定训练，对齐 MHA/GQA-norm） */
Layer *gru_new          (int input_dim, int hidden_dim, RNG *rng);      /* 门控循环单元 [N,T,F]->[N,T,H] */
Layer *gla_new          (int input_dim, int hidden_dim, RNG *rng);      /* 门控线性注意力（2024）[N,T,F]->[N,T,H] */
Layer *pool_mean_new    (int axis);                                     /* 序列均值池化 [N,T,H]->[N,H]（按轴消除） */
Layer *sequential_new    (Layer **layers, int n);                         /* 顺序组合多子层（链式中继前向） */
Layer *moe_new          (int in_dim, int out_dim, int n_experts, RNG *rng); /* 软路由专家混合 [N,F]->[N,H] */

/* 权重稀疏化（剪枝工具）：按绝对值保留 top keep_ratio 比例，其余置零（直接改 data，
 * 推理/部署用，不参与 autograd）。返回实际保留比例。 */
float q_sparsify(Tensor *t, float keep_ratio);
Layer *kan_layer_new     (int in, int out, int G, int k, float rmin, float rmax, RNG *rng); /* KAN 样条边 */

/* ===== 融合层（v6 核心优化） ===== */
Layer *fused_linear_act_new(int in_dim, int out_dim, int act_type, float act_param, RNG *rng, const char *name);
Layer *fused_bn_act_new(int C, float momentum, float eps, int act_type);

/* ---- 模型容器 ---- */
typedef struct {
    Layer **layers;
    int     nlayers;
    Var   **params;     /* 扁平参数列表（model_init 后有效） */
    int     nparams;
} Model;

void  model_init   (Model *m);                       /* 汇总各层参数 */
void  model_free   (Model *m);
void  model_zero_grad(Model *m);
void  model_train  (Model *m);
void  model_eval   (Model *m);
Var  *model_forward(Model *m, Var *x);              /* 顺序跑各层 */
Var  *lstm_fwd(Layer *L, Var *x);                   /* 单步序列前向（供测试/组合使用） */

#endif
