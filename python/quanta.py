#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
quanta —— 纯 C 轻量机器学习/深度学习框架的 Python 封装（ctypes）

设计目标（vibe coding）：
  - ``make`` 编译出 ``libquanta.so`` 后，``import quanta`` 即可用；零 pip 依赖。
  - 声明式建网：``quanta.Sequential([quanta.Linear(...), quanta.Tanh(), ...])``。
  - 一行训练：``net.train(X, Y, loss='huber', lr=1e-2, epochs=200)``。
  - 量化特优开箱即用：``quanta.features / walk_forward / backtest / sharpe``。
  - 断点 / 部署：``net.save('m.qmd') / net.load('m.qmd')``。

所有数值运算都在 C 侧（float32、零依赖、最少算力），Python 只做编排与 numpy 互通。
"""

import ctypes
import os
import numpy as np

# ---------------------------------------------------------------------------
# 1. 载入共享库
# ---------------------------------------------------------------------------
def _find_lib():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.environ.get("QUANTA_LIB", ""),
        os.path.join(here, "..", "libquanta.so"),
        os.path.join(os.getcwd(), "libquanta.so"),
        "libquanta.so",
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return os.path.abspath(c)
    raise FileNotFoundError(
        "找不到 libquanta.so。请先在仓库根目录执行 `make`（会生成 libquanta.so）。"
    )

_lib = ctypes.CDLL(_find_lib())

# ---------------------------------------------------------------------------
# 2. ctypes 类型声明（C 侧结构体的最小镜像）
# ---------------------------------------------------------------------------
class _Var(ctypes.Structure):
    pass  # 不透明：Python 侧从不解引用

class _Layer(ctypes.Structure):
    pass  # 不透明

class _RNG(ctypes.Structure):
    _fields_ = [("s", ctypes.c_uint64 * 4)]

class _Optimizer(ctypes.Structure):
    _fields_ = [("dummy", ctypes.c_int)]  # 不透明，仅占位

class _Trainer(ctypes.Structure):
    pass  # 不透明

class _Model(ctypes.Structure):
    # 必须真实声明：Python 侧要读 params / nparams 构造优化器
    _fields_ = [
        ("layers", ctypes.POINTER(ctypes.POINTER(_Layer))),
        ("nlayers", ctypes.c_int),
        ("params", ctypes.POINTER(ctypes.POINTER(_Var))),
        ("nparams", ctypes.c_int),
    ]

class _QModel(ctypes.Structure):
    _fields_ = [("m", _Model), ("built", ctypes.c_int)]

class WFold(ctypes.Structure):
    _fields_ = [
        ("tr_start", ctypes.c_int), ("tr_end", ctypes.c_int),
        ("te_start", ctypes.c_int), ("te_end", ctypes.c_int),
    ]

class BacktestCfg(ctypes.Structure):
    _fields_ = [("fee", ctypes.c_float), ("slippage", ctypes.c_float), ("lag", ctypes.c_int)]

class BacktestResult(ctypes.Structure):
    _fields_ = [
        ("equity", ctypes.POINTER(ctypes.c_float)),
        ("ret", ctypes.POINTER(ctypes.c_float)),
        ("T", ctypes.c_int),
        ("total_return", ctypes.c_float),
        ("ann_return", ctypes.c_float),
        ("sharpe", ctypes.c_float),
        ("sortino", ctypes.c_float),
        ("maxdd", ctypes.c_float),
        ("n_trades", ctypes.c_int),
    ]

# ---------------------------------------------------------------------------
# 3. 函数签名绑定
# ---------------------------------------------------------------------------
_f = _lib

# ---- 版本元信息（v7 新增）----
# 加载 .so 后第一时间核对，避免出现「头文件已更新、库还是旧的」这类静默语义漂移。
_f.q_version.restype = ctypes.c_char_p
_f.q_version.argtypes = []
_f.q_version_num.restype = ctypes.c_int
_f.q_version_num.argtypes = []

#: 本绑定层要求的**最低**底座版本（真实版本以 include/q_version.h 为单一真源）
MIN_BASE_VERSION = (1, 0, 0)


def header_version():
    """从 include/q_version.h 读 (MAJOR, MINOR, PATCH)，读不到返回 None。

    历史缺陷：这里曾把版本硬编码为常量，并让自检断言「库版本 == 该常量」。
    于是每次升版本都要记得改两处，漏改就把 pycheck 判 FAIL —— v8.2.0 交接版里
    头文件已是 8.2.0、绑定层仍钉旧值，自检当场红（是断言过期，不是库出错）。
    现在自检直接对照头文件：漂移当场暴露，且断言不会随版本升级而失效。
    """
    import re
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        with open(os.path.join(here, "..", "include", "q_version.h"), encoding="utf-8") as fh:
            txt = fh.read()
        g = lambda k: int(re.search(r"#define\s+Q_VERSION_%s\s+(\d+)" % k, txt).group(1))
        return (g("MAJOR"), g("MINOR"), g("PATCH"))
    except Exception:
        return None


#: 绑定层自身版本（随包发布时与头文件同步）
BINDING_VERSION = header_version() or MIN_BASE_VERSION


def version():
    """返回运行期底座版本三元组，例如 (7, 0, 0)。"""
    raw = _f.q_version().decode()
    return tuple(int(x) for x in raw.split("."))


def require_version(major, minor=0, patch=0):
    """底座版本低于要求时抛 RuntimeError（而不是后续用错语义静默出错）。"""
    got = version()
    if got < (major, minor, patch):
        raise RuntimeError(
            "quanta 底座版本过低: 需要 >=%d.%d.%d, 实际 %s"
            " —— 头文件与已加载的 libquanta.so 不匹配, 请重新 make lib"
            % (major, minor, patch, ".".join(map(str, got))))
    return got


require_version(*MIN_BASE_VERSION)

# ---- v8.1 新模块绑定（研究指标 / 块量化 / EMA / 数据增强）----
# 参数指针类型与 optim_create 保持一致（复用 _Var 前向声明模式）
# 参数指针在绑定阶段用通用 void** 类型（真实语义见下方 _Model 结构里的 params 字段）
_VP = ctypes.POINTER(ctypes.c_void_p)
_f.ema_create.restype = ctypes.c_void_p
_f.ema_create.argtypes = [_VP, ctypes.c_int, ctypes.c_float]
_f.ema_update.argtypes = [ctypes.c_void_p, _VP, ctypes.c_int]
_f.ema_copy_to.argtypes = [ctypes.c_void_p, _VP, ctypes.c_int]
_f.ema_restore.argtypes = [ctypes.c_void_p, _VP, ctypes.c_int]
_f.ema_free.argtypes = [ctypes.c_void_p]

_f.deflated_sharpe_ratio.restype = ctypes.c_float
_f.deflated_sharpe_ratio.argtypes = [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
_f.purged_kfold_splits.restype = ctypes.c_int
_f.qbq_encode.restype = None
_f.qbq_encode.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                          ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float)]
_f.qbq_decode.restype = None
_f.qbq_decode.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                          ctypes.POINTER(ctypes.c_float)]
_f.qbq_roundtrip_rmse.restype = ctypes.c_float
_f.qbq_roundtrip_rmse.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]


def deflated_sharpe(sharpe_obs, T, n_trials, skew=0.0, kurt=3.0):
    """v8.1：Deflated Sharpe Ratio（Bailey-López de Prado 2014），返回 [0,1]，负值=输入非法。"""
    return float(_f.deflated_sharpe_ratio(float(sharpe_obs), int(T), int(n_trials),
                                          float(skew), float(kurt)))


def qbq_roundtrip_rmse(x):
    """v8.1：q_blockquant 对称块量化（块=32）round-trip 的 RMSE。x: 1D ndarray。"""
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    return float(_f.qbq_roundtrip_rmse(x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), x.size))


class EmaModel:
    """v8.1 新增：参数 EMA 指数滑动平均（借鉴 timm.ModelEmaV2）

    用法：
        e = EmaModel(net, decay=0.999)
        # 训练中每步 optim_step 之后：
        e.update(net)
        # 验证/推理：
        e.apply(net); ... eval ...; e.restore(net)

    实现完全在 C 侧（零拷贝、可复现、shadow/backup 都在 native 内存）。
    代价 = 一份参数影子 + 一份暂存。"""
    def __init__(self, net, decay=0.999):
        # 与 train() 中同一模式：取底层 C Model 的 params / nparams 直接喂
        self._net = net
        mptr = _f.qmodel_model(net._qm)
        self._model = mptr.contents
        # 内存布局上 POINTER(POINTER(_Var)) == POINTER(c_void_p)，安全 cast：
        self._pp = ctypes.cast(self._model.params, ctypes.POINTER(ctypes.c_void_p))
        self._h = _f.ema_create(self._pp, int(self._model.nparams), float(decay))
        if not self._h:
            raise RuntimeError("ema_create 失败（参数为空或形状非法）")
        self._n = int(self._model.nparams)

    def update(self, net=None):
        _f.ema_update(self._h, self._pp, self._n)

    def apply(self, net=None):
        _f.ema_copy_to(self._h, self._pp, self._n)

    def restore(self, net=None):
        _f.ema_restore(self._h, self._pp, self._n)

    def free(self):
        if self._h:
            _f.ema_free(self._h)
            self._h = None

    def __del__(self):
        try: self.free()
        except Exception: pass

# ---- RNG（注意：rng_create 返回结构体「按值」，C 侧以 &rng 传入各层） ----
_f.rng_create.restype = _RNG
_f.rng_create.argtypes = [ctypes.c_ulonglong]

# ---- 层构造器 ----
_f.linear_new.restype = ctypes.POINTER(_Layer)
_f.linear_new.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RNG), ctypes.c_char_p]
_f.dropout_new.restype = ctypes.POINTER(_Layer)
_f.dropout_new.argtypes = [ctypes.c_float]
_f.batchnorm1d_new.restype = ctypes.POINTER(_Layer)
_f.batchnorm1d_new.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float]
_f.conv1d_causal_new.restype = ctypes.POINTER(_Layer)
_f.conv1d_causal_new.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RNG)]
_f.lstm_new.restype = ctypes.POINTER(_Layer)
_f.lstm_new.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RNG)]
# RNG 按值返回，传入各层时用 byref（见 rng()）
_f.act_relu_new.restype = ctypes.POINTER(_Layer);   _f.act_relu_new.argtypes = []
_f.act_tanh_new.restype = ctypes.POINTER(_Layer);   _f.act_tanh_new.argtypes = []
_f.act_sigmoid_new.restype = ctypes.POINTER(_Layer); _f.act_sigmoid_new.argtypes = []

# ---- R106 注意力层族（QK-Norm 稳定训练 / GLA 线性注意力）----
_f.mha_new_norm.restype = ctypes.POINTER(_Layer)
_f.mha_new_norm.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RNG),
                            ctypes.c_int, ctypes.c_float, ctypes.c_int]
_f.gqa_new_norm.restype = ctypes.POINTER(_Layer)
_f.gqa_new_norm.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RNG),
                            ctypes.c_int, ctypes.c_float, ctypes.c_int]
_f.gla_new.restype = ctypes.POINTER(_Layer)
_f.gla_new.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RNG)]
_f.transformer_block_new_norm.restype = ctypes.POINTER(_Layer)
_f.transformer_block_new_norm.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RNG),
                                          ctypes.c_int, ctypes.c_float, ctypes.c_int]
_f.swiglu_ffn_new.restype = ctypes.POINTER(_Layer)
_f.swiglu_ffn_new.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RNG)]
_f.dytan_new.restype = ctypes.POINTER(_Layer)
_f.dytan_new.argtypes = [ctypes.c_int]

# ---- QModel 桥接 ----
_f.qmodel_new.restype = ctypes.POINTER(_QModel);   _f.qmodel_new.argtypes = []
_f.qmodel_add.argtypes = [ctypes.POINTER(_QModel), ctypes.POINTER(_Layer)]
_f.qmodel_build.argtypes = [ctypes.POINTER(_QModel)]
_f.qmodel_train_mode.argtypes = [ctypes.POINTER(_QModel)]
_f.qmodel_eval_mode.argtypes = [ctypes.POINTER(_QModel)]
_f.qmodel_free.argtypes = [ctypes.POINTER(_QModel)]
_f.qmodel_model.restype = ctypes.POINTER(_Model);  _f.qmodel_model.argtypes = [ctypes.POINTER(_QModel)]
_f.qmodel_forward_buf.restype = ctypes.POINTER(ctypes.c_float)
_f.qmodel_forward_buf.argtypes = [ctypes.POINTER(_QModel), ctypes.POINTER(ctypes.c_float),
                                  ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
_f.qmodel_free_buf.argtypes = [ctypes.POINTER(ctypes.c_float)]
_f.qmodel_nparams.restype = ctypes.c_int;          _f.qmodel_nparams.argtypes = [ctypes.POINTER(_QModel)]
_f.qmodel_param_size.restype = ctypes.c_int
_f.qmodel_param_size.argtypes = [ctypes.POINTER(_QModel), ctypes.c_int]
_f.qmodel_param_get.restype = ctypes.c_float
_f.qmodel_param_get.argtypes = [ctypes.POINTER(_QModel), ctypes.c_int, ctypes.c_int]
_f.qmodel_param_set.argtypes = [ctypes.POINTER(_QModel), ctypes.c_int, ctypes.c_int, ctypes.c_float]

# ---- 优化器 ----
_f.optim_create.restype = ctypes.POINTER(_Optimizer)
_f.optim_create.argtypes = [ctypes.POINTER(ctypes.POINTER(_Var)), ctypes.c_int, ctypes.c_int, ctypes.c_float]
_f.optim_set_wd.argtypes = [ctypes.POINTER(_Optimizer), ctypes.c_float]
_f.optim_set_scheduler.argtypes = [ctypes.POINTER(_Optimizer), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]
_f.optim_cur_lr.restype = ctypes.c_float; _f.optim_cur_lr.argtypes = [ctypes.POINTER(_Optimizer)]
_f.optim_step.argtypes = [ctypes.POINTER(_Optimizer)]
_f.optim_free.argtypes = [ctypes.POINTER(_Optimizer)]

# ---- 训练器（命名损失，避免函数指针） ----
_f.qtrainer_new.restype = ctypes.POINTER(_Trainer)
_f.qtrainer_new.argtypes = [ctypes.POINTER(_QModel), ctypes.POINTER(_Optimizer),
                            ctypes.c_int, ctypes.c_float, ctypes.c_float,
                            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                            ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                            ctypes.c_int, ctypes.c_int]
_f.qtrainer_set_rng.argtypes = [ctypes.POINTER(_Trainer), ctypes.c_ulonglong]
_f.qtrainer_set_val.argtypes = [ctypes.POINTER(_Trainer), ctypes.POINTER(ctypes.c_float),
                                ctypes.c_int, ctypes.c_int, ctypes.c_int]
_f.qtrainer_set_intrain_val.argtypes = [ctypes.POINTER(_Trainer), ctypes.c_float, ctypes.c_int]
_f.qtrainer_run.restype = ctypes.c_float
_f.qtrainer_run.argtypes = [ctypes.POINTER(_Trainer), ctypes.c_int]
_f.qtrainer_free.argtypes = [ctypes.POINTER(_Trainer)]

# ---- 技术指标（批量多资产）----
_f.qpy_tech_sma.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                             ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
_f.qpy_tech_ema.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                             ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
_f.qpy_tech_rsi.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                             ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
_f.qpy_tech_macd.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                              ctypes.c_int, ctypes.c_int, ctypes.c_int,
                              ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                              ctypes.POINTER(ctypes.c_float)]
_f.qpy_tech_bollinger.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_float,
                                    ctypes.POINTER(ctypes.c_float),
                                    ctypes.POINTER(ctypes.c_float),
                                    ctypes.POINTER(ctypes.c_float)]
_f.qpy_tech_atr.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                             ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                             ctypes.c_int, ctypes.POINTER(ctypes.c_float)]

# ---- 低内存配置 API ----
_f.qpy_mem_budget.restype = ctypes.c_longlong;       _f.qpy_mem_budget.argtypes = []
_f.qpy_mem_available.restype = ctypes.c_longlong;    _f.qpy_mem_available.argtypes = []
_f.qpy_mem_pressure.restype = ctypes.c_double;       _f.qpy_mem_pressure.argtypes = []
_f.qpy_mem_fit_batch.restype = ctypes.c_int
_f.qpy_mem_fit_batch.argtypes = [ctypes.c_longlong, ctypes.c_int]
_f.qpy_mem_set_soft_limit.argtypes = [ctypes.c_longlong]
_f.qpy_mem_tracked.restype = ctypes.c_longlong;      _f.qpy_mem_tracked.argtypes = []
_f.qpy_mem_peak.restype = ctypes.c_longlong;         _f.qpy_mem_peak.argtypes = []
_f.qpy_mem_reset_peak.argtypes = []
_f.qpy_mem_report.argtypes = []

# ---- Trainer 低内存配置 ----
_f.qpy_trainer_set_ckpt.argtypes = [ctypes.POINTER(_Trainer), ctypes.c_int, ctypes.c_int]
_f.qpy_trainer_set_auto_batch.argtypes = [ctypes.POINTER(_Trainer), ctypes.c_int]
_f.qpy_trainer_set_graph_offload.argtypes = [ctypes.POINTER(_Trainer), ctypes.c_int]

# ---- 量化 ----
_f.quant_feature_dim.restype = ctypes.c_int; _f.quant_feature_dim.argtypes = [ctypes.c_int]
_f.quant_features.restype = ctypes.c_int
_f.quant_features.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
_f.walk_forward_splits.restype = ctypes.c_int
_f.walk_forward_splits.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.POINTER(WFold), ctypes.c_int]
_f.backtest.restype = BacktestResult
_f.backtest.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                        ctypes.c_int, BacktestCfg, ctypes.c_float]
_f.backtest_free.argtypes = [ctypes.POINTER(BacktestResult)]
_f.metric_sharpe.restype = ctypes.c_float
_f.metric_sharpe.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_float]

# ---- 序列化 ----
_f.q_save_model.argtypes = [ctypes.POINTER(_Model), ctypes.c_char_p]
_f.q_load_model.restype = ctypes.c_int; _f.q_load_model.argtypes = [ctypes.POINTER(_Model), ctypes.c_char_p]

# ---------------------------------------------------------------------------
# 4. 常量与映射
# ---------------------------------------------------------------------------
OPT_SGD, OPT_MOMENTUM, OPT_RMSPROP, OPT_ADAM, OPT_ADAMW = 0, 1, 2, 3, 4
SCHED_CONST, SCHED_STEP, SCHED_COSINE = 0, 1, 2
LOSS_MSE, LOSS_MAE, LOSS_BCE, LOSS_CE, LOSS_HUBER, LOSS_QUANTILE, LOSS_LOGCOSH, LOSS_SHARPE = range(8)
_LOSS_MAP = {
    "mse": LOSS_MSE, "mae": LOSS_MAE, "bce": LOSS_BCE, "ce": LOSS_CE,
    "huber": LOSS_HUBER, "quantile": LOSS_QUANTILE, "logcosh": LOSS_LOGCOSH, "sharpe": LOSS_SHARPE,
}

# ---------------------------------------------------------------------------
# 5. 工具
# ---------------------------------------------------------------------------
def _as_f32(x):
    a = np.ascontiguousarray(x, dtype=np.float32)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return a

def rng(seed=42):
    """确定性随机数发生器（与 C 侧可复现训练一致）。返回 RNG 结构体（按值）。"""
    return _f.rng_create(ctypes.c_ulonglong(seed))

# ---- 层构造助手（rng 为 rng() 返回的 RNG 结构体，按引用传入 C 侧） ----
def Linear(in_dim, out_dim, rng, name=b"W"):
    return _f.linear_new(in_dim, out_dim, ctypes.byref(rng), name)

def Dropout(p):
    return _f.dropout_new(p)

def BatchNorm1d(C, momentum=0.9, eps=1e-5):
    return _f.batchnorm1d_new(C, momentum, eps)

def Conv1d(in_ch, out_ch, kernel, rng):
    return _f.conv1d_causal_new(in_ch, out_ch, kernel, ctypes.byref(rng))

def LSTM(input_dim, hidden_dim, rng):
    return _f.lstm_new(input_dim, hidden_dim, ctypes.byref(rng))

def ReLU():   return _f.act_relu_new()
def Tanh():   return _f.act_tanh_new()
def Sigmoid():return _f.act_sigmoid_new()

# ---- R106 注意力层族（QK-Norm 稳定训练 / GLA 线性注意力）----
def MHA_norm(D, H, rng, use_rope=0, base=10000.0, causal=0):
    """多头注意力 + QK-Norm。输入 [N, T*D]（扁平）或 [N,T,D]。"""
    return _f.mha_new_norm(D, H, ctypes.byref(rng), use_rope, ctypes.c_float(base), causal)

def GQA_norm(D, H, G, rng, use_rope=0, base=10000.0, causal=0):
    """分组查询注意力 + QK-Norm（KV 头 G 个，H|G 整除）。"""
    return _f.gqa_new_norm(D, H, G, ctypes.byref(rng), use_rope, ctypes.c_float(base), causal)

def GLA(input_dim, hidden_dim, rng):
    """门控线性注意力（2024，线性复杂度 [N,T,F]->[N,T,H]）。"""
    return _f.gla_new(input_dim, hidden_dim, ctypes.byref(rng))

def TransformerBlock_norm(D, H, dff, rng, use_rope=0, base=10000.0, causal=0):
    """Pre-Norm Transformer 块 + QK-Norm（内部 MHA）。输入 [N,T,D] 或 [N,T*D] 扁平。"""
    return _f.transformer_block_new_norm(D, H, dff, ctypes.byref(rng), use_rope, ctypes.c_float(base), causal)

def SwiGLU(d, dff, rng):
    return _f.swiglu_ffn_new(d, dff, ctypes.byref(rng))

def DyTan(d):
    """Dynamic Tanh：y=α⊙tanh(x·β)，α 逐通道可学习（训练稳定性）。"""
    return _f.dytan_new(d)

# ---------------------------------------------------------------------------
# 6. 高层模型
# ---------------------------------------------------------------------------
class Net:
    """声明式序列模型：建层 -> build -> train / predict / save。"""

    def __init__(self):
        self._qm = _f.qmodel_new()
        self._ref = []  # 持有 C 侧 Layer 指针，避免被 GC 提前回收

    def add(self, layer_ptr):
        self._ref.append(layer_ptr)
        _f.qmodel_add(self._qm, layer_ptr)
        return self

    def build(self):
        _f.qmodel_build(self._qm)
        return self

    # 兼容 functional 风格
    def __call__(self, X):
        return self.predict(X)

    def predict(self, X):
        X = _as_f32(X)
        N, in_dim = int(X.shape[0]), int(X.shape[1])
        total = ctypes.c_int()
        xptr = X.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        buf = _f.qmodel_forward_buf(self._qm, xptr, N, in_dim, ctypes.byref(total))
        arr = np.ctypeslib.as_array(buf, shape=(total.value,)).copy()
        _f.qmodel_free_buf(buf)
        return arr.reshape(N, -1)

    def train(self, X, Y, loss="mse", lr=1e-2, batch=32, epochs=100, wd=0.0,
              optimizer="adam", scheduler="const", step_size=30, gamma=0.5,
              total_steps=None, huber_delta=1.0, quantile_tau=0.5,
              val=None, val_frac=0.0, patience=0, seed=0x1234, verbose=0,
              lowmem_config=None):
        """一行训练。loss ∈ {mse,mae,bce,ce,huber,quantile,logcosh,sharpe}。

        lowmem_config: 低内存配置字典，支持以下键：
            - gradient_checkpointing: bool 或 dict(mode=1, segments=4)
              mode: 0=关闭, 1=按段, 2=激进(每层)
            - auto_batch: bool（压力驱动自动 batch 缩放）
            - graph_offload: bool（压力驱动激活换出到文件）
        """
        X = _as_f32(X); Y = _as_f32(Y)
        N, in_dim = int(X.shape[0]), int(X.shape[1])
        ydim = int(Y.shape[1])
        kind = _LOSS_MAP[loss]
        opt_kind = {"sgd": OPT_SGD, "momentum": OPT_MOMENTUM, "rmsprop": OPT_RMSPROP,
                    "adam": OPT_ADAM, "adamw": OPT_ADAMW}[optimizer]

        mptr = _f.qmodel_model(self._qm)
        model = mptr.contents
        opt = _f.optim_create(model.params, model.nparams, opt_kind, lr)
        _f.optim_set_wd(opt, wd)

        # 学习率调度
        if scheduler == "step":
            ts = total_steps or (epochs * ((N + batch - 1) // batch))
            _f.optim_set_scheduler(opt, SCHED_STEP, ts, step_size, gamma)
        elif scheduler == "cosine":
            ts = total_steps or (epochs * ((N + batch - 1) // batch))
            _f.optim_set_scheduler(opt, SCHED_COSINE, ts, step_size, gamma)

        # 训练模式（dropout / batchnorm 生效）
        _f.qmodel_train_mode(self._qm)

        xptr = X.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        yptr = Y.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        tr = _f.qtrainer_new(self._qm, opt, kind, float(huber_delta), float(quantile_tau),
                             xptr, N, in_dim, yptr, ydim, batch, epochs)
        _f.qtrainer_set_rng(tr, ctypes.c_ulonglong(seed))
        if val is not None:
            V = _as_f32(val[0]); Vy = _as_f32(val[1])
            vptr = V.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            vyptr = Vy.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            _f.qtrainer_set_val(tr, vptr, int(V.shape[0]), int(Vy.shape[1]), int(patience))
        elif val_frac > 0:
            _f.qtrainer_set_intrain_val(tr, float(val_frac), int(patience))

        # 低内存配置
        if lowmem_config is not None:
            # 梯度检查点
            ckpt = lowmem_config.get("gradient_checkpointing", False)
            if ckpt:
                if isinstance(ckpt, dict):
                    mode = ckpt.get("mode", 1)
                    segments = ckpt.get("segments", 4)
                else:
                    mode, segments = 1, 4
                _f.qpy_trainer_set_ckpt(tr, int(mode), int(segments))
            # 自动 batch 缩放
            if lowmem_config.get("auto_batch", False):
                _f.qpy_trainer_set_auto_batch(tr, 1)
            # 自动图换出
            if lowmem_config.get("graph_offload", False):
                _f.qpy_trainer_set_graph_offload(tr, 1)

        best = _f.qtrainer_run(tr, int(verbose))
        _f.qtrainer_free(tr)
        _f.optim_free(opt)
        _f.qmodel_eval_mode(self._qm)  # 推理模式
        return float(best)

    def save(self, path):
        mptr = _f.qmodel_model(self._qm)
        if _f.q_save_model(mptr, os.fsencode(path)) != 0:
            raise RuntimeError("保存模型失败: %s" % path)

    def load(self, path):
        mptr = _f.qmodel_model(self._qm)
        if _f.q_load_model(mptr, os.fsencode(path)) != 0:
            raise RuntimeError("载入模型失败（架构不匹配?）: %s" % path)

    def nparams(self):
        return _f.qmodel_nparams(self._qm)

    def parameters(self):
        """返回 [(size,)] 列表，便于审计/热启动。"""
        out = []
        n = self.nparams()
        for i in range(n):
            out.append(_f.qmodel_param_size(self._qm, i))
        return out

    def __del__(self):
        try:
            if getattr(self, "_qm", None):
                _f.qmodel_free(self._qm)
        except Exception:
            pass

def Sequential(layers, rng=None):
    """quanta.Sequential([quanta.Linear(2,8,rng), quanta.Tanh(), quanta.Linear(8,1,rng)])"""
    net = Net()
    for L in layers:
        net.add(L)
    net.build()
    return net

# ---------------------------------------------------------------------------
# 7. 量化特优 API
# ---------------------------------------------------------------------------
def features(price, A=1):
    """严格因果特征。price: 一维(单资产)或二维[T,A](多资产)。返回 [T, F] numpy。"""
    price = np.ascontiguousarray(price, dtype=np.float32)
    if price.ndim == 1:
        T = price.shape[0]; A_ = 1
        p1d = price
    else:
        T, A_ = price.shape[0], price.shape[1]
        p1d = price.reshape(-1)  # 行主序 [T,A]
    F = _f.quant_feature_dim(A_)
    feat = np.zeros(T * F, dtype=np.float32)
    pptr = p1d.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    fptr = feat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    got = _f.quant_features(pptr, T, A_, fptr)
    assert got == F, "feature dim mismatch %d != %d" % (got, F)
    return feat.reshape(T, F)

def walk_forward(N, train_len, test_len, step=0, max_folds=64):
    """滚动切分；返回 [(tr_start,tr_end,te_start,te_end), ...]。"""
    folds = (WFold * max_folds)()
    n = _f.walk_forward_splits(N, train_len, test_len, step, folds, max_folds)
    return [(folds[i].tr_start, folds[i].tr_end, folds[i].te_start, folds[i].te_end)
            for i in range(n)]

def backtest(price, signal, fee=0.0005, slippage=0.0002, lag=1, ann_factor=252.0):
    """含成本回测（信号滞后 lag 步成交，杜绝未来函数）。返回 dict。"""
    price = np.ascontiguousarray(price, dtype=np.float32)
    signal = np.ascontiguousarray(signal, dtype=np.float32).ravel()
    T = int(price.shape[0])
    cfg = BacktestCfg(fee=fee, slippage=slippage, lag=int(lag))
    pptr = price.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    sptr = signal.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    res = _f.backtest(pptr, sptr, T, cfg, ann_factor)
    equity = np.ctypeslib.as_array(res.equity, shape=(res.T,)).copy() if res.T > 0 else np.array([])
    ret = np.ctypeslib.as_array(res.ret, shape=(res.T,)).copy() if res.T > 0 else np.array([])
    _f.backtest_free(ctypes.byref(res))
    return {
        "equity": equity, "ret": ret, "T": res.T,
        "total_return": res.total_return, "ann_return": res.ann_return,
        "sharpe": res.sharpe, "sortino": res.sortino,
        "maxdd": res.maxdd, "n_trades": res.n_trades,
    }

def sharpe(ret, ann_factor=252.0):
    ret = np.ascontiguousarray(ret, dtype=np.float32).ravel()
    return float(_f.metric_sharpe(ret.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                  ret.shape[0], ann_factor))

# ---------------------------------------------------------------------------
# 7.5 技术指标（批量多资产，OpenMP 并行）
# ---------------------------------------------------------------------------
class ta:
    """技术指标命名空间：所有函数输入输出均为 numpy 数组。

    单资产调用::

        sma = quanta.ta.sma(close, period=20)   # close: (T,)

    多资产批量调用::

        sma = quanta.ta.sma(prices, period=20)  # prices: (n_assets, T) 行主序
    """

    @staticmethod
    def sma(price, period=20):
        """简单移动平均。price: (T,) 单资产 或 (n_assets, T) 多资产。"""
        price = np.ascontiguousarray(price, dtype=np.float32)
        if price.ndim == 1:
            n_assets, n_days = 1, price.shape[0]
            p = price.reshape(1, -1)
        else:
            n_assets, n_days = price.shape[0], price.shape[1]
            p = price
        out = np.zeros_like(p)
        pptr = p.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        optr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        _f.qpy_tech_sma(pptr, n_assets, n_days, int(period), optr)
        return out.reshape(price.shape)

    @staticmethod
    def ema(price, period=20):
        """指数移动平均。"""
        price = np.ascontiguousarray(price, dtype=np.float32)
        if price.ndim == 1:
            n_assets, n_days = 1, price.shape[0]
            p = price.reshape(1, -1)
        else:
            n_assets, n_days = price.shape[0], price.shape[1]
            p = price
        out = np.zeros_like(p)
        pptr = p.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        optr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        _f.qpy_tech_ema(pptr, n_assets, n_days, int(period), optr)
        return out.reshape(price.shape)

    @staticmethod
    def rsi(price, period=14):
        """RSI 相对强弱指标。"""
        price = np.ascontiguousarray(price, dtype=np.float32)
        if price.ndim == 1:
            n_assets, n_days = 1, price.shape[0]
            p = price.reshape(1, -1)
        else:
            n_assets, n_days = price.shape[0], price.shape[1]
            p = price
        out = np.zeros_like(p)
        pptr = p.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        optr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        _f.qpy_tech_rsi(pptr, n_assets, n_days, int(period), optr)
        return out.reshape(price.shape)

    @staticmethod
    def macd(price, fast=12, slow=26, signal=9):
        """MACD。返回 (macd_line, signal_line, histogram)。"""
        price = np.ascontiguousarray(price, dtype=np.float32)
        orig_shape = price.shape
        if price.ndim == 1:
            n_assets, n_days = 1, price.shape[0]
            p = price.reshape(1, -1)
        else:
            n_assets, n_days = price.shape[0], price.shape[1]
            p = price
        macd = np.zeros_like(p)
        sig = np.zeros_like(p)
        hist = np.zeros_like(p)
        pptr = p.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        _f.qpy_tech_macd(pptr, n_assets, n_days, int(fast), int(slow), int(signal),
                         macd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                         sig.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                         hist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return (macd.reshape(orig_shape), sig.reshape(orig_shape), hist.reshape(orig_shape))

    @staticmethod
    def bollinger(price, period=20, k=2.0):
        """布林带。返回 (upper, middle, lower)。"""
        price = np.ascontiguousarray(price, dtype=np.float32)
        orig_shape = price.shape
        if price.ndim == 1:
            n_assets, n_days = 1, price.shape[0]
            p = price.reshape(1, -1)
        else:
            n_assets, n_days = price.shape[0], price.shape[1]
            p = price
        upper = np.zeros_like(p)
        middle = np.zeros_like(p)
        lower = np.zeros_like(p)
        pptr = p.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        _f.qpy_tech_bollinger(pptr, n_assets, n_days, int(period), float(k),
                              upper.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                              middle.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                              lower.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return (upper.reshape(orig_shape), middle.reshape(orig_shape), lower.reshape(orig_shape))

    @staticmethod
    def atr(high, low, close, period=14):
        """ATR 真实波幅。high/low/close 形状一致：(T,) 或 (n_assets, T)。"""
        high = np.ascontiguousarray(high, dtype=np.float32)
        low = np.ascontiguousarray(low, dtype=np.float32)
        close = np.ascontiguousarray(close, dtype=np.float32)
        orig_shape = high.shape
        if high.ndim == 1:
            n_assets, n_days = 1, high.shape[0]
            h = high.reshape(1, -1)
            l = low.reshape(1, -1)
            c = close.reshape(1, -1)
        else:
            n_assets, n_days = high.shape[0], high.shape[1]
            h, l, c = high, low, close
        out = np.zeros_like(h)
        _f.qpy_tech_atr(h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        l.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        n_assets, n_days, int(period),
                        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 7.6 低内存配置 API
# ---------------------------------------------------------------------------
class LowMem:
    """低内存子系统配置与监控。

    用法::

        # 查询内存状态
        print(quanta.lowmem.pressure())

        # 设置软限（超过 80% 开始拒绝分配）
        quanta.lowmem.set_soft_limit(8 * 1024**3)  # 8 GB

        # 计算安全 batch size
        safe_batch = quanta.lowmem.fit_batch(bytes_per_sample=1024*1024, desired=128)

        # 在 Trainer 中启用梯度检查点
        net.train(X, Y, lowmem_config={'gradient_checkpointing': True, ...})
    """

    @staticmethod
    def budget():
        """硬预算（字节）= min(物理内存, cgroup 限额)。"""
        return int(_f.qpy_mem_budget())

    @staticmethod
    def available():
        """实时可用字节（min(cgroup 剩余, MemAvailable)）。"""
        return int(_f.qpy_mem_available())

    @staticmethod
    def pressure():
        """内存压力 0.0(空闲) ~ 1.0(触限)。"""
        return float(_f.qpy_mem_pressure())

    @staticmethod
    def tracked():
        """当前跟踪分配字节数。"""
        return int(_f.qpy_mem_tracked())

    @staticmethod
    def peak():
        """历史峰值字节数。"""
        return int(_f.qpy_mem_peak())

    @staticmethod
    def reset_peak():
        """重置峰值统计。"""
        _f.qpy_mem_reset_peak()

    @staticmethod
    def set_soft_limit(bytes_):
        """设置软限（字节）。0 恢复默认（硬预算 × 0.80）。"""
        _f.qpy_mem_set_soft_limit(ctypes.c_longlong(bytes_))

    @staticmethod
    def fit_batch(bytes_per_sample, desired_batch):
        """
        根据当前内存预算计算安全的 batch size。

        Args:
            bytes_per_sample: 单样本占用字节数（估算激活+参数+梯度）
            desired_batch: 期望的 batch size
        Returns:
            int: 安全的 batch size（至少 1）
        """
        return int(_f.qpy_mem_fit_batch(ctypes.c_longlong(bytes_per_sample), desired_batch))

    @staticmethod
    def report():
        """打印内存预算/跟踪/池/换出全景报告。"""
        _f.qpy_mem_report()


# 便捷别名
lowmem = LowMem()

# ---- Net 训练方法增强：支持低内存配置 ----
# （在 Net.train 中通过 lowmem_config 参数启用）
# 我们扩展原 train 方法以支持低内存选项

# ---------------------------------------------------------------------------
# 8. 自测（make pycheck）
# ---------------------------------------------------------------------------
def _selftest():
    print("=== Quanta Python 自测 ===")
    ok = True
    def check(name, cond):
        nonlocal ok
        ok = ok and cond
        print("  [%s] %s" % ("PASS" if cond else "FAIL", name))

    hv = header_version()
    check("底座版本 == include/q_version.h（%s）" % (".".join(map(str, hv)) if hv else "读取失败"),
          hv is not None and version() == hv)
    check("底座版本 >= 绑定层最低要求（%s）" % ".".join(map(str, MIN_BASE_VERSION)),
          version() >= MIN_BASE_VERSION)
    rng_ = rng(42)
    net = Sequential([
        Linear(2, 8, rng_, b"W1"), Tanh(), Linear(8, 1, rng_, b"W2"),
    ])
    check("build nparams>0", net.nparams() > 0)

    X = np.random.RandomState(0).randn(400, 2).astype(np.float32)
    Y = (X[:, 0:1] * 0.7 + X[:, 1:1 + 1] * 0.3 + 0.05 * np.random.randn(400, 1).astype(np.float32))
    net.train(X, Y, loss="huber", lr=1e-2, batch=32, epochs=250, verbose=0)
    pred = net.predict(X)
    mse = float(np.mean((pred - Y) ** 2))
    check("train mse 明显下降 (<0.05)", mse < 0.05)

    # 保存 / 载入往返
    path = "/tmp/_quanta_selftest.qmd"
    net.save(path)
    net2 = Sequential([Linear(2, 8, rng(1), b"W1"), Tanh(), Linear(8, 1, rng(1), b"W2")])
    net2.load(path)
    pred2 = net2.predict(X)
    check("save/load 一致", np.max(np.abs(pred - pred2)) < 1e-5)

    # 量化：均值回复价格 + 滞后成交回测
    n = 600
    p = np.cumsum(np.random.RandomState(7).randn(n).astype(np.float32)) * 0.5 + 100.0
    sig = np.zeros(n, dtype=np.float32)
    sig[1:] = np.sign(np.diff(p))  # 简单反转信号
    r = backtest(p, sig, fee=0.0005, slippage=0.0002, lag=1, ann_factor=252.0)
    check("backtest 返回权益曲线长度一致", r["equity"].shape[0] == n)
    check("sharpe 为有限值", np.isfinite(r["sharpe"]))
    print("  回测: sharpe=%.3f sortino=%.3f maxdd=%.3f trades=%d"
          % (r["sharpe"], r["sortino"], r["maxdd"], r["n_trades"]))

    # ---- 技术指标 ----
    print("  --- 技术指标 ---")
    close = np.cumsum(np.random.RandomState(3).randn(100).astype(np.float32)) * 0.5 + 50.0

    sma = ta.sma(close, period=20)
    check("SMA 形状正确", sma.shape == close.shape)
    check("SMA 后段非零", np.any(sma[20:] != 0))

    ema = ta.ema(close, period=20)
    check("EMA 形状正确", ema.shape == close.shape)

    rsi = ta.rsi(close, period=14)
    check("RSI 形状正确", rsi.shape == close.shape)
    check("RSI 在 0-100 之间", np.all(rsi[14:] >= 0) and np.all(rsi[14:] <= 100))

    macd_line, signal_line, hist = ta.macd(close)
    check("MACD 形状正确", macd_line.shape == close.shape)

    upper, middle, lower = ta.bollinger(close, period=20, k=2.0)
    check("布林带形状正确", upper.shape == close.shape)
    check("布林带上轨 >= 中轨", np.all(upper[20:] >= middle[20:] - 1e-5))

    # 多资产批量
    prices = np.random.RandomState(5).randn(5, 100).astype(np.float32).cumsum(axis=1) + 50.0
    sma_batch = ta.sma(prices, period=10)
    check("批量 SMA 形状正确", sma_batch.shape == prices.shape)

    # ---- 低内存 API ----
    print("  --- 低内存 API ---")
    budget = lowmem.budget()
    check("内存预算 > 0", budget > 0)

    avail = lowmem.available()
    check("可用内存 > 0", avail > 0)

    pressure = lowmem.pressure()
    check("内存压力在 [0,1]", 0.0 <= pressure <= 1.0)

    tracked = lowmem.tracked()
    check("跟踪分配 >= 0", tracked >= 0)

    safe_batch = lowmem.fit_batch(1024 * 1024, 128)
    check("fit_batch >= 1", safe_batch >= 1)

    print("  内存: budget=%.1fMB avail=%.1fMB pressure=%.2f safe_batch=%d"
          % (budget / 1024 / 1024, avail / 1024 / 1024, pressure, safe_batch))

    print("SELFTEST", "ALL PASS" if ok else "FAILED")
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(_selftest())
