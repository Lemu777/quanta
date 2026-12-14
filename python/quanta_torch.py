#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
quanta_torch —— PyTorch 风格的 quanta API

让 PyTorch 用户可以几乎无缝切换到 quanta：

    import quanta_torch as qt

    x = qt.randn(32, 128, requires_grad=True)
    w = qt.randn(128, 64, requires_grad=True)
    y = x @ w
    y = qt.relu(y)
    loss = y.sum()
    loss.backward()
    print(x.grad)

设计原则：
  - 零外部依赖（除 numpy），ctypes 直连 libquanta.so
  - 零拷贝优先：numpy <-> quanta 张量共享底层内存
  - API 风格尽量贴近 PyTorch，降低迁移成本
  - 错误处理：C 侧异常时 Python 侧抛出 RuntimeError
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
# 2. ctypes 不透明类型
# ---------------------------------------------------------------------------
class _Var(ctypes.Structure):
    pass  # 不透明：Python 侧从不解引用

class _Optimizer(ctypes.Structure):
    _fields_ = [("dummy", ctypes.c_int)]  # 不透明，仅占位

_VarPtr = ctypes.POINTER(_Var)
_OptimizerPtr = ctypes.POINTER(_Optimizer)

# ---------------------------------------------------------------------------
# 3. 函数签名绑定（quanta_torch 风格 FFI）
# ---------------------------------------------------------------------------
_f = _lib

# ---- 张量创建 ----
_f.qpy_tensor_zeros.restype = _VarPtr
_f.qpy_tensor_zeros.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int]

_f.qpy_tensor_ones.restype = _VarPtr
_f.qpy_tensor_ones.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int]

_f.qpy_tensor_randn.restype = _VarPtr
_f.qpy_tensor_randn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                  ctypes.c_ulonglong, ctypes.c_int]

_f.qpy_tensor_from_array.restype = _VarPtr
_f.qpy_tensor_from_array.argtypes = [ctypes.POINTER(ctypes.c_float),
                                      ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                      ctypes.c_int]

_f.qpy_tensor_from_numpy.restype = _VarPtr
_f.qpy_tensor_from_numpy.argtypes = [ctypes.POINTER(ctypes.c_float),
                                      ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                      ctypes.c_int]

_f.qpy_tensor_free.argtypes = [_VarPtr]

# ---- 张量属性 ----
_f.qpy_tensor_ndim.restype = ctypes.c_int
_f.qpy_tensor_ndim.argtypes = [_VarPtr]

_f.qpy_tensor_shape.argtypes = [_VarPtr, ctypes.POINTER(ctypes.c_int)]

_f.qpy_tensor_nelem.restype = ctypes.c_int
_f.qpy_tensor_nelem.argtypes = [_VarPtr]

_f.qpy_tensor_dtype.restype = ctypes.c_int
_f.qpy_tensor_dtype.argtypes = []

_f.qpy_tensor_requires_grad.restype = ctypes.c_int
_f.qpy_tensor_requires_grad.argtypes = [_VarPtr]

_f.qpy_tensor_data_ptr.restype = ctypes.POINTER(ctypes.c_float)
_f.qpy_tensor_data_ptr.argtypes = [_VarPtr]

_f.qpy_tensor_get_data.argtypes = [_VarPtr, ctypes.POINTER(ctypes.c_float)]

_f.qpy_tensor_get_grad.restype = ctypes.c_int
_f.qpy_tensor_get_grad.argtypes = [_VarPtr, ctypes.POINTER(ctypes.c_float), ctypes.c_int]

# ---- 张量操作 ----
_f.qpy_tensor_add.restype = _VarPtr;    _f.qpy_tensor_add.argtypes = [_VarPtr, _VarPtr]
_f.qpy_tensor_sub.restype = _VarPtr;    _f.qpy_tensor_sub.argtypes = [_VarPtr, _VarPtr]
_f.qpy_tensor_mul.restype = _VarPtr;    _f.qpy_tensor_mul.argtypes = [_VarPtr, _VarPtr]
_f.qpy_tensor_div.restype = _VarPtr;    _f.qpy_tensor_div.argtypes = [_VarPtr, _VarPtr]
_f.qpy_tensor_matmul.restype = _VarPtr; _f.qpy_tensor_matmul.argtypes = [_VarPtr, _VarPtr]
_f.qpy_tensor_relu.restype = _VarPtr;   _f.qpy_tensor_relu.argtypes = [_VarPtr]
_f.qpy_tensor_sigmoid.restype = _VarPtr;_f.qpy_tensor_sigmoid.argtypes = [_VarPtr]
_f.qpy_tensor_tanh.restype = _VarPtr;   _f.qpy_tensor_tanh.argtypes = [_VarPtr]

_f.qpy_tensor_sum.restype = _VarPtr
_f.qpy_tensor_sum.argtypes = [_VarPtr, ctypes.POINTER(ctypes.c_int), ctypes.c_int]

_f.qpy_tensor_mean.restype = _VarPtr
_f.qpy_tensor_mean.argtypes = [_VarPtr, ctypes.POINTER(ctypes.c_int), ctypes.c_int]

_f.qpy_tensor_softmax.restype = _VarPtr
_f.qpy_tensor_softmax.argtypes = [_VarPtr, ctypes.c_int]

_f.qpy_tensor_add_scalar.restype = _VarPtr
_f.qpy_tensor_add_scalar.argtypes = [_VarPtr, ctypes.c_float]
_f.qpy_tensor_mul_scalar.restype = _VarPtr
_f.qpy_tensor_mul_scalar.argtypes = [_VarPtr, ctypes.c_float]
_f.qpy_tensor_pow_scalar.restype = _VarPtr
_f.qpy_tensor_pow_scalar.argtypes = [_VarPtr, ctypes.c_float]

# ---- autograd ----
_f.qpy_tensor_backward.argtypes = [_VarPtr]
_f.qpy_zero_grad.argtypes = [_VarPtr]
_f.qpy_tensor_requires_grad_.argtypes = [_VarPtr, ctypes.c_int]

_f.qpy_tensor_detach.restype = _VarPtr
_f.qpy_tensor_detach.argtypes = [_VarPtr]

# ---- 优化器 ----
_f.qpy_optim_sgd.restype = _OptimizerPtr
_f.qpy_optim_sgd.argtypes = [ctypes.POINTER(_VarPtr), ctypes.c_int,
                              ctypes.c_float, ctypes.c_float, ctypes.c_float]

_f.qpy_optim_adam.restype = _OptimizerPtr
_f.qpy_optim_adam.argtypes = [ctypes.POINTER(_VarPtr), ctypes.c_int,
                               ctypes.c_float, ctypes.c_float, ctypes.c_float,
                               ctypes.c_float, ctypes.c_float]

_f.qpy_optim_adamw.restype = _OptimizerPtr
_f.qpy_optim_adamw.argtypes = [ctypes.POINTER(_VarPtr), ctypes.c_int,
                                ctypes.c_float, ctypes.c_float, ctypes.c_float,
                                ctypes.c_float, ctypes.c_float]

_f.qpy_optim_lion.restype = _OptimizerPtr
_f.qpy_optim_lion.argtypes = [ctypes.POINTER(_VarPtr), ctypes.c_int,
                               ctypes.c_float, ctypes.c_float, ctypes.c_float,
                               ctypes.c_float]

_f.qpy_optim_step.argtypes = [_OptimizerPtr]
_f.qpy_optim_zero_grad.argtypes = [_OptimizerPtr]
_f.qpy_optim_free.argtypes = [_OptimizerPtr]

# ---- 损失函数 ----
_f.qpy_loss_mse.restype = _VarPtr;  _f.qpy_loss_mse.argtypes = [_VarPtr, _VarPtr]
_f.qpy_loss_mae.restype = _VarPtr;  _f.qpy_loss_mae.argtypes = [_VarPtr, _VarPtr]
_f.qpy_loss_cross_entropy.restype = _VarPtr
_f.qpy_loss_cross_entropy.argtypes = [_VarPtr, _VarPtr, ctypes.c_int]

# ---- 横截面算子（金融量化，可微）----
_f.qpy_cs_zscore.restype = _VarPtr
_f.qpy_cs_zscore.argtypes = [_VarPtr, ctypes.c_int, ctypes.c_float]
_f.qpy_cs_rank.restype = _VarPtr
_f.qpy_cs_rank.argtypes = [_VarPtr, ctypes.c_int]
_f.qpy_cs_quantile.restype = _VarPtr
_f.qpy_cs_quantile.argtypes = [_VarPtr, ctypes.c_int, ctypes.c_float]
_f.qpy_drawdown.restype = _VarPtr
_f.qpy_drawdown.argtypes = [_VarPtr, ctypes.c_int]
_f.qpy_turnover.restype = _VarPtr
_f.qpy_turnover.argtypes = [_VarPtr, ctypes.c_int]

# ---------------------------------------------------------------------------
# 4. 工具函数
# ---------------------------------------------------------------------------
_Q_MAX_DIM = 8

def _shape_to_c(shape):
    """将 Python tuple/list 形状转为 ctypes int 数组。"""
    arr = (ctypes.c_int * len(shape))(*shape)
    return arr, len(shape)

def _get_shape(var_ptr):
    """从 Var* 获取形状 tuple。"""
    ndim = _f.qpy_tensor_ndim(var_ptr)
    buf = (ctypes.c_int * _Q_MAX_DIM)()
    _f.qpy_tensor_shape(var_ptr, buf)
    return tuple(buf[i] for i in range(ndim))

def _as_float_ptr(arr):
    """获取 numpy 数组的 float 指针（要求 contiguous float32）。"""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), a

# ---------------------------------------------------------------------------
# 5. Tensor 类
# ---------------------------------------------------------------------------
class Tensor:
    """
    quanta_torch 张量：封装 C 侧 Var*，支持 autograd 与常见算子。

    示例::

        x = qt.randn(4, 8, requires_grad=True)
        y = x * 2 + 1
        loss = y.sum()
        loss.backward()
        print(x.grad)
    """

    def __init__(self, var_ptr, _ref=None, _owns_data=True, _prev=None):
        """
        内部构造函数。用户应使用 qt.randn/zeros/ones/tensor 等工厂函数。

        Args:
            var_ptr: ctypes Var* 指针
            _ref: 持有引用以防止底层数据被 GC（零拷贝 numpy 场景）
            _owns_data: 是否负责释放 C 侧资源（默认 True）
            _prev: 输入张量引用列表，保持计算图存活防止中间节点被提前 GC
        """
        self._ptr = var_ptr
        self._ref = _ref  # 保持 numpy 引用，防止 GC 回收数据
        self._owns_data = _owns_data
        self._grad_cache = None  # 缓存 grad numpy 数组
        self._prev = list(_prev) if _prev else []  # 计算图前驱引用

    # ---- 属性 ----
    @property
    def shape(self):
        """张量形状 tuple，例如 (32, 128)。"""
        return _get_shape(self._ptr)

    @property
    def ndim(self):
        """维度数量。"""
        return _f.qpy_tensor_ndim(self._ptr)

    @property
    def nelem(self):
        """总元素数。"""
        return _f.qpy_tensor_nelem(self._ptr)

    @property
    def dtype(self):
        """数据类型（目前仅 float32）。"""
        return np.float32

    @property
    def requires_grad(self):
        """是否需要梯度。"""
        return bool(_f.qpy_tensor_requires_grad(self._ptr))

    @property
    def grad(self):
        """
        梯度张量（numpy 数组）。如果尚未计算梯度，返回 None。

        注意：每次访问都会从 C 侧拷贝数据，修改返回值不会影响内部梯度。
        """
        nelem = self.nelem
        buf = np.zeros(nelem, dtype=np.float32)
        has_grad = _f.qpy_tensor_get_grad(
            self._ptr,
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            nelem
        )
        if not has_grad:
            return None
        return buf.reshape(self.shape)

    # ---- 生命周期 ----
    def __del__(self):
        if self._owns_data and self._ptr:
            try:
                _f.qpy_tensor_free(self._ptr)
            except Exception:
                pass
            self._ptr = None

    # ---- 数据导出 ----
    def numpy(self):
        """
        拷贝数据为 numpy 数组（行主序）。

        Returns:
            np.ndarray: 与张量形状一致的 float32 数组。
        """
        nelem = self.nelem
        buf = np.empty(nelem, dtype=np.float32)
        _f.qpy_tensor_get_data(
            self._ptr,
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        return buf.reshape(self.shape)

    def detach(self):
        """
        返回一个新张量，共享数据但脱离计算图（无梯度）。

        Returns:
            Tensor: 无梯度的新张量（共享底层数据）。
        """
        new_ptr = _f.qpy_tensor_detach(self._ptr)
        return Tensor(new_ptr, _ref=self._ref, _owns_data=True)

    def requires_grad_(self, mode=True):
        """
        就地设置是否需要梯度。

        Args:
            mode: True/False
        Returns:
            self
        """
        _f.qpy_tensor_requires_grad_(self._ptr, 1 if mode else 0)
        return self

    # ---- autograd ----
    def backward(self):
        """
        从当前张量开始反向传播，计算所有叶子节点的梯度。

        要求当前张量是标量（单元素），或已初始化梯度。
        """
        _f.qpy_tensor_backward(self._ptr)

    def zero_grad(self):
        """清零当前张量所在计算图的所有梯度。"""
        _f.qpy_zero_grad(self._ptr)

    # ---- 算子方法 ----
    def relu(self):
        """ReLU 激活：max(x, 0)。"""
        return Tensor(_f.qpy_tensor_relu(self._ptr), _prev=[self])

    def sigmoid(self):
        """Sigmoid 激活：1 / (1 + exp(-x))。"""
        return Tensor(_f.qpy_tensor_sigmoid(self._ptr), _prev=[self])

    def tanh(self):
        """Tanh 激活。"""
        return Tensor(_f.qpy_tensor_tanh(self._ptr), _prev=[self])

    def sum(self, dim=None, keepdim=False):
        """
        求和。

        Args:
            dim: 归约轴（int 或 tuple/list），None 表示全部归约为标量。
            keepdim: 是否保留维度（暂未实现，仅用于 API 兼容）。
        Returns:
            Tensor: 归约后的张量。
        """
        if dim is None:
            result = _f.qpy_tensor_sum(self._ptr, None, 0)
        else:
            if isinstance(dim, int):
                dims = [dim]
            else:
                dims = list(dim)
            ndim = self.ndim
            # 处理负轴
            dims = [d % ndim for d in dims]
            arr = (ctypes.c_int * len(dims))(*dims)
            result = _f.qpy_tensor_sum(self._ptr, arr, len(dims))
        return Tensor(result, _prev=[self])

    def mean(self, dim=None):
        """
        求均值。

        Args:
            dim: 归约轴（int 或 tuple/list），None 表示全部归约为标量。
        Returns:
            Tensor: 归约后的张量。
        """
        if dim is None:
            result = _f.qpy_tensor_mean(self._ptr, None, 0)
        else:
            if isinstance(dim, int):
                dims = [dim]
            else:
                dims = list(dim)
            ndim = self.ndim
            dims = [d % ndim for d in dims]
            arr = (ctypes.c_int * len(dims))(*dims)
            result = _f.qpy_tensor_mean(self._ptr, arr, len(dims))
        return Tensor(result, _prev=[self])

    def softmax(self, dim=-1):
        """
        Softmax 沿指定轴。

        Args:
            dim: 沿哪一维做 softmax。
        Returns:
            Tensor: 归一化后的张量。
        """
        ndim = self.ndim
        d = dim % ndim
        return Tensor(_f.qpy_tensor_softmax(self._ptr, d), _prev=[self])

    # ---- 操作符重载 ----
    def __add__(self, other):
        if isinstance(other, Tensor):
            return Tensor(_f.qpy_tensor_add(self._ptr, other._ptr), _prev=[self, other])
        else:
            return Tensor(_f.qpy_tensor_add_scalar(self._ptr, float(other)), _prev=[self])

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, Tensor):
            return Tensor(_f.qpy_tensor_sub(self._ptr, other._ptr), _prev=[self, other])
        else:
            return Tensor(_f.qpy_tensor_add_scalar(self._ptr, -float(other)), _prev=[self])

    def __rsub__(self, other):
        # other - self = -(self - other)
        neg = Tensor(_f.qpy_tensor_mul_scalar(self._ptr, -1.0), _prev=[self])
        return Tensor(_f.qpy_tensor_add_scalar(neg._ptr, float(other)), _prev=[neg])

    def __mul__(self, other):
        if isinstance(other, Tensor):
            return Tensor(_f.qpy_tensor_mul(self._ptr, other._ptr), _prev=[self, other])
        else:
            return Tensor(_f.qpy_tensor_mul_scalar(self._ptr, float(other)), _prev=[self])

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        if isinstance(other, Tensor):
            return Tensor(_f.qpy_tensor_div(self._ptr, other._ptr), _prev=[self, other])
        else:
            return Tensor(_f.qpy_tensor_mul_scalar(self._ptr, 1.0 / float(other)), _prev=[self])

    def __rtruediv__(self, other):
        # other / self
        inv = Tensor(_f.qpy_tensor_pow_scalar(self._ptr, -1.0), _prev=[self])
        result = inv * other
        return result

    def __neg__(self):
        return Tensor(_f.qpy_tensor_mul_scalar(self._ptr, -1.0), _prev=[self])

    def __matmul__(self, other):
        if not isinstance(other, Tensor):
            return NotImplemented
        return Tensor(_f.qpy_tensor_matmul(self._ptr, other._ptr), _prev=[self, other])

    def __pow__(self, power):
        return Tensor(_f.qpy_tensor_pow_scalar(self._ptr, float(power)), _prev=[self])

    # ---- 显示 ----
    def __repr__(self):
        data = self.numpy()
        return f"quanta_torch.Tensor(shape={self.shape}, requires_grad={self.requires_grad})\n{data}"

    def __str__(self):
        return self.__repr__()


# ---------------------------------------------------------------------------
# 6. 顶层工厂函数
# ---------------------------------------------------------------------------
_rng_seed_counter = [42]  # 简易种子序列

def _next_seed():
    """下一个种子（确保每次 randn 调用得到不同数据）。"""
    _rng_seed_counter[0] += 1
    return _rng_seed_counter[0]

def randn(*size, requires_grad=False, seed=None):
    """
    创建标准正态分布随机张量。

    Args:
        *size: 形状，例如 randn(32, 128)
        requires_grad: 是否需要梯度
        seed: 随机种子（None 则使用内部递增种子）
    Returns:
        Tensor: 随机初始化的张量
    """
    if seed is None:
        seed = _next_seed()
    shape_arr, ndim = _shape_to_c(size)
    ptr = _f.qpy_tensor_randn(ndim, shape_arr, ctypes.c_ulonglong(seed),
                               1 if requires_grad else 0)
    return Tensor(ptr)

def zeros(*size, requires_grad=False):
    """
    创建零值张量。

    Args:
        *size: 形状，例如 zeros(32, 128)
        requires_grad: 是否需要梯度
    Returns:
        Tensor: 零值张量
    """
    shape_arr, ndim = _shape_to_c(size)
    ptr = _f.qpy_tensor_zeros(ndim, shape_arr, 1 if requires_grad else 0)
    return Tensor(ptr)

def ones(*size, requires_grad=False):
    """
    创建全 1 张量。

    Args:
        *size: 形状
        requires_grad: 是否需要梯度
    Returns:
        Tensor: 全 1 张量
    """
    shape_arr, ndim = _shape_to_c(size)
    ptr = _f.qpy_tensor_ones(ndim, shape_arr, 1 if requires_grad else 0)
    return Tensor(ptr)

def tensor(data, requires_grad=False, copy=True):
    """
    从 list/numpy 创建张量。

    Args:
        data: list 或 numpy 数组
        requires_grad: 是否需要梯度
        copy: True=拷贝数据，False=零拷贝共享（仅 numpy float32 contiguous 时支持）
    Returns:
        Tensor
    """
    arr = np.asarray(data, dtype=np.float32)
    if not copy and arr.flags['C_CONTIGUOUS'] and arr.dtype == np.float32:
        # 零拷贝模式
        shape_arr, ndim = _shape_to_c(arr.shape)
        ptr = _f.qpy_tensor_from_numpy(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ndim, shape_arr, 1 if requires_grad else 0
        )
        return Tensor(ptr, _ref=arr)  # 持有引用防 GC
    else:
        # 拷贝模式
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        shape_arr, ndim = _shape_to_c(arr.shape)
        ptr = _f.qpy_tensor_from_array(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ndim, shape_arr, 1 if requires_grad else 0
        )
        return Tensor(ptr)


# ---------------------------------------------------------------------------
# 7. nn 模块
# ---------------------------------------------------------------------------
class _NNModule:
    """命名空间占位；实际 nn 通过下面的类实现。"""
    pass

class Module:
    """
    神经网络模块基类（PyTorch 风格）。

    子类应实现 __init__（注册子模块/参数）和 forward()。

    示例::

        class MyNet(qt.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = qt.nn.Linear(128, 64)
                self.relu = qt.nn.ReLU()
                self.fc2 = qt.nn.Linear(64, 10)

            def forward(self, x):
                x = self.fc1(x)
                x = self.relu(x)
                x = self.fc2(x)
                return x
    """

    def __init__(self):
        self._modules = {}   # 子模块
        self._params = []    # 参数列表（Tensor 列表）
        self.training = True

    def __setattr__(self, name, value):
        # 自动注册子模块和参数
        if isinstance(value, Module):
            if '_modules' not in self.__dict__:
                self.__dict__['_modules'] = {}
            self._modules[name] = value
        object.__setattr__(self, name, value)

    def parameters(self):
        """
        返回所有可训练参数的列表。

        Returns:
            list[Tensor]: 所有参数张量
        """
        params = list(self._params)
        for m in self._modules.values():
            params.extend(m.parameters())
        return params

    def forward(self, x):
        """前向传播，子类必须实现。"""
        raise NotImplementedError("子类必须实现 forward()")

    def __call__(self, x):
        return self.forward(x)

    def train(self):
        """设置为训练模式。"""
        self.training = True
        for m in self._modules.values():
            m.train()
        return self

    def eval(self):
        """设置为评估模式。"""
        self.training = False
        for m in self._modules.values():
            m.eval()
        return self


class Linear(Module):
    """
    全连接层：y = x @ W + b

    Args:
        in_features: 输入特征数
        out_features: 输出特征数
        bias: 是否使用偏置（默认 True）
    """

    def __init__(self, in_features, out_features, bias=True, seed=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        if seed is None:
            seed = _next_seed()

        # 权重 [in, out]，Xavier 初始化
        self.weight = randn(in_features, out_features, requires_grad=True, seed=seed)
        # 按 Xavier 缩放
        import math
        scale = math.sqrt(2.0 / (in_features + out_features))
        self.weight = self.weight * scale

        if bias:
            self.bias = zeros(out_features, requires_grad=True)
            self._params.append(self.bias)
        else:
            self.bias = None

        self._params.append(self.weight)

    def forward(self, x):
        """前向：x @ W + b"""
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out


class ReLU(Module):
    """ReLU 激活层。"""

    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x.relu()


class Sigmoid(Module):
    """Sigmoid 激活层。"""

    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x.sigmoid()


class Tanh(Module):
    """Tanh 激活层。"""

    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x.tanh()


class Sequential(Module):
    """
    顺序容器：按顺序执行各子模块。

    示例::

        model = qt.nn.Sequential(
            qt.nn.Linear(128, 64),
            qt.nn.ReLU(),
            qt.nn.Linear(64, 10),
        )
    """

    def __init__(self, *layers):
        super().__init__()
        for i, layer in enumerate(layers):
            setattr(self, f"layer_{i}", layer)
        self._layers = layers

    def forward(self, x):
        for layer in self._layers:
            x = layer(x)
        return x


class Flatten(Module):
    """
    展平层：将输入张量除第一维（batch）外的所有维度展平。

    输入形状 [N, *] -> 输出形状 [N, D]
    """

    def __init__(self, start_dim=1, end_dim=-1):
        super().__init__()
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, x):
        """暂不支持 reshape 操作，直接返回（假设输入已是 2D）。"""
        # 当前 quanta_torch v1 暂未暴露 reshape op
        # 对于 2D 输入直接返回；对于更高维输入用户需手动处理
        return x


# ---- nn.functional ----
class _Functional:
    """functional 命名空间。"""

    @staticmethod
    def relu(x):
        """ReLU 激活。"""
        return x.relu()

    @staticmethod
    def sigmoid(x):
        """Sigmoid 激活。"""
        return x.sigmoid()

    @staticmethod
    def tanh(x):
        """Tanh 激活。"""
        return x.tanh()

    @staticmethod
    def softmax(x, dim=-1):
        """Softmax 沿指定轴。"""
        return x.softmax(dim)

    @staticmethod
    def mse_loss(pred, target):
        """
        均方误差损失（MSE）。

        Args:
            pred: 预测值 Tensor
            target: 目标值 Tensor
        Returns:
            Tensor: 标量损失
        """
        return Tensor(_f.qpy_loss_mse(pred._ptr, target._ptr), _prev=[pred, target])

    @staticmethod
    def cross_entropy(logits, target, dim=-1):
        """
        交叉熵损失（含 softmax）。

        Args:
            logits: 未归一化的 logits [N, C]
            target: 目标概率分布（one-hot 或 soft label）[N, C]
            dim: 类别维度
        Returns:
            Tensor: 标量损失
        """
        ndim = logits.ndim
        d = dim % ndim
        return Tensor(_f.qpy_loss_cross_entropy(logits._ptr, target._ptr, d),
                      _prev=[logits, target])


# ---------------------------------------------------------------------------
# 8. optim 模块
# ---------------------------------------------------------------------------
class _OptimModule:
    """optim 命名空间占位。"""
    pass

class _OptimizerBase:
    """优化器基类。"""

    def __init__(self, params, opt_ptr, var_ptrs_arr):
        self._params = list(params)  # 持有参数 Tensor 引用（防 GC）
        self._ptr = opt_ptr
        self._var_ptrs = var_ptrs_arr  # 持有 ctypes 指针数组（防 GC，优化器直接引用它）

    def step(self):
        """执行一步参数更新。"""
        _f.qpy_optim_step(self._ptr)

    def zero_grad(self):
        """清零所有参数的梯度。"""
        _f.qpy_optim_zero_grad(self._ptr)

    def __del__(self):
        if self._ptr:
            try:
                _f.qpy_optim_free(self._ptr)
            except Exception:
                pass
            self._ptr = None


class SGD(_OptimizerBase):
    """
    随机梯度下降优化器（带动量支持）。

    Args:
        params: 待优化参数列表（Tensor 列表）
        lr: 学习率
        momentum: 动量系数（>0 启用动量）
        weight_decay: 权重衰减系数
    """

    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0):
        var_ptrs = (ctypes.POINTER(_Var) * len(params))(
            *[p._ptr for p in params]
        )
        opt = _f.qpy_optim_sgd(var_ptrs, len(params), float(lr),
                               float(momentum), float(weight_decay))
        super().__init__(params, opt, var_ptrs)


class Adam(_OptimizerBase):
    """
    Adam 优化器。

    Args:
        params: 待优化参数列表
        lr: 学习率
        betas: (beta1, beta2) 动量系数
        eps: 数值稳定小量
        weight_decay: 权重衰减
    """

    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        var_ptrs = (ctypes.POINTER(_Var) * len(params))(
            *[p._ptr for p in params]
        )
        opt = _f.qpy_optim_adam(var_ptrs, len(params), float(lr),
                                float(betas[0]), float(betas[1]),
                                float(eps), float(weight_decay))
        super().__init__(params, opt, var_ptrs)


class AdamW(_OptimizerBase):
    """
    AdamW 优化器（解耦权重衰减的 Adam）。

    Args:
        params: 待优化参数列表
        lr: 学习率
        betas: (beta1, beta2)
        eps: 数值稳定小量
        weight_decay: 解耦权重衰减
    """

    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        var_ptrs = (ctypes.POINTER(_Var) * len(params))(
            *[p._ptr for p in params]
        )
        opt = _f.qpy_optim_adamw(var_ptrs, len(params), float(lr),
                                 float(betas[0]), float(betas[1]),
                                 float(eps), float(weight_decay))
        super().__init__(params, opt, var_ptrs)


class Lion(_OptimizerBase):
    """
    Lion 优化器（符号动量，Chen et al. 2023）。

    Args:
        params: 待优化参数列表
        lr: 学习率（通常为 Adam 的 1/3 ~ 1/10）
        betas: (beta1, beta2)
        weight_decay: 权重衰减
    """

    def __init__(self, params, lr=0.001, betas=(0.9, 0.99), weight_decay=0.0):
        var_ptrs = (ctypes.POINTER(_Var) * len(params))(
            *[p._ptr for p in params]
        )
        opt = _f.qpy_optim_lion(var_ptrs, len(params), float(lr),
                                float(betas[0]), float(betas[1]),
                                float(weight_decay))
        super().__init__(params, opt, var_ptrs)


# ---------------------------------------------------------------------------
# 9. 组装 nn / optim / functional 命名空间
# ---------------------------------------------------------------------------
class _NNNamespace:
    """nn 命名空间。"""
    Module = Module
    Linear = Linear
    ReLU = ReLU
    Sigmoid = Sigmoid
    Tanh = Tanh
    Sequential = Sequential
    Flatten = Flatten
    functional = _Functional()


class _OptimNamespace:
    """optim 命名空间。"""
    SGD = SGD
    Adam = Adam
    AdamW = AdamW
    Lion = Lion


nn = _NNNamespace()
optim = _OptimNamespace()
functional = _Functional()


# ---------------------------------------------------------------------------
# 10. 便捷函数（从 quanta 原 API 引用，便于直接使用）
# ---------------------------------------------------------------------------
def relu(x):
    """ReLU 激活函数。"""
    return x.relu()

def sigmoid(x):
    """Sigmoid 激活函数。"""
    return x.sigmoid()

def tanh(x):
    """Tanh 激活函数。"""
    return x.tanh()

def softmax(x, dim=-1):
    """Softmax 函数。"""
    return x.softmax(dim)


# ---------------------------------------------------------------------------
# 10.5 横截面算子（金融量化，可微）
# ---------------------------------------------------------------------------
def cs_zscore(x, dim=-1, eps=1e-8):
    """
    横截面 Z-Score 标准化（按 dim 维归一化，均值为 0 标准差为 1）。

    Args:
        x: 输入张量
        dim: 沿哪一维做横截面标准化
        eps: 数值稳定小量
    Returns:
        Tensor: 标准化后的张量
    """
    ndim = x.ndim
    d = dim % ndim
    return Tensor(_f.qpy_cs_zscore(x._ptr, d, float(eps)), _prev=[x])


def cs_rank(x, dim=-1):
    """
    横截面排名（归一化到 [0,1]，平均排名处理并列）。

    Args:
        x: 输入张量
        dim: 沿哪一维做排名
    Returns:
        Tensor: 归一化排名 [0,1]
    """
    ndim = x.ndim
    d = dim % ndim
    return Tensor(_f.qpy_cs_rank(x._ptr, d), _prev=[x])


def cs_quantile(x, dim=-1, q=0.5):
    """
    横截面分位数截断（保留 top q 比例，其余置对应分位数值）。

    Args:
        x: 输入张量
        dim: 沿哪一维
        q: 分位数 (0,1)
    Returns:
        Tensor: 分位数截断后的张量
    """
    ndim = x.ndim
    d = dim % ndim
    return Tensor(_f.qpy_cs_quantile(x._ptr, d, float(q)), _prev=[x])


def drawdown(x, dim=-1):
    """
    回撤序列（相对累计最大值的跌幅）。

    Args:
        x: 输入张量（如净值曲线）
        dim: 沿哪一维计算
    Returns:
        Tensor: 回撤序列（<=0）
    """
    ndim = x.ndim
    d = dim % ndim
    return Tensor(_f.qpy_drawdown(x._ptr, d), _prev=[x])


def turnover(position, dim=-1):
    """
    换手率（相邻仓位差绝对值之和）。

    Args:
        position: 仓位序列
        dim: 沿哪一维计算
    Returns:
        Tensor: 换手率标量
    """
    ndim = position.ndim
    d = dim % ndim
    return Tensor(_f.qpy_turnover(position._ptr, d), _prev=[position])


# ---------------------------------------------------------------------------
# 11. 自测
# ---------------------------------------------------------------------------
def _selftest():
    """简单自测：基础运算 + 简单 MLP 训练。"""
    print("=== quanta_torch 自测 ===")
    ok = True
    def check(name, cond):
        nonlocal ok
        ok = ok and cond
        print("  [%s] %s" % ("PASS" if cond else "FAIL", name))

    # --- 基础张量运算 ---
    a = ones(2, 3)
    b = ones(2, 3) * 2
    c = a + b
    check("add shape", c.shape == (2, 3))
    check("add values", np.allclose(c.numpy(), 3.0))

    d = a * b
    check("mul values", np.allclose(d.numpy(), 2.0))

    # matmul
    x = randn(4, 8, seed=1)
    w = randn(8, 6, seed=2)
    y = x @ w
    check("matmul shape", y.shape == (4, 6))

    # 激活函数
    r = relu(randn(10, seed=3))
    check("relu 非负", np.all(r.numpy() >= 0))

    s = sigmoid(zeros(5))
    check("sigmoid(0)=0.5", np.allclose(s.numpy(), 0.5))

    # sum / mean
    z = ones(3, 4)
    check("sum all", np.isclose(z.sum().numpy().item(), 12.0))
    check("mean all", np.isclose(z.mean().numpy().item(), 1.0))

    # softmax
    sm = softmax(randn(5, 10, seed=4), dim=-1)
    sm_data = sm.numpy()
    check("softmax 求和=1", np.allclose(sm_data.sum(axis=-1), 1.0))

    # --- autograd ---
    x = randn(4, requires_grad=True, seed=5)
    y = x * 2 + 1
    loss = y.sum()
    loss.backward()
    g = x.grad
    check("backward grad 存在", g is not None)
    check("grad 形状正确", g.shape == (4,))
    check("grad 值正确（d(sum(2x+1))/dx = 2）", np.allclose(g, 2.0))

    # --- 简单 MLP 训练 ---
    N, in_dim, hid_dim, out_dim = 64, 8, 16, 2
    np.random.seed(0)
    X_np = np.random.randn(N, in_dim).astype(np.float32)
    W_true = np.random.randn(in_dim, out_dim).astype(np.float32) * 0.5
    Y_np = X_np @ W_true + 0.1 * np.random.randn(N, out_dim).astype(np.float32)

    model = nn.Sequential(
        nn.Linear(in_dim, hid_dim, seed=10),
        nn.ReLU(),
        nn.Linear(hid_dim, out_dim, seed=11),
    )
    params = model.parameters()
    opt = Adam(params, lr=1e-2)

    X = tensor(X_np)
    Y = tensor(Y_np)

    losses = []
    for step in range(100):
        opt.zero_grad()
        out = model(X)
        loss = functional.mse_loss(out, Y)
        losses.append(loss.numpy().item())
        loss.backward()
        opt.step()

    check("MLP loss 下降", losses[-1] < losses[0])
    check("MLP loss 显著下降 (< 初始的 50%)", losses[-1] < 0.5 * losses[0])
    print(f"  训练: loss 初始={losses[0]:.4f} 最终={losses[-1]:.4f}")

    # --- 对比 PyTorch（如可用）---
    try:
        import torch
        print("\n  --- 与 PyTorch 数值对比 ---")
        torch.manual_seed(42)
        # 前向对比
        x_np = np.random.randn(8, 16).astype(np.float32)
        w_np = np.random.randn(16, 4).astype(np.float32)

        x_qt = tensor(x_np.copy())
        w_qt = tensor(w_np.copy())
        y_qt = (x_qt @ w_qt).relu().sum()

        x_pt = torch.tensor(x_np.copy())
        w_pt = torch.tensor(w_np.copy())
        y_pt = (x_pt @ w_pt).relu().sum()

        diff = abs(y_qt.numpy().item() - y_pt.item())
        check("前向数值对比（matmul+relu+sum）", diff < 1e-4)
        print(f"  quanta={y_qt.numpy().item():.6f}  pytorch={y_pt.item():.6f}  diff={diff:.2e}")

        # 反向对比
        x_qt2 = tensor(x_np.copy(), requires_grad=True)
        w_qt2 = tensor(w_np.copy(), requires_grad=True)
        loss_qt = (x_qt2 @ w_qt2).relu().sum()
        loss_qt.backward()

        x_pt2 = torch.tensor(x_np.copy(), requires_grad=True)
        w_pt2 = torch.tensor(w_np.copy(), requires_grad=True)
        loss_pt = (x_pt2 @ w_pt2).relu().sum()
        loss_pt.backward()

        gx_diff = np.max(np.abs(x_qt2.grad - x_pt2.grad.numpy()))
        gw_diff = np.max(np.abs(w_qt2.grad - w_pt2.grad.numpy()))
        check("反向 grad 对比（x）", gx_diff < 1e-4)
        check("反向 grad 对比（w）", gw_diff < 1e-4)
        print(f"  grad_x max_diff={gx_diff:.2e}  grad_w max_diff={gw_diff:.2e}")

    except ImportError:
        print("\n  环境无 PyTorch，跳过对比测试")

    print("\nSELFTEST", "ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_selftest())
