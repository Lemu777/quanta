#!/usr/bin/env python3
"""
Bug 1 — 复现脚本：OpenMP GEMM 数据竞争导致前向/预测非确定性

前置条件：
  - quanta v5 底座已构建（libquanta.so）。OPENMP 取值取决于你如何构建：
      * 默认 `make lib`            -> OPENMP=1（竞态存在）
      * `make lib OPENMP=0 ...`    -> OPENMP=0（确定性，但单线程）
  - 运行务必设 OMP_NUM_THREADS=1（否则 OpenMP 内部多线程会加剧竞态，且更慢）

用法：
  QUANTA_V5_PYTHON=/path/to/quanta_v5/python  OMP_NUM_THREADS=1  python3 repro_bug1_gemm_race.py

预期结果：
  - OPENMP=1 构建：两次完全相同的 predict() 结果差异 > 1e-3（竞态），训练 loss 几乎不下降
  - OPENMP=0 构建：差异 == 0.0（确定性），训练正常收敛

说明：
  此前“save/load 不一致/模型坏了”的表象，本质是这条竞态——参数其实保存正确，
  但 load 后两次前向结果不同，被误判为存档损坏。单线程构建可规避，但不是修复。
"""
import sys, os, importlib.util
import numpy as np

QV5 = os.environ.get("QUANTA_V5_PYTHON", "/workspace/vendor/quanta_v5/python")
spec = importlib.util.spec_from_file_location("quanta_v5", os.path.join(QV5, "quanta.py"))
Q = importlib.util.module_from_spec(spec)
sys.modules["quanta_v5"] = Q
spec.loader.exec_module(Q)

rng = Q.rng(42)
net = Q.Sequential([])
net.add(Q.Linear(36, 128, rng, b"L0"))
net.add(Q.BatchNorm1d(128))
net.add(Q.ReLU())
net.add(Q.Linear(128, 36, rng, b"L1"))
net.build()

np.random.seed(0)
X = np.random.RandomState(0).randn(256, 36).astype(np.float32)
Y = np.random.RandomState(1).randn(256, 36).astype(np.float32)
net.train(X, Y, loss="huber", lr=1e-3, batch=64, epochs=20,
          optimizer="adamw", scheduler="cosine")

a = net.predict(X[:16])
b = net.predict(X[:16])
diff = float(np.max(np.abs(a - b)))
print("两次相同 predict() 的最大差异 = %.6g" % diff)
if diff > 1e-3:
    print(">>> 检测到 GEMM 竞态（非确定性）。请改用 OPENMP=0 构建或修复并行 GEMM。")
else:
    print(">>> 确定性 OK（差异为 0）。")
