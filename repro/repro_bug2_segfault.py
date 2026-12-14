#!/usr/bin/env python3
"""
Bug 2 — 复现脚本：训练真实 HRTF 数据时 C 侧段错误 (segfault in qtrainer_run)

前置条件：
  - 已用任意方式构建 quanta v5 底座（libquanta.so），其 Python 封装在 $QUANTA_V5_PYTHON/quanta.py
  - 本脚本只依赖 numpy + v5 底座，不依赖 QuantaSuite 工程（避免 v3/v5 同名冲突）

用法：
  QUANTA_V5_PYTHON=/path/to/quanta_v5/python  python3 repro_bug2_segfault.py crash
  QUANTA_V5_PYTHON=/path/to/quanta_v5/python  python3 repro_bug2_segfault.py random

现象：
  - crash  ：在“真实 HRTF 坐标展开数据”上 net.train() 第一个 batch 就段错误
             (Python traceback 指向 quanta.py 的 _f.qtrainer_run，C 侧 READ 近空指针)
  - random ：完全相同的张量形状、随机值，则训练正常 -> 说明是“数据值/分布”触发的 NULL 解引用，
             而非形状或容量问题（已确认：256 行小数据也崩，排除数据量/梯度累积爆炸）

数据文件（与本脚本同目录，由导出脚本生成）：
  - hrtf_crash_sample.npz    : Xc(256,36) 坐标,  Y(256,2)=[幅度,相位]，幅度在 [0.56,1.0] 正窄带
  - random_same_shape.npz    : 同形状的纯随机数据（不崩，作对照）
"""
import sys, os, importlib.util, argparse
import numpy as np

QV5 = os.environ.get("QUANTA_V5_PYTHON", "/workspace/vendor/quanta_v5/python")
spec = importlib.util.spec_from_file_location("quanta_v5", os.path.join(QV5, "quanta.py"))
Q = importlib.util.module_from_spec(spec)
sys.modules["quanta_v5"] = Q
spec.loader.exec_module(Q)

# 与 QuantaHRTF v5 崩溃时完全一致的宽度
W = [36, 384, 384, 384, 256, 256, 128, 2]


def build(seed=42):
    rng = Q.rng(seed)
    net = Q.Sequential([])
    for i in range(len(W) - 1):
        net.add(Q.Linear(W[i], W[i + 1], rng, ("H%d" % i).encode()))
        if W[i + 1] != 2:  # 末层输出=2 后不加 BN
            net.add(Q.BatchNorm1d(W[i + 1]))
            net.add(Q.ReLU())
            net.add(Q.Dropout(0.05))
    net.build()
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="?", default="crash", choices=["crash", "random"])
    args = ap.parse_args()
    fname = "hrtf_crash_sample.npz" if args.which == "crash" else "random_same_shape.npz"
    d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), fname))
    X, Y = d["Xc"], d["Y"]
    print("[%s] X=%s Y=%s  训练 1 epoch (huber/adamw/batch=32) ..." % (args.which, X.shape, Y.shape))
    net = build()
    net.train(X, Y, loss="huber", lr=1e-2, batch=32, epochs=1,
              optimizer="adamw", scheduler="cosine", huber_delta=0.2)
    print("[%s] OK（未崩溃）—— 若看到这行，说明 bug 已修复" % args.which)


if __name__ == "__main__":
    main()
