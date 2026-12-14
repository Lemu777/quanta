# -*- coding: utf-8 -*-
"""R95：quanta 底座优化关键方向——训练吞吐对照基准
旧版 Python autograd TriModalNet vs quanta C 底座（同参数量级，合成数据，CPU 32 线程）。
"""
import os, time, sys
_NCPUS = os.cpu_count() or 8
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, str(_NCPUS))
import numpy as np

def bench_legacy_python(batch=2048, iters=20):
    """旧版：TriModalNet 手写 autograd（TCN + 融合 MLP），forward+backward+Adam 一步。"""
    sys.path.insert(0, "/workspace/quanta/presets/trimodal_net")
    import model as M
    from model import TriModalNet as Net
    import train_eval as TE
    cfg = dict(TE.DEFAULT_CFG)
    rng = M.make_rng(20240816)
    net = Net(cfg, rng)
    ps = net.params()
    nparams = net.count_params()
    opt = M.Adam(ps, lr=2e-3)
    B = batch
    tech = np.random.RandomState(1).randn(B, cfg["tech_channels"], 60).astype(np.float32) * 0.5
    fund = np.random.RandomState(2).randn(B, cfg["fund_dim_in"]).astype(np.float32) * 0.3
    macro = np.random.RandomState(3).randn(B, cfg["macro_dim_in"]).astype(np.float32) * 0.3
    y = (np.random.RandomState(4).rand(B) > 0.5).astype(np.float32).reshape(B, 1)
    # warmup
    for _ in range(2):
        logit = net.forward(tech, fund, macro)
        loss = M.bce_with_logits(logit, y)
        loss.backward()
        opt.step()
        opt.zero_grad()
    t0 = time.time()
    for _ in range(iters):
        logit = net.forward(tech, fund, macro)
        loss = M.bce_with_logits(logit, y)
        loss.backward()
        opt.step()
        opt.zero_grad()
    dt = time.time() - t0
    tps = iters * B / dt
    print(f"[旧版Python] 参数={nparams:,} batch={B} iters={iters} 总耗时={dt:.1f}s -> {tps:,.0f} samples/s", flush=True)
    return tps

def bench_quanta_c(batch=2048, epochs=3):
    """quanta C 底座：同参数量级 MLP（Linear 堆叠，C GEMM + OpenMP），Trainer 批量训练。"""
    sys.path.insert(0, "/workspace/quanta/python")
    import quanta as Q
    in_dim = 60 * 20  # 技术窗口展平 1200
    rng = Q.rng(20240816)
    net = Q.Net()
    net.add(Q.Linear(in_dim, 512, rng)).add(Q.Tanh())
    net.add(Q.Linear(512, 512, rng)).add(Q.Tanh())
    net.add(Q.Linear(512, 512, rng)).add(Q.Tanh())
    net.add(Q.Linear(512, 256, rng)).add(Q.Tanh())
    net.add(Q.Linear(256, 1, rng))
    net.build()
    N = batch * 20
    X = np.random.RandomState(5).randn(N, in_dim).astype(np.float32) * 0.5
    Y = (np.random.RandomState(6).rand(N) > 0.5).astype(np.float32).reshape(N, 1)
    t0 = time.time()
    best = net.train(X, Y, loss="bce", lr=2e-3, batch=batch, epochs=epochs, verbose=0)
    dt = time.time() - t0
    tps = N * epochs / dt
    print(f"[quanta-C] 输入[{N},{in_dim}] batch={batch} epochs={epochs} 总耗时={dt:.1f}s -> {tps:,.0f} samples/s (best_loss={best:.4f})", flush=True)
    return tps

if __name__ == "__main__":
    print(f"=== R95 训练吞吐对照（CPU {_NCPUS} 线程）===", flush=True)
    a = bench_legacy_python()
    b = bench_quanta_c()
    print(f"=== 差距：quanta-C / 旧版Python = {b/a:.1f}x ===", flush=True)
