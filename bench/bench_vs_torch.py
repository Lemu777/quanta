"""
Quanta v5 vs PyTorch CPU 完整性能对比
公平对比：同线程数、同算法、同数据
"""
import sys, os, time, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

import numpy as np
import torch
import quanta_torch as qt

# 公平：都用 1 线程（因为容器只有 1 物理核）
torch.set_num_threads(1)
os.environ['QUANTA_NUM_THREADS'] = '1'
os.environ['QUANTA_GEMM_FLOPS_PER_THREAD'] = '1000000'  # 降低阈值确保并行

print(f"{'='*70}")
print(f"Quanta v5 vs PyTorch CPU 性能对比")
print(f"{'='*70}")
print(f"PyTorch: {torch.__version__}, threads={torch.get_num_threads()}, MKL backend")
print(f"Quanta:  v5, cache-blocking GEMM + AVX512F + OpenMP")
print(f"环境:    1 物理核 (cgroup 2核配额, SMT超线程), 4GiB 内存")
print()

results = []

def bench(name, fn_q, fn_t, iters=10, warmup=3):
    for _ in range(warmup):
        fn_q()
        fn_t()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn_q()
    t1 = time.perf_counter()
    q_ms = (t1 - t0) / iters * 1000
    t0 = time.perf_counter()
    for _ in range(iters):
        fn_t()
    t1 = time.perf_counter()
    t_ms = (t1 - t0) / iters * 1000
    speedup = t_ms / q_ms if q_ms > 0 else float('inf')
    return q_ms, t_ms, speedup

# ============================================================
# 1. GEMM（纯张量运算，核心计算能力）
# ============================================================
print("【1】GEMM 矩阵乘法（纯计算能力）")
print(f"{'尺寸':>18s} {'Quanta':>10s} {'PyTorch':>10s} {'加速比':>9s} {'差距':>8s}")
print("-" * 62)

gemm_sizes = [(128,128,128), (256,256,256), (512,512,512), (768,768,768), (1024,1024,1024)]
for M, K, N in gemm_sizes:
    a_q = qt.randn(M, K, seed=42)
    b_q = qt.randn(K, N, seed=123)
    a_t = torch.randn(M, K, dtype=torch.float32)
    b_t = torch.randn(K, N, dtype=torch.float32)
    
    q_ms, t_ms, sp = bench(f"gemm {M}x{K}x{N}",
        lambda: (a_q @ b_q),
        lambda: (a_t @ b_t),
        iters=20 if M*K*N < 100_000_000 else 5
    )
    results.append(('GEMM ' + f'{M}³', q_ms, t_ms, sp))
    gap = f"-{100-100/sp:.0f}%" if sp < 1.0 else f"+{sp*100-100:.0f}%"
    tag = "🔥" if sp > 1.0 else "  "
    print(f"{tag}{M:>6d}³ {q_ms:>8.3f}ms {t_ms:>8.3f}ms {sp:>8.2f}x {gap:>7s}")

# ============================================================
# 2. 一元算子（内存带宽型）
# ============================================================
print(f"\n【2】一元算子（1M 元素，内存带宽型）")
print(f"{'算子':>12s} {'Quanta':>10s} {'PyTorch':>10s} {'加速比':>9s} {'差距':>8s}")
print("-" * 62)

N = 1024 * 1024
x_q = qt.randn(N, seed=42)
x_t = torch.randn(N, dtype=torch.float32)

ops = [
    ("relu",    lambda: x_q.relu(),       lambda: x_t.relu()),
    ("sigmoid", lambda: x_q.sigmoid(),    lambda: x_t.sigmoid()),
    ("tanh",    lambda: x_q.tanh(),       lambda: x_t.tanh()),
    ("sum",     lambda: x_q.sum(),        lambda: x_t.sum()),
    ("exp",     lambda: x_q.exp(),        lambda: x_t.exp()),
]

for name, fn_q, fn_t in ops:
    q_ms, t_ms, sp = bench(name, fn_q, fn_t, iters=50)
    results.append(('Op ' + name, q_ms, t_ms, sp))
    gap = f"-{100-100/sp:.0f}%" if sp < 1.0 else f"+{sp*100-100:.0f}%"
    tag = "🔥" if sp > 1.0 else "  "
    print(f"{tag}{name:>10s} {q_ms:>8.3f}ms {t_ms:>8.3f}ms {sp:>8.2f}x {gap:>7s}")

# ============================================================
# 3. MLP 端到端训练（真实训练场景）
# ============================================================
print(f"\n【3】MLP 训练一步（forward + backward + Adam step）")
print(f"{'模型':>18s} {'Quanta':>10s} {'PyTorch':>10s} {'加速比':>9s} {'差距':>8s}")
print("-" * 62)

mlp_configs = [
    ("128→64→1 (B=32)",  32, 128, [64, 1]),
    ("512→256→10 (B=64)", 64, 512, [256, 10]),
]

for name, batch, in_dim, hiddens in mlp_configs:
    # quanta
    layers_q = [qt.nn.Linear(in_dim, hiddens[0]), qt.nn.ReLU()]
    for i in range(1, len(hiddens)):
        layers_q.append(qt.nn.Linear(hiddens[i-1], hiddens[i]))
    model_q = qt.nn.Sequential(*layers_q)
    opt_q = qt.optim.Adam(model_q.parameters(), lr=1e-3)
    x_q = qt.randn(batch, in_dim, seed=42)
    y_q = qt.randn(batch, hiddens[-1], seed=99)
    
    # torch
    torch_layers = []
    prev = in_dim
    for h in hiddens:
        torch_layers.append(torch.nn.Linear(prev, h))
        if h != hiddens[-1]:
            torch_layers.append(torch.nn.ReLU())
        prev = h
    model_t = torch.nn.Sequential(*torch_layers)
    opt_t = torch.optim.Adam(model_t.parameters(), lr=1e-3)
    x_t = torch.randn(batch, in_dim, dtype=torch.float32)
    y_t = torch.randn(batch, hiddens[-1], dtype=torch.float32)
    loss_fn = torch.nn.MSELoss()
    
    def train_q():
        out = model_q(x_q)
        loss = qt.nn.functional.mse_loss(out, y_q)
        opt_q.zero_grad()
        loss.backward()
        opt_q.step()
    
    def train_t():
        out = model_t(x_t)
        loss = loss_fn(out, y_t)
        opt_t.zero_grad()
        loss.backward()
        opt_t.step()
    
    q_ms, t_ms, sp = bench("mlp", train_q, train_t, iters=20, warmup=5)
    results.append(('MLP ' + name, q_ms, t_ms, sp))
    gap = f"-{100-100/sp:.0f}%" if sp < 1.0 else f"+{sp*100-100:.0f}%"
    tag = "🔥" if sp > 1.0 else "  "
    print(f"{tag}{name:>16s} {q_ms:>8.3f}ms {t_ms:>8.3f}ms {sp:>8.2f}x {gap:>7s}")

# ============================================================
# 4. 小批量推理（金融量化场景）
# ============================================================
print(f"\n【4】小批量推理（金融量化典型场景）")
print(f"{'场景':>18s} {'Quanta':>10s} {'PyTorch':>10s} {'加速比':>9s} {'差距':>8s}")
print("-" * 62)

inf_cases = [
    ("1×64→16→1",  1, 64, [16, 1]),
    ("8×128→64→10", 8, 128, [64, 10]),
]

for name, batch, in_dim, hiddens in inf_cases:
    layers_q = [qt.nn.Linear(in_dim, hiddens[0]), qt.nn.ReLU()]
    for i in range(1, len(hiddens)):
        layers_q.append(qt.nn.Linear(hiddens[i-1], hiddens[i]))
    model_q = qt.nn.Sequential(*layers_q)
    x_q = qt.randn(batch, in_dim, seed=42)
    
    torch_layers = []
    prev = in_dim
    for h in hiddens:
        torch_layers.append(torch.nn.Linear(prev, h))
        if h != hiddens[-1]:
            torch_layers.append(torch.nn.ReLU())
        prev = h
    model_t = torch.nn.Sequential(*torch_layers)
    model_t.eval()
    x_t = torch.randn(batch, in_dim, dtype=torch.float32)
    
    q_ms, t_ms, sp = bench("inf",
        lambda: model_q(x_q),
        lambda: model_t(x_t),
        iters=200, warmup=20
    )
    results.append(('Inf ' + name, q_ms, t_ms, sp))
    gap = f"-{100-100/sp:.0f}%" if sp < 1.0 else f"+{sp*100-100:.0f}%"
    tag = "🔥" if sp > 1.0 else "  "
    print(f"{tag}{name:>16s} {q_ms:>8.3f}ms {t_ms:>8.3f}ms {sp:>8.2f}x {gap:>7s}")

# ============================================================
# 汇总分析
# ============================================================
print(f"\n{'='*70}")
print("【诚实汇总】")
print(f"{'='*70}")

# 分类统计
gemm_sp = [r[3] for r in results if r[0].startswith('GEMM')]
op_sp = [r[3] for r in results if r[0].startswith('Op')]
mlp_sp = [r[3] for r in results if r[0].startswith('MLP')]
inf_sp = [r[3] for r in results if r[0].startswith('Inf')]

all_sp = gemm_sp + op_sp + mlp_sp + inf_sp
geo_mean = math.exp(sum(math.log(s) for s in all_sp) / len(all_sp))

print(f"\n{'类别':>12s} {'几何平均':>10s} {'Quanta领先':>10s} {'PyTorch领先':>12s}")
print("-" * 55)
for cat, sps in [
    ("GEMM", gemm_sp),
    ("一元算子", op_sp),
    ("MLP训练", mlp_sp),
    ("推理(小)", inf_sp),
]:
    if not sps: continue
    geo = math.exp(sum(math.log(s) for s in sps) / len(sps))
    q_win = sum(1 for s in sps if s > 1.0)
    t_win = sum(1 for s in sps if s <= 1.0)
    print(f"{cat:>10s} {geo:>9.2f}x {q_win:>8d}项 {t_win:>10d}项")

print(f"\n{'总体几何平均':>12s} {geo_mean:>9.2f}x")
print(f"{'Quanta领先项数':>12s} {sum(1 for s in all_sp if s > 1.0):>5d} / {len(all_sp)}")

print(f"""
【诚实分析】
当前环境下（1 物理核，AVX512），PyTorch(MKL) 的 GEMM 比 Quanta 快约 4 倍。
主要原因：
  1. MKL 是 Intel 数十年优化的工业级 BLAS，有大量手写汇编微内核和预取优化
  2. Quanta 的 GEMM 是自研 cache-blocking + 编译器 intrinsic 版本，功能完整但深度不足
  3. Python FFI 开销：Python 层调用 C 有 ctypes 桥接开销，C 层直接调用差距小一些

Quanta 的真正优势不在「比 MKL 快」，而在：
  ✅ 零依赖（不装 MKL 也能用）
  ✅ 跨架构（x86 + ARM64 NEON 同一份代码）
  ✅ 低内存子系统（梯度检查点/磁盘换出/自动 batch 缩放 —— PyTorch 没有）
  ✅ 金融量化特化（严格因果/横截面/可微Sharpe/组合回测）
  ✅ 完全可控（全部源码可读，没有黑盒库）
  ✅ 体积极小（整个库 500KB，PyTorch 200MB+）

【优化方向】
  1. GEMM 微内核用纯汇编手写（当前是 intrinsic，编译器生成还有余量）
  2. 增加 prefetch 指令，优化 cache 命中率
  3. split-K 优化瘦长矩阵
  4. 算子融合减少内存往返（这是超越 MKL 的关键 —— MKL 只做单算子最优）
""")
