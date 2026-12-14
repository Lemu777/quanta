"""
PyTorch GEMM 纯张量基准（尽量减少 Python 开销）
"""
import torch
import time
import math

torch.set_num_threads(2)
print(f"PyTorch {torch.__version__}, threads={torch.get_num_threads()}")
print(f"MKL threads: {torch.get_num_interop_threads()}")

def bench_gemm(M, K, N, iters):
    a = torch.randn(M, K, dtype=torch.float32)
    b = torch.randn(K, N, dtype=torch.float32)
    # warmup
    for _ in range(5):
        c = a @ b
    # timed
    t0 = time.perf_counter()
    for _ in range(iters):
        c = a @ b
    t1 = time.perf_counter()
    ms = (t1 - t0) / iters * 1000
    gflops = 2.0 * M * N * K / (ms * 1e-3) / 1e9
    print(f"  {M:4d}x{K:4d}x{N:4d}  {ms:8.3f} ms  {gflops:8.2f} GFLOPS")
    return gflops

print("\n=== PyTorch GEMM Benchmark ===")
print("  size                     ms        GFLOPS")
print("  " + "-" * 48)

peak = 0
sizes = [
    (64, 64, 64),
    (128, 128, 128),
    (256, 256, 256),
    (384, 384, 384),
    (512, 512, 512),
    (768, 768, 768),
    (1024, 1024, 1024),
    (2048, 256, 2048),
    (64, 4096, 64),
]
for M, K, N in sizes:
    flop = 2 * M * K * N
    iters = 100 if flop < 10_000_000 else 30 if flop < 100_000_000 else 10 if flop < 1_000_000_000 else 3
    g = bench_gemm(M, K, N, iters)
    peak = max(peak, g)

print("  " + "-" * 48)
print(f"  Peak: {peak:.2f} GFLOPS")
