#!/usr/bin/env python3
"""bench_torch_ref.py —— PyTorch torch.matmul SGEMM 基准（对照组）

与 bench/bench_vs_torch.c 严格对齐，保证对比公平：
  * 尺寸谱系逐位一致（SHAPES 与 C 侧 SHAPES[] 同序同值）。
  * 线程数一致：torch.set_num_threads(4)；调用方还需设 OMP_NUM_THREADS=4。
    本机运行在 cgroup 容器内（cpu.max=400000/100000 → 4 核），而 PyTorch 默认
    按宿主物理核数起 16 线程，会被 CFS 节流，测出来的是节流抖动而非真实性能。
  * 计时口径一致：time.perf_counter() 底层即 CLOCK_MONOTONIC；FLOPs = 2*M*N*K。
  * warmup 后按单次耗时自适应标定迭代次数，跑 NREPS 个 rep，报告中位数与最优值。
  * 输出张量 C 预分配并复用（matmul(..., out=C)），与 Quanta 侧复用 C 缓冲、
    beta=0 覆盖写对齐——两边都不把输出内存分配计入耗时。

用法：python3 bench_torch_ref.py [csv_path] [--threads N]
"""
import os
import sys
import time
import statistics

NREPS = 5
TARGET_SEC = 0.25
MAX_ITERS = 400000
MIN_ITERS = 3

# 必须与 bench_vs_torch.c 的 SHAPES[] 完全一致
SHAPES = [
    # 大方阵：吞吐上限
    ("sq512",              512,  512,  512),
    ("sq1024",            1024, 1024, 1024),
    ("sq2048",            2048, 2048, 2048),
    # 长瘦 / 扁平：访存受限
    ("flat_4096x4096x64", 4096, 4096,   64),
    ("thin_64x64x4096",     64,   64, 4096),
    # 小矩阵：调用开销与尾部处理
    ("tiny_96x8x3",         96,    8,    3),
    ("small_128",          128,  128,  128),
    # 典型 Transformer 形状
    ("xf_512x2048x512",    512, 2048,  512),
    ("xf_512x512x2048",    512,  512, 2048),
]


def main():
    csv_path = None
    threads = int(os.environ.get("QUANTA_BENCH_THREADS", "4"))
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--threads" and i + 1 < len(args):
            threads = int(args[i + 1])
            i += 2
        elif not args[i].startswith("-"):
            csv_path = args[i]
            i += 1
        else:
            i += 1

    try:
        import torch
    except Exception as e:  # noqa: BLE001
        print(f"PyTorch 不可用: {e}", file=sys.stderr)
        return 2

    torch.set_num_threads(max(1, threads))
    torch.set_grad_enabled(False)

    print(f"=== PyTorch {torch.__version__} torch.matmul SGEMM 基准 ===")
    print(f"线程数: torch.get_num_threads()={torch.get_num_threads()}  "
          f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', '(unset)')}")
    print(f"计时: time.perf_counter()(CLOCK_MONOTONIC)   FLOPs = 2*M*N*K   "
          f"reps={NREPS} 取中位数\n")

    rows = []
    for tag, M, N, K in SHAPES:
        A = torch.randn(M, K, dtype=torch.float32)
        B = torch.randn(K, N, dtype=torch.float32)
        C = torch.empty(M, N, dtype=torch.float32)
        flop = 2.0 * M * N * K

        # warmup：暖线程池 + 首触页 + cache
        for _ in range(3):
            torch.matmul(A, B, out=C)

        t0 = time.perf_counter()
        torch.matmul(A, B, out=C)
        t_single = max(time.perf_counter() - t0, 1e-9)
        iters = int(TARGET_SEC / t_single)
        iters = max(MIN_ITERS, min(MAX_ITERS, iters))

        g = []
        for _ in range(NREPS):
            a = time.perf_counter()
            for _ in range(iters):
                torch.matmul(A, B, out=C)
            dt = time.perf_counter() - a
            g.append(flop * iters / dt / 1e9)

        med = statistics.median(g)
        best = max(g)
        ms_med = flop / (med * 1e9) * 1e3
        print(f"  {tag:<20} M={M:<5d} N={N:<5d} K={K:<5d} iters={iters:<7d} "
              f"中位 {med:8.2f} GFLOPS  最优 {best:8.2f}  ({ms_med:.4f} ms/call)")
        rows.append((tag, M, N, K, med, best, ms_med))
        del A, B, C

    if csv_path:
        with open(csv_path, "w") as f:
            f.write("tag,M,N,K,gflops_median,gflops_best,ms_median\n")
            for tag, M, N, K, med, best, ms in rows:
                f.write(f"{tag},{M},{N},{K},{med:.4f},{best:.4f},{ms:.6f}\n")
        print(f"\n完成。{csv_path}")
    else:
        print("\n完成。(未写 CSV)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
