#!/usr/bin/env bash
# run_vs_torch.sh —— 一键跑 Quanta q_gemm vs PyTorch torch.matmul 并输出并列对比表
#
# 公平性约束（本机运行在 cgroup 容器内，cpu.max=400000/100000 → 真实配额 4 核，
# 而 nproc 报 32 是宿主值，不可信）：
#   * 两侧线程数一律钉死为 THREADS（默认 4）。
#   * PyTorch 侧同时设 OMP_NUM_THREADS / MKL_NUM_THREADS 并调 torch.set_num_threads()，
#     否则它默认按宿主 16 物理核起线程，被 CFS 节流，测出的是节流抖动。
#   * 两侧同尺寸、同 warmup 策略、同 reps 取中位数、同 FLOPs 口径(2*M*N*K)。
#
# 用法：bash bench/run_vs_torch.sh [threads]
set -uo pipefail

THREADS="${1:-4}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
OUT="$HERE/results"
mkdir -p "$OUT"
Q_CSV="$OUT/quanta.csv"
QT_CSV="$OUT/quanta_tuned.csv"
T_CSV="$OUT/torch.csv"
REPORT="$OUT/compare.txt"

# 调优分块：历史发现 q_device() 旧推导的 nc=2048（B 块 kc*nc*4≈2.4MB）远超
# L2(1MiB) 触发缓存抖动，且 mc=452 使 M=512 网格退化为 2×1。该缺陷已在
# q_cpuinfo.c 的 R204 修正中修复——NC 改按 per-core L2 推导并封顶 256、MC 封顶
# 128，默认即 mc=128/kc=288/nc=256 甜点。下方 TUNE_* 仅作为 env 覆盖的对照栏，
# 现与默认一致（用于回归守门）。
TUNE_MC="${TUNE_MC:-128}"
TUNE_NC="${TUNE_NC:-256}"

CC="${CC:-gcc}"
CFLAGS="-O3 -std=gnu11 -Wall -Wextra -Werror -I$ROOT/include -fPIC -fopenmp"

echo "############ 环境事实 ############"
echo "cgroup cpu.max      : $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo 'N/A')  (400000/100000 = 4 核)"
echo "cgroup memory.max   : $(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo 'N/A')"
echo "nproc (宿主值,不可信): $(nproc)"
echo "基准线程数          : $THREADS"
echo

# ---------- 1) 构建 ----------
echo "############ 构建 ############"
( cd "$ROOT" && make lib ) || { echo "libquanta.so 构建失败"; exit 1; }
$CC $CFLAGS "$HERE/bench_vs_torch.c" -o "$HERE/bench_vs_torch" \
    -L"$ROOT" -lquanta -Wl,-rpath,"$ROOT" -lm -fopenmp \
    || { echo "bench_vs_torch 编译失败"; exit 1; }
echo "OK"
echo

# ---------- 2) Quanta（默认自动分块）----------
echo "############ Quanta (q_gemm, 默认自动分块) ############"
env OMP_NUM_THREADS="$THREADS" QUANTA_BENCH_THREADS="$THREADS" \
    "$HERE/bench_vs_torch" "$Q_CSV" -t "$THREADS"
Q_RC=$?
echo

# ---------- 2b) Quanta（手动调优分块）----------
echo "############ Quanta (q_gemm, MC=$TUNE_MC NC=$TUNE_NC) ############"
env OMP_NUM_THREADS="$THREADS" QUANTA_BENCH_THREADS="$THREADS" \
    QUANTA_GEMM_MC="$TUNE_MC" QUANTA_GEMM_NC="$TUNE_NC" \
    "$HERE/bench_vs_torch" "$QT_CSV" -t "$THREADS"
echo

# ---------- 3) PyTorch ----------
echo "############ PyTorch (torch.matmul) ############"
if python3 -c "import torch" 2>/dev/null; then
    env OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" \
        OPENBLAS_NUM_THREADS="$THREADS" QUANTA_BENCH_THREADS="$THREADS" \
        python3 "$HERE/bench_torch_ref.py" "$T_CSV" --threads "$THREADS"
    T_RC=$?
else
    echo "PyTorch 不可用：import torch 失败。"
    echo "安装：pip3 install torch --index-url https://download.pytorch.org/whl/cpu"
    rm -f "$T_CSV"
    T_RC=2
fi
echo

# ---------- 4) 合并对比表 ----------
echo "############ 对比表 ############"
python3 - "$Q_CSV" "$QT_CSV" "$T_CSV" "$THREADS" "$TUNE_MC" "$TUNE_NC" <<'PY' | tee "$REPORT"
import csv, math, os, sys

q_path, qt_path, t_path, threads, tmc, tnc = sys.argv[1:7]

def load(p):
    if not p or not os.path.exists(p):
        return None
    with open(p) as f:
        return {r["tag"]: r for r in csv.DictReader(f)}

def g(d, tag):
    return float(d[tag]["gflops_median"]) if d and tag in d else None

def geo(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")

q, qt, t = load(q_path), load(qt_path), load(t_path)
if q is None:
    print("Quanta 结果缺失，无法出表。")
    sys.exit(1)

LABEL = {
    "sq512": "大方阵", "sq1024": "大方阵", "sq2048": "大方阵",
    "flat_4096x4096x64": "扁平/访存受限", "thin_64x64x4096": "长瘦/访存受限",
    "tiny_96x8x3": "小矩阵/调用开销", "small_128": "小矩阵",
    "xf_512x2048x512": "Transformer FFN", "xf_512x512x2048": "Transformer FFN",
}

print(f"SGEMM GFLOPS 对比（两侧均 {threads} 线程；5 reps 取中位数；FLOPs=2*M*N*K）")
print(f"Q默认 = q_device() 自动分块(R204修正: NC按L2推导, mc=128 kc=288 nc=256)；"
      f"Q调优 = QUANTA_GEMM_MC={tmc} NC={tnc}（env覆盖, 现与默认一致）")
print()
cols = (f"{'尺寸 (M×N×K)':<20}{'Q默认':>9}{'Q调优':>9}{'PyTorch':>9}"
        f"{'调优/T':>9}  说明")
print(cols)
print("-" * 72)

for tag, qr in q.items():
    size = f"{qr['M']}×{qr['N']}×{qr['K']}"
    qg, qtg, tg = g(q, tag), g(qt, tag), g(t, tag)
    qt_s = f"{qtg:9.1f}" if qtg is not None else f"{'未测得':>9}"
    tg_s = f"{tg:9.1f}" if tg is not None else f"{'未测得':>9}"
    if tg and qtg:
        r = f"{qtg / tg:8.2f}x"
    else:
        r = f"{'-':>9}"
    print(f"{size:<20}{qg:9.1f}{qt_s}{tg_s}{r}  {LABEL.get(tag,'')}")

print()
print(f"Quanta 默认峰值: {max(float(r['gflops_median']) for r in q.values()):8.1f} GFLOPS")
if qt:
    print(f"Quanta 调优峰值: {max(float(r['gflops_median']) for r in qt.values()):8.1f} GFLOPS")
if t:
    print(f"PyTorch  峰值  : {max(float(r['gflops_median']) for r in t.values()):8.1f} GFLOPS")
    print()
    for name, d in (("默认", q), ("调优", qt)):
        if not d:
            continue
        rs = [g(d, k) / g(t, k) for k in d if g(t, k)]
        wins = [k for k in d if g(t, k) and g(d, k) > g(t, k)]
        print(f"[{name}分块] 几何均值比 Q/T = {geo(rs):.3f}   "
              f"胜出 {len(wins)}/{len(rs)} 形状: {', '.join(wins) if wins else '无'}")
else:
    print()
    print("PyTorch 未测得，仅报告 Quanta 绝对值（未编造对照数字）。")
PY

echo
echo "产物: $Q_CSV, ${T_CSV}(若可用), $REPORT"
exit $(( Q_RC != 0 ? Q_RC : 0 ))
