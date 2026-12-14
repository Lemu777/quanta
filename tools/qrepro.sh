#!/usr/bin/env bash
# 可复现矩阵：同一份二进制在 (OMP_NUM_THREADS × OMP_THREAD_LIMIT) 网格上必须逐位一致。
# Why：v8.2.x 两轮都栽在「求和/分片顺序依赖运行时并行度」：
#   H24 = DetAcc 槽数取 omp_get_max_threads()；
#   H99 = GEMM split-K 按 tid 划分问题空间 —— 真实 team 被 OMP_THREAD_LIMIT 压小时，
#         高段 K 从不计算而归并仍读第 nth-1 份（脏）缓冲，GEMM 错到 maxabs=60。
#   只扫 OMP_NUM_THREADS 抓不到 THREAD_LIMIT 这一维 ⇒ 两个维度一起扫。
cd "$(dirname "$0")/.."
BIN=${BIN:-.build/bin/bed6}   # 注意：必须是本树现编的二进制（用 cp 来的旧床验锁会得出假 PASS）
[ -x "$BIN" ] || { echo "缺 $BIN（先 make engine）"; exit 2; }
MODES="gemm-kparts where-bcast sqdiff-bcast conv1d-pair conv1d-viewW cumsum-neg"
GEMMREF="gemm-ref"
ref=""
fail=0
# K100：第三维 = 模拟不同核数（QUANTA_LIGHT_THREADS 是设备推导的显式逃生舱，
# 用它代理「2 核笔记本 vs 8 核服务器」这一维 —— 没有它，跨核数不可复现只能靠相信代码）。
for lt in 2 4 8; do
 for tl in 1 2 4 8; do
  for n in 1 2 4 8; do
    [ "$n" -gt "$tl" ] && continue            # N 超过 limit 无意义（team 仍被 limit 封顶）
    h=$(QUANTA_LIGHT_THREADS=$lt OMP_THREAD_LIMIT=$tl OMP_NUM_THREADS=$n sh -c "for m in $MODES; do $BIN \$m; done" 2>/dev/null | md5sum | cut -c1-12)
    if [ -z "$ref" ]; then ref=$h; fi
    if [ "$h" != "$ref" ]; then
      echo "  [MISMATCH] light=$tl-mock thread-limit=$tl threads=$n hash=$h (参考 $ref)"
      for m in $MODES; do
        a=$(OMP_THREAD_LIMIT=$tl OMP_NUM_THREADS=$n "$BIN" "$m" 2>/dev/null | tail -1)
        b=$(OMP_THREAD_LIMIT=8 OMP_NUM_THREADS=8 "$BIN" "$m" 2>/dev/null | tail -1)
        [ "$a" != "$b" ] && echo "     $m: $a   <>   $b"
      done
      fail=1
    fi
  done
 done
done
if [ $fail -eq 0 ]; then echo "REPRO MATRIX: light-cores × thread-limit × threads 全网格逐位一致（参考 $ref）"; else echo "REPRO MATRIX: FAIL"; fi
exit $fail
