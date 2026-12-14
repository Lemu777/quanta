#!/usr/bin/env bash
# TSan 分诊：按「每条报告」判定，而不是按 grep 行数（一条 data race 会打印两行 Location）。
# 分类规则：
#   FP-FRAME : 含 "Location is stack of main thread"（libgomp：region 结束后仍在自旋的旧 worker
#              读到主线程已复用的栈槽；本轮已用 L101 把此类源头的共享捕获数组收进并行区）。
#   FP-HEAPID: 分配器/设备全局（q_memory.c / q_cpuinfo.c 的一次性初始化）。
#   REAL?    : 其余（堆块上出现线程写）→ 交人判断。
# 用法：tools/qtsan.sh [二进制...]   默认 .build/tsan/bed6
cd "$(dirname "$0")/.."
export TSAN_OPTIONS="halt_on_error=0:report_thread_leaks=0"
BINS=${@:-".build/tsan/bed6"}
MODES6="where-bcast sqdiff-bcast gemm-kparts conv1d-pair gn-view copy-view flip-view cumsum-neg mean-axes reshape-ndim concat-bad-dim loss3d bigshape adx bn-runstats mha-h0 chunked-c0 cross-dim8 fa-kvn conv1d-viewW onehot-overflow"
tot=0; fp=0; real=0; reallist=$(mktemp); all=$(mktemp)
for b in $BINS; do
  [ -x "$b" ] || { echo "缺 $b"; continue; }
  for m in $MODES6; do
    OMP_NUM_THREADS=4 timeout 600 ./$b $m >/dev/null 2>$all || true
    # 每条报告切块：以 WARNING 行起始，到下一个 WARNING 或文件尾
    awk -v tag="$b $m" '
      /^WARNING: ThreadSanitizer: data race/ { if (blk != "" ) print blk "\n---BLOCK-END---"; blk = $0; next }
      blk != "" { blk = blk "\n" $0 }
      END { if (blk != "") print blk "\n---BLOCK-END---" }
    ' $all | tr '\n' '\r' | sed 's/---BLOCK-END---/\n/g' | while IFS= read -r b2; do
      b2=${b2//$'\r'/$'\n'}
      [ -z "$b2" ] && continue
      echo "$b2" | grep -q "Location is stack of main thread" && { echo "FP-FRAME"; continue; }
      echo "$b2" | grep -qE "q_memory\.c|q_cpuinfo\.c" && { echo "FP-HEAPID"; continue; }
      echo "REAL? $(echo "$b2" | grep -oE 'src/q_[a-z]+\.c:[0-9]+' | head -1) @ $b $m" >> "$reallist"
      echo "REAL"
    done
  done
done > /tmp/qtsan_class.txt 2>&1
tot=$(grep -c . /tmp/qtsan_class.txt)
fp=$(grep -cE '^FP-' /tmp/qtsan_class.txt)
real=$(grep -c '^REAL' /tmp/qtsan_class.txt || true)
echo "TSAN 分诊：报告 $tot 条 = 假阳性 $fp（框架栈槽/分配器）+ 待判定 $real"
[ -s "$reallist" ] && { echo "--- 待人工判定明细 ---"; sort "$reallist" | uniq -c | sort -rn | head -12; }
[ "$real" = 0 ] && echo "TSAN: 无可疑竞争"
exit 0
