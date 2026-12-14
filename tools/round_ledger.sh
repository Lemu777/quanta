#!/usr/bin/env bash
# round_ledger.sh —— 自主迭代轮次账本：每跑一个种子 = 一轮发现执行
# 用法: ./tools/round_ledger.sh <start_round> <rounds>   （seed=r）
set -u
LEDGER="$(dirname "$0")/../deliverables/百轮账本.csv"
START=$1; N=$2
[ -f "$LEDGER" ] || echo 'round,probes,failed,verdict,ts' > "$LEDGER"
BIN=${BIN:-/tmp/qwen-sc}
for ((i=START;i<START+N;i++)); do
  out=$(QSEED=$((i*7919+13)) timeout 420 "$BIN" 2>&1)
  sum=$(echo "$out" | grep "^SUMMARY" | tail -1)
  fails=$(echo "$sum" | awk -F'|' '{print $3}' | tr -dc '0-9')
  probes=$(echo "$sum" | awk -F'|' '{print $2}' | tr -dc '0-9')
  v=KEEP; [ -z "$fails" ] && { fails=?; v=CRASH; }
  [ "$fails" != "0" ] && v=HOLD
  echo "$i,${probes:-?},${fails},${v},$(date -u +%H:%M:%S)" >> "$LEDGER"
  echo "R$i fail=$fails verdict=$v"
done
