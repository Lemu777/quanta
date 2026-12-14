#!/usr/bin/env bash
# 双床连跑：任一探针失败即退出码≠0（供 CI/账本调用）
cd "$(dirname "$0")/.."
./tools/bedwrap.sh .build/bin/bed1 || exit 1
./tools/bedwrap.sh .build/bin/bed2 || exit 1
if [ -x .build/bin/bed3 ]; then ./tools/bedwrap.sh .build/bin/bed3 || exit 1; fi
if [ -x .build/bin/bed4 ]; then
  # bed4 = conv2d(valid) 反传专项（H20 交接 bug 回归锁）：
  #   1) gc 模式：解析梯度 vs 双精度独立实现（中心差分）
  ./tools/bedwrap.sh .build/bin/bed4 gc || exit 1
  #   2) hash 模式：跨线程数逐位一致（抓求和顺序/竞争类缺陷）
  h1=$(OMP_NUM_THREADS=1 .build/bin/bed4 | sort)
  for n in 2 4 8; do
    hn=$(OMP_NUM_THREADS=$n .build/bin/bed4 | sort)
    if [ "$h1" != "$hn" ]; then
      echo "BED FAILED: conv2d 反传跨线程不一致 (T=1 vs T=$n)"
      diff <(echo "$h1") <(echo "$hn") | head -8
      exit 1
    fi
  done
  echo "== conv2d 反传跨线程一致 (T=1/2/4/8) =="
fi
if [ -x .build/bin/bed5 ]; then
  # bed5 = 主干模型算子 gradcheck 床（LN/RMS/BN/softmax/conv1d/flash-attn 审计盲区补齐）
  ./tools/bedwrap.sh .build/bin/bed5 || exit 1
  # H24 锁：这些算子的反向梯度必须跨线程数逐位一致（跨硬件可复现）
  b1=$(OMP_NUM_THREADS=1 .build/bin/bed5 hash | sort)
  for n in 2 4 8; do
    bn=$(OMP_NUM_THREADS=$n .build/bin/bed5 hash | sort)
    [ "$b1" = "$bn" ] || { echo "BED FAILED: 主干算子反向跨线程不一致 (T=1 vs T=$n)"; diff <(echo "$b1") <(echo "$bn") | head -6; exit 1; }
  done
  echo "== 主干算子反向跨线程一致 T=1/2/4/8 (H24) =="
fi

if [ -x .build/bin/bed6 ]; then
  # bed6 = 审计声明→证据床。模式清单由床自身 `modes` 子命令给出（避免 qrun 里手抄漂移
  #         ——之前正是手抄导致新加的 15 个锁根本没进门禁，却仍显示「24 个模式全通过」）。
  MODES6=$(./build/../.build/bin/bed6 modes 2>/dev/null || ./.build/bin/bed6 modes)
  n6=0
  for m in $MODES6; do
    n6=$((n6+1))
    if ! ASAN_OPTIONS=detect_leaks=0 ./.build/bin/bed6 "$m" >/tmp/bed6_$m.log 2>&1; then
      echo "BED FAILED: bed6 $m"; tail -6 /tmp/bed6_$m.log; exit 1
    fi
  done
  [ "$n6" -eq 0 ] && { echo "BED FAILED: bed6 未报告任何模式"; exit 1; }
  echo "== bed6: $n6 个模式（清单由床自报）全通过 =="
fi


# 可复现矩阵（threads × thread-limit × light-cores）也作为常驻门禁的一部分
if [ -x .build/bin/bed6 ]; then bash tools/qrepro.sh || exit 1; fi

if [ -x .build/bin/bed7 ]; then
  # bed7 = v9 新增面验证床（转置小片 / GEMM 打包 4 形态 / 4 骨架 NaN 一致性 / 块号化边角）
  M7=$(./.build/bin/bed7 modes); [ -n "$M7" ] || { echo "BED FAILED: bed7 未报告任何模式"; exit 1; }
  n7=0
  for m in $M7; do
    n7=$((n7+1))
    ./.build/bin/bed7 "$m" >/tmp/bed7_$m.log 2>&1 || { echo "BED FAILED: bed7 $m"; tail -6 /tmp/bed7_$m.log; exit 1; }
  done
  echo "== bed7: $n7 个 v9 新增面验证模式全通过 =="
fi
