# tools/ 说明（v8）
- qselfcheck.c / qselfcheck2.c：自主发现引擎两张探针床（`make engine` 构建并跑）。
- round_ledger.sh：轮次账本批跑器。patch_*.py：夜间批次的历史修复脚本（审计留痕用）。
- 约定：**编译产物一律输出到仓库内 .build/**（沙箱的 /tmp 会被清理，工具二进制不可依赖 /tmp 存活——v8 夜间两次踩坑后写入纪律）。
