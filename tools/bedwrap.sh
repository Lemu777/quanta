#!/usr/bin/env bash
BIN="$1"; shift
echo "== $BIN $* =="
[ -x "$BIN" ] || { echo "missing $BIN (make engine)"; exit 2; }
"$BIN" "$@"
rc=$?
[ $rc -ne 0 ] && echo "BED FAILED rc=$rc"
exit $rc
