#!/usr/bin/env bash
# run-all.sh TAG MODEL.gguf "PIN:CACHE:SHARE[:DRAFT_N] ..." — speed of each placement, then the full gate with the fastest one.
# Needs the CPU to itself: a quant running beside it cut decode speed from 6 to 1 tok/s.
set -euo pipefail; E=$(cd "$(dirname "$0")" && pwd); cd "$E/.."
bash "$E/speed.sh" "$1" "$2" "$3"
best=$(grep 'tok/s' "$E/results/$1.speed.txt" | awk '{print $3, $2}' | sort -rn | head -1 | cut -d' ' -f2)
[[ -n $best ]] || { echo "no placement worked"; exit 1; }
IFS=: read -r PIN CACHE SHARE DRAFT_N <<< "$best"; export PIN CACHE SHARE DRAFT_N; echo "gate with pin:cache:share $best"
bash "$E/gate.sh" "$1" "$2"
echo "all tests done"
