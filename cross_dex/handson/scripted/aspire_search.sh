#!/bin/bash
# aspire_search.sh <hand> <outdir> <procs> <n per proc> <seeds,comma> [extra args]: grasp search, rng = process index
set -uo pipefail
HAND=$1; OUT=$2; P=$3; N=$4; SEEDS=$5; shift 5
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"; pids=()
for ((p = 0; p < P; p++)); do
  bash "$HERE/run.sh" t45_grasp_search.py --hand "$HAND" --out "$OUT/p$p" --seeds "$SEEDS" --n "$N" --rng "$p" "$@" > "$OUT/p$p.log" 2>&1 &
  pids+=($!); sleep 20
done
for pid in "${pids[@]}"; do wait "$pid"; done
rm -rf "$OUT"/p*/scene-cache "$OUT"/p*/eps
echo "ASPIRE SEARCH DONE $OUT"
