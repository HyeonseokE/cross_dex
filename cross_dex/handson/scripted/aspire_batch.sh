#!/bin/bash
# Score one program version on a seed set with P parallel Isaac processes (seeds split round-robin), then aggregate.
# Usage: aspire_batch.sh <program.py> <hand> <outdir> <procs> <seeds,comma> <episodes,comma> [extra program args...]
set -uo pipefail
PROG=$1; HAND=$2; OUT=$3; P=$4; SEEDS=$5; EPS=$6; shift 6
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
IFS=, read -ra S <<< "$SEEDS"; IFS=, read -ra E <<< "$EPS"
pids=()
for ((p = 0; p < P; p++)); do
  ss=(); ee=()
  for ((i = p; i < ${#S[@]}; i += P)); do ss+=("${S[$i]}"); ee+=("${E[$i]}"); done
  [ ${#ss[@]} -eq 0 ] && continue
  sj=$(IFS=,; echo "${ss[*]}"); ej=$(IFS=,; echo "${ee[*]}")
  bash "$HERE/run.sh" "$PROG" --hand "$HAND" --out "$OUT/p$p" --seeds "$sj" --episodes "$ej" "$@" > "$OUT/p$p.log" 2>&1 &
  pids+=($!)
  sleep 20
done
for pid in "${pids[@]}"; do wait "$pid"; done
rm -rf "$OUT"/p*/scene-cache
"${WORKSPACE:-/workspace}/envs/handson/physx/bin/python" "$HERE/aspire_score.py" "$OUT"
echo "ASPIRE BATCH DONE $OUT"
