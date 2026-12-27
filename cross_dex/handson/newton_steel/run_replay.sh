#!/bin/bash
# Newton SolverSteel physical replay of the first N Sharpa W02 episodes of each listed task.
# Usage: run_replay.sh <out_dir> <scene_root> <N> <task numbers...>
set -uo pipefail
OUT=$1; SCENES=$2; N=$3; shift 3
WS=${WORKSPACE:-/workspace}
export WARP_CACHE_PATH=$WS/.cache/warp XDG_CACHE_HOME=$WS/.cache TMPDIR=$WS/.tmp
D=$WS/datasets/handson/${DS:-newton_sharpa_w02}
cd $WS/codes/handson; export PYTHONPATH=$WS/codes/cross_dex${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$OUT"
for t in "$@"; do
  for ep in $(ls -d "$D/tasks/$t"/*/ | head -n "$N"); do
    name=$(basename "$ep"); s=$(date +%s)
    [ -f "$OUT/$t-$name/RESULT.json" ] && { echo "task $t skip (done) $name"; continue; }
    for try in 1 2 3 4; do  # GPU shared through MPS: retry when the device was unavailable (MPS restart)
      $WS/envs/handson/newton_steel/bin/python $WS/codes/cross_dex/cross_dex/handson/newton_steel/replay_steel.py "$ep" "$SCENES/scene-$t" "$OUT/$t-$name" \
        --device cuda:0 ${EXTRA:-} > "$OUT/$t-$name.log" 2>&1
      grep -qE "Invalid device identifier|MPS client failed|error 700|error 999" "$OUT/$t-$name.log" || break
      echo "task $t retry $try ($name): GPU unavailable"; sleep 60
    done
    echo "task $t result=$([ -f "$OUT/$t-$name/RESULT.json" ] && echo yes || echo no) $(( $(date +%s)-s ))s $(grep -h '^STEEL RESULT' "$OUT/$t-$name.log" | tail -1 | cut -c1-400)"
  done
done
echo "STEEL REPLAY DONE $OUT"
