#!/bin/bash
# CPU (no GPU, no MPS) Newton SolverSteel replay, P episodes in parallel.
# Usage: run_replay_cpu.sh <out_dir> <scene_root> <N per task> <P> <task numbers...>
# Steel's CPU path has no joint friction (enable_joint_friction is turned off on CPU).
set -uo pipefail
OUT=$1; SCENES=$2; N=$3; P=$4; shift 4
WS=${WORKSPACE:-/workspace}
export WARP_CACHE_PATH=$WS/.cache/warp XDG_CACHE_HOME=$WS/.cache TMPDIR=$WS/.tmp CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
D=$WS/datasets/handson/${DS:-newton_sharpa_w02}
cd $WS/codes/handson; export PYTHONPATH=$WS/codes/cross_dex${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$OUT"
one() {
  t=$1; ep=$2; name=$(basename "$ep"); s=$(date +%s)
  [ -f "$OUT/$t-$name/RESULT.json" ] && { echo "task $t skip (done) $name"; return; }
  $WS/envs/handson/newton_steel/bin/python $WS/codes/cross_dex/cross_dex/handson/newton_steel/replay_steel.py "$ep" "$SCENES/scene-$t" "$OUT/$t-$name" \
    --device cpu ${EXTRA:-} > "$OUT/$t-$name.log" 2>&1
  echo "task $t result=$([ -f "$OUT/$t-$name/RESULT.json" ] && echo yes || echo no) $(( $(date +%s)-s ))s $(grep -h '^STEEL RESULT' "$OUT/$t-$name.log" | tail -1 | cut -c1-300)"
}
export -f one; export OUT SCENES WS
for t in "$@"; do for ep in $(ls -d "$D/tasks/$t"/*/ | head -n "$N"); do echo "$t $ep"; done; done | xargs -P "$P" -L 1 bash -c 'one "$0" "$1"'
echo "STEEL REPLAY DONE $OUT"
