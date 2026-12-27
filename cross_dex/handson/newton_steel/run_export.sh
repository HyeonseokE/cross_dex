#!/bin/bash
# Export the native HandsOn scene (Sharpa hand) of each listed task to flat USD for the Newton Steel replay.
# Usage: run_export.sh <out_dir> <dataset_dir_name> <task numbers...>
set -uo pipefail
OUT=$1; DS=$2; shift 2
WS=${WORKSPACE:-/workspace}
export XDG_CACHE_HOME=$WS/.cache TMPDIR=$WS/.tmp OMNI_KIT_ACCEPT_EULA=YES
D=$WS/datasets/handson/$DS
cd $WS/codes/handson; export PYTHONPATH=$WS/codes/cross_dex${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$OUT"
for t in "$@"; do
  ep=$(ls -d "$D/tasks/$t"/*/ | head -1)
  $WS/envs/handson/physx/bin/python $WS/codes/cross_dex/cross_dex/handson/newton_steel/export_scene.py "$ep" "$OUT/scene-$t" --hand ${HAND:-sharpa} > "$OUT/scene-$t.log" 2>&1
  echo "task $t rc=$? $(grep -h '^CROSSHAND' "$OUT/scene-$t.log" | tail -1)"
done
echo "EXPORT DONE $OUT"
