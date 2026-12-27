#!/bin/bash
# t45_collect.sh <hand> <out> <tune dir> <order json:key> <data dir with author/, params, layout_seeds.json> [extra args]: keeps t45_collect.py running
# until <out>/DONE exists (fresh Isaac process every 40 tries; a hung one ends itself). Runs the code next to this script (frozen copy).
set -uo pipefail
H=$1; O=$2; T=$3; L=$4; D=$5; shift 5
R=$(cd "$(dirname "$0")/../../.." && pwd); WS=${WORKSPACE:-/workspace}
export XDG_CACHE_HOME=$WS/.cache TMPDIR=$WS/.tmp OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=$CROSSHAND_GPU PYTHONPATH=$R
cd "$R"; mkdir -p "$O"; rm -f "$O/.over"
# naturalness of new successes every 2 min, so that the collection counts and repeats by itself (<O>/natural.json)
( while [ ! -f "$O/.over" ]; do [ -f "$O/ledger.jsonl" ] && bash "$R/cross_dex/handson/scripted/t45_natural.sh" "$O" "$H" "$WS/envs/dexverse/opfa/bin/python" > /dev/null 2>> "$O/natural.err"; sleep 120; done ) &
trap 'touch "$O/.over"' EXIT
for i in $(seq 1 600); do
  [ -f "$O/DONE" ] && break
  timeout -s KILL 10800 "$WS/envs/handson/physx/bin/python" $WS/codes/cross_dex/cross_dex/handson/scripted/t45_collect.py --hand "$H" --out "$O" --tune "$T" --order "$L" --seeds "$D/layout_seeds.json" \
    --params "$D/params.json" --author "$D/author_t45.json" --retarget "$D/retarget_t45_{hand}.json" "$@" >> "$O/run.log" 2>&1
  rc=$?; echo "process $i ended rc $rc" >> "$O/run.log"; rm -rf "$O/scene-cache"; sleep $([ $rc = 5 ] && echo 30 || echo 5)       # 5: got no GPU
done
echo "COLLECT DONE $H" >> "$O/run.log"
