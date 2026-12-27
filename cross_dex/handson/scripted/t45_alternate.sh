#!/bin/bash
# t45_alternate.sh <data dir> <collection dir> <wuji2 tune dir>:<out name> <sharpa tune dir>:<out name> [wuji2 tries] [sharpa tries]
# One Isaac process at a time (RAM): a batch of Wuji2 tries, then a smaller one of Sharpa, until both collections are DONE.
set -uo pipefail
B=$1; C=$2; WT=${3%%:*}; WO=$C/${3##*:}; ST=${4%%:*}; SO=$C/${4##*:}; NW=${5:-25}; NS=${6:-10}
R=$(cd "$(dirname "$0")/../../.." && pwd); WS=${WORKSPACE:-/workspace}
export XDG_CACHE_HOME=$WS/.cache TMPDIR=$WS/.tmp OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=$CROSSHAND_GPU PYTHONPATH=$R
cd "$R"; mkdir -p "$WO" "$SO"
batch() {   # hand out tune tries extra...
  local H=$1 O=$2 T=$3 N=$4; shift 4
  [ -f "$O/DONE" ] && return
  local n0 n; n0=$(cat "$O/ledger.jsonl" 2>/dev/null | wc -l); n=$n0
  while [ $((n - n0)) -lt "$N" ] && [ ! -f "$O/DONE" ]; do       # a process ends after a failed try (t45_collect.py --fresh)
    local m=$n
    timeout -s KILL 7200 "$WS/envs/handson/physx/bin/python" $WS/codes/cross_dex/cross_dex/handson/scripted/t45_collect.py --hand "$H" --out "$O" --tune "$T" --order "$R/cross_dex/handson/scripted/t45_layouts.json:order150" \
      --seeds "$B/inputs/layout_seeds.json" --params "$B/inputs/params.json" --author "$B/inputs/author_t45.json" --retarget "$B/inputs/retarget_t45_{hand}.json" \
      --per-process $((N - n + n0)) --idle-only 1 --idle-min 2 "$@" >> "$O/run.log" 2>&1
    echo "batch $H ended rc $?" >> "$O/run.log"; rm -rf "$O/scene-cache"; sleep 5
    n=$(cat "$O/ledger.jsonl" 2>/dev/null | wc -l)
    [ "$n" = "$m" ] && { sleep 60; break; }          # no work ready, or it did not start
  done
}
for i in $(seq 1 400); do
  [ -f "$WO/DONE" ] && [ -f "$SO/DONE" ] && break
  batch wuji2 "$WO" "$B/tune/$WT" "$NW"
  batch sharpa "$SO" "$B/tune/$ST" "$NS" ${SHARPA_ARGS:---steps 900 --low-cap 3 --rounds 0,1,2}
done
echo "ALTERNATE DONE"
