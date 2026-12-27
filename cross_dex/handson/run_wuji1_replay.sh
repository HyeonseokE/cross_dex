#!/bin/bash
# Replay released PhysX/Wuji1 demos (EEF52 commands from a one-time t0 restore). One fresh process per episode.
# Usage: run_wuji1_replay.sh <out_dir> <episode ids...>
# Env: WUJI1_DATA (default $WORKSPACE/datasets/handson/physx_wuji1), EP_TIMEOUT (s), EXTRA (replay_wuji1.py flags)
set -uo pipefail
WS=${WORKSPACE:-/workspace}
OUT=$1; shift
D=${WUJI1_DATA:-$WS/datasets/handson/physx_wuji1}
mkdir -p "$OUT"
export XDG_CACHE_HOME=$WS/.cache TMPDIR=$WS/.tmp OMNI_KIT_ACCEPT_EULA=YES
cd $WS/codes/handson; export PYTHONPATH=$WS/codes/cross_dex${PYTHONPATH:+:$PYTHONPATH}
for ep in "$@"; do
  s=$(date +%s)
  timeout -s KILL ${EP_TIMEOUT:-1800} $WS/envs/handson/physx/bin/python $WS/codes/cross_dex/cross_dex/handson/replay_wuji1.py \
    --states-root "$D/physx_wuji1_states" --eef52-root "$D/eef52" --episode "$ep" --output "$OUT/$ep" ${EXTRA:-} \
    > "$OUT/$ep.log" 2>&1
  rc=$?
  rm -rf "$OUT/$ep/scene-cache"
  echo "$ep rc=$rc $(( $(date +%s)-s ))s $(grep -hE '^WUJI1 (RESULT|ERROR)' "$OUT/$ep.log" | tail -1 | cut -c1-400)"
done
echo "WUJI1 REPLAY DONE $OUT"
