#!/bin/bash
# ours: evaluation of the three held-out cells only (2026-11-28 diagnosis): one smolvla_dexjoco_eval.sh instance per cell, all in one
# run dir, at the same time (each its own server, 1 worker). Used for: rollout videos (VIDEO=1, EPISODES=10) and the region-token
# ablation (DXJX_AFF_ABLATE=random|zero, read by smolvla_aff.py in the server).
#   CK=<ckpt> PROJECT=<name> LAYOUT=single_right38 SERVE_ARGS="..." EPISODES=10 VIDEO=1 GPU=2 EGL_DEVICE=2 bash heldout_diag.sh
set -u
WS=${WORKSPACE:-/workspace}; HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CELLS=${CELLS:-hammer_nail:xhand,pick_bucket:allegro,single_hand_hanoi:wuji}
SERVER=${SERVER:-$(find $WS/experiments -mindepth 1 -maxdepth 1 -type d ! -name '_*' ! -name '.*' -printf '%f\n' | head -1)}
export RUN=${RUN:-$WS/experiments/$SERVER/RSS2027/ours/dexjoco-affordance-guided/$PROJECT/$(date -u -d '+9 hours' +%Y%m%d-%H%M%S)_${SERVER}_$(basename $CK | cut -c1-24)-heldout}
mkdir -p $RUN/logs
P=()
for c in ${CELLS//,/ }; do
  TASKS=${c%%:*} HANDS=${c##*:} WORKERS=1 bash $HERE/smolvla_dexjoco_eval.sh &
  P+=($!); sleep 20
done
wait "${P[@]}"
n=$(ls $RUN/eval/*/summary.json 2>/dev/null | wc -l)
echo "[heldout-diag] $(date -u -d '+9 hours' +%H:%M) $n/$(echo ${CELLS//,/ } | wc -w) cells, ablation ${DXJX_AFF_ABLATE:-none}, video ${VIDEO:-0}" >> $RUN/logs/eval.log
for f in $RUN/eval/*/summary.json; do python3 -c "import json,sys; s=json.load(open(sys.argv[1])); print('[heldout-diag]', sys.argv[1].split('/')[-2], f\"{s['successes']}/{s['episodes']}\")" $f >> $RUN/logs/eval.log; done
echo "HELDOUT_DIAG_DONE $n" >> $RUN/logs/eval.log
