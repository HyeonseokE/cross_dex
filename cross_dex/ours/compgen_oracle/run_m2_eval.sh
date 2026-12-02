#!/bin/bash
# ours: closed-loop evaluation of the oracle M2 (eval_m2.py) on the held-out diagonal cells, one evaluator per cell in
# parallel on one GPU (RSS2027 compgen oracle, 2026-11-28). Cells, pickles and episodes as shared_eval/pi05/eval_shared.sh
# (UNIQUE_LAYOUTS: unique_eps.py), so the episodes are the ones of the pi0.5 E-h diagonal evaluation.
#   R=<run dir> M2_DIR=<dir with model_goal.pt, m2_assets.npz> GPU=1 [EPS=0,...,29] [MAX_STEPS=3000] [RESID_FIX_DIR=]
#   [CELLS="Dexverse-GraspBleach-v0:shadow ..."] bash run_m2_eval.sh        -> $R/eval/final/<task>/<hand>/eval/metrics.json
set -u
: "${R:?}" "${M2_DIR:?}"
WS=${WORKSPACE:-/workspace}
GPU=${GPU:-0}; MAX_STEPS=${MAX_STEPS:-3000}; EPS=${EPS:-$(seq -s, 0 29)}; WT=${DEXVERSE_WORKTREE:-DexVerse}
CELLS=${CELLS:-"Dexverse-GraspBleach-v0:shadow Dexverse-GraspKettle-v0:sharpa Dexverse-GraspPan-v0:inspire Dexverse-FunctionalHammerStrike-v0:wuji"}
LATENT=${LATENT:-$WS/checkpoints/dexverse/ours_spaces/xlvla-local-pair-inspire60-hn/model.pt}
WRIST_DIR=${WRIST_DIR:-$WS/checkpoints/dexverse/xlvla/hf6/_dl/latent/6hand-vae/wrist}
PKL_ROOT=${XLVLA_PKL_ROOT:-$WS/datasets/dexverse/teleop_pkl_bs1}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
UNIQ=$HERE/../shared_eval/pi05/unique_eps.py
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p $R/logs $R/eval/final
log() { echo "[m2-eval $(date -u -d '+9 hours' +%m-%d\ %H:%M)] $*" | tee -a $R/logs/run_m2_eval.log; }
pids=()
for c in $CELLS; do
  t=${c%%:*}; h=${c##*:}; o=$R/eval/final/$t/$h; mkdir -p $o
  pk=$(ls $PKL_ROOT/*/$t/${t}_*_floating_${h}_right.pkl 2>/dev/null | head -1)
  [ -n "$pk" ] || { log "$t $h: no pickle"; continue; }
  ep=$( source $WS/codes/_setup/dexverse_env.sh $WT >/dev/null 2>&1; python $UNIQ $pk $EPS )
  printf '%s\n%s\n' "$pk $EPS" "$ep" > $o/episodes
  rf=null; [ -n "${RESID_FIX_DIR:-}" ] && rf="\"$RESID_FIX_DIR/$t.pt\""
  echo "{\"mode\": \"pi05_latent\", \"hand\": \"$h\", \"task\": \"$t\", \"latent_ckpt\": \"$LATENT\", \"wrist\": \"$WRIST_DIR/wrist_calib_$t.json\", \"replan\": ${REPLAN:-10}, \"residual_fix\": $rf, \"m2_model\": \"$M2_DIR/model_goal.pt\", \"m2_assets\": \"$M2_DIR/m2_assets.npz\", \"log_dir\": \"$o/actions\"}" > $o/server.json
  rm -rf $o/eval $o/actions
  ( source $WS/codes/_setup/dexverse_env.sh $WT >/dev/null; cd $DEXVERSE_ROOT; unset DEXVERSE_FINGER_DRIVE DEXVERSE_DRIVE_SPECS
    exec env CUDA_VISIBLE_DEVICES=$GPU python $HERE/eval_m2.py --demos $pk --ckpt $o --output_dir $o/eval --episodes $ep \
      --max_steps $MAX_STEPS --headless ) < /dev/null > $o/eval.log 2>&1 &
  pids+=($!); log "$t $h: pid $! episodes $ep"
  sleep ${STAGGER:-60}
done
for p in "${pids[@]}"; do wait $p; done
for c in $CELLS; do
  t=${c%%:*}; h=${c##*:}
  log "$t $h: $(python3 -c "import json,sys; m=json.load(open(sys.argv[1])); print(sum(e['success'] for e in m['episodes']), '/', m['num_episodes'])" $R/eval/final/$t/$h/eval/metrics.json 2>/dev/null || echo no metrics)"
done
log "ALL DONE"
