#!/bin/bash
# DexVerse: open-loop replay check of the hxt codec action conversion (dexverse_action.py), 2026-12-02. Per hand, one episode of TASK
# from the demo's initial state, three action sources: raw (recorded actions, reference), ours (codec action -> native, lead 1),
# ours-lead<L> (LEAD codec steps composed: the recorded wrist targets lead the achieved state by ~10 env steps). Evaluator =
# dexverse_xlvla/run_eval.py with its replay server (as ours/diag/self_replay.sh), videos on. Modes run in parallel per hand.
# CODEC_ACT=command CODEC=<hxt_codec_v2>: the v2 (recorded-command) codec actions.
#   GPU=1 TASK=Dexverse-GraspKettle-v0 EP=0 LEAD=4 OUT=<dir> bash dexverse_replay_check.sh
set -u
WS=${WORKSPACE:-/workspace}; GPU=${GPU:-0}; TASK=${TASK:-Dexverse-GraspKettle-v0}; EP=${EP:-0}; LEAD=${LEAD:-4}
HANDS=${HANDS:-shadow inspire sharpa wuji allegro leap}; OUT=${OUT:?out dir}; WT=${DEXVERSE_WORKTREE:-DexVerse}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); CODE=$WS/codes/dexverse/DexLatent; PY=$WS/envs/dexverse/dexlatent/bin/python
XWO=${XWO:-$WS/checkpoints/dexverse/wrist_f/xwo}
export XLVLA_COMMON_DP=${XLVLA_COMMON_DP:-$WS/codes/dexverse/$WT/baselines/lerobot_dp} XLVLA_PKL_ROOT=${XLVLA_PKL_ROOT:-$WS/datasets/dexverse/teleop_pkl_bs1}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p $OUT
one() {   # hand mode lead
  local h=$1 m=$2 L=$3 O=$OUT/$h/$2-lead$3
  mkdir -p $O
  ( cd $CODE && PYTHONPATH=$CODE $PY $HERE/dexverse_action.py --task $TASK --hand $h --episodes $EP --mode $m --lead $L --out $O --xwo $XWO --codec_act ${CODEC_ACT:-command} --codec ${CODEC:-$WS/datasets/dexverse/hxt_codec_v2} ) > $O/build.log 2>&1 \
    || { echo "[replay-check] $h $m lead$L BUILD FAILED" >> $OUT/summary.log; return; }
  local DEMOS MS
  DEMOS=$(ls $XLVLA_PKL_ROOT/*/$TASK/${TASK}_*_floating_${h}_right.pkl); MS=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['max_steps'])" $O/replay.json)
  ( source $WS/codes/_setup/dexverse_env.sh $WT >/dev/null; cd $DEXVERSE_ROOT
    unset DEXVERSE_FINGER_DRIVE DEXVERSE_DRIVE_SPECS
    CUDA_VISIBLE_DEVICES=$GPU python $CODE/dexverse_xlvla/run_eval.py --demos $DEMOS --ckpt $O/policy --output_dir $O/eval \
      --episodes $EP --max_steps $MS --headless ) > $O/eval.log 2>&1
  local r
  r=$($PY -c "import json,sys; m=json.load(open(sys.argv[1])); print(sum(e['success'] for e in m['episodes']), m['num_episodes'])" $O/eval/metrics.json 2>/dev/null || echo "EVAL FAILED")
  echo "[replay-check] $(date -u -d '+9 hours' +%H:%M) $h $m lead$L: $r  videos: $(find $O/eval -name '*.mp4' | head -3 | tr '\n' ' ')" >> $OUT/summary.log
}
# MODES (default "raw:1 ours:1 ours:$LEAD"): mode:lead pairs run in parallel per hand
MODES=${MODES:-raw:1 ours:1 ours:$LEAD}
for h in $HANDS; do
  for ml in $MODES; do one $h ${ml%%:*} ${ml##*:} & sleep 20; done
  wait
done
echo "REPLAY_CHECK_DONE" >> $OUT/summary.log
