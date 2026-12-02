#!/bin/bash
# ours: simulator check of the f-common wrist before training (CLAUDE.md "행동·상태 의미는 시뮬레이터에서 확인"): a hand's own demos
# are replayed open loop through training vector -> inference conversion (f_replay_check.py) in the common evaluator, with video.
#   GPU=2 [TAG=eh] [WFS="fdexo fdexofull"] [HANDS="shadow inspire leap"] [TASK=Dexverse-GraspKettle-v0] [EPS=0-1] bash f_replay_run.sh
# Output: $WS/.tmp/wf_replay/<tag>_<wf>/<hand>/{replay.json, eval/metrics.json, eval/videos}; last line "REPLAY DONE".
set -u
WS=${WORKSPACE:-/workspace}; GPU=${GPU:-0}; TAG=${TAG:-eh}; WFS=${WFS:-fdexo fdexofull}; HANDS=${HANDS:-shadow inspire leap}
TASK=${TASK:-Dexverse-GraspKettle-v0}; EPS=${EPS:-0-1}
WP=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); WF=$WS/checkpoints/dexverse/wrist_f; H6=$WS/checkpoints/dexverse/xlvla/hf6/_dl/latent/6hand-vae
X=$WS/codes/dexverse/DexLatent; PY=$WS/envs/dexverse/dexlatent/bin/python
declare -A CK=([xl]=$H6/checkpoint_epoch_25000.pt [eh]=$WS/checkpoints/dexverse/ours_spaces/xlvla-local-pair-inspire60-hn/model.pt)
declare -A FM=([fplay]=f6_play.pt [fdexo]=f6_dexo.pt [fdexofull]=f6_dexo_full.pt)
export XLVLA_TELEOP_ROOT=${XLVLA_TELEOP_ROOT:-$WS/datasets/dexverse/teleop_lerobot_goal} XLVLA_WRIST_MOUNT=$WP/mount_flange.json PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export XLVLA_COMMON_DP=${XLVLA_COMMON_DP:-$WS/codes/dexverse/DexVerse/baselines/lerobot_dp}
for w in $WFS; do for h in $HANDS; do
  o=$WS/.tmp/wf_replay/${TAG}_$w${CTRL:+_ctrl}/$h; mkdir -p $o      # CTRL=1: control without f (recorded wrist, decoded fingers)
  ( cd $X && $PY $WP/f_replay_check.py --task $TASK --hand $h --ckpt ${CK[$TAG]} --wrist $H6/wrist --xwo $WF/xwo --f $WF/${FM[$w]} \
      --bridge $WP/xwo_inspire/inspire_bridge.json --out $o --episodes $EPS ${CTRL:+--no_f} ) > $o/build.log 2>&1 || { echo "$w $h: build FAILED"; exit 1; }
  demos=$(tail -1 $o/build.log); ms=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['max_steps'])" $o/replay.json)
  eps=$($PY -c "import json,sys; print(','.join(map(str, json.load(open(sys.argv[1]))['episodes'])))" $o/replay.json)
  rm -rf $o/eval
  ( source $WS/codes/_setup/dexverse_env.sh DexVerse >/dev/null; cd $DEXVERSE_ROOT; unset DEXVERSE_FINGER_DRIVE DEXVERSE_DRIVE_SPECS
    CUDA_VISIBLE_DEVICES=$GPU python $X/dexverse_xlvla/run_eval.py --demos $demos --ckpt $o/policy --output_dir $o/eval --episodes $eps \
      --max_steps $ms --headless ) > $o/eval.log 2>&1
  echo "$w $h: $($PY -c "import json,sys; m=json.load(open(sys.argv[1])); print(sum(e['success'] for e in m['episodes']), '/', m['num_episodes'])" $o/eval/metrics.json 2>/dev/null || echo eval FAILED)"
done; done
echo "REPLAY DONE"
