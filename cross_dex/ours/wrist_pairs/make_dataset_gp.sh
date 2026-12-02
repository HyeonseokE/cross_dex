#!/bin/bash
# ours: pi0.5 training sets whose wrist origin is the demo grasp point (grasp_point.json: mean pinch centre of the teleop demos per
# hand, wrist_pairs/rel_motion.py), axes = our canonical frame, no f. dexverse_xlvla.make_dataset unchanged with XLVLA_WRIST_MOUNT.
#   [TAGS="eh xl"] [PAR=2] bash make_dataset_gp.sh      -> $WS/datasets/dexverse/ours_latent/pi05-6hand-mt-goal-<tag>-gp/all
set -u
WS=${WORKSPACE:-/workspace}; TAGS=${TAGS:-eh xl}; PAR=${PAR:-2}
WP=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); H6=$WS/checkpoints/dexverse/xlvla/hf6/_dl/latent/6hand-vae
cd $WS/codes/dexverse/DexLatent
export XLVLA_TELEOP_ROOT=${XLVLA_TELEOP_ROOT:-$WS/datasets/dexverse/teleop_lerobot_goal} XLVLA_WRIST_MOUNT=$WP/grasp_point.json OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
declare -A CK=([xl]=$H6/checkpoint_epoch_25000.pt [ea]=$WS/checkpoints/dexverse/ours_spaces/xlvla-local-pair-allegrofix/model.pt
  [eh]=$WS/checkpoints/dexverse/ours_spaces/xlvla-local-pair-inspire60-hn/model.pt [e2c]=$WS/checkpoints/dexverse/ours_spaces/xlvla-local-pair-staged-cont60k/model.pt)
L=$WS/logs/pi05_ours/wf; mkdir -p $L
for t in $TAGS; do
  out=$WS/datasets/dexverse/ours_latent/pi05-6hand-mt-goal-$t-gp
  [ -f $out/all/meta/xlvla_cells.json ] && { echo "$t: exists"; continue; }
  while [ $(jobs -rp | wc -l) -ge $PAR ]; do sleep 10; done
  $WS/envs/dexverse/dexlatent/bin/python -m dexverse_xlvla.make_dataset --ckpt ${CK[$t]} --wrist $H6/wrist --out $out \
    --task Dexverse-GraspBleach-v0,Dexverse-GraspPan-v0,Dexverse-GraspKettle-v0,Dexverse-FunctionalHammerStrike-v0 \
    --hands shadow,allegro,inspire,leap,sharpa,wuji > $L/make_${t}_gp.log 2>&1 &
done
wait; echo "$(date -u -d '+9 hours' '+%m-%d %H:%M') all done"
