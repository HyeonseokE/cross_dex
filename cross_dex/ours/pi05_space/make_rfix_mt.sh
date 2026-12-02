#!/bin/bash
# ours: self-residual modules f_h for the multitask pi0.5 policies (train_mt.sh), one file per task, each hand fitted on its own
# demos of that task (episodes 0-44; 45-49 held out) = crosshand_dp/residual_fix.py with defaults. The GraspBleach / GraspKettle /
# GraspPan files were made by hand on 2026-11-23/24 with the same command; this script adds the missing tasks (2026-11-25: FH).
# Output: <space dir>/residual_fix/<task>.{pt,json}, used by  TAG=<t> RESID_FIX_DIR=<space dir>/residual_fix bash eval_mt.sh
#   TAG=ea|eh|e2c|xl [GPU=0] [TASKS=Dexverse-FunctionalHammerStrike-v0] bash make_rfix_mt.sh   (dexlatent env; finished tasks are skipped)
set -eu
WS=${WORKSPACE:-/workspace}; TAG=${TAG:?ea|eh|e2c|xl}; GPU=${GPU:-0}
declare -A SPACE=([ea]=xlvla-local-pair-allegrofix [eh]=xlvla-local-pair-inspire60-hn [e2c]=xlvla-local-pair-staged-cont60k)
TASKS=${TASKS:-Dexverse-GraspBleach-v0,Dexverse-GraspKettle-v0,Dexverse-GraspPan-v0,Dexverse-FunctionalHammerStrike-v0}
D=$WS/checkpoints/dexverse/ours_spaces/${SPACE[$TAG]:-}; LAT=$D/model.pt
[ $TAG = xl ] && { D=$WS/checkpoints/dexverse/xlvla/hf6/_dl/latent/6hand-vae; LAT=$D/checkpoint_epoch_25000.pt; }
O=$D/residual_fix; mkdir -p $O
cd $WS/codes/dexverse/DexLatent
for t in $(echo $TASKS | tr ',' ' '); do
  [ -s $O/$t.pt ] && [ -s $O/$t.json ] && { echo "$t: done, skipped"; continue; }
  CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$WS/codes/cross_dex $WS/envs/dexverse/dexlatent/bin/python -m cross_dex.ours.crosshand_dp.residual_fix \
    --latent_ckpt $LAT --task $t --out $O/$t.pt.tmp --json $O/$t.json
  mv $O/$t.pt.tmp $O/$t.pt
done
echo "ALL DONE $O"
