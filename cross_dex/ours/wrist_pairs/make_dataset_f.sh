#!/bin/bash
# ours: f-common wrist pi0.5 training sets (make_dataset_f.py) for latent spaces x f models. CPU only; finished sets skipped.
#   [TAGS="xl eh"] [WFS="fdexo fdexofull"] [PAR=4] bash make_dataset_f.sh
# Output: $WS/datasets/dexverse/ours_latent/pi05-6hand-mt-goal-<tag>-<wf>/{all, all-diag, <task>/<hand>}
# f models: $WS/checkpoints/dexverse/wrist_f/{xwo, f6_dexo.pt (play + Dexonomy 5,710), f6_dexo_full.pt (play + all Dexonomy, balanced)}
set -u
WS=${WORKSPACE:-/workspace}; TAGS=${TAGS:-xl eh}; WFS=${WFS:-fdexo fdexofull}; PAR=${PAR:-4}
WP=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); WF=$WS/checkpoints/dexverse/wrist_f; H6=$WS/checkpoints/dexverse/xlvla/hf6/_dl/latent/6hand-vae
cd $WS/codes/dexverse/DexLatent
export XLVLA_TELEOP_ROOT=${XLVLA_TELEOP_ROOT:-$WS/datasets/dexverse/teleop_lerobot_goal} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
declare -A CK=([xl]=$H6/checkpoint_epoch_25000.pt [ea]=$WS/checkpoints/dexverse/ours_spaces/xlvla-local-pair-allegrofix/model.pt
  [eh]=$WS/checkpoints/dexverse/ours_spaces/xlvla-local-pair-inspire60-hn/model.pt [e2c]=$WS/checkpoints/dexverse/ours_spaces/xlvla-local-pair-staged-cont60k/model.pt)
declare -A FM=([fplay]=f6_play.pt [fdexo]=f6_dexo.pt [fdexofull]=f6_dexo_full.pt)
L=$WS/logs/pi05_ours/wf; mkdir -p $L
for t in $TAGS; do for w in $WFS; do
  out=$WS/datasets/dexverse/ours_latent/pi05-6hand-mt-goal-$t-$w
  grep -qs '^DONE' $L/make_${t}_$w.log && [ -f $out/all-diag/meta/info.json ] && { echo "$t $w: exists"; continue; }
  while [ $(jobs -rp | wc -l) -ge $PAR ]; do sleep 10; done
  echo "$(date -u -d '+9 hours' '+%m-%d %H:%M') $t $w: make -> $out"
  $WS/envs/dexverse/dexlatent/bin/python $WP/make_dataset_f.py --ckpt ${CK[$t]} --wrist ${WRIST_DIR:-$H6/wrist} --out $out --xwo $WF/xwo \
    --f $WF/${FM[$w]} --bridge $WP/xwo_inspire/inspire_bridge.json --mount $WP/mount_flange.json > $L/make_${t}_$w.log 2>&1 &
done; done
wait; echo "$(date -u -d '+9 hours' '+%m-%d %H:%M') all done"
