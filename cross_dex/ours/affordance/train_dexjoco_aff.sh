#!/bin/bash
# RSS2027 affordance-guided, DexJoCo-X composition generalization (2026-11-27): the DexJoCo-X pi0.5 XL-VLA recipe
# (baselines/lerobot_pi05/train_dexjoco_pi05.sh: same base, data, layout, optimizer, schedule) on the single-arm set WITHOUT the
# held-out (task, hand) cells, with (AFF=1) or without (AFF=0, the baseline of this comparison) the Afford-VLA style affordance.
#   GPUS=3 PER_GPU=64 AFF=1 STEPS=30000 bash train_dexjoco_aff.sh
# HOLDOUT (default hammer_nail:xhand,pick_bucket:allegro,single_hand_hanoi:wuji) must be the one the masks were built with.
# An interrupted run resumes from its last checkpoint (same output dir).
set -u
WS=${WORKSPACE:-/workspace}; GPUS=${GPUS:-0}; PER_GPU=${PER_GPU:-64}; AFF=${AFF:-1}; STEPS=${STEPS:-30000}; SEED=${SEED:-42}; WORKERS=${WORKERS:-8}
HOLDOUT=${HOLDOUT:-hammer_nail:xhand,pick_bucket:allegro,single_hand_hanoi:wuji}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); BASEDIR=$HERE/../../baselines/lerobot_pi05
PY=${LEROBOT_PI05_PYTHON:-$WS/envs/dexverse/lerobot-pi05/bin/python}; ACC=$(dirname $PY)/accelerate
SERVER=${SERVER:-$(find $WS/experiments -mindepth 1 -maxdepth 1 -type d ! -name '_*' ! -name '.*' -printf '%f\n' | head -1)}
NG=$(echo $GPUS | tr ',' '\n' | wc -l); GB=$((PER_GPU * NG))
DATA=${DATA:-$WS/datasets/dexjoco/xlvla_pi05/single}; MASKS=${MASKS:-$WS/datasets/dexjoco/affordance_labels/masks_front_diag.npz}
BASE=$WS/checkpoints/dexjoco/pi05_base_dxjx_xlvla_single
TAG=$([ $AFF = 1 ] && echo aff || echo base)
# NOEMB (default 1, 2026-11-30): prompt without "Embodiment: <hand>. " (baselines/lerobot_pi05/dexjoco_prompt.py), names get -noemb
NOEMB=${NOEMB:-1}; [ $NOEMB = 1 ] && TAG=$TAG-noemb; NAME=pi05-dexjoco-x-xlvla-single-diag-$TAG-b$GB-s$((STEPS / 1000))k
OUT=$WS/checkpoints/dexjoco/$NAME
B=$WS/experiments/$SERVER/RSS2027/ours/dexjoco-affordance-guided/pi05-xlvla-diag-$TAG
SLUG=pi05-diag-$TAG-b$GB-s$((STEPS / 1000))k
ls $DATA/merged/meta/info.json $DATA/valid_mask_by_task_index.json $MASKS $PY >/dev/null || { echo "missing inputs"; exit 1; }
# training episodes = all but the held-out cells (keys of the mask file are in training-set order)
EPS=$($PY - "$MASKS" "$HOLDOUT" <<'PYEOF'
import sys, numpy as np
keys = np.load(sys.argv[1])['episode_key']; hold = {tuple(x.split(':')) for x in sys.argv[2].split(',') if x}
keep = [i for i, k in enumerate(keys) if tuple(k.split('|')[:2]) not in hold]
assert len(keys) - len(keep) == 50 * len(hold), (len(keys), len(keep))
print('[' + ','.join(map(str, keep)) + ']')
PYEOF
) || { echo "episode list failed"; exit 1; }
RUN=$(ls -d $B/*_${SERVER}_$SLUG 2>/dev/null | tail -1)
if [ -z "$RUN" ]; then
  RUN=$B/$(date -u -d '+9 hours' +%Y%m%d-%H%M%S)_${SERVER}_$SLUG; mkdir -p $RUN/logs $RUN/artifacts
  cat > $RUN/meta.json <<JSON
{"run_id": "$(basename $RUN)", "project": "pi05-xlvla-diag-$TAG", "server": "$SERVER", "agent": "claude-code",
 "git_repo": "HyeonseokE/cross_dex", "git_commit": "$(git -C $WS/codes/cross_dex rev-parse --short HEAD 2>/dev/null || echo 기록 없음)", "git_dirty": null,
 "docker_image": null, "command": "NOEMB=$NOEMB GPUS=$GPUS PER_GPU=$PER_GPU AFF=$AFF STEPS=$STEPS bash cross_dex/ours/affordance/train_dexjoco_aff.sh",
 "seed": $SEED, "global_batch": $GB, "holdout": "$HOLDOUT", "affordance": $AFF, "dataset": "$DATA", "masks": "$MASKS", "checkpoints": "$OUT",
 "start_time": "$(date -u -d '+9 hours' +%Y-%m-%dT%H:%M:%S+09:00)", "end_time": null, "status": "running"}
JSON
fi
log() { echo "[train-aff $(date -u -d '+9 hours' '+%m-%d %H:%M')] $*" | tee -a $RUN/logs/train_main.log; }
if [ ! -f $BASE/config.json ]; then
  log "base $BASE"
  $PY $BASEDIR/make_base_dexjoco_pi05.py --src $WS/checkpoints/dexjoco/pi05_base --dst $BASE --width 38 --state-dim 38 \
     --tokenizer-max-length 256 --tokenizer-dir $WS/checkpoints/dexjoco/paligemma_tokenizer_hf >> $RUN/logs/make_base.log 2>&1 || { log "make_base FAILED"; exit 1; }
fi
cp $DATA/latent_stats.json $DATA/valid_mask_by_task_index.json $RUN/artifacts/ 2>/dev/null
RESUME=()
[ -f $OUT/checkpoints/last/pretrained_model/train_config.json ] && RESUME=(--resume=true --config_path=$OUT/checkpoints/last/pretrained_model/train_config.json)
[ -d $OUT ] && [ ${#RESUME[@]} = 0 ] && { log "$OUT exists without a checkpoint: moved to $OUT.incomplete_$(date +%s)"; mv $OUT $OUT.incomplete_$(date +%s); }
[ -d $WS/envs/tools/ffmpeg/lib ] && export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$WS/envs/tools/ffmpeg/lib
export DXJX_LAYOUT=single_right38 DXJX_VALID_MASK=$DATA/valid_mask_by_task_index.json DXJX_FREEZE_LANGUAGE=1 DXJX_NOEMB=$NOEMB
export DXJX_AFF=$AFF DXJX_AFF_MASKS=$MASKS DXJX_AFF_DATA=$DATA/merged
export HF_HUB_OFFLINE=1 HF_HOME=$WS/.cache/huggingface TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
log "start: AFF=$AFF holdout $HOLDOUT, GPUs $GPUS x batch $PER_GPU = $GB, $STEPS steps, data $DATA ${RESUME[*]:+(resume)}"
cd $HERE
CUDA_VISIBLE_DEVICES=$GPUS $ACC launch $([ $NG -gt 1 ] && echo --multi_gpu) --num_processes $NG --num_machines 1 --mixed_precision bf16 --dynamo_backend no \
  train_dexjoco_aff.py \
  --dataset.repo_id=dxjx_xlvla/single --dataset.root=$DATA/merged --dataset.episodes="$EPS" \
  --policy.path=$BASE --policy.push_to_hub=false --policy.device=cuda --policy.dtype=float32 --policy.gradient_checkpointing=true \
  --policy.chunk_size=25 --policy.n_action_steps=25 \
  --policy.optimizer_lr=5e-5 --policy.scheduler_warmup_steps=1000 --policy.scheduler_decay_steps=$STEPS --policy.scheduler_decay_lr=5e-6 \
  --rename_map='{"observation.images.front": "observation.images.base_0_rgb", "observation.images.wrist_right": "observation.images.right_wrist_0_rgb", "observation.images.wrist_left": "observation.images.left_wrist_0_rgb"}' \
  --batch_size=$PER_GPU --steps=$STEPS --save_freq=$((STEPS < 5000 ? STEPS : 5000)) --log_freq=20 --num_workers=$WORKERS --seed=$SEED \
  --wandb.enable=false --output_dir=$OUT --job_name=$NAME "${RESUME[@]}" >> $RUN/logs/train.log 2>&1
rc=$?
for d in $OUT/checkpoints/*/pretrained_model; do cp $DATA/latent_stats.json $d/ 2>/dev/null; [ $NOEMB = 1 ] && echo '{"strip_embodiment": true}' > $d/prompt.json; done
if [ $rc = 0 ] && [ -d $OUT/checkpoints/$(printf %06d $STEPS) ]; then log "TRAIN_DONE $OUT"; else log "train FAILED rc $rc (logs/train.log)"; exit 1; fi
