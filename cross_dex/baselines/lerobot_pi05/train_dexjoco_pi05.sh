#!/bin/bash
# LeRobot 0.4.4 pi0.5 on DexJoCo-X Training v1 (2026-11-27): the joint-space baseline's recipe (HF CSI-Dex/pi05-dexjoco-x-*3task-7hand,
# training/run_lerobot.sh) with a selectable finger representation. Data-parallel over the GPUs of GPUS (accelerate).
#   GPUS=0,3 PER_GPU=64 GROUP=single FINGERS=xlvla bash train_dexjoco_pi05.sh       # global batch = PER_GPU x #GPUs (128)
# GROUP   single (hammer_nail, pick_bucket, single_hand_hanoi; chunk 25) | bimanual (3 bimanual tasks; chunk 50, interleaved tokens)
# FINGERS xlvla (XL-VLA latent, 38-D arms: dexjoco_xlvla.py, dataset from dexjoco_xlvla_data.py)   [native: not wired here]
# Same as the baseline: pi05_base init, lr 5e-5 (warmup 1000, cosine to 5e-6 over 30000), 30000 steps, AdamW (0.9, 0.95, wd 0.01,
# clip 1.0), float32 weights + bf16 autocast, gradient checkpointing, language model frozen, tokenizer length 256 / 384, no image
# augmentation, masked loss. Different: global batch (baseline 32 x 8 = 256; here PER_GPU x #GPUs), seed 42 (baseline 1000,
# EXPERIMENT_RULES 4), stock LeRobot data loading (the baseline used the colleague's fastload cache).
# An interrupted run resumes from its last checkpoint (same output dir).
set -u
WS=${WORKSPACE:-/workspace}; GPUS=${GPUS:-0}; PER_GPU=${PER_GPU:-64}; GROUP=${GROUP:-single}; FINGERS=${FINGERS:-xlvla}
STEPS=${STEPS:-30000}; SEED=${SEED:-42}; WORKERS=${WORKERS:-8}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${LEROBOT_PI05_PYTHON:-$WS/envs/dexverse/lerobot-pi05/bin/python}; ACC=$(dirname $PY)/accelerate
SERVER=${SERVER:-$(find $WS/experiments -mindepth 1 -maxdepth 1 -type d ! -name '_*' ! -name '.*' -printf '%f\n' | head -1)}
NG=$(echo $GPUS | tr ',' '\n' | wc -l); GB=$((PER_GPU * NG))
[ "$FINGERS" = xlvla ] || { echo "FINGERS=$FINGERS not supported"; exit 1; }
if [ $GROUP = single ]; then LAYOUT=single_right38; CHUNK=25; SDIM=38; TOK=256; else LAYOUT=ego_interleave38; CHUNK=50; SDIM=76; TOK=384; fi
DATA=${DATA:-$WS/datasets/dexjoco/xlvla_pi05/$GROUP}
BASE=$WS/checkpoints/dexjoco/pi05_base_dxjx_${FINGERS}_$GROUP
NAME=pi05-dexjoco-x-$FINGERS-${GROUP}3task-7hand-b$GB
# NOEMB (default 1, 2026-11-30): prompt without "Embodiment: <hand>. " (dexjoco_prompt.py), names get -noemb
NOEMB=${NOEMB:-1}; [ $NOEMB = 1 ] && NAME=$NAME-noemb
OUT=$WS/checkpoints/dexjoco/$NAME
B=$WS/experiments/$SERVER/RSS2027/comparison/dexjoco-pi05/pi05-lerobot-$FINGERS-${GROUP}3task
SLUG=pi05-$FINGERS-${GROUP:0:3}-b$GB
ls $DATA/merged/meta/info.json $DATA/valid_mask_by_task_index.json $DATA/latent_stats.json $PY >/dev/null || { echo "missing inputs"; exit 1; }
RUN=$(ls -d $B/*_${SERVER}_$SLUG 2>/dev/null | tail -1)
if [ -z "$RUN" ]; then
  RUN=$B/$(date -u -d '+9 hours' +%Y%m%d-%H%M%S)_${SERVER}_$SLUG; mkdir -p $RUN/logs $RUN/artifacts
  cat > $RUN/meta.json <<JSON
{"run_id": "$(basename $RUN)", "project": "pi05-lerobot-$FINGERS-${GROUP}3task", "server": "$SERVER", "agent": "claude-code",
 "git_repo": "HyeonseokE/cross_dex", "git_commit": "$(git -C $WS/codes/cross_dex rev-parse --short HEAD 2>/dev/null || echo 기록 없음)", "git_dirty": null,
 "docker_image": null, "command": "NOEMB=$NOEMB GPUS=$GPUS PER_GPU=$PER_GPU GROUP=$GROUP FINGERS=$FINGERS bash cross_dex/baselines/lerobot_pi05/train_dexjoco_pi05.sh",
 "seed": $SEED, "global_batch": $GB, "layout": "$LAYOUT", "dataset": "$DATA", "checkpoints": "$OUT",
 "baseline": "HF CSI-Dex/pi05-dexjoco-x-${GROUP}3task-7hand (joint space, same recipe, batch 256, seed 1000)",
 "start_time": "$(date -u -d '+9 hours' +%Y-%m-%dT%H:%M:%S+09:00)", "end_time": null, "status": "running"}
JSON
fi
log() { echo "[train-dexjoco $(date -u -d '+9 hours' '+%m-%d %H:%M')] $*" | tee -a $RUN/logs/train_main.log; }
if [ ! -f $BASE/config.json ]; then
  log "base $BASE"
  $PY $HERE/make_base_dexjoco_pi05.py --src $WS/checkpoints/dexjoco/pi05_base --dst $BASE --width 38 --state-dim $SDIM \
     --tokenizer-max-length $TOK --tokenizer-dir $WS/checkpoints/dexjoco/paligemma_tokenizer_hf >> $RUN/logs/make_base.log 2>&1 || { log "make_base FAILED"; exit 1; }
fi
cp $DATA/latent_stats.json $DATA/valid_mask_by_task_index.json $RUN/artifacts/ 2>/dev/null
RESUME=()
[ -f $OUT/checkpoints/last/pretrained_model/train_config.json ] && RESUME=(--resume=true --config_path=$OUT/checkpoints/last/pretrained_model/train_config.json)
[ -d $OUT ] && [ ${#RESUME[@]} = 0 ] && { log "$OUT exists without a checkpoint: moved to $OUT.incomplete_$(date +%s)"; mv $OUT $OUT.incomplete_$(date +%s); }
[ -d $WS/envs/tools/ffmpeg/lib ] && export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$WS/envs/tools/ffmpeg/lib
export DXJX_LAYOUT=$LAYOUT DXJX_VALID_MASK=$DATA/valid_mask_by_task_index.json DXJX_FREEZE_LANGUAGE=1 DXJX_NOEMB=$NOEMB
export HF_HUB_OFFLINE=1 HF_HOME=$WS/.cache/huggingface TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
log "start: GPUs $GPUS x batch $PER_GPU = $GB, $LAYOUT, chunk $CHUNK, $STEPS steps, data $DATA ${RESUME[*]:+(resume)}"
cd $HERE
CUDA_VISIBLE_DEVICES=$GPUS $ACC launch $([ $NG -gt 1 ] && echo --multi_gpu) --num_processes $NG --num_machines 1 --mixed_precision bf16 --dynamo_backend no \
  train_dexjoco_pi05.py \
  --dataset.repo_id=dxjx_xlvla/$GROUP --dataset.root=$DATA/merged \
  --policy.path=$BASE --policy.push_to_hub=false --policy.device=cuda --policy.dtype=float32 --policy.gradient_checkpointing=true \
  --policy.chunk_size=$CHUNK --policy.n_action_steps=$CHUNK \
  --policy.optimizer_lr=5e-5 --policy.scheduler_warmup_steps=1000 --policy.scheduler_decay_steps=30000 --policy.scheduler_decay_lr=5e-6 \
  --rename_map='{"observation.images.front": "observation.images.base_0_rgb", "observation.images.wrist_right": "observation.images.right_wrist_0_rgb", "observation.images.wrist_left": "observation.images.left_wrist_0_rgb"}' \
  --batch_size=$PER_GPU --steps=$STEPS --save_freq=5000 --log_freq=20 --num_workers=$WORKERS --seed=$SEED \
  --wandb.enable=false --output_dir=$OUT --job_name=$NAME "${RESUME[@]}" >> $RUN/logs/train.log 2>&1
rc=$?
for d in $OUT/checkpoints/*/pretrained_model; do cp $DATA/latent_stats.json $d/ 2>/dev/null; [ $NOEMB = 1 ] && echo '{"strip_embodiment": true}' > $d/prompt.json; done
if [ $rc = 0 ] && [ -d $OUT/checkpoints/$(printf %06d $STEPS) ]; then log "TRAIN_DONE $OUT"; else log "train FAILED rc $rc (logs/train.log)"; exit 1; fi
