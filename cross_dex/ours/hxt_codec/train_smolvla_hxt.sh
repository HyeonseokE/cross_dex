#!/bin/bash
# ours: SmolVLA on DexJoCo-X predicting the hand-agnostic task code z_T (hand x task codec, 2026-12-02). Copy of
# ours/affordance/train_smolvla_aff.sh (same recipe: lerobot/smolvla_base, chunk 25, the recipe's masked loss, NOEMB, FULLFT, held-out
# cells excluded) with SPACE=hxt: DATA = hxt_pi05/<VARIANT>/single (build_smolvla_set.py, action / state 64-D), base = 64-D SmolVLA base
# (make_base_smolvla_dexjoco.py --dim 64), AFF=0, results under RSS2027/ours/dexjoco-hxt-codec/smolvla-hxt-<VARIANT>.
#   VARIANT=zte-arm0 GPUS=0 PER_GPU=128 FULLFT=1 STEPS=20000 [FASTLOAD=<cache>] bash train_smolvla_hxt.sh
set -u
WS=${WORKSPACE:-/workspace}; GPUS=${GPUS:-0}; PER_GPU=${PER_GPU:-64}; AFF=${AFF:-1}; STEPS=${STEPS:-30000}; SEED=${SEED:-42}; WORKERS=${WORKERS:-8}
HOLDOUT=${HOLDOUT:-hammer_nail:xhand,pick_bucket:allegro,single_hand_hanoi:wuji}
HXT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); HERE=$(cd $HXT/../affordance && pwd); BASEDIR=$HERE/../../baselines/lerobot_pi05
PY=${LEROBOT_PI05_PYTHON:-$WS/envs/dexverse/lerobot-pi05/bin/python}; ACC=$(dirname $PY)/accelerate
SERVER=${SERVER:-$(find $WS/experiments -mindepth 1 -maxdepth 1 -type d ! -name '_*' ! -name '.*' -printf '%f\n' | head -1)}
NG=$(echo $GPUS | tr ',' '\n' | wc -l); GB=$((PER_GPU * NG))
SPACE=hxt; VARIANT=${VARIANT:?VARIANT=<zte-arm0|ztehr-arm0|noh>}; PORT=${PORT:-29500}; AFF=0
DIM=64; DDIR=hxt_pi05/$VARIANT
DATA=${DATA:-$WS/datasets/dexjoco/$DDIR/single}; MASKS=${MASKS:-$WS/datasets/dexjoco/affordance_labels/masks_front_diag.npz}
BASE=$WS/checkpoints/dexjoco/smolvla_base_dxjx_${DIM}d_single
FULLFT=${FULLFT:-1}; FT=(); TAG=$VARIANT
[ $FULLFT = 1 ] && { FT=(--policy.train_expert_only=false --policy.freeze_vision_encoder=false); TAG=$TAG-ft; }
# ALLCELLS=1 (2026-11-29, upper bound of the held-out cells, user: "상한이 0에 가까운 칸은 따로 표시"): train on all 21 cells, names get -all
ALLCELLS=${ALLCELLS:-0}; [ $ALLCELLS = 1 ] && { HOLDOUT=""; TAG=$TAG-all; }
# NOEMB (default 1, 2026-11-30 user: no embodiment in the prompt, as DexVerse): "Embodiment: <hand>. " dropped from the prompt
# (baselines/lerobot_pi05/dexjoco_prompt.py); names get -noemb. NOEMB=0 is refused since 2026-12-02 (train_dexjoco_pi05.py; prompts are also checked for hand names).
NOEMB=${NOEMB:-1}; [ $NOEMB = 1 ] && TAG=$TAG-noemb
 NAME=smolvla-dexjoco-x-hxt-$TAG-b$GB-s$((STEPS / 1000))k
OUT=$WS/checkpoints/dexjoco/$NAME
B=$WS/experiments/$SERVER/RSS2027/ours/dexjoco-hxt-codec/smolvla-hxt-$TAG
SLUG=smolvla-hxt-$TAG-b$GB-s$((STEPS / 1000))k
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
{"run_id": "$(basename $RUN)", "project": "smolvla-$SPACE-diag-$TAG", "server": "$SERVER", "agent": "claude-code",
 "git_repo": "HyeonseokE/cross_dex", "git_commit": "$(git -C $WS/codes/cross_dex rev-parse --short HEAD 2>/dev/null || echo 기록 없음)", "git_dirty": null,
 "docker_image": null, "command": "VARIANT=$VARIANT GPUS=$GPUS PER_GPU=$PER_GPU FULLFT=$FULLFT NOEMB=$NOEMB STEPS=$STEPS FASTLOAD=${FASTLOAD:-} bash cross_dex/ours/hxt_codec/train_smolvla_hxt.sh",
 "seed": $SEED, "global_batch": $GB, "holdout": "$HOLDOUT", "affordance": $AFF, "full_finetune": $FULLFT, "noemb": $NOEMB, "dataset": "$DATA", "masks": "$MASKS", "checkpoints": "$OUT",
 "start_time": "$(date -u -d '+9 hours' +%Y-%m-%dT%H:%M:%S+09:00)", "end_time": null, "status": "running"}
JSON
fi
log() { echo "[train-aff $(date -u -d '+9 hours' '+%m-%d %H:%M')] $*" | tee -a $RUN/logs/train_main.log; }
if [ ! -f $BASE/config.json ]; then
  log "base $BASE"
  HF_HOME=$WS/.cache/huggingface $PY $HERE/make_base_smolvla_dexjoco.py --dst $BASE --dim $DIM >> $RUN/logs/make_base.log 2>&1 || { log "make_base FAILED"; exit 1; }
fi
cp $DATA/latent_stats.json $DATA/valid_mask_by_task_index.json $DATA/checks.json $RUN/artifacts/ 2>/dev/null
RESUME=()
[ -f $OUT/checkpoints/last/pretrained_model/train_config.json ] && RESUME=(--resume=true --config_path=$OUT/checkpoints/last/pretrained_model/train_config.json)
[ -d $OUT ] && [ ${#RESUME[@]} = 0 ] && { log "$OUT exists without a checkpoint: moved to $OUT.incomplete_$(date +%s)"; mv $OUT $OUT.incomplete_$(date +%s); }
[ -d $WS/envs/tools/ffmpeg/lib ] && export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$WS/envs/tools/ffmpeg/lib
export DXJX_LAYOUT=single_right$DIM DXJX_VALID_MASK=$DATA/valid_mask_by_task_index.json
export DXJX_AFF=$AFF DXJX_AFF_MASKS=$MASKS DXJX_AFF_DATA=$DATA/merged DXJX_FASTLOAD=${FASTLOAD:-} DXJX_AFF_ONEPASS=${ONEPASS:-0} DXJX_NOEMB=$NOEMB
export HF_HUB_OFFLINE=1 HF_HOME=$WS/.cache/huggingface TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
log "start: SPACE=$SPACE AFF=$AFF FULLFT=$FULLFT ONEPASS=${ONEPASS:-0} NOEMB=$NOEMB holdout $HOLDOUT, GPUs $GPUS x batch $PER_GPU = $GB, $STEPS steps, data $DATA ${RESUME[*]:+(resume)}"
cd $HERE
CUDA_VISIBLE_DEVICES=$GPUS $ACC launch $([ $NG -gt 1 ] && echo --multi_gpu) --main_process_port $PORT --num_processes $NG --num_machines 1 --mixed_precision bf16 --dynamo_backend no \
  train_smolvla_aff.py \
  --dataset.repo_id=dxjx_hxt/single --dataset.root=$DATA/merged --dataset.episodes="$EPS" \
  --policy.path=$BASE --policy.push_to_hub=false --policy.device=cuda \
  --policy.chunk_size=25 --policy.n_action_steps=25 --policy.scheduler_decay_steps=$STEPS \
  --batch_size=$PER_GPU --steps=$STEPS --save_freq=$((STEPS < 5000 ? STEPS : 5000)) --log_freq=50 --num_workers=$WORKERS --seed=$SEED \
  --wandb.enable=false --output_dir=$OUT --job_name=$NAME "${FT[@]}" "${RESUME[@]}" >> $RUN/logs/train.log 2>&1
rc=$?
for d in $OUT/checkpoints/*/pretrained_model; do cp $DATA/latent_stats.json $DATA/decoder.pt $d/ 2>/dev/null; [ $NOEMB = 1 ] && echo '{"strip_embodiment": true}' > $d/prompt.json; done
if [ $rc = 0 ] && [ -d $OUT/checkpoints/$(printf %06d $STEPS) ]; then log "TRAIN_DONE $OUT"; else log "train FAILED rc $rc (logs/train.log)"; exit 1; fi
