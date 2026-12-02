#!/bin/bash
# RSS2027 affordance-guided, DexJoCo-X composition generalization, DEVELOPMENT model (2026-11-27): SmolVLA (lerobot/smolvla_base,
# action expert trained, VLM frozen) on the single-arm XL-VLA set (single_right38, chunk 25, the recipe's masked loss) WITHOUT the
# held-out (task, hand) cells, with (AFF=1) or without (AFF=0) the Afford-VLA style affordance. pi0.5 = train_dexjoco_aff.sh.
# SmolVLA's own optimizer / schedule defaults (lr 1e-4, warmup 1000, cosine to 2.5e-6 over 30000) except the decay length = STEPS.
#   GPUS=0,3 PER_GPU=64 AFF=1 STEPS=20000 [SPACE=xlvla|joint|eh] [PORT=29501] bash train_smolvla_aff.sh
# SPACE: action representation of the set (xlvla = single_right38 XL-VLA latent fingers, joint = single_right32 native labels,
# eh = single_right38 E-h latent fingers, f = single_right38 F (XL-VLA + local consistency) latent fingers, 2026-11-29); DATA defaults to its dataset. FASTLOAD=<dir>: video frames from a RAM cache
# (fastload.py build, 2026-11-28). PORT: accelerate main process port (two DDP runs at once).
# HOLDOUT (default hammer_nail:xhand,pick_bucket:allegro,single_hand_hanoi:wuji) must be the one the masks were built with.
# An interrupted run resumes from its last checkpoint (same output dir).
# FULLFT=1 (2026-11-28, user: "E-h 둘 다 풀 파인튜닝"): VLM trained too (vision encoder + text layers; LeRobot keeps only the layers the
# expert never reads frozen) via SmolVLA's own train_expert_only=false freeze_vision_encoder=false; names get the suffix -ft.
# ONEPASS=1 (AFF=1): the VLM run once per step instead of twice (smolvla_aff.onepass_forward, same loss: check_onepass.py).
set -u
WS=${WORKSPACE:-/workspace}; GPUS=${GPUS:-0}; PER_GPU=${PER_GPU:-64}; AFF=${AFF:-1}; STEPS=${STEPS:-30000}; SEED=${SEED:-42}; WORKERS=${WORKERS:-8}
HOLDOUT=${HOLDOUT:-hammer_nail:xhand,pick_bucket:allegro,single_hand_hanoi:wuji}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); BASEDIR=$HERE/../../baselines/lerobot_pi05
PY=${LEROBOT_PI05_PYTHON:-$WS/envs/dexverse/lerobot-pi05/bin/python}; ACC=$(dirname $PY)/accelerate
SERVER=${SERVER:-$(find $WS/experiments -mindepth 1 -maxdepth 1 -type d ! -name '_*' ! -name '.*' -printf '%f\n' | head -1)}
NG=$(echo $GPUS | tr ',' '\n' | wc -l); GB=$((PER_GPU * NG))
SPACE=${SPACE:-xlvla}; PORT=${PORT:-29500}
case $SPACE in xlvla) DIM=38; DDIR=xlvla_pi05;; joint) DIM=32; DDIR=joint_pi05;; eh) DIM=38; DDIR=eh_pi05;; f) DIM=38; DDIR=f_pi05;; *) echo "SPACE $SPACE?"; exit 1;; esac
DATA=${DATA:-$WS/datasets/dexjoco/$DDIR/single}; MASKS=${MASKS:-$WS/datasets/dexjoco/affordance_labels/masks_front_diag.npz}
BASE=$WS/checkpoints/dexjoco/smolvla_base_dxjx_${DIM}d_single; [ $DIM = 38 ] && [ -d $WS/checkpoints/dexjoco/smolvla_base_dxjx_xlvla_single ] && BASE=$WS/checkpoints/dexjoco/smolvla_base_dxjx_xlvla_single
FULLFT=${FULLFT:-0}; FT=(); TAG=$([ $AFF = 1 ] && echo aff || echo base)
[ $FULLFT = 1 ] && { FT=(--policy.train_expert_only=false --policy.freeze_vision_encoder=false); TAG=$TAG-ft; }
# ALLCELLS=1 (2026-11-29, upper bound of the held-out cells, user: "상한이 0에 가까운 칸은 따로 표시"): train on all 21 cells, names get -all
ALLCELLS=${ALLCELLS:-0}; [ $ALLCELLS = 1 ] && { HOLDOUT=""; TAG=$TAG-all; }
# NOEMB (default 1, 2026-11-30 user: no embodiment in the prompt, as DexVerse): "Embodiment: <hand>. " dropped from the prompt
# (baselines/lerobot_pi05/dexjoco_prompt.py); names get -noemb. NOEMB=0 is refused since 2026-12-02 (train_dexjoco_pi05.py; prompts are also checked for hand names).
NOEMB=${NOEMB:-1}; [ $NOEMB = 1 ] && TAG=$TAG-noemb
 NAME=smolvla-dexjoco-x-$SPACE-single-diag-$TAG-b$GB-s$((STEPS / 1000))k
OUT=$WS/checkpoints/dexjoco/$NAME
B=$WS/experiments/$SERVER/RSS2027/ours/dexjoco-affordance-guided/smolvla-$SPACE-diag-$TAG
SLUG=smolvla-$SPACE-diag-$TAG-b$GB-s$((STEPS / 1000))k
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
 "docker_image": null, "command": "GPUS=$GPUS PER_GPU=$PER_GPU AFF=$AFF FULLFT=$FULLFT NOEMB=$NOEMB ONEPASS=${ONEPASS:-0} STEPS=$STEPS SPACE=$SPACE bash cross_dex/ours/affordance/train_smolvla_aff.sh",
 "seed": $SEED, "global_batch": $GB, "holdout": "$HOLDOUT", "affordance": $AFF, "full_finetune": $FULLFT, "noemb": $NOEMB, "dataset": "$DATA", "masks": "$MASKS", "checkpoints": "$OUT",
 "start_time": "$(date -u -d '+9 hours' +%Y-%m-%dT%H:%M:%S+09:00)", "end_time": null, "status": "running"}
JSON
fi
log() { echo "[train-aff $(date -u -d '+9 hours' '+%m-%d %H:%M')] $*" | tee -a $RUN/logs/train_main.log; }
if [ ! -f $BASE/config.json ]; then
  log "base $BASE"
  HF_HOME=$WS/.cache/huggingface $PY $HERE/make_base_smolvla_dexjoco.py --dst $BASE --dim $DIM >> $RUN/logs/make_base.log 2>&1 || { log "make_base FAILED"; exit 1; }
fi
cp $DATA/latent_stats.json $DATA/valid_mask_by_task_index.json $RUN/artifacts/ 2>/dev/null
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
  --dataset.repo_id=dxjx_xlvla/single --dataset.root=$DATA/merged --dataset.episodes="$EPS" \
  --policy.path=$BASE --policy.push_to_hub=false --policy.device=cuda \
  --policy.chunk_size=25 --policy.n_action_steps=25 --policy.scheduler_decay_steps=$STEPS \
  --batch_size=$PER_GPU --steps=$STEPS --save_freq=$((STEPS < 5000 ? STEPS : 5000)) --log_freq=50 --num_workers=$WORKERS --seed=$SEED \
  --wandb.enable=false --output_dir=$OUT --job_name=$NAME "${FT[@]}" "${RESUME[@]}" >> $RUN/logs/train.log 2>&1
rc=$?
for d in $OUT/checkpoints/*/pretrained_model; do cp $DATA/latent_stats.json $d/ 2>/dev/null; [ $NOEMB = 1 ] && echo '{"strip_embodiment": true}' > $d/prompt.json; done
if [ $rc = 0 ] && [ -d $OUT/checkpoints/$(printf %06d $STEPS) ]; then log "TRAIN_DONE $OUT"; else log "train FAILED rc $rc (logs/train.log)"; exit 1; fi
