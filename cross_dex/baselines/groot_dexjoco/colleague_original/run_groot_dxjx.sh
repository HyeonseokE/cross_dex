#!/bin/bash
# GR00T N1.7 full fine-tune (LLM + vision + projector + DiT) on one DexJoCo-X group.
# usage: run_groot_dxjx.sh <single|bimanual> <out dir> <max steps>
# Matched to the pi0.5 DexJoCo-X runs: global batch 256, lr 5e-5, warmup 1000 steps (cosine), chunk 25, absolute actions.
set -euo pipefail
G=$1; OUT=$2; STEPS=$3
W=$HOME/workspace/GR00T
cd $W/Isaac-GR00T
export LD_LIBRARY_PATH=$W/ffmpeg_env/lib
export ACTION_HORIZON=${ACTION_HORIZON:-25}
ulimit -n 1048576
WR=$(python3 -c "print(min(0.5, 1000 / $STEPS))")
exec .venv/bin/torchrun --nproc_per_node=${NPROC:-4} --master_port=${PORT:-29630} gr00t/experiment/launch_finetune.py \
  --base-model-path nvidia/GR00T-N1.7-3B \
  --dataset-path $W/data/dexjocox_$G \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path $W/configs/dexjocox_${G}_config.py \
  --tune-llm --tune-visual --tune-projector --tune-diffusion-model \
  --num-gpus ${NPROC:-4} \
  --global-batch-size ${GBS:-256} \
  --learning-rate ${LR:-5e-5} \
  --warmup-ratio $WR \
  --max-steps $STEPS \
  --save-steps ${SAVE_STEPS:-5000} \
  --save-total-limit 20 \
  --dataloader-num-workers ${WORKERS:-8} \
  --output-dir $OUT \
  --no-use-wandb --fast-decode-threads ${DECODE:-2} ${EXTRA:-}
