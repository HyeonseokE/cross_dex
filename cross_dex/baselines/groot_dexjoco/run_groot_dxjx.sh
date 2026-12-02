#!/bin/bash
# GR00T N1.7 full fine-tune (LLM + vision + projector + DiT) on one DexJoCo-X group.
# usage: GROOT_ROOT=<dir with Isaac-GR00T/ (+ .venv)> run_groot_dxjx.sh <single|bimanual> <GR00T dataset dir (build_groot_dxjx.py)> <out dir> <max steps>
# Colleague's version: colleague_original/run_groot_dxjx.sh (HF CSI-Dex/groot-n17-dexjoco-x-*; global batch 256, lr 5e-5, warmup 1000
# steps (cosine), chunk 25, absolute actions). Changes (2026-12-02):
#   - before launching, the dataset's prompts (meta/tasks.jsonl, episodes.jsonl) are checked for hand names by
#     baselines/lerobot_pi05/dexjoco_prompt.py; any "Embodiment" / hand name stops here (user: no embodiment information in training)
#   - paths from arguments / GROOT_ROOT instead of $HOME/workspace/GR00T; modality configs from this folder
#   - global batch default 128 (RSS2027 DexJoCo-X retrain spec), GBS overrides
set -euo pipefail
G=$1; DATA=$2; OUT=$3; STEPS=$4
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${GROOT_ROOT:?set GROOT_ROOT (directory holding Isaac-GR00T/)}"
PY=${GROOT_PYTHON:-$GROOT_ROOT/Isaac-GR00T/.venv/bin/python}
$PY - "$DATA" "$HERE/../lerobot_pi05" <<'PYEOF'
import json, sys
sys.path.insert(0, sys.argv[2]); import dexjoco_prompt
n = 0
for f in ("tasks.jsonl", "episodes.jsonl"):
    for line in open(f"{sys.argv[1]}/meta/{f}"):
        r = json.loads(line)
        for s in ([r["task"]] if "task" in r else r.get("tasks", [])):
            dexjoco_prompt.check(s, f"GR00T dataset {f}"); n += 1
print(f"[groot-dxjx] {n} prompts checked: no hand names", flush=True)
PYEOF
cd $GROOT_ROOT/Isaac-GR00T
[ -n "${FFMPEG_LIB:-}" ] && export LD_LIBRARY_PATH=$FFMPEG_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export ACTION_HORIZON=${ACTION_HORIZON:-25}
ulimit -n 1048576 || true
WR=$(python3 -c "print(min(0.5, 1000 / $STEPS))")
exec $(dirname $PY)/torchrun --nproc_per_node=${NPROC:-4} --master_port=${PORT:-29630} gr00t/experiment/launch_finetune.py \
  --base-model-path nvidia/GR00T-N1.7-3B \
  --dataset-path $DATA \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path $HERE/dexjocox_${G}_config.py \
  --tune-llm --tune-visual --tune-projector --tune-diffusion-model \
  --num-gpus ${NPROC:-4} \
  --global-batch-size ${GBS:-128} \
  --learning-rate ${LR:-5e-5} \
  --warmup-ratio $WR \
  --max-steps $STEPS \
  --save-steps ${SAVE_STEPS:-5000} \
  --save-total-limit ${SAVE_LIMIT:-1} \
  --dataloader-num-workers ${WORKERS:-8} \
  --output-dir $OUT \
  --no-use-wandb --fast-decode-threads ${DECODE:-2} ${EXTRA:-}
