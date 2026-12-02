#!/bin/bash
# ours: open-loop probe (diag/pi05_openloop.py) of the composition (diagonal) pi0.5 policy and, on the same demo frames, the
# multitask policy of one space (2026-11-25). No simulator: the policies are fed demo observations of all 24 cells of the full
# multitask set and their action chunks are compared with the recorded ones (wrist mm / deg, finger latent).
# Output: one run dir <experiments>/<server>/RSS2027/ours/dexverse-ours-pi05/openloop-probe/<time>_<server>_pi05-<tag>-openloop/
#   artifacts/{diag,mt}.json, logs/{diag,mt}.log, meta.json. A finished json is skipped.
#   TAG=ea|eh|e2c [GPU=2] [EPISODES=6 FRAMES=10] bash openloop_diag.sh
set -u
WS=${WORKSPACE:-/workspace}; TAG=${TAG:?ea|eh|e2c}; GPU=${GPU:-0}; EPISODES=${EPISODES:-6}; FRAMES=${FRAMES:-10}
SERVER=${SERVER:-$(find $WS/experiments -mindepth 1 -maxdepth 1 -type d ! -name '_*' ! -name '.*' -printf '%f\n' | head -1)}
CKS=$WS/checkpoints/dexverse/xlvla/pi05/checkpoints; ROOT=${ROOT:-$WS/datasets/dexverse/ours_latent/pi05-6hand-mt-goal-$TAG/all}
B=$WS/experiments/$SERVER/RSS2027/ours/dexverse-ours-pi05/openloop-probe; slug=pi05-$TAG-openloop
ls $ROOT/meta/xlvla_cells.json $CKS/ours-pi05-6hand-mt-goal-diag-$TAG/$TAG-mt-diag-bs32/19999/params $CKS/ours-pi05-6hand-mt-goal-$TAG/$TAG-mt-bs32/19999/params >/dev/null || { echo "missing inputs"; exit 1; }
R=$(ls -d $B/*_${SERVER}_$slug 2>/dev/null | tail -1)
if [ -z "$R" ]; then
  R=$B/$(date -u -d "+9 hours" +%Y%m%d-%H%M%S)_${SERVER}_$slug; mkdir -p $R/logs $R/artifacts
  cat > $R/meta.json <<JSON
{"run_id": "$(basename $R)", "project": "openloop-probe", "server": "$SERVER", "agent": "claude-code",
 "command": "TAG=$TAG GPU=$GPU EPISODES=$EPISODES FRAMES=$FRAMES bash cross_dex/ours/pi05_space/openloop_diag.sh", "seed": null,
 "dataset": "$ROOT", "git_repo": "HyeonseokE/cross_dex", "git_commit": "$(git -C $WS/codes/cross_dex rev-parse --short HEAD 2>/dev/null || echo 기록 없음)", "git_dirty": null, "docker_image": null,
 "start_time": "$(date -u -d "+9 hours" +%Y-%m-%dT%H:%M:%S+09:00)", "end_time": null, "status": "running"}
JSON
fi
export OPENPI_DATA_HOME=$WS/.cache/openpi OPENPI_ROOT=$WS/codes/dexverse/openpi XLVLA_PI05_OUT=$WS/checkpoints/dexverse/xlvla/pi05 XLA_PYTHON_CLIENT_PREALLOCATE=false HF_HOME=$WS/.cache/hf
cd $WS/codes/dexverse/DexLatent; st=done
for k in diag mt; do
  [ -s $R/artifacts/$k.json ] && { echo "$k: done, skipped"; continue; }
  if [ $k = diag ]; then run=ours-pi05-6hand-mt-goal-diag-$TAG; repo=pi05-6hand-mt-goal-diag-$TAG; exp=$TAG-mt-diag-bs32
  else run=ours-pi05-6hand-mt-goal-$TAG; repo=pi05-6hand-mt-goal-$TAG; exp=$TAG-mt-bs32; fi
  CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$WS/codes/dexverse/DexLatent:$WS/codes/cross_dex $WS/envs/dexverse/openpi/bin/python -m cross_dex.ours.diag.pi05_openloop \
    --ckpt $CKS/$run/$exp/19999 --run $run --repo_id $repo --root $ROOT --episodes $EPISODES --frames $FRAMES --out $R/artifacts/$k.json.tmp > $R/logs/$k.log 2>&1 \
    && mv $R/artifacts/$k.json.tmp $R/artifacts/$k.json || { echo "$k: FAILED (see $R/logs/$k.log)"; st=failed; }
done
python3 - $R/meta.json $st <<'PY'
import json, sys, subprocess
p, st = sys.argv[1:3]; m = json.load(open(p)); m["status"] = st
m["end_time"] = subprocess.run(["date", "-u", "-d", "+9 hours", "+%Y-%m-%dT%H:%M:%S+09:00"], capture_output=True, text=True).stdout.strip()
json.dump(m, open(p, "w"), ensure_ascii=False, indent=1)
PY
[ $st = done ] && echo "ALL DONE $R" || exit 1
