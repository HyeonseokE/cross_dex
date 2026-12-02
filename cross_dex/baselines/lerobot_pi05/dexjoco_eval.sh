#!/bin/bash
# Evaluation of a LeRobot pi0.5 checkpoint on DexJoCo-X with the official evaluator (2026-11-26).
# One policy server per GPU (dexjoco_serve.py, lerobot-pi05 venv) + WORKERS evaluator processes (DexJoCo-X evaluation/evaluate.py,
# unchanged, reference environment envs/dexjoco/main) that take (task, hand) pairs from a shared queue (claims by mkdir).
# EPISODES=50 (2026-11-26, user): only the first repeat (indices 0-49), run with --diagnostic (see below).
# Official protocol per pair: 150 episodes = 3 repeats of 50, action horizon 25, execution horizon 8, layout arm40_v1, native.
#   GPU=0 WORKERS=6 bash dexjoco_eval.sh                       # formal run (resumes: finished pairs are skipped)
#   SMOKE=1 GPU=0 bash dexjoco_eval.sh                         # connection check: 1 pair, 1 episode, 16 steps, --diagnostic
# Several GPUs: start one instance per GPU with the same RUN (they share the queue; each has its own server and port).
# A stopped run resumes per episode: finished pairs are skipped and finished episodes of unfinished pairs are reused.
# EGL_DEVICE (default = GPU): EGL device the evaluators render on. EGL numbers devices in its own order: on p1 (2026-11-27) EGL device 3 was
#   physical GPU 1 and device 2 was physical GPU 2, so check with nvidia-smi pmon (type G) where the evaluators land.
# env: LAYOUT (single_right32 | ego_interleave32 for bimanual checkpoints), PROJECT (results folder name), MAX_BATCH (16: requests the server runs as one model call; 1 = no batching), CK (checkpoint dir), DATA (Training v1 root), TASKS, HANDS, EPISODES (150), ABSENT (zeros|omit), VIDEO=1, RUN (run dir)
set -u
WS=${WORKSPACE:-/workspace}; GPU=${GPU:-0}; WORKERS=${WORKERS:-4}
DJ=${DEXJOCO_ROOT:-$WS/codes/dexjoco/DexJoCo-X}
CK=${CK:-$WS/checkpoints/dexjoco/pi05-dexjoco-x-single3task-7hand}
DATA=${DATA:-$WS/datasets/dexjoco/training_v1}
TASKS=${TASKS:-hammer_nail,pick_bucket,single_hand_hanoi}
HANDS=${HANDS:-allegro,inspire,leap,linkerhand_l20,sharpa_wave,wuji,xhand}
EPISODES=${EPISODES:-150}; ABSENT=${ABSENT:-omit}; LAYOUT=${LAYOUT:-single_right32}; PROJECT=${PROJECT:-pi05-lerobot-single3task}
SIM_PY=${DEXJOCO_PYTHON:-$WS/envs/dexjoco/main/bin/python}
POL_PY=${LEROBOT_PI05_PYTHON:-$WS/envs/dexverse/lerobot-pi05/bin/python}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SERVER=${SERVER:-$(find $WS/experiments -mindepth 1 -maxdepth 1 -type d ! -name '_*' ! -name '.*' -printf '%f\n' | head -1)}
B=$WS/experiments/$SERVER/RSS2027/comparison/dexjoco-pi05/$PROJECT
SLUG=$(basename $CK | tr '_' '-' | cut -c1-30); EXTRA=()
if [ -n "${SMOKE:-}" ]; then
  TASKS=${TASKS%%,*}; HANDS=${HANDS%%,*}; EPISODES=1; WORKERS=1; EXTRA=(--diagnostic --max-steps 16); SLUG=smoke
elif [ $EPISODES != 150 ]; then
  # fewer than the formal 150 (3 x 50): the official evaluator accepts it only with --diagnostic and marks rows and summary
  # diagnostic_only. EPISODES=50 = the first repeat of the protocol (episode indices 0-49, same seeds as the formal run).
  EXTRA=(--diagnostic)
fi
RUN=${RUN:-$(ls -d $B/*_${SERVER}_$SLUG 2>/dev/null | tail -1)}
[ -n "$RUN" ] || RUN=$B/$(date -u -d "+9 hours" +%Y%m%d-%H%M%S)_${SERVER}_$SLUG
mkdir -p $RUN/logs $RUN/eval
log() { echo "[dexjoco-eval $(date -u -d '+9 hours' +%m-%d\ %H:%M)] GPU$GPU $*" >> $RUN/logs/eval.log; }
ls $CK/model.safetensors $DATA/prepared $DATA/bundle/manifests $SIM_PY $POL_PY >/dev/null || { echo "missing inputs"; exit 1; }
[ -e $RUN/meta.json ] || cat > $RUN/meta.json <<JSON
{"run_id": "$(basename $RUN)", "project": "$PROJECT", "server": "$SERVER", "agent": "claude-code",
 "command": "GPU=$GPU WORKERS=$WORKERS${SMOKE:+ SMOKE=1} bash cross_dex/baselines/lerobot_pi05/dexjoco_eval.sh (evaluate.py --layout arm40_v1 --representation native --episodes $EPISODES --action-horizon 25 --execution-horizon 8)",
 "policy_ckpt": "$CK", "absent_cameras": "$ABSENT", "layout": "$LAYOUT", "tasks": "$TASKS", "hands": "$HANDS", "seed": null,
 "git_repo": "HyeonseokE/cross_dex", "git_commit": "$(git -C $WS/codes/cross_dex rev-parse --short HEAD 2>/dev/null || echo 기록 없음)",
 "dexjoco_commit": "$(git -C $DJ rev-parse --short HEAD 2>/dev/null || echo 기록 없음)", "git_dirty": null, "docker_image": null,
 "start_time": "$(date -u -d "+9 hours" +%Y-%m-%dT%H:%M:%S+09:00)", "end_time": null, "status": "running"}
JSON

PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( cd $DJ && exec env -u LD_PRELOAD -u PYTHONPATH CUDA_VISIBLE_DEVICES=$GPU HF_HOME=$WS/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    $POL_PY $HERE/dexjoco_serve.py --dexjoco $DJ --data-root $DATA --ckpt $CK --absent $ABSENT --tasks $TASKS --hands $HANDS --layout $LAYOUT --port $PORT --max-batch ${MAX_BATCH:-16}
) < /dev/null >> $RUN/logs/server_gpu$GPU.log 2>&1 &
SPID=$!; trap 'kill $SPID 2>/dev/null' EXIT
log "server pid $SPID port $PORT, $WORKERS workers, episodes $EPISODES, run $RUN"
for i in $(seq 180); do
  grep -q "listening on .*:$PORT\$" $RUN/logs/server_gpu$GPU.log 2>/dev/null && break
  kill -0 $SPID 2>/dev/null || { log "server died while loading"; exit 1; }
  sleep 5
done
grep -q "listening on .*:$PORT\$" $RUN/logs/server_gpu$GPU.log || { log "server not ready after 15 min"; exit 1; }

# finished = a summary of this episode count (a 150-episode summary is not a finished 50-episode pair: it is resumed, all reused)
done_pair() { grep -q "\"episodes_per_hand_task\": $EPISODES," $RUN/eval/$1__$2/summary.json 2>/dev/null; }
worker() {
  local t h o
  for t in ${TASKS//,/ }; do for h in ${HANDS//,/ }; do
    o=$RUN/eval/${t}__$h
    done_pair $t $h && continue
    mkdir $RUN/eval/.claim_${t}__$h 2>/dev/null || continue
    # a stopped worker must give its pair back: a claim left behind makes every later worker skip the pair (2026-11-27)
    trap "rmdir $RUN/eval/.claim_${t}__$h 2>/dev/null" EXIT; trap 'exit 143' TERM INT
    # an unfinished pair: the evaluator needs a fresh output directory, so the earlier one is kept as <pair>.partN and its
    # finished episodes are reused (dexjoco_resume.py: the official evaluator, unchanged, skips the simulation of those indices)
    PREV=$(ls -d $o.part* 2>/dev/null | tr '\n' ','); RUNPY=(evaluation/evaluate.py)
    if [ -d $o ]; then
      if ls $o/${t}__${h}__[0-9][0-9][0-9].json >/dev/null 2>&1 && [ -z "${SMOKE:-}" ]; then
        n=$(ls -d $o.part* 2>/dev/null | wc -l); mv $o $o.part$n; PREV=$PREV$o.part$n,
      else rm -rf $o; fi
    fi
    [ -n "$PREV" ] && [ -z "${SMOKE:-}" ] && RUNPY=($HERE/dexjoco_resume.py --prev $PREV --)
    log "$t $h: start${PREV:+ (resume from $PREV)}"
    ( cd $DJ && env -u LD_PRELOAD -u PYTHONPATH MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=${EGL_DEVICE:-$GPU} PYOPENGL_PLATFORM=egl OPENBLAS_CORETYPE=Haswell \
        OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        $SIM_PY "${RUNPY[@]}" --server ws://127.0.0.1:$PORT --layout arm40_v1 --representation native \
        --hand $h --task $t --episodes $EPISODES --action-horizon 25 --execution-horizon 8 ${VIDEO:+--video} "${EXTRA[@]}" \
        --output $o ) < /dev/null > $RUN/logs/${t}__$h.log 2>&1
    if done_pair $t $h; then
      log "$t $h: $(python3 -c "import json,sys; s=json.load(open(sys.argv[1])); print(f\"{s['successes']}/{s['episodes']}\")" $o/summary.json)"
    else log "$t $h: FAILED (see logs/${t}__$h.log)"; fi
    rmdir $RUN/eval/.claim_${t}__$h 2>/dev/null; trap - EXIT
  done; done
}
PIDS=(); for i in $(seq $WORKERS); do worker & PIDS+=($!); sleep 2; done
wait "${PIDS[@]}"
n=0; total=0; for t in ${TASKS//,/ }; do for h in ${HANDS//,/ }; do total=$((total + 1)); done_pair $t $h && n=$((n + 1)); done; done
log "ALL DONE: $n/$total pairs"
# with one instance per GPU, the instance that ends first sees the other's pairs still claimed: it writes nothing
if [ $n -eq $total ]; then echo ok > $RUN/eval/QUEUE_DONE
elif ! ls -d $RUN/eval/.claim_* >/dev/null 2>&1; then echo fail > $RUN/eval/QUEUE_DONE; fi
