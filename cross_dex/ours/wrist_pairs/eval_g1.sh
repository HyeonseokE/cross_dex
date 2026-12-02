#!/bin/bash
# ours: evaluation of comparison group 1 of the wrist adaptation ablation (2026-11-26): the LeRobot 0.4.4 pi0.5 policy trained
# on [mounting-face wrist 9 | finger joints 22] with no wrist correction and no latent space
# (HF Dexverse-CSI/pi05-cross-dex-hand-mount-single-20k, trained by a colleague; 4 tasks x 6 hands, prompt without the hand name).
# Same cells and protocol as pi05_space/eval_mt.sh (TASK_TAG=4t): 4 tasks x 6 hands, 30 episodes (0-29, distinct initial
# layouts), MAX_STEPS 1500, repeat r = NOISE=episode NOISE_SEED=r, one shared model per run (shared_eval/pi05/eval_shared.sh).
# Differences from the openpi runs: the model server is shared_eval/pi05/lerobot_server.py (SHARED_SERVER=lerobot), the session
# runs the baseline class in pi05_joint mode (state / action = [wrist 9 | fingers normalized by the URDF limits, zero-padded to 22])
# with the wrist origin at the arm mounting face (XLVLA_WRIST_MOUNT = mount_flange.json, the file the training set was built with).
#   [REPS="1"] GPU=2 WORKERS=6 bash eval_g1.sh
# G1_WRIST=xlvla (2026-11-26): the same recipe trained on the original xlvla wrist (geometric constant, comparison group 2):
# HF Dexverse-CSI/pi05-xlvla-single-20k (LeRobot, batch 128). The wrist is then the baseline's own canonical wrist
# (WRIST_DIR, as the openpi joint policy); XLVLA_WRIST_MOUNT is not set. Run slug pi05-g2-lerobotjoint-mt-4t-r<rep>.
# Run dir: experiments/<server>/RSS2027/ours/dexverse-ours-pi05/pi05-space-mt-eval/<time>_<server>_pi05-g1-mountjoint-mt-4t-r<rep>.
set -u
WS=${WORKSPACE:-/workspace}; GPU=${GPU:-0}; WORKERS=${WORKERS:-4}; REPS=${REPS:-1}
TASKS=${TASKS:-Dexverse-GraspBleach-v0,Dexverse-GraspKettle-v0,Dexverse-GraspPan-v0,Dexverse-FunctionalHammerStrike-v0}
NCELL=$(( $(echo $TASKS | tr ',' '\n' | wc -l) * 6 ))
SERVER=${SERVER:-$(find $WS/experiments -mindepth 1 -maxdepth 1 -type d ! -name '_*' ! -name '.*' -printf '%f\n' | head -1)}
B=$WS/experiments/$SERVER/RSS2027/ours/dexverse-ours-pi05/pi05-space-mt-eval
H6=$WS/checkpoints/dexverse/xlvla/hf6
WP=$WS/codes/cross_dex/cross_dex/ours/wrist_pairs
GW=${G1_WRIST:-mount}; NAME=pi05-cross-dex-hand-mount-single-20k; SLUG=pi05-g1-mountjoint; WDESC="arm mounting face, no correction (comparison group 1)"
[ $GW = xlvla ] && { NAME=pi05-xlvla-single-20k; SLUG=pi05-g2-lerobotjoint; WDESC="xlvla canonical wrist = geometric constant (comparison group 2), LeRobot batch 128"; }
export CK=${CK:-$WS/checkpoints/dexverse/lerobot_pi05/$NAME}
# joint mode reads only the hand models (joint order, limits) from the latent checkpoint
export LATENT=${LATENT:-$H6/_dl/latent/6hand-vae/checkpoint_epoch_25000.pt} WRIST_DIR=${WRIST_DIR:-$H6/_dl/latent/6hand-vae/wrist}
export SHARED_SERVER=lerobot; unset XLVLA_WRIST_MOUNT
[ $GW = mount ] && export XLVLA_WRIST_MOUNT=$WP/mount_flange.json
export MODE=pi05_joint PI05_RUN=lerobot-pi05 PI05_REPO=$NAME PI05_ADIM=31 TASKS \
  EPS=$(seq -s, 0 29) MAX_STEPS=1500 SHARED=1 GATHER_MS=5 NOISE=episode HANDS=shadow,inspire,sharpa,wuji,allegro,leap
E=$WS/codes/cross_dex/cross_dex/ours/shared_eval/pi05/eval_shared.sh
ls $CK/model.safetensors $CK/config.json $CK/policy_preprocessor.json $CK/paligemma_tokenizer_hf $LATENT ${XLVLA_WRIST_MOUNT:-} >/dev/null || { echo "missing inputs"; exit 1; }
COMMIT=$(git -C $WS/codes/cross_dex rev-parse --short HEAD 2>/dev/null || echo 기록 없음)
mkdir -p $WS/logs/pi05_ours

for rep in $REPS; do
  slug=$SLUG-mt-4t-r$rep
  export R=$(ls -d $B/*_${SERVER}_$slug 2>/dev/null | tail -1) NOISE_SEED=$rep
  if [ -n "$R" ] && [ "$(cat $R/eval/QUEUE_DONE 2>/dev/null)" = ok ]; then echo "$slug: done, skipped"; continue; fi
  if [ -z "$R" ]; then
    R=$B/$(date -u -d "+9 hours" +%Y%m%d-%H%M%S)_${SERVER}_$slug; mkdir -p $R/logs
    cat > $R/meta.json <<JSON
{"run_id": "$(basename $R)", "project": "pi05-space-mt-eval", "server": "$SERVER", "agent": "claude-code", "eval_repeat": $rep,
 "wrist": "$WDESC", "command": "${G1_WRIST:+G1_WRIST=$G1_WRIST }REPS=$rep GPU=$GPU WORKERS=$WORKERS bash cross_dex/ours/wrist_pairs/eval_g1.sh -> eval_shared.sh (SHARED_SERVER=lerobot MODE=pi05_joint NOISE=episode NOISE_SEED=$rep, EPS 0-29, MAX_STEPS 1500)",
 "seed": 42, "latent_space": "none (finger joints 22, URDF-limit normalized)",
 "policy_ckpt": "$CK (HF Dexverse-CSI/$NAME, LeRobot 0.4.4 PI05Policy)", "git_repo": "HyeonseokE/cross_dex", "git_commit": "$COMMIT", "git_dirty": null, "docker_image": null,
 "start_time": "$(date -u -d "+9 hours" +%Y-%m-%dT%H:%M:%S+09:00)", "end_time": null, "status": "running"}
JSON
  fi
  echo "$(date -u -d "+9 hours" "+%m-%d %H:%M") $slug: GPU$GPU $WORKERS sessions -> $R"
  GPU=$GPU WORKERS=$WORKERS bash $E >> $WS/logs/pi05_ours/eval_${slug}.out 2>&1
  n=$(grep -h 'want 30' $R/logs/eval_shared.log 2>/dev/null | sed 's/^\[[^]]*\] //' | sort -u | grep -c '/30')
  st=failed; [ "$n" -ge $NCELL ] && st=done
  mkdir -p $R/eval; echo $([ $st = done ] && echo ok || echo fail) > $R/eval/QUEUE_DONE
  python3 - $R/meta.json $st <<'PY'
import json, sys, subprocess
p, st = sys.argv[1:3]; m = json.load(open(p)); m["status"] = st
m["end_time"] = subprocess.run(["date", "-u", "-d", "+9 hours", "+%Y-%m-%dT%H:%M:%S+09:00"], capture_output=True, text=True).stdout.strip()
json.dump(m, open(p, "w"), ensure_ascii=False, indent=1)
PY
  echo "$(date -u -d "+9 hours" "+%m-%d %H:%M") $slug: $n/$NCELL cells ($st)"
  [ $st = done ] || exit 1
done
