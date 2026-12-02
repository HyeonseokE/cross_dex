#!/bin/bash
# Replay + render the GraspKettle teleop pickles with the mount-part hand assets (DEXVERSE_HAND_MOUNT=1, build_mount_usd.py).
# Same replay as codes/_setup/bs1_pipeline/convert.sh (common pickle_to_lerobot.py, recorded actions), other output root.
#   replay_mount.sh <gpu> <hand> [<hand> ...]        hand = shadow | sharpa
# Output: $OUT/<Task>/<hand>_right/ (LeRobot set + trajectories_replayed/) and $OUT/<Task>/<hand>_right.log ("ALL DONE <hand> rc=<n>")
ulimit -c 0
WS=${WORKSPACE:-/workspace}; TASK=${TASK:-Dexverse-GraspKettle-v0}
source $WS/codes/_setup/dexverse_env.sh DexVerse >/dev/null; cd $WS/codes/dexverse/DexVerse
unset DEXVERSE_FINGER_DRIVE DEXVERSE_DRIVE_SPECS
I=${PKL_ROOT:-$WS/datasets/dexverse/teleop_pkl_bs1}; O=${OUT:-$WS/datasets/dexverse/teleop_lerobot_mount}; g=$1; shift
for h in "$@"; do
  p=$(ls $I/*/$TASK/${TASK}_*_floating_${h}_right.pkl | head -1); d=$O/$TASK/${h}_right; mkdir -p "$d"
  echo "START $h gpu=$g $p $(date -d '+9 hours' '+%F %T') KST" >> "$d.log"
  DEXVERSE_HAND_MOUNT=1 CUDA_VISIBLE_DEVICES=$g python scripts/data_tools/pickle_to_lerobot.py "$p" \
    --datasets_dir "$d" --lerobot_python $WS/envs/dexverse/lerobot/bin/python >> "$d.log" 2>&1
  echo "ALL DONE $h rc=$? $(date -d '+9 hours' '+%F %T') KST" >> "$d.log"
done
