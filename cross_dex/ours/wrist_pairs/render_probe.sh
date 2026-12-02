#!/bin/bash
# Can this server render the DexVerse dataset cameras? Replays one teleop episode with camera rendering (spool only, no
# LeRobot writer) and stops after the first spooled episode or after 15 minutes.
#   render_probe.sh <gpu>          prints "RESULT render=ok|fail ..." and leaves the log in $WS/.tmp/render_probe/probe.log
WS=${WORKSPACE:-/workspace}; g=$1; O=$WS/.tmp/render_probe; rm -rf $O; mkdir -p $O
source $WS/codes/_setup/dexverse_env.sh DexVerse >/dev/null || exit 1
WORKSPACE=$WS bash $WS/codes/_setup/link_assets.sh >/dev/null 2>&1
cd $WS/codes/dexverse/DexVerse
p=$(ls $WS/datasets/dexverse/teleop_pkl_bs1/*/Dexverse-GraspKettle-v0/*_floating_shadow_right.pkl | head -1)
CUDA_VISIBLE_DEVICES=$g python scripts/record_demos.py --task Dexverse-GraspKettle-v0 --robot_type floating_shadow_right --replay_demos "$p" \
  --dataset_file $O/replay.pkl --num_demos 0 --headless --datasets_dir $O --lerobot_root $O/set --no_spool_writer > $O/probe.log 2>&1 &
pid=$!
for i in $(seq 180); do
  sleep 5
  kill -0 $pid 2>/dev/null || break
  grep -q "episode spooled" $O/probe.log && break
done
n=$(grep -c "episode spooled" $O/probe.log)
kill $pid 2>/dev/null; sleep 5; kill -9 $pid 2>/dev/null
echo "RESULT render=$([ "$n" -ge 1 ] && echo ok || echo fail) spooled=$n spool_size=$(du -sh $O/set.spool 2>/dev/null | cut -f1)"
grep -i -m5 "vulkan\|ray tracing\|rtx\|no device\|Failed to create" $O/probe.log | cut -c1-200
