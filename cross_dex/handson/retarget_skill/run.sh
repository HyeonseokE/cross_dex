#!/bin/bash
# Run a cross_dex/handson/retarget_skill python entry in the PhysX env. Usage: run.sh <script.py> [args...]
# CROSSHAND_GPU=<physical gpu> pins Isaac (cuda:0 of CUDA_VISIBLE_DEVICES) and the Kit renderer to that GPU.
set -uo pipefail
WS=${WORKSPACE:-/workspace}
export XDG_CACHE_HOME=$WS/.cache TMPDIR=$WS/.tmp OMNI_KIT_ACCEPT_EULA=YES
cd $WS/codes/handson; export PYTHONPATH=$WS/codes/cross_dex${PYTHONPATH:+:$PYTHONPATH}
[ -n "${CROSSHAND_GPU:-}" ] && export CUDA_VISIBLE_DEVICES=$CROSSHAND_GPU
exec timeout -s KILL ${JOB_TIMEOUT:-7200} $WS/envs/handson/physx/bin/python $WS/codes/cross_dex/cross_dex/handson/retarget_skill/"$@"
