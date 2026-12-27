#!/bin/bash
# Run a cross_dex/handson/render entry in the PhysX env. CROSSHAND_GPU=<physical gpu> (see scripted/run.sh)
set -uo pipefail
WS=${WORKSPACE:-/workspace}
export XDG_CACHE_HOME=$WS/.cache TMPDIR=$WS/.tmp OMNI_KIT_ACCEPT_EULA=YES
cd $WS/codes/handson; export PYTHONPATH=$WS/codes/cross_dex${PYTHONPATH:+:$PYTHONPATH}
[ -n "${CROSSHAND_GPU:-}" ] && export CUDA_VISIBLE_DEVICES=$CROSSHAND_GPU
# exit code 3 = Kit hung (render_dataset.py watchdog): start again, finished videos are skipped
for i in $(seq ${RETRIES:-20}); do
  timeout -s KILL ${JOB_TIMEOUT:-36000} $WS/envs/handson/physx/bin/python $WS/codes/cross_dex/cross_dex/handson/render/"$@"
  rc=$?; [ $rc -ne 3 ] && exit $rc
  echo "[run.sh] restart $i after a hang"
done
exit 3
