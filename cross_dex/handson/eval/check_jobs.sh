#!/bin/bash
# check_jobs.sh <dir with jobs.json and <run>/rollout.npz> <part> <parts>: check_t37 for every part-th job, one process each; the author's demos (wuji1) twice, with judge.py and --plain
WS=${WORKSPACE:-/workspace}; T=$1; export XDG_CACHE_HOME=$WS/.cache TMPDIR=$WS/.tmp OMNI_KIT_ACCEPT_EULA=YES PYTHONHASHSEED=0 PXR_WORK_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1; cd $WS/codes/handson; export PYTHONPATH=$WS/codes/cross_dex${PYTHONPATH:+:$PYTHONPATH}; export CUDA_VISIBLE_DEVICES=$CROSSHAND_GPU; PY=$WS/envs/handson/physx/bin/python
python3 -c "
import json,sys
for i,q in enumerate(json.load(open('$T/jobs.json'))):
    if i%$3==$2: print(q['hand'],q['run'],q['reset_seed'])" | while read h r s; do
  if [ $h = wuji1 ]; then a="--actions $T/$r.npy"; m="judge plain"; else a="--rollout $T/$r/rollout.npz"; m=judge; fi
  for k in $m; do o=$T/out_${r}_$k; [ -e $o/CHECK.json ] && continue; rm -rf $o; [ $k = plain ] && b="$a --plain" || b=$a
    timeout -s KILL 1500 $PY -m cross_dex.handson.eval.check_t37 --hand $h --reset-seed $s --out $o $b < /dev/null 2>&1 | tee $o.log | grep "CHECK DONE\|Error" | tail -2; rm -rf $o/scene-cache; done; done; echo "CHECK JOBS DONE"
