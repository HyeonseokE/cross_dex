#!/bin/bash
# check_skill.sh <dir with skill_jobs.json, <run>/rollout.npz and <run>/variant.json> <part> <parts>: the collection program as the policy of the evaluator (check_t37 --skill)
WS=${WORKSPACE:-/workspace}; T=$1; export XDG_CACHE_HOME=$WS/.cache TMPDIR=$WS/.tmp OMNI_KIT_ACCEPT_EULA=YES; cd $WS/codes/handson; export PYTHONPATH=$WS/codes/cross_dex${PYTHONPATH:+:$PYTHONPATH}; export CUDA_VISIBLE_DEVICES=$CROSSHAND_GPU; PY=$WS/envs/handson/physx/bin/python
python3 -c "
import json
for i,q in enumerate(json.load(open('$T/skill_jobs.json'))):
    if i%$3==$2: print(q['hand'],q['run'],q['reset_seed'],'e00'+q['run'].split('_')[1][3:])" | while read h r s e; do o=$T/skill_$r; [ -e $o/CHECK.json ] && continue; rm -rf $o
  timeout -s KILL 2400 $PY -m cross_dex.handson.eval.check_t37 --hand $h --reset-seed $s --rollout $T/$r/rollout.npz --skill $T/$r/variant.json --episode $e --data $DATA --out $o < /dev/null > $o.log 2>&1; grep "CHECK DONE" $o.log | tail -1; rm -rf $o/scene-cache; done; echo "CHECK SKILL DONE"
