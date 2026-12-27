#!/bin/bash
# Render the episodes listed in a JSON file (indices), block by block for every set in turn; episodes added to the file later are taken too.
# pairs_list.sh <author states> <out root> <list.json> <block> <name>=<set root> [...]   (EXTRA: more options)
A=$1; O=$2; L=$3; B=$4; shift 4
H=$(cd "$(dirname "$0")" && pwd)
while true; do
  E=$(python3 - "$L" "$O" "$B" "${@%%=*}" <<'P'
import json, os, sys
l, o, b, names = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
def done(n, i):
    d = os.path.join(o, n)
    v = [x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x)) and x not in ('lock',) and not x.startswith('work_')] if os.path.isdir(d) else []
    return len(v) >= 3 and all(os.path.exists(os.path.join(d, x, f'episode_{i:06d}.mp4')) for x in v)
print(','.join(map(str, [i for i in json.load(open(l)) if not all(done(n, i) for n in names)][:b])))
P
)
  [ -z "$E" ] && break
  for s in "$@"; do
    # rendering stands back: starts only with NEED_MB free on its GPU, and tries the block again after a failure (memory taken meanwhile)
    while [ "$(nvidia-smi -i "${CROSSHAND_GPU:-0}" --query-gpu=memory.free --format=csv,noheader,nounits)" -lt "${NEED_MB:-12000}" ]; do sleep 60; done
    bash "$H/run.sh" render_dataset.py --out "$O/${s%%=*}" --author "$A" --root "${s#*=}" --episodes "$E" --stream 1 ${EXTRA:-} || { F=$((${F:-0} + 1)); [ $F -ge 15 ] && exit 1; sleep 120; }
  done
done
echo "PAIRS DONE"
