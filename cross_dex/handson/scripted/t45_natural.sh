#!/bin/bash
# t45_natural.sh <collection dir> <hand> <python>: checks the hands of new successes with natural.py (limits FIX there) -> <dir>/natural.json, detail in natural.csv
set -uo pipefail
O=$1; H=$2; PY=$3; R=$(cd "$(dirname "$0")/../../.." && pwd); N=${NATURAL:-$R/cross_dex/handson/skills/paired/natural.py}; T=$(mktemp -d "$O/.nat.XXXX"); trap 'rm -rf "$T"' EXIT
D=$(python3 - "$O" <<'P'
import json, sys
from pathlib import Path
o = Path(sys.argv[1]); f = o / 'natural.json'; n = json.loads(f.read_text()) if f.exists() else {}
print(' '.join(r['dir'] for r in map(json.loads, open(o / 'ledger.jsonl')) if r['success'] and Path(r['dir']).name not in n))
P
)
[ -z "$D" ] && exit 0
for s in right left; do OMP_NUM_THREADS=1 nice -n 10 "$PY" -W ignore "$N" score --task t45 --hand "$H" --side $s --csv "$T/$s.csv" $D > /dev/null 2> "$T/err" || { tail -3 "$T/err"; exit 1; }; done
python3 - "$O" "$T" <<'P'
import csv, json, sys
from pathlib import Path
o, t = Path(sys.argv[1]), Path(sys.argv[2]); L, O = dict(hyper=10, idle=60, spread=12, jump=50), ('overlap', 'palm', 'hands', 'arms'); R, V = {}, {}
for s in ('right', 'left'):
    for r in csv.DictReader(open(t / f'{s}.csv')):
        e = Path(r['path']).name
        R.setdefault(e, []).extend(f"{s} {k} {float(r[k]):.0f} {r[k + '_finger']} {r[k + '_phase']} f{r[k + '_frame']}" for k, m in L.items() if float(r[k]) > m)
        R[e].extend(f"{s} {k} {float(r[k + '_mm']):.1f} mm {r[k + '_pair']} f{r[k + '_step']}" for k in O if float(r.get(k + '_mm') or 0) > 5)       # absolute, executed hands
        V[e] = max(V.get(e, 0.), *(float(r.get(k + '_mm') or 0) for k in O))
f = o / 'natural.json'; n = json.loads(f.read_text()) if f.exists() else {}
n.update({k: not v for k, v in R.items()}); (o / 'natural.tmp').write_text(json.dumps(n)); (o / 'natural.tmp').rename(f)
with open(o / 'natural.csv', 'a') as h:
    for k, v in R.items():
        w = 'fail' if v else 'pass'          # overlaps: 5 mm (user, 12-25 10:50)
        h.write(k + ',' + w + ',' + f'overlap {V[k]:.1f} mm; ' + '; '.join(v) + '\n'); print(k, w, f'overlap {V[k]:.1f} mm', '; '.join(v))
P
