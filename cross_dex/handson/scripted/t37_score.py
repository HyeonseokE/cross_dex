"""Aggregate t37_aspire run dirs: success (<= target / <= budget / all, median steps), failure modes, per-episode line
with the program log. Usage: python t37_score.py <run dir> [...] [--log]"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

show_log = '--log' in sys.argv
for d in [Path(x) for x in sys.argv[1:] if not x.startswith('--')]:
    rows = [json.loads(l) for l in (d / 'results.jsonl').read_text().splitlines() if l.strip()] if (d / 'results.jsonl').exists() else []
    ok = [r for r in rows if r.get('success')]
    st = [r['first_success_step'] for r in ok]
    modes = Counter((r.get('mode') or r.get('failure') or '?').split('@')[0] for r in rows if not r.get('success'))
    print(f"{d.name}: {sum(r.get('in_target', False) for r in rows)}/{len(rows)} <=278, {sum(r.get('in_budget', False) for r in rows)}/{len(rows)} <=777, "
          f"all {len(ok)}/{len(rows)} median {int(np.median(st)) if st else '-'} modes {dict(modes)}")
    P = [r.get('phys') or {} for r in rows]
    print(f"   phys: lift>=3cm {sum((q.get('lift_cm') or 0) >= 3 for q in P)}/{len(rows)}, held>=60st {sum((q.get('lifted_steps') or 0) >= 60 for q in P)}, "
          f"scrub_contact {sum((q.get('scrub_steps') or 0) > 0 for q in P)}, bands>=1 {sum((q.get('bands') or 0) >= 1 for q in P)}, "
          f"judge_true {sum((q.get('judge_true_frac') or 0) * (q.get('held_steps') or 0) for q in P):.0f}/{sum(q.get('held_steps') or 0 for q in P)} held steps")
    for r in rows:
        print(f"  {r.get('episode')} ref={r.get('ref')} {'OK' if r.get('success') else 'FAIL'} {r.get('first_success_step')} {r.get('failure')} "
              f"lift={r.get('brush_lift_max') and round(r['brush_lift_max'], 3)} prog={r.get('progress_max')} path={r.get('path_max') and round(r['path_max'], 3)} "
              f"disp={r.get('disp_max') and round(r['disp_max'], 3)} L={r.get('left_contact')} safe={r.get('safe_seen')} steps={r.get('steps')}")
        if r.get('conds'):
            print('      conds', r['conds'])
        ph = r.get('phys')
        if ph:
            print('      phys', {k: v for k, v in ph.items()})
        if show_log:
            for e in r.get('log') or []:
                print('     ', e)
