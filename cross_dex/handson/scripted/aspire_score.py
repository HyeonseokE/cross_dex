"""Aggregate an aspire batch dir (p*/results.jsonl): success x/n, failure modes, per-seed line. Writes <dir>/score.json."""
import json
import sys
from collections import Counter
from pathlib import Path

d = Path(sys.argv[1])
rows = [json.loads(l) for f in sorted(d.glob('p*/results.jsonl')) for l in f.read_text().splitlines() if l.strip()]
rows.sort(key=lambda r: r.get('episode') or '')
ok = sum(bool(r.get('success')) for r in rows)
modes = Counter((r.get('failure') or '').split('@')[0] for r in rows if not r.get('success'))
print(f'SCORE {ok}/{len(rows)} modes {dict(modes.most_common())}')
for r in rows:
    print(f"  {r.get('episode')} {'OK ' if r.get('success') else 'FAIL'} {r.get('failure')} lift={r.get('spoon_lift_max_m') if r.get('spoon_lift_max_m') is None else round(r['spoon_lift_max_m'], 3)} "
          f"stir={r.get('stir_deg_max')} sec={r.get('sectors_max')} flags={r.get('final_flags')} {r.get('wall_s')}s")
(d / 'score.json').write_text(json.dumps(dict(success=ok, n=len(rows), modes=dict(modes), rows=[{k: r.get(k) for k in (
    'episode', 'seed', 'success', 'failure', 'stage_right', 'spoon_lift_max_m', 'stir_deg_max', 'sectors_max', 'final_flags', 'log')} for r in rows]), indent=1, default=str))
