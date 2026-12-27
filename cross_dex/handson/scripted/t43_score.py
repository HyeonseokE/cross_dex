"""Score t43_aspire.py program runs: '<=260 / <=663 / all (median success step)' and failure modes per hand.
Usage: python t43_score.py <run dir> [<run dir> ...]   (run dirs with results.jsonl; rows grouped by hand)"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

rows = defaultdict(list)
for d in sys.argv[1:]:
    f = Path(d) / 'results.jsonl'
    for l in (f.read_text().splitlines() if f.exists() else []):
        if l.strip():
            r = json.loads(l)
            rows[r['hand']].append(r)
for hand, rs in rows.items():
    st = sorted(r['first_success_step'] for r in rs if r.get('success'))
    a = sum(s <= 260 for s in st); b = sum(s <= 663 for s in st)
    med = st[len(st) // 2] if st else None
    modes = Counter((r.get('failure') or '?') for r in rs if not r.get('success'))
    print(f'{hand}: {a}/{b}/{len(st)} of {len(rs)} (median {med}) fail {dict(modes)}')
    for r in rs:
        lg = [m for _, m in (r.get('log') or []) if m.startswith(('lift rise', 'secure ok', 'place ok', 'cut '))]
        print(f"  {r['episode']} src={r.get('src')} {'OK %s' % r['first_success_step'] if r.get('success') else r.get('failure')} cuts={r.get('cuts')} lift={r.get('lift_max_m', 0):.3f} {' | '.join(lg)[:160]}")
