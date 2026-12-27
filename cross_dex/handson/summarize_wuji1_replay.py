"""Summarize replay_wuji1.py RESULT.json files: per-task success and trajectory errors.

Usage: python summarize_wuji1_replay.py <run_dir> [<run_dir> ...]   (later dirs override earlier ones per episode)
Writes nothing; prints a markdown table and a JSON line per episode.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    rows = {}
    for d in sys.argv[1:]:
        for f in sorted(Path(d).glob('e*/RESULT.json')):
            r = json.loads(f.read_text())
            rows[r['episode']] = r
    by = defaultdict(list)
    for r in rows.values():
        by[r['task']].append(r)
    print('| task | replay success | success incl. <=60 hold steps | object pos err RMS (mm, median over eps) | max (mm) | palm err RMS (mm) |')
    print('|---|---|---|---|---|---|')
    for task in sorted(by):
        rs = sorted(by[task], key=lambda r: r['episode'])
        n = len(rs)
        s = sum(r['native_success'] for r in rs)
        h = sum(r['native_success'] or r.get('success_within_hold', False) for r in rs)
        obj_rms, obj_max = [], []
        for r in rs:
            errs = list((r.get('object_position_error_m') or {}).values()) + \
                list((r.get('articulation_root_position_error_m') or {}).values())
            errs = [e for e in errs if e]
            if errs:
                obj_rms.append(max(e['rms'] for e in errs))
                obj_max.append(max(e['max'] for e in errs))
        palm = [r.get('palm_xyz_error_m', r.get('right_palm_xyz_error_m')) for r in rs]
        palm = [p['rms'] for p in palm if p]
        med = lambda v: f'{1000 * np.median(v):.1f}' if v else '-'
        print(f'| {task} | {s}/{n} ({100 * s / n:.0f}%) | {h}/{n} ({100 * h / n:.0f}%) | {med(obj_rms)} | '
              f'{(1000 * max(obj_max)) if obj_max else float("nan"):.0f} | {med(palm)} |')
    for r in sorted(rows.values(), key=lambda r: (r['task'], r['episode'])):
        print(json.dumps(dict(ep=r['episode'], task=r['task'], success=r['native_success'], first=r['first_native_success_step'],
                              n=r['recorded_length'], hold=r.get('hold_steps_to_success'),
                              obj={k.rsplit('/', 1)[-1]: v and round(1000 * v['rms'], 1) for k, v in r['object_position_error_m'].items()},
                              root={k.rsplit('/', 1)[-1]: v and round(1000 * v['rms'], 1) for k, v in (r.get('articulation_root_position_error_m') or {}).items()},
                              dof={k.rsplit(':', 1)[-1]: v and round(v['rms'], 3) for k, v in r['articulation_dof_error'].items()})))


if __name__ == '__main__':
    main()
