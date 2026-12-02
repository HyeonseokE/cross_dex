"""How many distinct source demos per DexJoCo-X cell? (2026-12-01)  python dexjoco_source_count.py <training_v1>
Per cell: distinct finger command sequences (exact, after removing consecutive repeats), and whether the TCP path is the
scene_000 path shifted by a constant (scene expansion = rigid transform of one demo)."""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
TASKS = ['hammer_nail', 'pick_bucket', 'single_hand_hanoi', 'bimanual_microwave_cook', 'bimanual_photograph', 'bimanual_unlock_ipad']
out = {}
for t in TASKS:
    m = json.load(open(D / 'bundle/manifests' / f'{t}.json'))
    for h in sorted({r['hand'] for r in m}):
        rows = sorted([r for r in m if r['hand'] == h], key=lambda r: r['scene_id'])
        keys, lens, shift_res = set(), [], []
        ref = None
        for r in rows:
            z = np.load(D / 'bundle' / r['tensor'])
            a, am = z['action'], z['action_mask']
            f = np.concatenate([a[:, arm, 6:][:, am[0, arm, 6:]] for arm in range(2)], 1)
            keep = np.r_[True, np.any(np.abs(np.diff(f, axis=0)) > 1e-9, axis=1)]
            keys.add(np.round(f[keep], 6).tobytes())
            lens.append(len(a))
            p = z['state'][:, 0, :3]
            if ref is None:
                ref = p
            else:
                n = min(len(p), len(ref))
                d = p[:n] - ref[:n]
                shift_res.append(float(np.linalg.norm(d - d.mean(0), axis=1).mean()))
        out[f'{t}/{h}'] = dict(distinct_finger_sequences=len(keys), steps_distinct=len(set(lens)),
                               tcp_path_minus_constant_shift_vs_scene000_m=float(np.median(shift_res)))
        print(t, h, out[f'{t}/{h}'], flush=True)
print(json.dumps(out))
