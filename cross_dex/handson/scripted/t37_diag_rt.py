"""Stage reach of t37 rollouts from logged object poses (CPU): brush lift, bristle-on-bottle bands (official geometry:
bristle point brush-local (-0.088,0,0), radial error |r-0.0347| <= 0.035, band centres z 0.060/0.125/0.190 +-0.035 in
the bottle frame), bottle displacement, palm tracking. Usage: python t37_diag_rt.py <run dir> [<run dir> ...]"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

BRISTLE = np.array([-0.088, 0.0, 0.0])
BANDS = (0.060, 0.125, 0.190)


def T(p):
    m = np.eye(4); m[:3, :3] = R.from_quat(np.asarray(p)[[4, 5, 6, 3]]).as_matrix(); m[:3, 3] = p[:3]; return m


def stages(bottle, brush):
    lift = brush[:, 2] - brush[0, 2]
    bands, rmin = [False] * 3, 9.0
    for b, r in zip(bottle, brush):
        B, Br = T(b), T(r)
        p = (np.linalg.inv(B) @ Br @ np.r_[BRISTLE, 1])[:3]
        rr = float(np.hypot(p[0], p[1])); err = abs(rr - 0.0347)
        rmin = min(rmin, err)
        if err <= 0.035:
            for i, c in enumerate(BANDS):
                if abs(p[2] - c) <= 0.035:
                    bands[i] = True
    disp = float(np.linalg.norm(bottle[:, :2] - bottle[0, :2], axis=1).max())
    return dict(lift=round(float(lift.max()), 3), bands=''.join('LMH'[i] if v else '-' for i, v in enumerate(bands)),
                rerr_min=round(rmin, 3), bottle_disp=round(disp, 3))


def main():
    for run in map(Path, sys.argv[1:]):
        for line in (run / 'results.jsonl').read_text().splitlines():
            r = json.loads(line)
            d = next(run.glob(f"{r['episode']}_s*"), None)
            if d is None or not (d / 'rollout.npz').exists():
                print(run.name, r['episode'], r.get('failure')); continue
            z = np.load(d / 'rollout.npz')
            names = [str(n) for n in z['body_names']]
            bi = next(i for i, n in enumerate(names) if n.endswith('Bottle'))
            ri = next(i for i, n in enumerate(names) if n.endswith('Brush'))
            s = stages(z['bodies'][:, bi], z['bodies'][:, ri])
            print(run.name, r['episode'], 'OK' if r['success'] else 'FAIL', r.get('first_success_step'), r.get('failure'),
                  r.get('last_phase'), json.dumps(s), r.get('wall_s'))


if __name__ == '__main__':
    main()
