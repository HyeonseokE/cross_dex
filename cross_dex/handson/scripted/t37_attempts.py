"""Right-hand grasp attempts per Wuji1 t37 author episode (rt_ref npz): closure onsets (upward crossings of 0.55 x max)
before the brush lift; brush yaw before the last onset; palm in the brush-start frame at the last onset.
Usage: python t37_attempts.py <rt_ref/t37/<hand>> <out.json>"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R


def T(p):
    m = np.eye(4); m[:3, :3] = R.from_quat(np.asarray(p, float)[[4, 5, 6, 3]]).as_matrix(); m[:3, 3] = p[:3]; return m


out = {}
for f in sorted(Path(sys.argv[1]).glob('e*.npz')):
    z = np.load(f)
    c = z['right_closure']; br = z['right_tool']
    up = br[:, 2] > br[0, 2] + 0.02
    lift = int(np.argmax(up)) if up.any() else len(c) - 1
    thr = 0.55 * c.max()
    on = [t for t in range(1, lift + 1) if c[t] >= thr > c[t - 1]]
    yaw = np.degrees(np.unwrap([math.atan2(T(b)[1, 0], T(b)[0, 0]) for b in br]))
    last = on[-1] if on else lift
    out[f.stem] = dict(lift=lift, onsets=on, attempts=len(on), yaw_before_last=round(float(yaw[last] - yaw[0]), 1),
                       yaw_at_lift=round(float(yaw[lift] - yaw[0]), 1))
Path(sys.argv[2]).write_text(json.dumps(out, indent=0))
att = [v['attempts'] for v in out.values()]
one = [k for k, v in out.items() if v['attempts'] == 1 and abs(v['yaw_before_last']) < 10]
print('attempts hist', {a: att.count(a) for a in sorted(set(att))}, 'clean single attempt', len(one))
print('yaw_at_lift median', np.median([v['yaw_at_lift'] for v in out.values()]))
