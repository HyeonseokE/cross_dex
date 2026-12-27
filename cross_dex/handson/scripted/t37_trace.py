"""Per-step trace of one t37_aspire rollout (every N steps): right/left palm tracking error (command vs measured),
brush rise / yaw change, palm-in-brush vs the episode start, forces, band progress. Usage: t37_trace.py <ep dir> [N]"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

d = Path(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
z = np.load(d / 'rollout.npz'); s = json.loads((d / 'summary.json').read_text())
log = s['log']
a, pr, pl, br = z['action'], z['palm_r'], z['palm_l'], z['brush']


def T(p):
    m = np.eye(4); m[:3, :3] = R.from_quat(np.asarray(p, float)[[4, 5, 6, 3]]).as_matrix(); m[:3, 3] = p[:3]; return m


def yaw(p):
    return math.degrees(R.from_quat(np.asarray(p, float)[[4, 5, 6, 3]]).as_euler('zyx')[0])


B0 = T(br[0])
for k in range(0, len(a), N):
    st = [e[2] for e in log if e[0] <= k + 1 and e[1] == 'right']
    rot_err = math.degrees((R.from_rotvec(a[k, 3:6]) * R.from_quat(np.asarray(pr[k], float)[[4, 5, 6, 3]]).inv()).magnitude())
    pib = np.linalg.inv(T(br[k])) @ T(pr[k])
    print(f"{k:4d} {(st[-1] if st else '')[:12]:12s} eR={np.linalg.norm(a[k, :3] - pr[k, :3]):.3f}/{rot_err:3.0f} "
          f"eL={np.linalg.norm(a[k, 26:29] - pl[k, :3]):.3f} brz={br[k, 2] - br[0, 2]:+.3f} bryaw={yaw(br[k]) - yaw(br[0]):+5.0f} "
          f"pib={np.round(pib[:3, 3], 3)} fR={z['f_r'][k]:5.1f} fL={z['f_l'][k]:5.1f} fS={z['f_scrub'][k]:4.1f} prog={z['progress'][k]} safe={int(z['safe'][k])} gerr={(z['gerr'][k] if 'gerr' in z.files else -1):.3f} tips={z['gtips'][k] if 'gtips' in z.files else -1}")
