"""Export the finger chains of a robot hand (MuJoCo xml) to JSON for skills/hand_ik.py (numpy FK, no mujoco on the servers).
Usage: python export_hand_chain.py <hand> <out.json>   (right hand; EEF52 hand20 order, palm frame)"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'retarget_skill'))
from handfk import HandFK  # noqa: E402

hand, out = sys.argv[1], Path(sys.argv[2])
k = HandFK(hand, 'right')
m = k.m
fingers = []
for f in range(1, 6):
    chain, b = [], k.bodies[(f, 4)]
    while b != k.palm:
        js = [j for j in range(m.njnt) if m.jnt_bodyid[j] == b]
        assert len(js) <= 1
        chain.append(dict(pos=m.body_pos[b].tolist(), quat=m.body_quat[b].tolist(),
                          joint=None if not js else dict(name=m.joint(js[0]).name, idx=k.names.index(m.joint(js[0]).name),
                                                         axis=m.jnt_axis[js[0]].tolist(), pos=m.jnt_pos[js[0]].tolist())))
        b = m.body_parentid[b]
    fingers.append(dict(chain=chain[::-1], tip=k.tip_local[f].tolist()))
out.write_text(json.dumps(dict(hand=hand, lo=k.lo.tolist(), hi=k.hi.tolist(), names=k.names, fingers=fingers)))

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cross_dex.handson.skills.hand_ik import HandChain  # noqa: E402
from handfk import tips  # noqa: E402
h = HandChain(out)
rng = np.random.default_rng(0)
print('max tip error (m)', max(np.abs(h.tips(q) - tips(k.points(q))).max() for q in rng.uniform(k.lo, k.hi, (50, 20))))
