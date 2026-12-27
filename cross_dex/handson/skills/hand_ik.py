"""Fingertip FK / IK of a hand in the palm frame with numpy only (chains exported by scripted/export_hand_chain.py)."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R


class HandChain:
    def __init__(self, path):
        d = json.loads(Path(path).read_text())
        self.lo, self.hi = np.array(d['lo']), np.array(d['hi'])
        self.fingers = []
        for f in d['fingers']:
            ch = []
            for b in f['chain']:
                j = b['joint']
                ch.append((np.array(b['pos']), R.from_quat(np.array(b['quat'])[[1, 2, 3, 0]]).as_matrix(),
                           None if j is None else (j['idx'], np.array(j['axis']) / np.linalg.norm(j['axis']), np.array(j['pos']))))
            self.fingers.append((ch, np.array(f['tip'])))

    def tip(self, i, q):
        """Fingertip i (0 thumb .. 4 little) in the palm frame."""
        ch, t = self.fingers[i]
        M, p = np.eye(3), np.zeros(3)
        for pos, rot, j in ch:
            p = p + M @ pos
            M = M @ rot
            if j is not None:
                Q = R.from_rotvec(q[j[0]] * j[1]).as_matrix()
                p = p + M @ (j[2] - Q @ j[2])
                M = M @ Q
        return p + M @ t

    def tips(self, q):
        return np.array([self.tip(i, q) for i in range(5)])

    def solve(self, targets, q0, w_q=0.004, qlim=None, q_ref=None, w_ref=None):
        """Joints whose tips reach targets {finger: xyz in the palm frame}, close to q0 (w_q m per rad); joints of the
        other fingers stay at q0. qlim {joint: [lo, hi]} narrows joint ranges (e.g. no sideways splay); q_ref {finger:
        4 joint values} replaces q0 as the start and prior of that finger (weight w_ref, default w_q)."""
        lo, hi = self.lo.copy(), self.hi.copy()
        for j, (a, b) in (qlim or {}).items():
            lo[int(j)], hi[int(j)] = max(lo[int(j)], a), min(hi[int(j)], b)
        q = np.clip(np.asarray(q0, float), lo, hi)
        for i, t in targets.items():
            s = slice(4 * i, 4 * i + 4)
            ref = q[s].copy()
            wq = w_q
            rf = (q_ref or {}).get(i, (q_ref or {}).get(str(i)))
            if rf is not None:
                ref, wq = np.clip(np.asarray(rf, float), lo[s], hi[s]), (w_q if w_ref is None else w_ref)

            def res(x):
                qq = q.copy(); qq[s] = x
                return np.r_[self.tip(i, qq) - t, wq * (x - ref)]
            q[s] = least_squares(res, np.clip(ref, lo[s] + 1e-4, hi[s] - 1e-4), bounds=(lo[s], hi[s]), x_scale=0.3).x
        return q
