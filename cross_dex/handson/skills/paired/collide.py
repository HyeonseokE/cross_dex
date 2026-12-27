"""Fingers through each other, through the palm, the other hand or an arm. Neither PhysX (the benchmark's setting, not changed) nor the planning MuJoCo
collides a robot with itself, so plans and recordings are checked here. Same collision shapes as the simulators (one convex hull per link).

  C = hand_collision('sharpa')                  one per process, any task
  d, pair = C.distance(q)                       (T,15) m, negative = overlap: the 10 finger pairs, then every finger with the palm; C.pairs names them
  c, g = C.cost(q, margin=.001)                 0 when every pair is margin apart, else sum of ((margin - d) / 1 mm)^2, and its gradient over the 20 joints
  r = C.residual(q, margin=.001)                (15,) (margin - d) / 1 mm, clipped at 0: for least-squares IK (contact_ik extra=)
  d, k = C.way(q0, q1, n=8)                     smallest distance on the straight joint way from q0 to q1, and where (0..1)
  Both().measure(...)                           two arms and hands of a recording: hand-hand and finger-arm distances as well
Overlaps that the shapes already have in the flat open hand (one hull per link fills hollows) are measured per hand and link pair and taken off (offsets());
links 1 and 2 are not checked against the palm, they turn inside its hull."""
import itertools
import os
from pathlib import Path

import mujoco
import numpy as np

from .hand import joint_names

MJCF = Path(os.environ.get('HANDSON_MJCF', '/workspace/datasets/handson/paired/t50/mjcf'))
F = ('thumb', 'index', 'middle', 'ring', 'pinky')
PAIRS = list(itertools.combinations(range(5), 2)) + [(f, 5) for f in range(5)]       # 5 = palm
NAMES = [f'{F[a]}-{F[b]}' if b < 5 else f'{F[a]}-palm' for a, b in PAIRS]
FAR = .03


def _spec(hand, side):
    s = mujoco.MjSpec.from_file(str([f for f in sorted(MJCF.glob(f'rokae_{hand}_{side}_isaac_*.xml')) if 'scene' not in f.name and 'newton' not in f.name][0]))
    for a in list(s.actuators) + list(s.sensors) + list(s.keys):
        s.delete(a)
    for m in s.meshes:
        m.maxhullvert = 96
    return s


def _open(hand):
    """flat open hand, thumb out to the side: whatever overlaps here comes from the shapes, not from the posture"""
    q = np.zeros(20)
    if hand == 'wuji1':
        q[0] = .06                      # its lower limit
    return q


class _Model:
    def __init__(self, M, sides, prefix):
        self.M, self.D, self.ft = M, mujoco.MjData(M), np.zeros(6)
        n = lambda i: M.body(i).name  # noqa: E731
        col = [g for g in range(M.ngeom) if M.geom_contype[g] or M.geom_conaffinity[g]]
        self.L, self.palm, self.QH, self.VH, self.arm, self.QA = {}, {}, {}, {}, {}, {}
        for hand, s in sides:
            p = prefix[s]
            self.L[s] = [[[g for g in col if n(M.geom_bodyid[g]) == f'{p}{s}_finger{f}_link{k}'] for k in (1, 2, 3, 4)] for f in range(1, 6)]
            self.palm[s] = [g for g in col if n(M.geom_bodyid[g]) == f'{p}{s}_palm_link' or n(M.geom_bodyid[g]).endswith('_wrist_link') and n(M.geom_bodyid[g]).startswith(p + s[0])]
            j = [M.joint(p + x).id for x in joint_names(hand, s)]
            self.QH[s], self.VH[s] = M.jnt_qposadr[j], M.jnt_dofadr[j]
            a = [M.joint(f'{p}joint{k}_{s}') for k in range(1, 8)]
            self.QA[s] = [int(x.qposadr[0]) for x in a]
            self.arm[s] = [g for g in col if any(M.geom_bodyid[g] == M.jnt_bodyid[x.id] for x in a[1:6])]
        self.rad, self.cen = M.geom_rbound, None

    def gap(self, g, h, far=FAR):
        """signed distance of two shapes (far: not nearer than that)"""
        D = self.D
        if np.linalg.norm(D.geom_xpos[g] - D.geom_xpos[h]) > self.rad[g] + self.rad[h] + far:
            return far
        return mujoco.mj_geomDistance(self.M, D, g, h, far, self.ft)


class HandCollision(_Model):
    def __init__(self, hand, side='right'):
        super().__init__(_spec(hand, side).compile(), [(hand, side)], {side: ''})
        self.hand, self.side, self.pairs = hand, side, NAMES
        L, P = self.L[side], self.palm[side]
        self.G = []                     # per pair: [(shape, shape, link a, link b)]
        for a, b in PAIRS:
            B = [(3, h) for h in P] if b == 5 else [(k, h) for k in range(4) for h in L[b][k]]
            self.G.append([(g, h, ka, kb) for ka in range(4) for g in L[a][ka] for kb, h in B if not (b == 5 and ka < 2)])      # links 1, 2 turn inside the hull of the palm
        self.off = [np.zeros(len(x)) for x in self.G]
        self._pose(_open(hand))
        for i, x in enumerate(self.G):
            self.off[i] = np.array([min(0., self.gap(g, h)) for g, h, _a, _b in x])

    def offsets(self):
        """{(pair, link, link): mm of overlap of the healthy postures}"""
        return {(NAMES[i], a + 1, b + 1): round(-1e3 * float(o), 1) for i, x in enumerate(self.G) for (g, h, a, b), o in zip(x, self.off[i]) if o < -1e-4}

    def _pose(self, q):
        self.D.qpos[self.QH[self.side]] = q
        mujoco.mj_kinematics(self.M, self.D)

    def _one(self, q, grad=False):
        self._pose(q)
        d, J = np.full(15, FAR), np.zeros((15, 20))
        if grad:
            mujoco.mj_comPos(self.M, self.D)
        for i, x in enumerate(self.G):
            for (g, h, _a, _b), o in zip(x, self.off[i]):
                v = self.gap(g, h) - o
                if v < d[i]:
                    d[i] = v
                    if grad and v < FAR:
                        J[i] = self._jac(g, h, v + o)
        return (d, J) if grad else d

    def _jac(self, g, h, raw):
        a, b = self.ft[:3].copy(), self.ft[3:].copy()
        n = b - a
        if np.linalg.norm(n) < 1e-9:
            return np.zeros(20)
        n = n / np.linalg.norm(n) * (1 if raw >= 0 else -1)           # from g to h: moving h along n opens the gap
        ja, jb = np.zeros((3, self.M.nv)), np.zeros((3, self.M.nv))
        mujoco.mj_jac(self.M, self.D, ja, None, a, self.M.geom_bodyid[g])
        mujoco.mj_jac(self.M, self.D, jb, None, b, self.M.geom_bodyid[h])
        return (n @ (jb - ja))[self.VH[self.side]]

    def distance(self, q):
        q = np.asarray(q, float)
        d = np.array([self._one(x) for x in np.atleast_2d(q)])
        return d if q.ndim == 2 else d[0]

    def residual(self, q, margin=.001):
        return np.maximum(margin - self._one(np.asarray(q, float)), 0) / .001

    def cost(self, q, margin=.001):
        d, J = self._one(np.asarray(q, float), True)
        r = np.maximum(margin - d, 0) / .001
        return float(r @ r), -2 * (r / .001) @ J

    def way(self, q0, q1, n=8):
        u = np.linspace(0, 1, n)
        d = np.array([self._one((1 - x) * np.asarray(q0, float) + x * np.asarray(q1, float)).min() for x in u])
        return float(d.min()), float(u[d.argmin()])


_H = {}


def hand_collision(hand, side='right'):
    if (hand, side) not in _H:
        _H[hand, side] = HandCollision(hand, side)
    return _H[hand, side]


class Both(_Model):
    """right and left robot of a recording in one model (joint angles and base poses as recorded)"""

    def __init__(self, hand):
        s, l = _spec(hand, 'right'), _spec(hand, 'left')
        s.worldbody.add_frame().attach_body(l.body('base_left'), 'L_', '')
        super().__init__(s.compile(), [(hand, 'right'), (hand, 'left')], dict(right='', left='L_'))
        self.base = dict(right=self.M.body('base_right').id, left=self.M.body('L_base_left').id)

    def measure(self, arm, q, root):
        """arm, q, root: {side: (7,), (20,), pose7 wxyz} -> (hand-hand distance, what), (finger-arm distance, what); m"""
        M, D = self.M, self.D
        for s in ('right', 'left'):
            M.body_pos[self.base[s]], M.body_quat[self.base[s]] = root[s][:3], root[s][3:7]
            D.qpos[self.QA[s]], D.qpos[self.QH[s]] = arm[s], q[s]
        mujoco.mj_kinematics(M, D)
        S = {s: [(f'{s} {F[f]}{k + 1}', g) for f in range(5) for k in range(4) for g in self.L[s][f][k]] + [(f'{s} palm', g) for g in self.palm[s]] for s in ('right', 'left')}
        near = lambda A, B: min(((self.gap(g, h), f'{a} - {b}') for a, g in A for b, h in B), default=(FAR, ''))  # noqa: E731
        arms = [(f'{s} arm', g) for s in ('right', 'left') for g in self.arm[s]]
        return near(S['right'], S['left']), min((near([x for x in S[s] if 'palm' not in x[0]], arms) for s in ('right', 'left')))
