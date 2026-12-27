"""Closed loop on the OBJECT pose while it is in the hand. Source: evodex skills/t50_skill.py Skill.follow / bottle / act."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R, RotationSpline, Slerp

from .se3 import ease, mul


class ObjectFollower:
    """palm command = object goal @ measured in-hand pose. Only small slips are followed (a lost object must not drag the
    hand away); correct() integrates the arm's steady tracking error away."""

    def __init__(self, max_slip=(.025, .6), max_corr=(.03, .25)):
        self.rel = self.r0 = None
        self.ms, self.mc = max_slip, max_corr
        self.bi, self.br = np.zeros(3), np.zeros(3)

    def update(self, rel, g=.2):
        """rel: measured palm in the object frame; g: low-pass gain"""
        if self.rel is None:
            self.r0 = self.rel = rel
            return rel
        d, a = rel[0] - self.r0[0], (self.r0[1].inv() * rel[1]).as_rotvec()
        n, m = np.linalg.norm(d), np.linalg.norm(a)
        t = (self.r0[0] + d * min(1, self.ms[0] / (n + 1e-9)), self.r0[1] * R.from_rotvec(a * min(1, self.ms[1] / (m + 1e-9))))
        self.rel = (self.rel[0] * (1 - g) + t[0] * g, Slerp([0, 1], R.concatenate([self.rel[1], t[1]]))(g))
        return self.rel

    def palm(self, obj_goal):
        return mul(obj_goal, self.rel)

    def correct(self, T, W_, gain=.08):
        """T: wanted palm, W_: measured palm -> command"""
        self.bi = np.clip(self.bi + gain * (T[0] - W_[0]), -self.mc[0], self.mc[0])
        self.br = self.br + gain * (T[1] * W_[1].inv()).as_rotvec()
        self.br *= min(1, self.mc[1] / (np.linalg.norm(self.br) + 1e-9))
        return T[0] + self.bi, R.from_rotvec(self.br) * T[1]


class ViaPath:
    """object path start -> way-points -> goal (cubic / rotation spline, clamped); arrives at u = end, then holds"""

    def __init__(self, poses, end=.88):
        X = np.linspace(0, 1, len(poses))
        self.end = end
        self.cs = CubicSpline(X, np.array([p[0] for p in poses]), bc_type='clamped')
        self.rs = RotationSpline(X, R.concatenate([p[1] for p in poses]))

    def __call__(self, u):
        v = min(1, u / self.end)
        v = .5 * v + .5 * ease(v)
        return self.cs(v), self.rs(v)


class StageClock:
    """named stages with a number of control steps each; k is the skill's own clock (holding = not advancing it)"""

    def __init__(self, N):
        self.N, self.names = N, list(N)
        self.b = np.cumsum([0] + [N[n] for n in self.names])

    def __call__(self, k):
        i = min(int(np.searchsorted(self.b, k, side='right') - 1), len(self.names) - 1)
        return self.names[i], (k - self.b[i] + 1) / self.N[self.names[i]]

    @property
    def total(self):
        return int(self.b[-1])


def between(A, B, u):
    """straight line + slerp"""
    return A[0] + (B[0] - A[0]) * u, Slerp([0, 1], R.concatenate([A[1], B[1]]))(u)
