"""Poses as (xyz, scipy Rotation). Source: evodex skills/demo_params.py, skills/t50_skill.py."""
import numpy as np
from scipy.spatial.transform import Rotation as R


def W2R(w):
    """Rotation of a wxyz pose7."""
    return R.from_quat(np.asarray(w)[[4, 5, 6, 3]])


def T7(w):
    return np.asarray(w[:3], float), W2R(w)


def T7w(p):
    """pose6 (xyz, rotvec) -> pose."""
    p = np.asarray(p, float)
    return p[:3], R.from_rotvec(p[3:6])


def mul(A, B):
    return A[0] + A[1].apply(B[0]), A[1] * B[1]


def inv(A):
    return A[1].inv().apply(-A[0]), A[1].inv()


def to7(T):
    return np.r_[T[0], T[1].as_quat()[[3, 0, 1, 2]]]


def row(T, q):
    """right half of an EEF52 command: palm xyz, rotvec, 20 finger targets."""
    return np.r_[T[0], T[1].as_rotvec(), q]


def ease(u):
    v = min(max(u, 0.0), 1.0)
    return v * v * (3 - 2 * v)


def table_pose(O, t):
    """Object pose after moving by (dx, dy) and turning by yaw (world) on the table, kept flat."""
    return O[0] + np.array([t[0], t[1], 0]), R.from_euler('z', t[2]) * O[1]
