"""Front face of the spray trigger in the bottle frame (metres; measured on the collision shape at 0, .15, .3, .45 rad) and the way of the pressing finger."""
import numpy as np

HINGE_Y, FRONT_Z, X = .088, .069, -.001         # the lever spans x -4.5..12 mm; every demo touches it near its palm-side edge
Y0, Y_MIN, Y_MAX = .028, -.005, .045          # place on the lever: planned, and what the controller may use when the bottle has slipped
HOVER = .005
Y_DUO, UPPER_DZ = .058, .006             # second finger near the hinge; the front face lies this much lower there


def front(y, theta):
    return np.array([X, y, FRONT_Z - (HINGE_Y - y) * np.sin(theta)])


def pull_start(trig):
    """first frame of the last squeeze"""
    k = int(np.argmax(trig > .3)) if (trig > .3).any() else len(trig) - 1
    while k > 0 and trig[k - 1] < trig[k] and trig[k] > .05:
        k -= 1
    return k


def path(trig, y=Y0):
    """(T,3) point the finger surface goes to, (T,) its distance to the lever: waits HOVER in front of it, closes in over 5 frames, then moves with it"""
    k, T = pull_start(trig), len(trig)
    h = np.interp(np.arange(T), [k - 5, k], [HOVER, 0.])
    th = np.where(np.arange(T) < k, 0., trig)
    return np.array([front(y, a) for a in th]) + np.c_[np.zeros((T, 2)), h], np.where(np.arange(T) < k, h, -.0015)
