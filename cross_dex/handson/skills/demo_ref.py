"""Hand-agnostic demo-reference helpers (author demos as references for a scripted skill).

- heading of an object axis on the table and the nearest-heading demo episode
- method selection by heading bin: a list of [lo, hi, overrides] in the params (same structure for every hand,
  per-hand differences only in the override values)
- demo paths re-expressed for our layout: an approach path in the object's initial frame, and an object carry
  path in a target frame (e.g. a plant), so the end pose of the carry is the demo's end pose relative to the target

Pure numpy; no env access. Used by cross_dex/handson/scripted/t50_skill.py (v63-v84).
"""
import math

import numpy as np


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def heading_deg(T, axis=2):
    """Heading (deg) of the object's `axis` column projected on the world xy plane."""
    f = np.asarray(T)[:3, axis]
    return math.degrees(math.atan2(f[1], f[0]))


def select_bin(params, heading, key='heading_bins'):
    """Return params merged with the overrides of the first bin [lo, hi) containing heading (else params)."""
    for lo, hi, ov in params.get(key) or []:
        if lo <= heading < hi:
            return dict(params, **ov, _bin=[lo, hi])
    return params


def nearest_episode(eps, heading, exclude=(), accept=None):
    """eps: list of dicts with 'ep' and 'yaw' (deg). Returns (heading distance, episode dict) of the episode with the
    nearest heading among those not in exclude and with accept(e) true; None if there is none."""
    ex = set(exclude)
    best = None
    for e in eps:
        if e['ep'] in ex or (accept is not None and not accept(e)):
            continue
        d = abs(wrap180(e['yaw'] - heading))
        if best is None or d < best[0]:
            best = (d, e)
    return best


def rot_angle_deg(Ra, Rb):
    return math.degrees(math.acos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


def path_in_frame(poses_T, frame0_T):
    """Demo world poses (4x4) -> the same poses relative to a demo frame (e.g. the object's initial pose)."""
    inv = np.linalg.inv(frame0_T)
    return [inv @ P for P in poses_T]


def path_to_world(rel_T, frame_T, tail_T=None):
    """Relative poses -> world poses in our frame; tail_T (e.g. palm-in-object grasp) is right-multiplied."""
    out = [frame_T @ P for P in rel_T]
    return out if tail_T is None else [P @ tail_T for P in out]
