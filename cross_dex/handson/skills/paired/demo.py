"""Skill parameters from one author demo (no joint trajectory is used). Source: evodex skills/demo_params.py, imag/human50.py.

demo dict (load_demo): id, arm (T,7), hand (T,20), palm (T,7 wxyz), obj (T,7), trig (T), cmd (T,26), table (T,7), others {name: (T,7)}."""
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from .se3 import T7, inv, mul

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / 'handson' / 'scripts' / 'physx_wuji1'))


def yaw_y(q):
    """heading of the body's +y axis"""
    m = q.as_matrix()
    return np.arctan2(m[1, 1], m[0, 1])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def load_demo(states, ep, obj=('art', 0), others=None, table='table/table', parquet=None, side='right'):
    """ep: 'e009100'. obj / others values: ('art', index) or ('body', name suffix)."""
    from states import read_episode
    m, st = read_episode(str(states), ep)
    i, N = m['robot_sides'].index(side), m['robot_joint_names'][side]
    rb = m['rigid_body_names']

    def get(ref):
        if ref[0] == 'art':
            return st['physx_task_articulation_root_state'][:, ref[1], :7]
        return st['physx_task_rigid_body_state'][:, [k for k, n in enumerate(rb) if n.endswith(ref[1])][0], :7]
    q = st['physx_robot_joint_position'][:, i]
    d = dict(id=int(ep[1:]), arm=q[:, [N.index(f'joint{k}_{side}') for k in range(1, 8)]],
             hand=q[:, [N.index(f'{side}_finger{f}_joint{k}') for f in range(1, 6) for k in range(1, 5)]],
             palm=st['physx_tcp_state'][:, i, :7], obj=get(obj), table=get(('body', table)),
             others={k: get(v) for k, v in (others or {}).items()})
    if st.get('physx_task_articulation_dof_position') is not None and st['physx_task_articulation_dof_position'].size:
        d['trig'] = st['physx_task_articulation_dof_position'][:, 0, 0]
    if parquet:
        import pyarrow.parquet as pq
        A = np.array(pq.read_table(Path(parquet) / f'episode_{ep[1:]}.parquet', columns=['action'])['action'].to_pylist())
        d['cmd'] = A[:, :26] if side == 'right' else A[:, 26:52]
    return d


def touch(sim, h, i, dmax=.006, part='trigger'):
    """Closest points between every hand link and the object at frame i (sim: ArmHandSim with the author's hand).
    -> {(finger 1-5 | 0 palm, link, 'body' | part): (gap m, point, outward normal)} in the object frame."""
    M, D = sim.M, sim.D
    sim.set(h['arm'][i], h['hand'][i], h['obj'][i], {k: v[i] for k, v in h['others'].items()}, h['table'][i][2],
            h['trig'][i] / sim.task.aux_scale if 'trig' in h else 0.)
    O, out, ft = T7(h['obj'][i]), {}, np.zeros(6)
    ob = [g for g in range(M.ngeom) if M.geom_bodyid[g] in sim.OBJ and (M.geom_contype[g] or M.geom_conaffinity[g])]
    for g in range(M.ngeom):
        b = M.geom_bodyid[g]
        if not (M.geom_contype[g] or M.geom_conaffinity[g]) or not (b in sim.FB or b == sim.PALM):
            continue
        for o in ob:
            d = mujoco.mj_geomDistance(M, D, g, o, .03, ft)
            if d < dmax:
                f = sim.FB.get(b, 0)
                k = (f, int(M.body(b).name[-1]) if f else 0, part if M.geom_bodyid[o] == sim.TR else 'body')
                v = (ft[3:] - ft[:3]) * (1 if d >= 0 else -1)
                v = v / (np.linalg.norm(v) + 1e-9)
                p = O[1].inv().apply(ft[3:] - O[0])
                if k not in out or d < out[k][0]:
                    out[k] = (float(d), p, O[1].inv().apply(-v))
    return out


def rel_palm(h):
    """palm pose in the object frame, every frame"""
    return [mul(inv(T7(o)), T7(p)) for o, p in zip(h['obj'], h['palm'])]


def hold_contacts(sim, h, frames, min_frames=3):
    """median contact per link over the frames in which the object is held"""
    A = {}
    for i in frames:
        for k, v in touch(sim, h, i).items():
            A.setdefault(k, []).append(v)
    return {k: (float(np.median([v[0] for v in V])), np.median([v[1] for v in V], 0), np.mean([v[2] for v in V], 0))
            for k, V in A.items() if len(V) >= min_frames}


def last_lift(h, before, dz=.010):
    """first frame of the LAST lift before `before` (people often move or turn the object on the table first)"""
    z = h['obj'][:, 2] - h['obj'][0, 2]
    i = before
    while i > 0 and z[i] > dz:
        i -= 1
    return i + 1


def approach(rel, lift, dist=.08):
    """(unit direction in the object frame the palm comes from, rotation in deg during it, start frame)"""
    e, a = rel[lift][0], lift
    while a > 0 and np.linalg.norm(rel[a][0] - e) < dist:
        a -= 1
    ap = rel[a][0] - e
    return ap / np.linalg.norm(ap), np.degrees((rel[a][1].inv() * rel[lift][1]).magnitude()), a


def via_points(h, a, b, origin, fractions=(1 / 3, 2 / 3)):
    """object way-points between frames a and b, positions relative to `origin` (world axes)"""
    k = [int(round(a + (b - a) * f)) for f in fractions]
    return [(T7(h['obj'][i])[0] - origin, T7(h['obj'][i])[1]) for i in k]


def table_moves(sim, h, L, rel, turn_y=(-.10, -.02), turn_y0=-.055, yaw=yaw_y):
    """Moves on the table before the last lift L. turns: object turned with another hand pose and released (re-grasp);
    slide: object brought to a better place with the final grasp. Targets (dx, dy, yaw) in world, about the start pose.
    turn_y: allowed range of the turning grasp along the object's long axis (+y)."""
    s = h['obj']
    T, g = [T7(x) for x in s], []
    for i in range(1, L):
        if np.linalg.norm(s[i, :3] - s[i - 1, :3]) > 6e-4 or (T[i][1] * T[i - 1][1].inv()).magnitude() > .008:
            if g and i - g[-1][1] <= 6:
                g[-1][1] = i
            else:
                g.append([i, i])
    turns, last = [], 0
    for a, b in g:
        m = (a + b) // 2
        d = wrap(yaw(T[b][1]) - yaw(T[a - 1][1]))
        off = np.degrees((rel[m][1].inv() * rel[L][1]).magnitude())
        if off > 40 and abs(d) > np.radians(15):
            c = [v[1][1] for k, v in touch(sim, h, m).items() if v[0] < .003 and k[0]]
            turns.append(dict(frames=(a, b), palm=rel[m], target=(s[b, 0] - s[0, 0], s[b, 1] - s[0, 1], wrap(yaw(T[b][1]) - yaw(T[0][1]))),
                              y=float(np.clip(np.mean(c), *turn_y)) if c else turn_y0))
            last = b
    e = max(L - 1, last)
    dy, dx = wrap(yaw(T[e][1]) - yaw(T[last][1])), s[e, :2] - s[last, :2]
    slide = (s[e, 0] - s[0, 0], s[e, 1] - s[0, 1], wrap(yaw(T[e][1]) - yaw(T[0][1]))) \
        if abs(dy) > np.radians(25) or np.linalg.norm(dx) > .08 else None
    return dict(turns=turns, slide=slide)


def palm_way(h, a, b, n=5):
    """n palm poses (world) of the author between frames a and b"""
    return [T7(h['palm'][int(round(i))]) for i in np.linspace(a, b, n)]
