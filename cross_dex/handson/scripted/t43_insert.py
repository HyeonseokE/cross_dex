"""Ring-insertion grasp for t43 (CPU, mujoco FK): palm pose in the scissors frame F + hand joints such that the thumb
tip sits inside the FIXED ring and the index tip inside the MOVING ring (author grasp: thumb in fixed ring, index in
moving ring), with the palm orientation and finger shape kept close to the author's (retargeted) grasp.

Variables: palm position (3) + rotation correction (rotvec, 3) w.r.t. the author palm-in-F rotation, 20 hand joints.
Residuals: thumb/index tip -> ring centre lowered by `depth` (F frame, hinge at its reset value 0.68), middle tip near
the moving ring's outer side (author: middle touches the moving handle 60 %), other fingertips above the ring plane,
joint prior (retargeted author grasp), rotation prior. Writes palm-in-F (4x4) and joints for 'insert' (open hook)
and 'hook' (thumb/index flexed deeper) shapes.
Usage: python t43_insert.py --hand wuji2 --author author_t43_right_only_agg.json --retarget retarget_wuji2.json --out insert_wuji2.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t43_author import HandMesh, HINGE, FIXED_RING_C, MOVING_RING_C  # noqa: E402


def moving_ring_in_F(h=0.68):
    Rm = R.from_rotvec([0, 0, h]).as_matrix()
    return Rm @ (MOVING_RING_C - HINGE) + HINGE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True)
    ap.add_argument('--author', default=None)
    ap.add_argument('--retarget', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--depth', type=float, default=0.004)
    ap.add_argument('--open_depth', type=float, default=0.0, help='extra index depth in the open shape (keeps it in the ring)')
    ap.add_argument('--w_rot', type=float, default=0.05)
    ap.add_argument('--w_q', type=float, default=0.02)
    ap.add_argument('--no_back', action='store_true', help='pip / dip / ip (and thumb mcp) not bent backwards: lower bound 0 '
                    '(the default solution has the thumb ip at -0.5 rad, which the author never shows)')
    ap.add_argument('--w_thumb', type=float, default=1.0, help='weight multiplier of the thumb prior (the paired / author thumb joints) in all shapes')
    ap.add_argument('--w_mid', type=float, default=0.0, help='weight of: tips not above the insertion depth half way from insert to pinch')
    ap.add_argument('--bound', action='append', default=[], help='j:lo:hi joint range override (author range, e.g. finger abduction)')
    ap.add_argument('--ref', default=None, help='per-episode reference rt_ref/<hand>/<ep> (no suffix): the author palm-in-F '
                    'and retargeted fingers at the frame where the author scissors start to rise replace the aggregate')
    ap.add_argument('--rise_m', type=float, default=0.005)
    ap.add_argument('--yaw_deg', type=float, default=0.0, help='prior palm pose rotated about the F z axis through the thumb-ring '
                    'centre (per-layout value: the smallest yaw at which the arm reaches the insertion pose, t43_reach.py)')
    a = ap.parse_args()
    mesh = HandMesh(a.hand, 'right')
    if a.ref:
        z = np.load(a.ref + '.npz')
        X = np.asarray(json.loads(Path(a.ref + '.json').read_text())['X']['right'])
        sz = z['right_tool'][:, 2]
        up = sz > sz[0] + a.rise_m
        g = int(np.argmax(up)) if up.any() else len(sz) - 1

        def T7(p):
            m = np.eye(4); m[:3, :3] = R.from_quat(np.asarray(p)[[4, 5, 6, 3]]).as_matrix(); m[:3, 3] = p[:3]; return m
        G0 = np.linalg.inv(T7(z['right_tool'][g])) @ T7(z['right_palm'][g]) @ X
        q0 = np.asarray(z['right_q2'][g])
    else:
        agg = json.loads(Path(a.author).read_text())
        rt = json.loads(Path(a.retarget).read_text())
        G0 = np.asarray(agg['right_palm_in_fixed_grasp']['T']) @ np.asarray(rt['X_palm_offset'])
        q0 = np.asarray(rt['keyframes']['q_grasp']['q'])
    if a.yaw_deg:
        Z = np.eye(4); Z[:3, :3] = R.from_euler('z', a.yaw_deg, degrees=True).as_matrix()
        Z[:3, 3] = FIXED_RING_C - Z[:3, :3] @ FIXED_RING_C
        G0 = Z @ G0
    lo = np.array([mesh.m.joint(n).range[0] for n in mesh.names])
    hi = np.array([mesh.m.joint(n).range[1] for n in mesh.names])
    tf = FIXED_RING_C + [0, 0, -a.depth]
    tm = moving_ring_in_F() + [0, 0, -a.depth]

    def tips(q):
        pts = mesh.points(q)
        return {p: v[np.argmax(np.linalg.norm(v, axis=1))] for p, v in pts.items() if p != 'palm'}, pts

    def pose(x):
        G = np.eye(4)
        G[:3, :3] = R.from_rotvec(x[3:6]).as_matrix() @ G0[:3, :3]
        G[:3, 3] = x[:3]
        return G

    d2 = a.depth + 0.002
    Rm = R.from_rotvec([0, 0, 0.6]).as_matrix()
    # shapes sharing one palm pose: insert (tips at ring centres, hinge 0.68), pinch (thumb presses the fixed ring's
    # inner bar, index the moving ring's inner bar at hinge 0: scissors closed and clamped), open (index presses the
    # moving ring's outer bar at hinge 0.6, thumb as in pinch)
    T_SHAPES = {
        'insert': {'f1': tf, 'f2': tm},
        'pinch': {'f1': np.array([0.006, -0.054, -d2]), 'f2': np.array([-0.008, -0.054, -d2])},
        'open': {'f1': np.array([0.006, -0.054, -d2]), 'f2': Rm @ (np.array([0.048, -0.054, -d2 - a.open_depth]) - HINGE) + HINGE},
    }
    W_SHAPE = {'insert': 3.0, 'pinch': 2.0, 'open': 1.5}
    names = list(T_SHAPES)

    def resid(x):
        G = pose(x)
        w = lambda v: G[:3, :3] @ v + G[:3, 3]
        r = [a.w_rot * x[3:6]]
        for k, nm in enumerate(names):
            q = x[6 + 20 * k: 26 + 20 * k]
            tp, pts = tips(q)
            r += [W_SHAPE[nm] * (w(tp[f]) - t) for f, t in T_SHAPES[nm].items()]
            for f in ('f3', 'f4', 'f5'):   # other fingertips above the ring plane (no table / handle collision)
                r.append([3.0 * max(0.0, 0.015 - w(tp[f])[2])])
            pz = (G[:3, :3] @ pts['palm'].T).T[:, 2] + G[2, 3]
            r.append([3.0 * max(0.0, 0.02 - pz.min())])
            prior = q0 if nm == 'insert' else x[6:26]   # pinch/open: stay near the insert shape except thumb/index
            wq = np.full(20, a.w_q); wq[:8] *= (1.0 if nm == 'insert' else 0.3)
            if a.w_thumb != 1.0:
                r.append(a.w_q * a.w_thumb * (q[:4] - q0[:4]))
            r.append(wq * (q - prior) if nm == 'insert' else np.r_[wq[:8] * 0.2 * (q[:8] - prior[:8]), 2.0 * (q[8:] - prior[8:])])
        if a.w_mid > 0:     # thumb / index tips stay in the rings half way from insert to pinch (joint-space blend)
            qm = 0.5 * (x[6:26] + x[26:46])
            tpm, _ = tips(qm)
            for f in ('f1', 'f2'):
                r.append([a.w_mid * max(0.0, w(tpm[f])[2] + a.depth)])
        return np.concatenate([np.atleast_1d(v) for v in r])

    lo_model = lo.copy()
    if a.no_back:
        lo = lo.copy(); lo[[2, 3, 6, 7, 10, 11, 14, 15, 18, 19]] = np.maximum(lo[[2, 3, 6, 7, 10, 11, 14, 15, 18, 19]], 0.0)
    for b in a.bound:      # explicit range of one joint (inside the model range; replaces the --no_back bound of that joint)
        j, l_, h_ = b.split(':'); lo = lo.copy(); hi = hi.copy(); lo[int(j)], hi[int(j)] = max(lo_model[int(j)], float(l_)), min(hi[int(j)], float(h_))
    q0c = np.clip(q0, lo, hi)
    x0 = np.r_[G0[:3, 3], np.zeros(3), q0c, q0c, q0c]
    lb = np.r_[G0[:3, 3] - 0.08, [-1.2] * 3, lo, lo, lo]
    ub = np.r_[G0[:3, 3] + 0.08, [1.2] * 3, hi, hi, hi]
    sol = least_squares(resid, x0, bounds=(lb, ub), x_scale=0.05)
    G = pose(sol.x)
    qs = {nm: sol.x[6 + 20 * k: 26 + 20 * k] for k, nm in enumerate(names)}
    w = lambda v: G[:3, :3] @ v + G[:3, 3]
    out = dict(hand=a.hand, G_insert=G.tolist(), cost=float(sol.cost),
               rot_change_deg=float(np.degrees(np.linalg.norm(sol.x[3:6]))),
               palm_shift_mm=((G[:3, 3] - G0[:3, 3]) * 1000).round(1).tolist())
    for nm, q in qs.items():
        tp, pts = tips(q)
        out[f'q_{nm}'] = q.tolist()
        out[f'tips_{nm}_mm'] = {f: (w(tp[f]) * 1000).round(1).tolist() for f in tp}
        out[f'targets_{nm}_mm'] = {f: (t * 1000).round(1).tolist() for f, t in T_SHAPES[nm].items()}
        out[f'palm_min_z_{nm}_mm'] = float(((G[:3, :3] @ pts['palm'].T).T[:, 2] + G[2, 3]).min() * 1000)
    out['mid_z_mm'] = {f: [round(float(w(tips(k_ * qs['insert'] + (1 - k_) * qs['pinch'])[0][f])[2] * 1000), 1) for k_ in (0.75, 0.5, 0.25)] for f in ('f1', 'f2')}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if not k.startswith(('G_', 'q_'))}, indent=0))


if __name__ == '__main__':
    main()
