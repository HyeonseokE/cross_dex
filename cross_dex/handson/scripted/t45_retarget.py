"""Fingertip-based retargeting of the Wuji1 t45 keyframe hand shapes (both sides) to Wuji2 / Sharpa (MuJoCo FK only).

Same objective as retarget_grasp.py (per-finger link2/link3/link4/tip points in the palm frame, one palm offset X per
side shared by all keyframes of that side), with a side argument. Also reports, for the author median palm pose in the
object frame, where every fingertip sits in the object frame (Wuji1 vs the retargeted hand) = contact evidence.

Usage: python t45_retarget.py --author author_t45.json --hand wuji2 --out retarget_t45_wuji2.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[4] / 'handson' / 'handson'))
XML_DIR = HERE.parents[4] / 'handson' / 'handson' / 'handson' / 'sim' / 'envs' / 'xmls'
WEIGHTS = {'link2': 0.5, 'link3': 1.0, 'link4': 2.0, 'tip': 3.0}
SIDE_KEYS = {'right': (('qR_pre', 'qR_grasp', 'qR_stir'), 'palm_r_in_spoon_grasp'),
             'left': (('qL_pre', 'qL_hold', 'qL_stir'), 'palm_l_in_pot_hold')}


class HandFK:
    def __init__(self, hand, side):
        import mujoco
        from handson.sim.envs.hand_specs import native_hand_joint_names
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(XML_DIR / f'rokae_{hand}_{side}.xml'))
        self.d = mujoco.MjData(self.m)
        self.names = list(native_hand_joint_names(hand, side))
        self.qadr = [self.m.joint(n).qposadr[0] for n in self.names]
        self.lo = np.array([self.m.joint(n).range[0] for n in self.names])
        self.hi = np.array([self.m.joint(n).range[1] for n in self.names])
        self.palm = self.m.body(f'{side}_palm_link').id
        self.bodies = {(f, k): self.m.body(f'{side}_finger{f}_link{k}').id for f in range(1, 6) for k in (2, 3, 4)}
        self.tip_local = {}
        for f in range(1, 6):
            b = self.bodies[(f, 4)]
            best, bestd = np.zeros(3), -1.0
            for g in range(self.m.ngeom):
                if self.m.geom_bodyid[g] != b or self.m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                    continue
                mid = self.m.geom_dataid[g]
                v = self.m.mesh_vert[self.m.mesh_vertadr[mid]:self.m.mesh_vertadr[mid] + self.m.mesh_vertnum[mid]]
                gm = R.from_quat(self.m.geom_quat[g][[1, 2, 3, 0]]).as_matrix()
                vl = v @ gm.T + self.m.geom_pos[g]
                dist = np.linalg.norm(vl, axis=1)
                i = int(np.argmax(dist))
                if dist[i] > bestd:
                    best, bestd = vl[i], dist[i]
            self.tip_local[f] = best

    def points(self, q):
        self.d.qpos[:] = 0
        for a, v in zip(self.qadr, q):
            self.d.qpos[a] = v
        self.mj.mj_kinematics(self.m, self.d)
        Pp, Rp = self.d.xpos[self.palm], self.d.xmat[self.palm].reshape(3, 3)
        out = {}
        for (f, k), b in self.bodies.items():
            out[(f, f'link{k}')] = Rp.T @ (self.d.xpos[b] - Pp)
        for f in range(1, 6):
            b = self.bodies[(f, 4)]
            w = self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ self.tip_local[f]
            out[(f, 'tip')] = Rp.T @ (w - Pp)
        return out


def solve(src, dst, q1s):
    targets = [src.points(q) for q in q1s]
    pts = sorted(targets[0])
    w = np.array([WEIGHTS[p[1]] for p in pts])
    k = len(q1s)

    def unpack(x):
        X = np.eye(4); X[:3, :3] = R.from_rotvec(x[3:6]).as_matrix(); X[:3, 3] = x[:3]
        return X, [x[6 + 20 * i: 26 + 20 * i] for i in range(k)]

    def resid(x):
        X, qs = unpack(x)
        r = []
        for q, tgt in zip(qs, targets):
            P = dst.points(q)
            for p, wi in zip(pts, w):
                r.append(np.sqrt(wi) * ((X[:3, :3] @ P[p] + X[:3, 3]) - tgt[p]))
        r.append(0.02 * x[3:6])
        return np.concatenate(r)

    x0 = np.concatenate([np.zeros(6)] + [np.clip(q, dst.lo, dst.hi) for q in q1s])
    lo = np.concatenate([[-0.05] * 3, [-0.6] * 3] + [dst.lo] * k)
    hi = np.concatenate([[0.05] * 3, [0.6] * 3] + [dst.hi] * k)
    sol = least_squares(resid, x0, bounds=(lo, hi), x_scale=0.1)
    X, qs = unpack(sol.x)
    return X, qs, targets, pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--author', required=True)
    ap.add_argument('--hand', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    agg = json.loads(Path(a.author).read_text())['aggregate']
    out = dict(hand=a.hand)
    for side, (keys, objkey) in SIDE_KEYS.items():
        src, dst = HandFK('wuji1', side), HandFK(a.hand, side)
        q1s = [np.clip(np.asarray(agg[k]['median']), src.lo, src.hi) for k in keys]
        X, qs, targets, pts = solve(src, dst, q1s)
        G = np.asarray(agg[objkey]['T'])   # wuji1 palm in object frame
        rep = {}
        for key, q, q1, tgt in zip(keys, qs, q1s, targets):
            P = dst.points(q)
            err = {f'f{p[0]}_{p[1]}': float(np.linalg.norm((X[:3, :3] @ P[p] + X[:3, 3]) - tgt[p]) * 1000) for p in pts}
            tips_obj_w1 = {f'f{f}': (G[:3, :3] @ tgt[(f, 'tip')] + G[:3, 3]).round(4).tolist() for f in range(1, 6)}
            GX = G @ X
            tips_obj_dst = {f'f{f}': (GX[:3, :3] @ P[(f, 'tip')] + GX[:3, 3]).round(4).tolist() for f in range(1, 6)}
            direct = dst.points(np.clip(q1, dst.lo, dst.hi))
            rep[key] = dict(q=q.tolist(), q_wuji1=q1.tolist(),
                            tip_err_mm={k2: round(v, 1) for k2, v in err.items() if k2.endswith('tip')},
                            max_err_mm=round(max(err.values()), 1),
                            direct_copy_tip_err_mm={f'f{f}': round(float(np.linalg.norm(direct[(f, 'tip')] - tgt[(f, 'tip')]) * 1000), 1) for f in range(1, 6)},
                            tips_in_object_wuji1=tips_obj_w1, tips_in_object_retarget=tips_obj_dst)
        out[side] = dict(X_palm_offset=X.tolist(), X_pose6=np.r_[X[:3, 3], R.from_matrix(X[:3, :3]).as_rotvec()].tolist(),
                         object_frame=('spoon' if side == 'right' else 'dutch_oven'), keyframes=rep, joint_names=dst.names)
        print(side, json.dumps(dict(X=np.round(out[side]['X_pose6'], 4).tolist(),
                                    **{k: (v['tip_err_mm'], v['max_err_mm'], 'direct', v['direct_copy_tip_err_mm']) for k, v in rep.items()})))
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
