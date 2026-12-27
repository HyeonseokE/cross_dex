"""Fingertip-based retarget of the Wuji1 t37 author hand keyframes (both sides) to Wuji2 / Sharpa W02 (MuJoCo FK only).

Same objective as retarget_grasp.py (per-finger link2/3/4 origins + distal tip point, one palm offset X per side shared by all
keyframes of that side), generalized to the left hand. Also writes the corrected predicate fingertip offsets per hand/side:
the authors' Wuji1 offsets are the tip-mesh centres (~92 % of the farthest link4 vertex); the same fraction of the target hand's
farthest link4 vertex is used (Wuji2's tip is along -z of link4, Sharpa's along +x, Wuji1's along +z).

Usage: python t37_retarget.py --keyframes author_keyframes.json --hand wuji2 --out t37_retarget_wuji2.json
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
KEYS = {'right': ('qR_pre', 'qR_grasp', 'qR_hold'), 'left': ('qL_pre', 'qL_hold')}
WEIGHTS = {'link2': 0.5, 'link3': 1.0, 'link4': 2.0, 'tip': 3.0}
# authors' predicate offsets (abc_collection_env _B02_WUJI_*FINGERTIP_LOCAL_OFFSETS) norm / Wuji1 farthest-vertex norm
WUJI1_TIP_FRACTION = {1: 0.0313 / 0.0333, 2: 0.0267 / 0.0292}


class SideFK:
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
            out[(f, 'tip')] = Rp.T @ (self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ self.tip_local[f] - Pp)
        return out


def retarget_side(kf, hand, side):
    src, dst = SideFK('wuji1', side), SideFK(hand, side)
    keys = KEYS[side]
    q1s = [np.clip(np.asarray(kf[k]['median']), src.lo, src.hi) for k in keys]
    targets = [src.points(q) for q in q1s]
    pts = sorted(targets[0])
    w = np.array([WEIGHTS[p[1]] for p in pts])

    def unpack(x):
        X = np.eye(4); X[:3, :3] = R.from_rotvec(x[3:6]).as_matrix(); X[:3, 3] = x[:3]
        return X, [x[6 + 20 * i: 26 + 20 * i] for i in range(len(keys))]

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
    lo = np.concatenate([[-0.05] * 3, [-0.6] * 3] + [dst.lo] * len(keys))
    hi = np.concatenate([[0.05] * 3, [0.6] * 3] + [dst.hi] * len(keys))
    sol = least_squares(resid, x0, bounds=(lo, hi), x_scale=0.1)
    X, qs = unpack(sol.x)
    rep = {}
    for key, q, tgt in zip(keys, qs, targets):
        P = dst.points(q)
        err = {f'f{p[0]}_{p[1]}': float(np.linalg.norm((X[:3, :3] @ P[p] + X[:3, 3]) - tgt[p]) * 1000) for p in pts}
        rep[key] = dict(q=q.tolist(), tip_err_mm={k: round(v, 1) for k, v in err.items() if k.endswith('tip')},
                        max_err_mm=max(err.values()))
    tips = {}
    for f in range(1, 6):
        frac = WUJI1_TIP_FRACTION[1 if f == 1 else 2]
        tips[f'{side}_finger{f}_tip'] = [f'{side}_finger{f}_link4', (dst.tip_local[f] * frac).tolist()]
    return dict(X_palm_offset=X.tolist(), X_pose6=np.r_[X[:3, 3], R.from_matrix(X[:3, :3]).as_rotvec()].tolist(),
                keyframes=rep, lo=dst.lo.tolist(), hi=dst.hi.tolist(), joint_names=dst.names,
                predicate_tip_offsets=tips, wuji1_tip_local=[src.tip_local[f].tolist() for f in range(1, 6)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keyframes', required=True)
    ap.add_argument('--hand', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    kf = json.loads(Path(a.keyframes).read_text())['aggregate']
    out = dict(hand=a.hand, **{side: retarget_side(kf, a.hand, side) for side in ('right', 'left')})
    # author grasp-motion hand knots: joints only, with the right palm offset X fixed
    src, dst = SideFK('wuji1', 'right'), SideFK(a.hand, 'right')
    X = np.asarray(out['right']['X_palm_offset'])
    for i, q1 in enumerate(kf.get('grasp_q', [])):
        q1 = np.clip(np.asarray(q1), src.lo, src.hi)
        tgt = src.points(q1)
        pts = sorted(tgt)
        w = np.array([WEIGHTS[p[1]] for p in pts])

        def resid(q):
            P = dst.points(q)
            return np.concatenate([np.sqrt(wi) * ((X[:3, :3] @ P[p] + X[:3, 3]) - tgt[p]) for p, wi in zip(pts, w)])
        sol = least_squares(resid, np.clip(q1, dst.lo, dst.hi), bounds=(dst.lo, dst.hi), x_scale=0.1)
        P = dst.points(sol.x)
        err = {f'f{p[0]}_{p[1]}': float(np.linalg.norm((X[:3, :3] @ P[p] + X[:3, 3]) - tgt[p]) * 1000) for p in pts}
        out['right']['keyframes'][f'grasp_q{i:02d}'] = dict(q=sol.x.tolist(), tip_err_mm={k: round(v, 1) for k, v in err.items() if k.endswith('tip')},
                                                            max_err_mm=max(err.values()))
    Path(a.out).write_text(json.dumps(out, indent=1))
    for side in ('right', 'left'):
        o = out[side]
        print(a.hand, side, 'X', np.round(o['X_pose6'], 3), {k: (v['tip_err_mm'], round(v['max_err_mm'], 1)) for k, v in o['keyframes'].items() if not k.startswith('grasp_q') or k.endswith('09')})


if __name__ == '__main__':
    main()
