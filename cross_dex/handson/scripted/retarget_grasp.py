"""Fingertip-based retargeting of the authors' Wuji1 t47 grasp keyframes to another hand (MuJoCo FK only).

For each keyframe hand configuration q1 (EEF52 hand20 order) of Wuji1, find target-hand joints q2 and one
palm-frame offset X (shared by all keyframes) such that X * FK2(q2) matches FK1(q1) at the per-finger key points
(link2/link3/link4 origins and the distal fingertip point), i.e. the same fingers touch the same places in the
object frame when the target palm is placed at G_author * X.

Usage: python retarget_grasp.py --keyframes author_keyframes.json --hand wuji2 --out retarget_wuji2.json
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
KEYS = ('q_hook', 'q_before_grasp', 'q_grasp', 'q_prepress', 'q_press')
WEIGHTS = {'link2': 0.5, 'link3': 1.0, 'link4': 2.0, 'tip': 3.0}


class HandFK:
    def __init__(self, hand):
        import mujoco
        from handson.sim.envs.hand_specs import native_hand_joint_names
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(XML_DIR / f'rokae_{hand}_right.xml'))
        self.d = mujoco.MjData(self.m)
        self.names = list(native_hand_joint_names(hand, 'right'))
        self.qadr = [self.m.joint(n).qposadr[0] for n in self.names]
        self.lo = np.array([self.m.joint(n).range[0] for n in self.names])
        self.hi = np.array([self.m.joint(n).range[1] for n in self.names])
        self.palm = self.m.body('right_palm_link').id
        self.bodies = {(f, k): self.m.body(f'right_finger{f}_link{k}').id for f in range(1, 6) for k in (2, 3, 4)}
        # distal fingertip point: link4 collision-geometry vertex farthest from the link4 origin (link4 frame)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keyframes', required=True)
    ap.add_argument('--hand', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--template', default=None, help='author_turn_template.json: also retarget its per-frame hand20 with the fitted X')
    ap.add_argument('--templates', default=None, help='author_templates.json: retarget every episode hand20 sequence (stride 2, interpolated)')
    a = ap.parse_args()
    kf = json.loads(Path(a.keyframes).read_text())['aggregate']
    src, dst = HandFK('wuji1'), HandFK(a.hand)
    q1s = [np.clip(np.asarray(kf[k]['median']), src.lo, src.hi) for k in KEYS]
    targets = [src.points(q) for q in q1s]
    pts = sorted(targets[0])
    w = np.array([WEIGHTS[p[1]] for p in pts])

    def unpack(x):
        X = np.eye(4); X[:3, :3] = R.from_rotvec(x[3:6]).as_matrix(); X[:3, 3] = x[:3]
        return X, [x[6 + 20 * i: 26 + 20 * i] for i in range(len(KEYS))]

    def resid(x):
        X, qs = unpack(x)
        r = []
        for q, tgt in zip(qs, targets):
            P = dst.points(q)
            for p, wi in zip(pts, w):
                r.append(np.sqrt(wi) * ((X[:3, :3] @ P[p] + X[:3, 3]) - tgt[p]))
        r.append(0.02 * x[3:6])  # mild preference for no palm rotation
        return np.concatenate(r)

    x0 = np.concatenate([np.zeros(6)] + [np.clip(q, dst.lo, dst.hi) for q in q1s])
    lo = np.concatenate([[-0.05] * 3, [-0.6] * 3] + [dst.lo] * len(KEYS))
    hi = np.concatenate([[0.05] * 3, [0.6] * 3] + [dst.hi] * len(KEYS))
    sol = least_squares(resid, x0, bounds=(lo, hi), x_scale=0.1)
    X, qs = unpack(sol.x)
    report = {}
    for key, q, tgt in zip(KEYS, qs, targets):
        P = dst.points(q)
        err = {f'f{p[0]}_{p[1]}': float(np.linalg.norm((X[:3, :3] @ P[p] + X[:3, 3]) - tgt[p]) * 1000) for p in pts}
        report[key] = dict(q=q.tolist(), tip_err_mm={k: round(v, 1) for k, v in err.items() if k.endswith('tip')},
                           max_err_mm=max(err.values()))
    # same-semantics direct copy baseline (no retargeting) for comparison
    direct = {}
    for key, q, tgt in zip(KEYS, q1s, targets):
        P = dst.points(np.clip(q, dst.lo, dst.hi))
        direct[key] = {f'f{p[0]}_tip': round(float(np.linalg.norm(P[p] - tgt[p]) * 1000), 1) for p in pts if p[1] == 'tip'}
    out = dict(hand=a.hand, X_palm_offset=X.tolist(), X_pose6=np.r_[X[:3, 3], R.from_matrix(X[:3, :3]).as_rotvec()].tolist(),
               keyframes=report, direct_copy_tip_err_mm=direct, cost=float(sol.cost),
               joint_names=dst.names, tip_local=[dst.tip_local[f].tolist() for f in range(1, 6)])
    if a.template:
        tpl = json.loads(Path(a.template).read_text())
        seq, prev, errs = [], np.clip(np.asarray(tpl['hand20'][0]), dst.lo, dst.hi), []
        for q1 in tpl['hand20']:
            tgt = src.points(np.clip(np.asarray(q1), src.lo, src.hi))

            def r1(q):
                P = dst.points(q)
                return np.concatenate([np.sqrt(wi) * ((X[:3, :3] @ P[p] + X[:3, 3]) - tgt[p]) for p, wi in zip(pts, w)])
            sol1 = least_squares(r1, np.clip(prev, dst.lo, dst.hi), bounds=(dst.lo, dst.hi))
            prev = sol1.x
            seq.append(prev.tolist())
            errs.append(float(np.abs(sol1.fun).max()) * 1000)
        out['template'] = dict(source=a.template, episode=tpl['episode'], hand20=seq, max_err_mm=max(errs))
    if a.templates:
        def seq_retarget(hand20, stride=2):
            prev = np.clip(np.asarray(hand20[0]), dst.lo, dst.hi)
            idx = list(range(0, len(hand20), stride))
            if idx[-1] != len(hand20) - 1:
                idx.append(len(hand20) - 1)
            sol = []
            for i in idx:
                tgt = src.points(np.clip(np.asarray(hand20[i]), src.lo, src.hi))

                def r1(q):
                    P = dst.points(q)
                    return np.concatenate([np.sqrt(wi) * ((X[:3, :3] @ P[p] + X[:3, 3]) - tgt[p]) for p, wi in zip(pts, w)])
                prev = least_squares(r1, np.clip(prev, dst.lo, dst.hi), bounds=(dst.lo, dst.hi), max_nfev=60).x
                sol.append(prev)
            sol = np.stack(sol)
            full = np.stack([np.interp(np.arange(len(hand20)), idx, sol[:, j]) for j in range(sol.shape[1])], 1)
            return full.round(5).tolist()
        tpls = json.loads(Path(a.templates).read_text())
        out['templates'] = {e['episode']: seq_retarget(e['hand20']) for e in tpls}
    Path(a.out).write_text(json.dumps(out))
    print(json.dumps(dict(hand=a.hand, X=out['X_pose6'], **{k: (v['tip_err_mm'], round(v['max_err_mm'], 1)) for k, v in report.items()},
                          direct=direct['q_grasp']), indent=0))


if __name__ == '__main__':
    main()
