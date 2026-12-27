"""t37 contact IK: put the same fingers of another hand on the same brush points, facing the same way, as the author's
Wuji1 did while carrying the brush (t37_pairdemo.py contacts), near a given palm pose, without going into the brush.

Method follows the evodex paired-demo note (METHOD_KO.md step 2, skills/t50_skill.py contact_ik); t37 re-implementation
with MuJoCo geom distances: each author contact becomes a 1 mm target sphere at the author's brush point; residuals =
gap finger-link <-> sphere, contact normal vs the author's, penetration of every hand collider into the brush colliders,
palm and finger priors.

Variables: palm pose in the brush frame (6) + the 20 finger joints (skill order = MJCF chain order).
Usage (python API): solve(hand_xml, contacts, P0, q0) -> dict(P=4x4 palm-in-brush, q=20, report)
"""
import math

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from t37_pairdemo import BRUSH_COL


class HandScene:
    def __init__(self, xml, side='right', table_z=None):
        sp = mujoco.MjSpec.from_file(xml)
        b = sp.worldbody.add_body(name='brush', mocap=True)
        for gname, c, ax, h, r in BRUSH_COL:
            q = [math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0]
            b.add_geom(name=f'brush_{gname}', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, h / 2, 0], pos=list(c), quat=q,
                       contype=0, conaffinity=0)
        # table under the resting brush (brush frame z = -0.0135, the stability foot), used for the grasp on the table
        b.add_geom(name='brush_table', type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.4, 0.4, 0.01], pos=[0, 0, -0.0135 - 0.01],
                   contype=0, conaffinity=0)
        self.nt = 6
        for k in range(self.nt):
            t = sp.worldbody.add_body(name=f'tgt{k}', mocap=True)
            t.add_geom(name=f'tgt{k}', type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.001, 0, 0], contype=0, conaffinity=0)
        self.M = M = sp.compile(); self.D = mujoco.MjData(M)
        self.palm = M.body(f'{side}_palm_link').id
        arm = [f'joint{i}_{side}' for i in range(1, 8)]
        self.arm_adr = [M.jnt_qposadr[M.joint(n).id] for n in arm]
        fj = [M.joint(i).name for i in range(M.njnt) if M.joint(i).name not in arm]
        self.fadr = [M.jnt_qposadr[M.joint(n).id] for n in fj]
        self.lo, self.hi = M.jnt_range[[M.joint(n).id for n in fj]].T
        self.brush_mocap = M.body_mocapid[M.body('brush').id]
        self.tgt_mocap = [M.body_mocapid[M.body(f'tgt{k}').id] for k in range(self.nt)]
        self.tgt_geom = [M.geom(f'tgt{k}').id for k in range(self.nt)]
        self.brush_geoms = [M.geom(f'brush_{g[0]}').id for g in BRUSH_COL]
        self.table_geom = M.geom('brush_table').id
        fl = {}
        for f in range(1, 6):
            for l in range(1, 5):
                fl[M.body(f'{side}_finger{f}_link{l}').id] = (f, l)
        fl[self.palm] = (0, 0)
        self.col = [(g, fl[M.geom_bodyid[g]]) for g in range(M.ngeom)
                    if M.geom_bodyid[g] in fl and (M.geom_contype[g] or M.geom_conaffinity[g])]
        self.table_z = table_z
        self.ft = np.zeros(6)

    def place(self, P, q):
        """palm-in-brush P (4x4), finger q -> world: arm at zero, brush placed at palm @ inv(P)"""
        D = self.D
        D.qpos[:] = 0; D.qpos[self.fadr] = q
        mujoco.mj_kinematics(self.M, D)
        W = np.eye(4); W[:3, :3] = D.xmat[self.palm].reshape(3, 3); W[:3, 3] = D.xpos[self.palm]
        B = W @ np.linalg.inv(P)
        D.mocap_pos[self.brush_mocap] = B[:3, 3]
        D.mocap_quat[self.brush_mocap] = R.from_matrix(B[:3, :3]).as_quat()[[3, 0, 1, 2]]
        self.B = B
        return B

    def set_targets(self, pts):
        for k in range(self.nt):
            p = (self.B @ np.r_[pts[k], 1])[:3] if k < len(pts) else np.array([0, 0, -5.0])
            self.D.mocap_pos[self.tgt_mocap[k]] = p
        mujoco.mj_kinematics(self.M, self.D)

    def closest_brush(self, f, l):
        """closest link (f,l) <-> brush pair: gap, brush point (brush frame), normal brush->hand (brush frame)"""
        best = None
        for g, key in self.col:
            if key != (f, l):
                continue
            for o in self.brush_geoms:
                d = mujoco.mj_geomDistance(self.M, self.D, g, o, 0.05, self.ft)
                if best is None or d < best[0]:
                    best = (d, self.ft[3:].copy(), self.ft[:3].copy())
        d, po, pg = best
        v = (pg - po) * (1 if d >= 0 else -1); v /= np.linalg.norm(v) + 1e-12
        Bi = np.linalg.inv(self.B)
        return d, (Bi @ np.r_[po, 1])[:3], Bi[:3, :3] @ v

    def dist(self, g, o, dmax=0.05):
        d = mujoco.mj_geomDistance(self.M, self.D, g, o, dmax, self.ft)
        v = self.ft[:3] - self.ft[3:]   # from o's point to g's point
        n = np.linalg.norm(v)
        return d, (v / n if n > 1e-9 else np.zeros(3)) * (1 if d >= 0 else -1)


def x2P(P0, x):
    P = P0.copy(); P[:3, 3] = P0[:3, 3] + x[:3]; P[:3, :3] = R.from_rotvec(x[3:6]).as_matrix() @ P0[:3, :3]; return P


def solve(hs, contacts, P0, q0, margin=0.0, table=False, table_clear=0.003, w_palm_m=0.02, w_palm_deg=20.0, w_q=0.5, w_norm=0.3, pen_tol=0.0005,
          free_fingers=(), it=60):
    """contacts: list of dict(finger, link, pt (brush frame), n (brush outward normal, toward the hand)).
    margin: target gap (negative = squeeze into the brush for grip force). free_fingers: fingers not in contacts that
    must stay off the brush (penetration only)."""
    tgt = [(c['finger'], c['link'], np.asarray(c['pt'], float), np.asarray(c['n'], float)) for c in contacts]
    want = {(f, l) for f, l, _, _ in tgt}
    q0 = np.clip(np.asarray(q0, float), hs.lo, hs.hi)

    def res(x):
        P = x2P(P0, x); q = np.clip(q0 + x[6:], hs.lo, hs.hi)
        hs.place(P, q); hs.set_targets([t[2] for t in tgt])
        r = []
        Bi = np.linalg.inv(hs.B)[:3, :3]
        for k, (f, l, pt, n) in enumerate(tgt):
            d, pb, v = hs.closest_brush(f, l)
            r.append((d - margin) / 0.001)
            r.extend((pb - pt) / 0.003)
            r.extend(w_norm * (v - n) / 0.15)
        for g, key in hs.col:
            for o in hs.brush_geoms:
                d, _ = hs.dist(g, o, 0.01)
                allow = -max(-margin, 0) - pen_tol if key in want else -pen_tol
                r.append(min(0.0, d - allow) / 0.001)
        if table:
            for g, key in hs.col:
                d, _ = hs.dist(g, hs.table_geom, 0.02)
                r.append(min(0.0, d - table_clear) / 0.001)
        r.extend(x[:3] / w_palm_m)
        r.extend(np.degrees(x[3:6]) / w_palm_deg)
        r.extend(w_q * x[6:] / 0.3)
        return np.array(r)

    x0 = np.zeros(6 + len(q0))
    sol = least_squares(res, x0, method='trf', diff_step=1e-3, max_nfev=it * (len(x0) + 1), ftol=1e-10, xtol=1e-10, gtol=1e-10, x_scale=np.r_[[0.01] * 3, [0.1] * 3, [0.2] * len(q0)])
    P = x2P(P0, sol.x); q = np.clip(q0 + sol.x[6:], hs.lo, hs.hi)
    rep = report(hs, P, q, tgt)
    rep['palm_move_cm'] = round(100 * float(np.linalg.norm(sol.x[:3])), 1)
    rep['palm_turn_deg'] = round(float(np.degrees(np.linalg.norm(sol.x[3:6]))), 1)
    rep['cost'] = round(float(sol.cost), 2)
    return dict(P=P, q=q, report=rep)


def report(hs, P, q, tgt):
    hs.place(P, q); hs.set_targets([t[2] for t in tgt]); Bi = np.linalg.inv(hs.B)[:3, :3]
    out = dict(contacts=[], pen_mm=0.0)
    for k, (f, l, pt, n) in enumerate(tgt):
        d, pb, v = hs.closest_brush(f, l)
        out['contacts'].append(dict(finger=f, link=l, gap_mm=round(1e3 * d, 1), pt_err_mm=round(1e3 * float(np.linalg.norm(pb - pt)), 1),
                                    normal_err_deg=round(float(np.degrees(np.arccos(np.clip(np.dot(v, n), -1, 1)))), 0)))
    pen = 0.0
    for g, key in hs.col:
        for o in hs.brush_geoms:
            d, _ = hs.dist(g, o, 0.01); pen = min(pen, d)
    out['pen_mm'] = round(-1e3 * pen, 1)
    out['table_gap_mm'] = round(1e3 * min(hs.dist(g, hs.table_geom, 0.1)[0] for g, _ in hs.col), 1)
    return out
