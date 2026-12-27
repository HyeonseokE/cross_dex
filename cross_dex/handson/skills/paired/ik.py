"""Contact IK: palm pose + finger joints that put the same fingers on the same object spots with the same normals, near the
demo palm pose, without touching the table or cutting into the object. Source: evodex skills/t50_skill.py contact_ik."""
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from .se3 import T7, mul


def box_inside(lo, hi):
    """depth function of an axis-aligned box in the object frame: < 0 inside. None = open side."""
    def f(L):
        t = [L[:, k] - hi[k] for k in range(3) if hi[k] is not None] + [lo[k] - L[:, k] for k in range(3) if lo[k] is not None]
        return np.max(t, 0)
    return f


def contact_ik(sim, H, C, palm, obj, table_top, depth, hold=None, points=None, prior=(.02, .25), follow_from=1, q0=None,
               starts=6, rng=None, bounds=(.06, .8), depth_tol=.0008, table_gap=.002, max_nfev=60, q_scale=1.2, extra=None):
    """C: {finger index 0-4: (point, outward normal)} in the object frame; hold: fingers of C that must touch (default all);
    points: {finger: (object-frame point, scale m)} free targets without a normal (e.g. index hovering over a trigger);
    palm: demo palm in the object frame; prior: how freely the palm may leave it (m, rad); depth(points in the object frame)
    -> signed distance to the object (< 0 inside); follow_from: fingers >= this without a contact copy the nearest holding one;
    q0: full qpos of the sim at the start pose. q_scale: how freely the joints may leave H.neutral (rad).
    extra: function of the hand joints giving more residuals (e.g. fingers through each other). Result: palm, q, C, hold, cost, gap / tan (mm per finger), pen (mm), x."""
    C = dict(C)
    points = points or {}
    hold = [f for f in C if f not in points] if hold is None else list(hold)
    O, M, D, NEU = T7(obj), sim.M, H.D, H.neutral
    q0 = sim.D.qpos.copy() if q0 is None else q0
    ORD = list(H.G)

    def unpack(x):
        return (palm[0] + x[:3], palm[1] * R.from_rotvec(x[3:6])), x[6:]

    def res(x, full=False):
        T, q = unpack(x)
        c, a = H.fk(q)
        cb, ab, r = T[1].apply(c) + T[0], T[1].apply(a), []
        for f in hold:
            p, n = C[f]
            e = cb[f] - (p + n * H.r[f])
            en = e @ n
            r += [en / .001, *((e - en * n) / .005), .7 * (1 + ab[f] @ n) * 3]
        for f, (p, s) in points.items():
            r += list((cb[f] - p) / s)
        r += list(x[:3] / prior[0]) + list(x[3:6] / prior[1]) + list((q - NEU) / q_scale) + list(q[1::4] / .6)
        for f in range(4, follow_from - 1, -1):
            if f not in hold and f not in points and any(hold):
                g = min((k for k in hold if k), key=lambda k: abs(k - f))
                r += list((q[4 * f:4 * f + 4] - q[4 * g:4 * g + 4]) / .15)
        # clearance: whole hand vs object and table at the real start pose of the object
        D.qpos[:] = q0
        W_ = mul(O, T)
        D.qpos[sim.QH] = q
        mujoco.mj_kinematics(M, D)
        A = W_[1].as_matrix() @ D.xmat[H.P].reshape(3, 3).T
        v = []
        for b in ORD:
            for g in H.G[b]:
                wv = ((H.pts[g] @ D.geom_xmat[g].reshape(3, 3).T + D.geom_xpos[g] - D.xpos[H.P]) @ A.T) + W_[0]
                v.append(min(0, wv[:, 2].min() - table_top - table_gap) / .0015)
                v.append(min(0, depth(O[1].inv().apply(wv - O[0])).min() + depth_tol) / .0015)
        r += v
        if extra is not None and not full:
            r += list(extra(q))
        return np.array(r) if not full else (np.array(v), cb)
    lo, hi = H.lo.copy(), H.hi.copy()
    lo[2::4], lo[3::4] = np.maximum(lo[2::4], .05), np.maximum(lo[3::4], .05)   # no backward-bent finger joints
    best, rng = None, rng or np.random.default_rng(0)
    D.qpos[:] = q0
    bp, br = bounds[0] * np.ones(3), bounds[1] * np.ones(3)
    for k in range(starts):
        s0 = NEU + (rng.normal(size=20) * .25 if k else 0)
        x0 = np.r_[(rng.normal(size=3) * .01 if k else np.zeros(3)), np.zeros(3), np.clip(s0, lo, hi)]
        s = least_squares(res, x0, bounds=(np.r_[-bp, -br, lo - 1e-6], np.r_[bp, br, hi + 1e-6]), max_nfev=max_nfev)
        if best is None or s.cost < best.cost:
            best = s
    T, q = unpack(best.x)
    v, cb = res(best.x, True)
    return dict(palm=T, q=q, C=C, hold=hold, cost=float(best.cost),
                gap={f + 1: float(1e3 * ((cb[f] - C[f][0]) @ C[f][1] - H.r[f])) for f in hold},
                tan={f + 1: float(1e3 * np.linalg.norm(np.cross(cb[f] - C[f][0], C[f][1]))) for f in hold},
                pen=float(-v.min() * 1.5), x=best.x)


def table_top(sim, thick=True):
    """height of the table surface in the current sim state (box geoms)"""
    b = [g for g in range(sim.M.ngeom) if sim.M.geom_bodyid[g] == sim.TB and sim.M.geom_conaffinity[g]]
    return max(sim.D.geom_xpos[g][2] + sim.M.geom_size[g][2] for g in b)


def arm_track(sim, poses, q0, it=3, max_step=(.012, .06)):
    """Arm-only check (no dynamics, no contact): follow palm poses with the env's own damped IK. -> (error per pose in cm,
    rotation counted as 1 cm per 0.1 rad; smallest joint margin in rad per pose; final arm joints). A grasp whose use pose
    cannot be followed here fails in the simulator with the arm at a joint limit."""
    M, D, q = sim.M, mujoco.MjData(sim.M), np.array(q0, float)
    E, G = [], []

    def pose():
        D.qpos[sim.QA] = q
        mujoco.mj_kinematics(M, D)
        mujoco.mj_comPos(M, D)
        return D.xpos[sim.PALM].copy(), R.from_matrix(D.xmat[sim.PALM].reshape(3, 3))
    cur = pose()
    for T in poses:
        n = int(max(1, np.linalg.norm(T[0] - cur[0]) / max_step[0], (T[1] * cur[1].inv()).magnitude() / max_step[1]))
        w = (T[1] * cur[1].inv()).as_rotvec()
        for k in range(1, n + 1):
            g = (cur[0] + (T[0] - cur[0]) * k / n, R.from_rotvec(w * k / n) * cur[1])
            for _ in range(it):
                p = pose()
                mujoco.mj_jacBody(M, D, sim.jp, sim.jr, sim.PALM)
                J = np.vstack([sim.jp, sim.jr])[:, sim.VA]
                e = np.r_[g[0] - p[0], (g[1] * p[1].inv()).as_rotvec()]
                q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + .04 ** 2 * np.eye(6), e), sim.LO, sim.HI)
        p = pose()
        E.append(1e2 * np.linalg.norm(T[0] - p[0]) + 10 * (T[1] * p[1].inv()).magnitude())
        G.append(float(np.minimum(q - sim.LO, sim.HI - q).min()))
        cur = T
    return np.array(E), np.array(G), q
