"""t37: keep the brush where it is in the hand by the finger forces (object-level impedance grasp).

Why: the brush is held by fingertips. The joint drives are soft (kp 8 Nm/rad for every hand), a fixed finger command turns the brush 4..8 deg per N at
the bristles, and squeezing harder makes it worse (the normal forces of a pinch add a tipping moment N * handle diameter). So the finger
command is computed every control step from the measured state (privileged brush pose, joints):
  1. contacts: finger links on the handle, with point, normal and Jacobian (MuJoCo kinematics of this hand)
  2. wanted wrench on the brush = weight + PI(D) on its displacement in the hand since the start of the hold
  3. contact forces = that wrench + an internal squeeze, inside the friction cones (least squares, SLSQP)
  4. finger command = joints at the start of the hold + J^T f / kp (the drive springs stay, the wrench only adds to them)
The physics, the drives and the arm are not touched. Same law for both hands; used by t37_aspire.py through a server process (JSON lines).
  serve : --hand sharpa            {"op":"start"|"act", q, arm, brush, cmd, ff} -> {"cmd":[20], ...}
  sim   : --hand --run --at        MuJoCo check: hold, then push the bristles in 8 directions
"""
import argparse
import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
os.environ.setdefault('T37_CONDIM', '3')
sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parent)]
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402

import t37_paired as TP  # noqa: E402
from cross_dex.handson.skills.paired.hand import joint_names  # noqa: E402

KP = 8.0
Q = lambda x: R.from_quat(np.asarray(x, float)[..., [1, 2, 3, 0]])  # noqa: E731  wxyz
PAR = dict(nf=8.0, mu=.65, wt=.2, lt=.05, kt=300., kr=.3, kroll=.02, it=.2, ir=.2, i_roll=0., dr=.0, fi_max=5., mi_max=2.5, nmin=1.0, nmax=55., tol=.0025, ramp=15, dq_max=.6, mass=.11, spring=1, leak=0., leak_roll=None, little_close=None, j3=None,      # leak_roll: the same for the turn about the handle only (0: held; with leak the brush rolled out of the hand, always the same way: 69 of 69 dropped, Sharpa)
          
           fingers=(1, 2, 3, 4), beside=1, follow=0, sep=.006, sep_max=.12, sep_gap=1.5)     # beside: the little finger is not loaded, it follows the ring finger; sep: rad of abduction per mm and step against overlap


class ForceGrip:
    def __init__(self, hand, par=None):
        self.im = TP.make_sim(hand, dict(condim=3)); self.p = dict(PAR, **(par or {})); M = self.im.M
        self.va = [M.jnt_dofadr[M.joint(n).id] for n in joint_names(hand)]; lim = M.jnt_range[[M.joint(n).id for n in joint_names(hand)]]; self.lo, self.hi = lim.T
        self.bg = [M.geom(f'brush_{n}').id for n in ('handle', 'ferrule')]
        self.hg = [g for g in range(M.ngeom) if (M.geom_contype[g] or M.geom_conaffinity[g]) and M.geom_bodyid[g] in self.im.FB]
        from cross_dex.handson.skills.paired.collide import hand_collision
        self.col = hand_collision(hand); self.sp = np.zeros(5); self.off3 = 0; self.ring = None; self.l5 = self.l5s = False
        self.k = 0; self.rel0 = None; self.I = np.zeros(6); self.e0 = None; self.last = None

    def reach(self, arm, way, n=5):
        """arm at the measured joints, way: palm poses (4x4) -> [largest position error mm, turn error deg, smallest joint margin rad] of the arm's own IK
        (same damped steps as the env) along it, n steps between two poses"""
        im, M, D = self.im, self.im.M, self.im.D; q = np.asarray(arm, float).copy(); W = [np.asarray(w, float) for w in way]; e_ = [0., 0.]; m = 9.
        jp, jr = np.zeros((3, M.nv)), np.zeros((3, M.nv))

        def fk():
            D.qpos[im.QA] = q; mujoco.mj_kinematics(M, D); mujoco.mj_comPos(M, D)
        fk(); p0, R0 = D.xpos[im.PALM].copy(), R.from_matrix(D.xmat[im.PALM].reshape(3, 3))
        for w in W:
            p1, R1 = w[:3, 3], R.from_matrix(w[:3, :3]); dv = (R1 * R0.inv()).as_rotvec(); k = max(n, int(np.ceil(max(np.linalg.norm(p1 - p0) / .012, np.linalg.norm(dv) / .1))))
            for i in range(k):
                u = (i + 1) / k; pt, Rt = p0 + (p1 - p0) * u, R.from_rotvec(dv * u) * R0
                for _ in range(4):
                    mujoco.mj_jacBody(M, D, jp, jr, im.PALM); J = np.vstack([jp, jr])[:, im.VA]; e = np.r_[pt - D.xpos[im.PALM], (Rt * R.from_matrix(D.xmat[im.PALM].reshape(3, 3)).inv()).as_rotvec()]
                    q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + .04 ** 2 * np.eye(6), e), im.LO, im.HI); fk()
            e = np.r_[p1 - D.xpos[im.PALM], (R1 * R.from_matrix(D.xmat[im.PALM].reshape(3, 3)).inv()).as_rotvec()]
            e_ = [max(e_[0], 1e3 * float(np.linalg.norm(e[:3]))), max(e_[1], float(np.degrees(np.linalg.norm(e[3:]))))]; m = min(m, float(np.minimum(q - im.LO, im.HI - q).min())); p0, R0 = p1, R1
        return [round(e_[0], 1), round(e_[1], 1), round(m, 2)]

    def contacts(self):
        M, D = self.im.M, self.im.D; ft = np.zeros(6); best = {}
        for g in self.hg:
            b = M.geom_bodyid[g]
            if self.im.FB[b] not in self.p['fingers']:
                continue
            for o in self.bg:
                if np.linalg.norm(D.geom_xpos[g] - D.geom_xpos[o]) > M.geom_rbound[g] + M.geom_rbound[o] + .01:
                    continue
                d = mujoco.mj_geomDistance(M, D, g, o, .01, ft)
                if d < self.p['tol'] and (b not in best or d < best[b][0]):
                    c, ax = D.geom_xpos[o], D.geom_xmat[o].reshape(3, 3)[:, 2]          # normal = radial direction of the round handle (the
                    v = ft[3:] - c; v = v - ax * (v @ ax); n = np.linalg.norm(v)        # distance query's own normal is noise at a gap near 0)
                    if n > 1e-6:
                        best[b] = (d, ft[3:].copy(), v / n)         # point on the brush, normal brush -> finger
        mujoco.mj_comPos(M, D); out = []
        for b, (d, p, n) in best.items():
            jp = np.zeros((3, M.nv)); mujoco.mj_jac(M, D, jp, None, p, b); out.append((self.im.FB[b], p, n, jp[:, self.va], d))
        return out

    def better(self, arm, q, brush, w_opp=1., keep=(1., .5), fingers=(2, 3, 4), margin=.001, xs=None):
        """A held brush -> finger joints and brush-in-palm at which thumb and fingers face each other: the same fingertips at the same points along the
        handle, touching, thumb normal opposite to the mean of the fingers, the fingers' normals alike, no fingers through each other, near the
        present posture. (thumb and fingers of the grasp off the table are 25..35 deg away from that: squeezing pushes the brush out sideways)"""
        from scipy.optimize import least_squares
        from cross_dex.handson.skills.paired.collide import hand_collision
        col = hand_collision(self.im.hand); im, M, D = self.im, self.im.M, self.im.D; fs = (1,) + tuple(fingers); q = np.asarray(q, float); far = dict(bottle=np.r_[5., 5., 1., 1, 0, 0, 0])
        im.set(np.asarray(arm, float), q, np.asarray(brush, float), far, 0.); st = im.state(); Pa = R.from_rotvec(st['palm'][3:]); pp = st['palm'][:3]
        r0, p0 = Pa.inv() * Q(st['obj'][3:]), Pa.inv().apply(st['obj'][:3] - pp); tip = {f: [g for g in self.hg if im.FB[M.geom_bodyid[g]] == f and M.body(M.geom_bodyid[g]).name.endswith('link4')] for f in fs}
        h = self.bg[0]; ft = np.zeros(6); act = np.concatenate([np.arange(4 * f - 4, 4 * f) for f in fs]); c_ = r0.apply([.045, 0, 0])

        def look(x):
            q_ = q.copy(); q_[act] = np.clip(q[act] + x[6:], self.lo[act], self.hi[act]); dr = R.from_rotvec(x[3:6]); r_ = dr * r0; p_ = p0 + x[:3] + c_ - dr.apply(c_)
            b = R.as_quat(Pa * r_); D.qpos[im.QH] = q_; D.qpos[im.SQ:im.SQ + 7] = np.r_[pp + Pa.apply(p_), b[[3, 0, 1, 2]]]; mujoco.mj_kinematics(M, D)
            c, ax = D.geom_xpos[h], D.geom_xmat[h].reshape(3, 3)[:, 2]; sg = np.sign(ax @ (Pa * r_).apply([1., 0, 0])); o = {}
            for f in fs:
                d, g = min((mujoco.mj_geomDistance(M, D, g, h, .06, ft), g) for g in tip[f]); d = mujoco.mj_geomDistance(M, D, g, h, .06, ft); v = ft[3:] - c; t = v @ ax; v = v - ax * t; o[f] = (d, sg * t, v / (np.linalg.norm(v) + 1e-12))
            return q_, (r_, p_), o
        x0 = {f: v[1] for f, v in look(np.zeros(6 + len(act)))[2].items()}
        if xs is not None:
            x0 = dict(zip(fs, xs))

        def res(x):
            q_, _r, o = look(x); m = np.mean([o[f][2] for f in fingers], 0); m /= np.linalg.norm(m)
            return np.concatenate([[(o[f][0] + .0003) / .0005 for f in fs], [(o[f][1] - x0[f]) / .003 for f in fs], w_opp * (o[1][2] + m) / .1, *[(o[f][2] - m) / .25 for f in fingers],
                                   keep[0] * x[:3] / .01, keep[0] * x[3:6] / .2, keep[1] * x[6:] / .25, .7 * col.residual(q_, margin)])
        r = least_squares(res, np.zeros(6 + len(act)), diff_step=1e-4, x_scale=np.r_[[.01] * 3, [.1] * 3, [.15] * len(act)], max_nfev=60)
        q_, (rr, p_), o = look(r.x); ang = lambda a, b: float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))  # noqa: E731
        m = np.mean([o[f][2] for f in fingers], 0); m /= np.linalg.norm(m); o0 = look(np.zeros(len(r.x)))[2]; m0 = np.mean([o0[f][2] for f in fingers], 0); m0 /= np.linalg.norm(m0)
        return q_, (rr, p_), dict(opp0=round(180 - ang(o0[1][2], m0), 1), opp=round(180 - ang(o[1][2], m), 1), gap_mm=[round(1e3 * o[f][0], 1) for f in fs], x_mm=[round(1e3 * o[f][1] + 101.3) for f in fs],
                                  overlap_mm=round(-1e3 * float(col.distance(q_).min()), 1), overlap0_mm=round(-1e3 * float(col.distance(q).min()), 1), brush_mm=round(1e3 * float(np.linalg.norm(r.x[:3])), 1), brush_deg=round(float(np.degrees(np.linalg.norm(r.x[3:6]))), 1),
                                  dq_max=round(float(np.abs(r.x[6:]).max()), 2), cost=round(float(r.cost), 1))

    def forces(self, C, F, Mo, c0, nf):
        """contact forces on the brush with resultant F, moment Mo about c0"""
        p = self.p; m = len(C); G = np.zeros((6, 3 * m)); Ns = np.zeros((m, 3 * m))
        for i, (_f, x, n, _J, _d) in enumerate(C):
            r = x - c0; G[:3, 3 * i:3 * i + 3] = np.eye(3); G[3:, 3 * i:3 * i + 3] = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]]); Ns[i, 3 * i:3 * i + 3] = -n
        W = np.r_[F, Mo]; s = np.r_[np.ones(3), np.ones(3) / .02]; th = np.array([c[0] == 1 for c in C]); others = max((~th).sum(), 1)
        n0 = np.where(th, nf * others / max(th.sum(), 1), nf); wn = np.where(th, p['wt'], 1.)
        f0 = np.concatenate([-c[2] * a for c, a in zip(C, n0)]) if self.last is None or len(self.last) != 3 * m else self.last
        T = np.eye(3 * m) - Ns.T @ Ns                                       # tangential part

        def cost(f):
            a = Ns @ f; e = (G @ f - W) * s; t = T @ f
            j = (wn * (a - n0) ** 2).sum() + p['lt'] * t @ t + 60 * e @ e
            return j, 2 * Ns.T @ (wn * (a - n0)) + 2 * p['lt'] * t + 120 * G.T @ (s * e)
        mu = p['mu']
        con = [dict(type='ineq', fun=lambda f: (mu * (Ns @ f)) ** 2 - ((T @ f).reshape(m, 3) ** 2).sum(1),
                    jac=lambda f: 2 * mu ** 2 * (Ns @ f)[:, None] * Ns - 2 * np.stack([np.where(np.arange(3 * m) // 3 == i, T @ f, 0) for i in range(m)])),
               dict(type='ineq', fun=lambda f: Ns @ f - p['nmin'], jac=lambda f: Ns), dict(type='ineq', fun=lambda f: p['nmax'] - Ns @ f, jac=lambda f: -Ns)]
        r = minimize(cost, f0, jac=True, constraints=con, method='SLSQP', options=dict(maxiter=60, ftol=1e-4))
        self.last = r.x if np.isfinite(r.x).all() else f0
        return self.last.reshape(m, 3), (G @ self.last - W)

    def act(self, arm, q, brush, cmd, ext=None, nf=None):
        """arm, q: measured joints; brush: measured pose7 wxyz; cmd: the finger command in force; ext: force of the bottle on the brush and its point
        (6, world), taken up at once instead of after the brush has turned -> new finger command"""
        p = self.p; im = self.im; q, cmd = np.asarray(q, float), np.asarray(cmd, float)
        im.set(np.asarray(arm, float), q, np.asarray(brush, float), dict(bottle=np.r_[5., 5., 1., 1, 0, 0, 0]), 0.)
        st = im.state(); Pa = R.from_rotvec(st['palm'][3:]); pp = st['palm'][:3]; Rb = Q(st['obj'][3:]); pb = st['obj'][:3]
        if self.rel0 is None:
            self.rel0 = (Pa.inv() * Rb, Pa.inv().apply(pb - pp)); self.tau0 = KP * (cmd - q); self.base = cmd.copy(); self.qref = q.copy()
        C = self.contacts(); fs = {c[0] for c in C}
        if len(C) < 2 or 1 not in fs or len(fs) < 2:
            return cmd, dict(n=len(C), lost=True)
        if p['little_close'] is not None and not self.l5:      # the little finger joins the running grip: straight, closing from its base until it touches, then loaded like the others (closed before, it tipped the loosely held brush)
            if 5 in fs:
                self.l5 = True; self.qref[16:20] = q[16:20]; self.tau0[16:20] = 0.; self.base[16:20] = q[16:20]
            elif self.k >= p['ramp']:
                a = np.radians(p['little_close']); d = a - self.base[16:20]; d[0] = d[0] if not self.l5s else 0.
                if np.abs(d).max() > .02 and not self.l5s:
                    self.base[16:20] += np.clip(d, -.07, .07)
                else:
                    self.l5s = True; self.base[16] = min(self.base[16] + .015, self.hi[16] - .02)
        cx = np.mean([Rb.inv().apply(c[1] - pb)[0] for c in C]); c0 = pb + Rb.apply([cx, 0, 0])
        Rt = Pa * self.rel0[0]; ct = pp + Pa.apply(self.rel0[1]) + Rt.apply([cx, 0, 0])
        ax = Rb.apply([1., 0, 0]); et = c0 - ct; er = (Rb * Rt.inv()).as_rotvec(); ea = (er @ ax) * ax; ep = er - ea
        ei = np.r_[et, ep]; w = min(1., (self.k + 1) / p['ramp'])
        self.I[:3] = np.clip(self.I[:3] + p['it'] * p['kt'] * Pa.inv().apply(et), -p['fi_max'], p['fi_max'])        # kept in the palm frame
        self.I[3:] = np.clip(self.I[3:] + Pa.inv().apply(p['ir'] * p['kr'] * ep + p['i_roll'] * p['kroll'] * ea), -p['mi_max'], p['mi_max'])
        de = np.zeros(3) if self.e0 is None else ep - self.e0; self.e0 = ep
        F = -p['kt'] * et - Pa.apply(self.I[:3]) + np.array([0, 0, 9.81 * p['mass']])
        Mo = -p['kr'] * ep - p['kroll'] * ea - Pa.apply(self.I[3:]) - p['dr'] * de + np.cross(pb + Rb.apply([.05, 0, 0]) - c0, [0, 0, 9.81 * p['mass']])
        if ext is not None:
            e = np.asarray(ext, float); F = F - e[:3]; Mo = Mo - np.cross(e[3:] - c0, e[:3])
        f, res = self.forces(C, F, Mo, c0, p['nf'] if nf is None else nf)
        tau = np.zeros(20)
        for (fi, _x, _n, J, _d), v in zip(C, f):
            tau += J.T @ v
        tau[2::4] *= p['j3'] or (2.2 if self.im.hand == 'sharpa' else 1.)            # Sharpa in PhysX: the third joint of a finger needs about twice the drive offset for the same load (measured)
        new = self.base.copy()
        for k in {c[0] for c in C}:
            j = slice(4 * k - 4, 4 * k); new[j] = (self.qref if p['spring'] else q)[j] + np.clip(((1 - w) * self.tau0[j] + w * tau[j]) / KP, -p['dq_max'], p['dq_max'])
        # neighbours through each other: turned apart at the abduction joints (+ is away from the thumb for both right hands), slowly
        d = 1e3 * self.col.distance(q); nb = {(1, 2): 4, (2, 3): 7, (3, 4): 9}; over = {k: max(0., p['sep_gap'] - float(d[i])) for k, i in nb.items()}; self.sp *= .985
        for (a_, b_), v in over.items():
            if p['beside'] and b_ == 4:
                self.sp[4] += p['sep'] * v; continue
            self.sp[a_] -= .5 * p['sep'] * v; self.sp[b_] += .5 * p['sep'] * v
        self.sp = np.clip(self.sp, -p['sep_max'], p['sep_max']); self.sp[4] = max(self.sp[4], 0.)
        if p['beside']:
            r_, l_ = slice(12, 16), slice(16, 20); t = q[r_] * [1, 1, 1, 1] - [.12, 0, .05, 0]; t[1] = q[13] + .06; u = min(1., (self.k + 1) / 25.); new[l_] = self.base[l_] + (t - self.base[l_]) * u
        if p['follow']:                               # ring finger that never reaches the handle: beside the middle finger, not curled on under the brush (Wuji2 e005993)
            self.off3 = 0 if 4 in fs else self.off3 + 1
            if self.off3 > 5:
                t = q[8:12] - [.05, 0, 0, 0]; t[1] = q[9] + .06; self.ring = (self.ring if self.ring is not None else new[12:16]) ; self.ring = self.ring + np.clip(t - self.ring, -.05, .05); new[12:16] = self.ring
            else:
                self.ring = None
        new[[5, 9, 13, 17]] += self.sp[1:]
        if p['leak'] > 0 and self.k > p['ramp']:      # give in slowly: the wanted grip and the springs follow the measured ones, else the force against a small slip grows until the brush is squeezed out (thumb 50 N)
            a_, rm, pm = p['leak'], Pa.inv() * Rb, Pa.inv().apply(pb - pp)
            rv = (rm * self.rel0[0].inv()).as_rotvec(); xa = rm.apply([1., 0, 0]); lr = a_ if p['leak_roll'] is None else p['leak_roll']; va = (rv @ xa) * xa; Ia = (self.I[3:] @ xa) * xa
            self.rel0 = (R.from_rotvec(a_ * (rv - va) + lr * va) * self.rel0[0], self.rel0[1] + a_ * (pm - self.rel0[1])); self.qref = self.qref + a_ * (q - self.qref); self.I *= 1. - a_; self.I[3:] += (a_ - lr) * Ia
        self.k += 1
        return np.clip(new, self.lo, self.hi), dict(n=len(C), l5=int(self.l5) + int(self.l5s), N=[round(float(-v @ c[2]), 1) for c, v in zip(C, f)], f=[int(c[0]) for c in C], res=round(float(np.linalg.norm(res[:3])), 2),
                                                   mres=round(float(np.linalg.norm(res[3:])), 3), turn=round(float(np.degrees(np.linalg.norm(ep))), 1), roll=round(float(np.degrees(er @ ax)), 1), slip_mm=round(1e3 * float(np.linalg.norm(et)), 1))


def serve(a):
    g = None
    for line in sys.stdin:
        try:
            k = json.loads(line)
            if k['op'] == 'start':
                g = ForceGrip(a.hand, k.get('par')) if g is None else g
                g.p = dict(PAR, **(k.get('par') or {})); g.k = 0; g.sp[:] = 0; g.off3 = 0; g.ring = None; g.l5 = g.l5s = False; g.rel0 = None; g.I[:] = 0; g.e0 = None; g.last = None; o = dict(ok=1)
            elif k['op'] == 'reach':
                o = dict(reach=[g.reach(k['arm'], w) for w in k['ways']])
            else:
                c, i = g.act(k['arm'], k['q'], k['brush'], k['cmd'], k.get('ext'), k.get('nf')); o = dict(cmd=c.tolist(), info=i)
        except Exception as e:  # noqa: BLE001
            o = dict(error=repr(e))
        print(json.dumps(o, default=float), flush=True)


def sim(a):
    from t37_hold import BR, Hold, state
    H = Hold(a.hand, a.mu); S = state(a.run, a.at); im = H.im; par = json.loads(a.par); far = dict(bottle=np.r_[5., 5., 1., 1, 0, 0, 0])
    v = im.M.jnt_dofadr[im.M.joint(im.task.obj_joint).id]; g = ForceGrip(a.hand, par)

    def fresh(n, show=False):
        g.k, g.rel0, g.e0, g.last = 0, None, None, None; g.I[:] = 0
        im.set(S['arm'], S['q'], S['brush'], far, 0., hand_t=S['cmd']); im.D.xfrc_applied[:] = 0; pc = im.state()['palm'].copy(); cmd = S['cmd'].copy(); ob = im.D.qpos[im.SQ:im.SQ + 7].copy()
        for k in range(n):
            s = im.state(); cmd, i = g.act(s['arm'], s['hand'], s['obj'], cmd); im.step(np.r_[pc, cmd])
            if k < 2:                                      # let the contacts of the recorded state settle
                im.D.qpos[im.SQ:im.SQ + 7] = ob; im.D.qvel[v:v + 6] = 0; mujoco.mj_forward(im.M, im.D)
            if show and k % 5 == 0:
                print('  ', k, i, 'measured', im.forces()[0].round(1))
        return pc, cmd
    pc, cmd = fresh(60, True); ax = Q(im.state()['obj'][3:]).apply([1., 0, 0]); e1 = np.cross(ax, [0, 0, 1.]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
    for th in np.arange(8) * np.pi / 4:
        pc, cmd = fresh(30); u = np.cos(th) * e1 + np.sin(th) * e2; held = 0.; tr = []
        for fo in (1, 2, 3, 5, 8):
            for _ in range(15):
                s = im.state(); b = s['obj']; im.D.xfrc_applied[im.SP, :3] = u * fo; im.D.xfrc_applied[im.SP, 3:] = np.cross(Q(b[3:]).apply(BR) + b[:3] - im.D.xipos[im.SP], u * fo)
                cmd, i = g.act(s['arm'], s['hand'], s['obj'], cmd); im.step(np.r_[pc, cmd])
            tr.append(i.get('turn', 999))
            if tr[-1] > 20:
                break
            held = fo
        print('  push', u.round(2), 'held N', held, 'turn', tr, i, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what'); ap.add_argument('--hand', default='sharpa'); ap.add_argument('--run'); ap.add_argument('--at', type=int, default=196)
    ap.add_argument('--mu', type=float, default=.75); ap.add_argument('--par', default='{}')
    a = ap.parse_args(); globals()[a.what](a)
