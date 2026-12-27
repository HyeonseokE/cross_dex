"""t43_squeeze_scissors with paired-demo skills (cross_dex/handson/skills/paired): per layout the author demo of the SAME layout gives
where the fingers sit in the rings, the palm pose at the insertion, the scissors way-points and cut pose, the stage lengths
(t43_pair.py); per hand a contact IK; per layout a CEM in MuJoCo (CPU). Writes one run-time plan per layout (t43_pskill.py).
  python t43_paired.py tune --hand wuji2 --eps e012298,e012231 --out <dir> --jobs 8 [--round 0]"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cross_dex.handson.skills.paired.cem import Space, cem  # noqa: E402
from cross_dex.handson.skills.paired.hand import PadHand  # noqa: E402
from cross_dex.handson.skills.paired.ik import contact_ik, table_top  # noqa: E402
from cross_dex.handson.skills.paired.se3 import T7, T7w, inv, mul  # noqa: E402
from cross_dex.handson.skills.paired.sim import ArmHandSim, TaskScene  # noqa: E402
import t43_pskill as K  # noqa: E402

DATA = Path(os.environ.get('T43_PAIRED_DATA', '/workspace/datasets/handson/paired/t43'))
HYPS = [dict(mu=m, mass=a, spring=k) for m, a, k in ((.6, 1, 1), (.45, 1, 1), (.9, 1, 1), (.7, 1.2, 1.5), (.6, 1.4, 1), (.6, .7, 1), (.6, 1, .5), (1.2, 1, 1))]   # .6: the creep along the fingers matches PhysX best
CAPS = dict(F=[((-.004, .020), (.018, .096), .0035), ((-.045, -.076), (-.045, -.032), .006), ((.005, -.076), (.005, -.032), .006),
               ((-.045, -.032), (.005, -.032), .006), ((-.045, -.076), (.005, -.076), .006)],
            M=[((-.004, .020), (-.018, .096), .0035), ((-.004, -.076), (-.004, -.032), .006), ((.046, -.076), (.046, -.032), .006),
               ((-.004, -.032), (.046, -.032), .006), ((-.004, -.076), (.046, -.076), .006)])


class T43(TaskScene):
    scene_xml = str(DATA / 'mjcf' / 't43_squeeze_scissors_scene_isaac.xml')
    obj, obj_joint, aux_joint, aux_body = 'd05_scissors_root_body', 'd05_scissors_root', 'd05_scissors_hinge', 'd05_scissors_moving'
    hyp0 = dict(mu=.9, mass=1., spring=1., kp=1.)

    def configure(self, s, h, robot):
        super().configure(s, h, robot)
        for g in s.geoms:
            if g.name.startswith('d05_'):
                g.mass = g.mass * h['mass']
        j = s.joint('d05_scissors_hinge')
        j.stiffness = np.array(j.stiffness) * h['spring']


SPACE = Space([  # name, start, sigma, low, high
    ('off0', 0, .006, -.06, .06), ('off1', 0, .006, -.06, .06), ('off2', 0, .006, -.05, .05),
    ('rot0', 0, .08, -.7, .7), ('rot1', 0, .08, -.7, .7), ('rot2', 0, .08, -.7, .7),
    ('th0', 0, .004, -.012, .012), ('th1', 0, .004, -.012, .012), ('ix0', 0, .004, -.012, .012), ('ix1', 0, .004, -.012, .012),
    ('dep', .004, .004, -.006, .020), ('sq', .010, .004, .002, .030), ('hg', .18, .08, .0, .45),
    ('hop', .04, .012, .02, .09), ('slow', 1., .2, .7, 2.), ('via2', 0, .015, -.02, .05),
    ('amp', 1., .12, .6, 1.3), ('cdz', 0, .006, -.02, .012), ('ramp', 7, 1.2, 4, 10), ('dwell', 2, 1.5, 0, 10), ('kz', .03, .04, 0, .3), ('live', .9, .6, 0, 2.99),
    ('scl', .9, .12, .5, 1.2), ('tilt', 0., .15, -.6, .9), ('sink', .006, .006, 0., .028), ('yaw', 0., .3, -1.4, 1.4)])
_SIM = {}


def make_sim(hand, h=None):
    xml = None if hand == 'wuji1' else str(sorted((DATA / 'mjcf').glob(f'rokae_{hand}_right_isaac_*.xml'))[0])
    return ArmHandSim(T43(), hand, h, robot_xml=xml)


def sim_of(hand, m=0):
    if (hand, m) not in _SIM:
        im = make_sim(hand, HYPS[m]); _SIM[hand, m] = (im, PadHand(im), K.HandChain(DATA / f'chain_{hand}.json'))
    return _SIM[hand, m]


def depth_fn(h):
    """signed distance of points in F to the scissors capsules at hinge h"""
    seg = [(np.r_[a, 0.], np.r_[b, 0.], r) for a, b, r in CAPS['F']] + [(K.m2f(np.r_[a, 0.], h), K.m2f(np.r_[b, 0.], h), r) for a, b, r in CAPS['M']]

    def f(L):
        d = []
        for a, b, r in seg:
            t = np.clip((L - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
            d.append(np.linalg.norm(L - a - t[:, None] * (b - a), axis=1) - r)
        return np.min(d, 0)
    return f


def context(hand, ep):
    P = json.loads((DATA / 'pair' / f'{ep}.json').read_text()); L = json.loads((DATA / 'layouts.json').read_text())[ep]
    im, H, ch = sim_of(hand); im.set(L['arm0'], np.zeros(20), L['scissors0'], table_z=L['table_z'], trig=P['h0'])
    im._q0 = im.D.qpos.copy(); im._top = table_top(im); st0 = dict(im.state(), table_z=L['table_z'], h0=P['h0'], hand_t=np.zeros(20))
    return P, st0


def insertion_ik(hand, ep):
    """palm + fingers at the insertion: thumb and index pads where the author's were in the two rings (open scissors), the other
    pads near the author's, palm near the author's, clear of the scissors and the table"""
    P, st0 = context(hand, ep); im, H, _c = sim_of(hand); I = P['ins']; G = np.asarray(I['palm']); h0 = P['h0']
    pads = np.asarray(I['pads'], float).copy()
    pads[1] = K.m2f(R.from_rotvec([0, 0, -I['h']]).apply(pads[1] - K.HINGE_P) + K.HINGE_P, h0)      # index moves with its ring
    # inside the holes with room for the finger (hole half widths 19 x 16 mm, finger radius ~8 mm)
    pads[0] = np.r_[np.clip(pads[0][:2], [-.029, -.061], [-.011, -.047]), min(pads[0][2], .002)]
    m = R.from_rotvec([0, 0, -h0]).apply(pads[1] - K.HINGE_P) + K.HINGE_P
    pads[1] = K.m2f(np.r_[np.clip(m[:2], [.012, -.061], [.030, -.047]), min(m[2], .002)], h0)
    pts = {0: (pads[0], .0015), 1: (pads[1], .0015), **{f: (np.r_[pads[f][:2], max(pads[f][2], .02)], .02) for f in (2, 3, 4)}}
    r = contact_ik(im, H, {}, (G[:3, 3], R.from_matrix(G[:3, :3])), st0['obj'], im._top, depth_fn(h0), hold=[], points=pts,
                   prior=(.02, .2), follow_from=9, q0=im._q0, starts=4, bounds=(.08, 1.0), table_gap=.001)
    c = H.fk(r['q'])[0]; cb = r['palm'][1].apply(c) + r['palm'][0]
    return dict(T=np.r_[r['palm'][0], r['palm'][1].as_rotvec()], q=r['q'], pads=pads, err=1e3 * np.linalg.norm(cb - pads, axis=1)[:2], pen=r['pen'], x=r['x'][:6], cost=r['cost'])


def plan_of(x, hand, P, G, H):
    """tuned values -> run-time plan"""
    v = SPACE.asdict(x); T0 = K.pose(G['T'])
    T = (T0[0] + [v['off0'], v['off1'], v['off2']], T0[1] * R.from_rotvec([v['rot0'], v['rot1'], v['rot2']])); TI = inv(T)
    pf = lambda p: TI[0] + TI[1].apply(p)   # noqa: E731
    c = np.zeros((5, 3)); th = G['pads'][0] + [v['th0'], v['th1'], -v['dep']]; h0 = P['h0']
    ixm = R.from_rotvec([0, 0, -h0]).apply(G['pads'][1] - K.HINGE_P) + K.HINGE_P + [v['ix0'], v['ix1'], -v['dep']]
    keep = {f: T0[1].apply(H.fk(G['q'])[0][f]) + T0[0] for f in (2, 3, 4)}
    for f in keep:
        c[f] = pf(keep[f])
    c[0], c[1] = pf(th), pf(K.m2f(ixm, h0)); qg = H.reach(c, G['q'], G['q'], [0, 1, 2, 3, 4], w=.004)
    # open: same place, tips lifted out of the rings by bending less is not needed (hop clears them): the insertion shape itself
    # grip at the holding hinge hg: thumb on the fixed ring's inner bar (F x -1 mm surface), index on the moving ring's inner bar
    # (M x 2 mm surface), both pressed sq deep
    rt, ri = H.r[0], H.r[1]
    g = c.copy(); g[0] = pf(np.r_[.005 - .006 - rt + v['sq'], th[1], th[2]]); g[1] = pf(K.m2f(np.r_[-.004 + .006 + ri - v['sq'], ixm[1], ixm[2]], v['hg']))
    qs = H.reach(g, qg, qg, [0, 1], w=.004)
    # sink: once the rings hang in the hand, the tips go further through them (author tips 25-30 / 17-25 mm deep while cutting)
    g2 = g.copy(); dz = np.array([0, 0, -v['sink']])
    for f in (0, 1):
        g2[f] = pf(T[0] + T[1].apply(g[f]) + dz)
    qd = H.reach(g2, qs, qs, [0, 1], w=.004)
    # what one palm pose cannot reach: insertion pads, grip pads (m)
    e1, e2 = H.fk(qg)[0], H.fk(qs)[0]; err = [np.linalg.norm(e1[0] - c[0]), np.linalg.norm(e1[1] - c[1]), np.linalg.norm(e2[0] - g[0]), np.linalg.norm(e2[1] - g[1])]
    t = P['t']; near = int(np.clip(t['lift'] - t['near'], 22, 34)); way = []
    for M in P['via'] + [P['hang']['T']]:
        M = np.asarray(M); way.append(np.r_[M[:3, 3] + [0, 0, v['via2']], R.from_matrix(M[:3, :3]).as_rotvec()])
    way[-1][2] = max(way[-1][2], .05)
    for w, f in zip(way, (0., .5, 1.)):      # blades raised a little more than the author's (rings hang on the fingers)
        w[3:] = (R.from_rotvec(w[3:]) * R.from_rotvec([v['tilt'] * f, 0, 0])).as_rotvec()
        w[3:] = (R.from_euler('z', v['yaw'] * f) * R.from_rotvec(w[3:])).as_rotvec()      # heading of the cut is free
    lin = sum(np.linalg.norm(b[:3] - a[:3]) for a, b in zip([np.zeros(6)] + way[:-1], way))
    F0 = np.asarray(P['F0']); y = np.arctan2(F0[1, 0], F0[0, 0]); R0 = R.from_euler('z', -y) * R.from_matrix(F0[:3, :3])
    Rs = [R0] + [R.from_rotvec(w[3:]) for w in way]; ang = sum((a.inv() * b).magnitude() for a, b in zip(Rs[:-1], Rs[1:]))
    carry = int(max(10, t['cut'] - t['lift'], v['slow'] * lin / .010, v['slow'] * ang / .06))
    return dict(hand=hand, episode=P['episode'], T=np.r_[T[0], T[1].as_rotvec()].tolist(), qo=qg.tolist(), qg=qg.tolist(), qs=qs.tolist(), qd=qd.tolist(), back=.03,
                approach=P['approach'], hop=v['hop'], N=dict(approach=24, reach=near, close=12, carry=carry), way=[w.tolist() for w in way],
                cut=dict(amp=v['amp'], dz=v['cdz'], ramp=int(round(v['ramp'])), dwell=int(round(v['dwell'])), stall=6, middle=True, kz=v['kz'], live=int(v['live']), scl=v['scl']), x=np.asarray(x, float).tolist(), ik_err=[float(e) for e in err])


class Counter:
    """the native predicate (d_collection_env._update_d05_cut_state) on control steps: lifted >= 3.5 cm, both halves touched"""

    def __init__(s, top):
        s.top, s.cuts, s.ph, s.off, s.ok = top, 0, 0, 0, False

    def __call__(s, z, h, ff, fm):
        act = z - s.top >= .035 and ff > .02 and fm > .02
        if not act:
            s.off += 1
            if s.off >= 4:
                s.ph = 0 if s.cuts < 3 else s.ph
        else:
            s.off = 0
            if s.ph in (0, 1) and h >= .52:
                s.ph = 2
            elif s.ph == 2 and h <= .20:
                s.cuts += 1; s.ph = 3 if s.cuts >= 3 else 1
        s.ok = s.cuts >= 3 and act


def half_forces(im):
    ff = fm = 0.; f = np.zeros(6)
    for i in range(im.D.ncon):
        c = im.D.contact[i]; a, b = im.M.geom_bodyid[c.geom1], im.M.geom_bodyid[c.geom2]
        for x, y in ((a, b), (b, a)):
            if y in im.OBJ and (x in im.FB or x == im.PALM):
                mujoco.mj_contactForce(im.M, im.D, i, f)
                if y == im.TR:
                    fm += f[0]
                else:
                    ff += f[0]
    return ff, fm


def rollout(hand, m, plan, st0, maxn=380):
    im, H, ch = sim_of(hand, m); im.set(st0['arm'], st0['hand'], st0['obj'], table_z=st0['table_z'], trig=st0['h0'], hand_t=st0['hand_t'])
    sk = K.Skill43(plan, ch, st0); cn = Counter(im._top if hasattr(im, '_top') else table_top(im)); o = []; e = 0
    for _ in range(maxn):
        s = im.state(); ff, fm = half_forces(im); cn(s['obj'][2], s['trig'], ff, fm)
        c, n = sk.act(dict(s, h=s['trig'], cuts=cn.cuts, phase=cn.ph)); im.step(c)
        o.append(dict(s, tag=n, cmd=c, ff=ff, fm=fm, cuts=cn.cuts, ph=cn.ph))
        if cn.ok:
            break
        if n == 'carry' and s['obj'][2] - st0['obj'][2] < .012 and sk.k >= sk.clock.b[4] - 1:
            break
        if n == 'cut':
            e += 1
            if e > 75 or s['obj'][2] - st0['obj'][2] < .012:
                break
    return o, cn, sk


def cost(o, cn, sk, x, st0):
    v = SPACE.asdict(x); nm = np.linalg.norm; z0 = st0['obj'][2]; T = lambda n: [s for s in o if s['tag'] == n]  # noqa: E731
    cl, ca, cu = T('close'), T('carry'), T('cut'); d = {}
    rise = max([s['obj'][2] - z0 for s in ca] or [0.]); end = o[-1]['obj'][2] - z0
    push = nm(cl[0]['obj'][:2] - st0['obj'][:2]) if cl else .1
    rel = lambda s: mul(inv(T7(s['obj'])), T7w(s['palm']))  # noqa: E731
    slip = 0.
    if ca:
        A, B = rel(ca[0]), rel(ca[-1]); slip = nm(A[0] - B[0]) / .01 + (A[1].inv() * B[1]).magnitude() / .3
    held = np.mean([(s['ff'] > .05) + (s['fm'] > .05) for s in ca]) / 2 if ca else 0.
    g = 5.
    if cu:
        G, C = sk.way[-1], T7(cu[0]['obj']); g = nm(G[0] - C[0]) / .02 + (G[1].inv() * C[1]).magnitude() / .2
    op = sum(1 for a, b in zip(cu[:-1], cu[1:]) if b['ph'] == 2 and a['ph'] != 2)
    crp = 0.
    if len(cu) > 5:      # scissors creeping along the fingers while cutting (jams in PhysX)

        zz = [mul(inv(T7(s['obj'])), T7w(s['palm']))[0][2] for s in cu]; crp = min((max(zz) - min(zz)) / .02, 6.)
    al = np.array([s['arm'] for s in ca + cu]) if ca else np.zeros((1, 7)); im = sk.im
    lim = float(np.clip(.08 - np.minimum(al - im.LO[:7], im.HI[:7] - al).min(1), 0, .08).mean() / .08)
    hc = [s['trig'] for s in cu if s['obj'][2] - z0 > .02]; swing = 0.
    if hc:     # partial credit: how far the hinge got towards the next threshold while both halves are touched
        swing = min(1., max(hc[-40:]) / .54) if cn.ph in (0, 1) else min(1., (.9 - min(hc[-20:])) / .7)
    sag = 0.
    if cu:      # droop of the scissors at the cut start: blades should point up as asked
        sag = max(0., np.degrees(np.arcsin(np.clip(sk.way[-1][1].as_matrix()[2, 1], -1, 1)) - np.arcsin(np.clip(T7(cu[0]['obj'])[1].as_matrix()[2, 1], -1, 1))))
    dp = [sk.depth(T7(s['obj']), T7w(s['palm']), s['hand']) for s in cu[:1]]      # tips through the rings when the first opening starts
    arr = nm(cl[0]['cmd'][:3] - cl[0]['palm'][:3]) if cl else .05
    d.update(arrive=min(arr / .004, 6.), sag=min(sag / 12, 4), deep=3 * float(np.clip((.012 - np.min(dp)) / .012, 0, 1.5)) if dp else 4.5, swing=2 * (1 - swing) * (not cn.ok), touch=3 * (1 - np.mean([(s['ff'] > .02) and (s['fm'] > .02) for s in cu])) if cu else 3., lift=10 * (1 - min(max(rise, 0), .05) / .05), drop=6 * (end < .035), cuts=5 * (3 - cn.cuts) - 1.5 * min(op, 3 - cn.cuts) * (cn.cuts < 3),
             held=4 * (1 - held), push=min(push / .015, 4), slip=min(.5 * slip, 5), creep=crp, goal=min(.5 * g, 5), limit=2 * lim, len=len(o) / 60 if cn.ok else 5.,
             human=.25 * nm([v[k] / .01 for k in ('off0', 'off1', 'off2')]) + .25 * nm([v[k] / .15 for k in ('rot0', 'rot1', 'rot2')]) + .15 * nm([v[k] / .008 for k in ('th0', 'th1', 'ix0', 'ix1')]) + .2 * abs(v['via2']) / .015 + 1.2 * abs(v['tilt']) + .5 * abs(v['yaw']))
    return float(sum(d.values())), dict(d, _ok=bool(cn.ok), _cuts=cn.cuts, _n=len(o), _rise=rise)


def job(a):
    hand, ep, G, st0, P, m, x = a
    try:
        im, H, _c = sim_of(hand, m)
        plan = plan_of(x, hand, P, G, H); o, cn, sk = rollout(hand, m, plan, st0); sk.im = im
        c = cost(o, cn, sk, x, st0); e = min(sum(plan['ik_err']) / .008, 6.)
        return c[0] + e, dict(c[1], ik=e)
    except (np.linalg.LinAlgError, ValueError):
        return 99., {}


def human(v):
    nm = np.linalg.norm
    return .25 * nm([v[k] / .01 for k in ('off0', 'off1', 'off2')]) + .25 * nm([v[k] / .15 for k in ('rot0', 'rot1', 'rot2')]) + .15 * nm([v[k] / .008 for k in ('th0', 'th1', 'ix0', 'ix1')])


def arm_reach(im, q, targets, it=45):
    """the controller's damped least squares arm IK, kinematic, along palm targets; -> [(position error m, rotation error rad, smallest joint margin rad)]"""
    M, D = im.M, im.D; out = []; D.qpos[:] = im._q0; D.qpos[im.QA] = q
    for p, Rt in targets:
        Rm = Rt.as_matrix()
        for _ in range(it):
            mujoco.mj_kinematics(M, D); mujoco.mj_comPos(M, D); mujoco.mj_jacBody(M, D, im.jp, im.jr, im.PALM); J = np.vstack([im.jp, im.jr])[:, im.VA]
            e = np.r_[p - D.xpos[im.PALM], R.from_matrix(Rm @ D.xmat[im.PALM].reshape(3, 3).T).as_rotvec()]
            D.qpos[im.QA] = np.clip(D.qpos[im.QA] + np.clip(J.T @ np.linalg.solve(J @ J.T + .04 ** 2 * np.eye(6), e), -.12, .12), im.LO, im.HI)
        a = D.qpos[im.QA]; out.append((float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:])), float(np.minimum(a - im.LO, im.HI - a).min())))
    return out


def reach_cost(im, plan, st0):
    """arm errors at the insertion and at the cut pose (grip kept), in the units of the kinematic search (~mm)"""
    T, O = K.pose(plan['T']), T7(st0['obj']); y = O[1].as_matrix(); Y = (O[0], R.from_euler('z', np.arctan2(y[1, 0], y[0, 0])))
    G = mul(O, T); pre = (G[0] + [0, 0, .06], G[1]); C = mul(mul(Y, K.pose(plan['way'][-1])), T)
    r = arm_reach(im, st0['arm'], [pre, G, C]); c = 0.
    for (e, w, m), k in zip(r[1:], (1., .5)):
        c += k * (1e3 * e + 60 * w + 60 * max(0., .06 - m))
    return c, r


def job_ik(a):
    """kinematics only: one palm pose near the author's from which both the insertion and the grip are reachable, above the table"""
    hand, ep, G, st0, P, m, x = a; im, H, _c = sim_of(hand); plan = plan_of(x, hand, P, G, H); T = K.pose(plan['T']); O = T7(st0['obj']); pen = 0.
    if not hasattr(im, '_top'):
        context(hand, ep)
    for q in (plan['qg'], plan['qs']):
        im.D.qpos[:] = im._q0; H.D.qpos[:] = im._q0; H.fk(np.asarray(q)); W_ = mul(O, T); A = W_[1].as_matrix() @ H.D.xmat[H.P].reshape(3, 3).T
        for b in H.G:
            for g in H.G[b]:
                z = ((H.pts[g] @ H.D.geom_xmat[g].reshape(3, 3).T + H.D.geom_xpos[g] - H.D.xpos[H.P]) @ A.T)[:, 2].min() + W_[0][2]
                pen = max(pen, im._top - z)
    e = 1e3 * np.array(plan['ik_err'])
    ra, rr = reach_cost(im, plan, st0)
    return float(e.sum() / 2 + max(0, 1e3 * pen) + human(SPACE.asdict(x)) + .5 * abs(x[SPACE.index('yaw')[0]]) + abs(x[SPACE.index('tilt')[0]]) + ra), dict(_ok=e.max() < 3 and pen < .002, e=e.round(1).tolist(), pen=1e3 * pen, arm=[(round(1e3 * u[0], 1), round(np.degrees(u[1]), 1), round(u[2], 2)) for u in rr])


ROB = (0, 1, 2, 3)      # friction .9 / 1.2 / .7 / .5: hypotheses of the robust second search


def job_rob(a):
    """mean + 0.5 std over the friction hypotheses; stops early when the nominal one is far off"""
    hand, ep, G, st0, P, m, x = a
    if m != 0:
        return job(a)
    r = [job((hand, ep, G, st0, P, 0, x))]
    if r[0][0] > 30:
        return r[0][0] + 10, dict(r[0][1], _ok=False)
    r += [job((hand, ep, G, st0, P, k, x)) for k in ROB[1:]]
    c = np.array([v[0] for v in r])
    return float(c.mean() + .5 * c.std()), dict(r[0][1], _ok=all(v[1].get('_ok', False) for v in r), _nok=sum(v[1].get('_ok', False) for v in r))


def first(a):
    hand, ep = a; warnings.filterwarnings('ignore'); P, st0 = context(hand, ep); return P, st0, insertion_ik(hand, ep)


def final(a):
    hand, ep, G, st0, P, x = a; H = sim_of(hand)[1]; plan = plan_of(x, hand, P, G, H); o, cn, _s = rollout(hand, 0, plan, st0)
    return plan, dict(cuts=cn.cuts, n=len(o), h=[round(s['trig'], 2) for s in o[::6]], z=[round(float(s['obj'][2] - st0['obj'][2]), 3) for s in o[::6]], tag=[s['tag'][:2] for s in o[::6]])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['tune', 'ik']); ap.add_argument('--hand', required=True)
    ap.add_argument('--eps', required=True); ap.add_argument('--out', type=Path, required=True); ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--round', type=int, default=0); ap.add_argument('--iters', type=int, default=10); ap.add_argument('--n', type=int, default=160)
    ap.add_argument('--iters2', type=int, default=8); ap.add_argument('--n2', type=int, default=80); ap.add_argument('--x0', default='', help='start from the plan of this round (skips the nominal search)')
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); ctx = mp.get_context('fork')
    for ep in a.eps.split(','):
        t = time.time()
        if a.mode == 'tune' and (a.out / f'{ep}_r{a.round}.json').exists():
            continue
        try:
            one(a, ep, ctx, t)
        except Exception:
            import traceback
            print('ERR', ep, traceback.format_exc()[-900:], flush=True)
    print('TUNE DONE', a.hand, flush=True)


def one(a, ep, ctx, t):
        with ctx.Pool(a.jobs) as po:
            P, st0, G = po.apply(first, ((a.hand, ep),))
            print('IK', a.hand, ep, 'pad err mm', G['err'].round(1).tolist(), 'pen %.1f' % G['pen'], 'palm shift mm', (1e3 * G['x'][:3]).round().tolist(), 'deg', np.degrees(G['x'][3:6]).round().tolist(), '%.0fs' % (time.time() - t), flush=True)
            if a.mode == 'ik':
                print('   start', po.apply(final, ((a.hand, ep, G, st0, P, SPACE.x0),))[1], flush=True); return
            args = lambda L: [(a.hand, ep, G, st0, P, m, x) for m, x in L]   # noqa: E731
            lg = lambda s: print('  ', s, flush=True)   # noqa: E731
            x0, ev = None, 0
            if a.x0:
                f = a.out / f'{ep}_r{a.x0}.json'
                x0 = np.asarray(json.loads(f.read_text())['x'], float) if f.exists() else None
            if x0 is None:
                act = [k[:3] in ('off', 'rot', 'th0', 'th1', 'ix0', 'ix1', 'dep', 'hg', 'til', 'yaw') for k in SPACE.keys]
                r = cem(lambda L: po.map(job_ik, args(L), chunksize=4), Space([(k, x, 2 * g, lo, hi) for k, x, g, lo, hi in zip(SPACE.keys, SPACE.x0, SPACE.sg, SPACE.lo, SPACE.hi)]), 14, 320, 1, lambda i: False, seed=a.round, top=1, active=act); z = r['x']
                print('   reach: pads insertion / grip mm', r['info'][0].get('e'), 'table mm %.1f' % r['info'][0].get('pen', 0), 'cost %.1f' % r['J'], 'arm insertion / cut (mm, deg, margin)', r['info'][0].get('arm', [])[1:], flush=True)
                S1 = Space([(k, x, g, lo, hi) for k, x, g, lo, hi in zip(SPACE.keys, z, SPACE.sg, SPACE.lo, SPACE.hi)])
            if x0 is None:      # nominal search until a few candidates succeed, then the robust search around the best
                for sd in range(3):
                    r = cem(lambda L: po.map(job, args(L), chunksize=1), S1, a.iters, a.n, 4, lambda i: i.get('_ok', False), seed=10 * a.round + sd, log=lg, top=14)
                    ev += r['evals']
                    if x0 is None or r['J'] < bj:
                        x0, bj = r['x'], r['J']
                    print('   nominal search', sd, 'J %.1f' % r['J'], 'ok', r['good'], flush=True)
                    if sum(r['good']) >= 3:
                        break
            sp = Space([(k, x, .6 * g, lo, hi) for k, x, g, lo, hi in zip(SPACE.keys, x0, SPACE.sg, SPACE.lo, SPACE.hi)])
            r = cem(lambda L: po.map(job_rob, args(L), chunksize=1), sp, a.iters2, a.n2, len(HYPS), lambda i: i.get('_ok', False), seed=a.round, log=lg, top=6)
            r['evals'] += ev
            plan, tr = po.apply(final, ((a.hand, ep, G, st0, P, r['x']),))
        plan.update(J=r['J'], ok_hyps=int(sum(r['good'])), evals=r['evals'], round=a.round, sim=tr, params=SPACE.asdict(r['x']))
        (a.out / f'{ep}_r{a.round}.json').write_text(json.dumps(plan)); print('   traj', json.dumps(tr), flush=True)
        print('TUNED', a.hand, ep, 'J %.2f' % r['J'], 'ok hyps %d/8' % sum(r['good']), 'steps', tr['n'], 'cuts', tr['cuts'], {k: round(v, 2) for k, v in r['info'][0].items() if not k.startswith('_') and v > .1}, '%.0fs' % (time.time() - t), flush=True)


if __name__ == '__main__':
    main()
