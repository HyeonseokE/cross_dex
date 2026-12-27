"""t45_stir_pot with paired-demo skills (cross_dex/handson/skills/paired): every layout uses the author demo of the SAME layout.

Task part (scene, demo parameters). Hulls of pot / spoon are the PhysX cooked ones (evodex runs/hull45.pkl); friction as in the
benchmark (combine mode max: spoon 1.2 / 1.0, pot 1.4 / 1.1).
  scene    python t45_paired.py scene              write <DATA>/mjcf/t45_scene_mj.xml (table, pot, spoon, dummy bases)
  replay   python t45_paired.py replay --eps 5800  author Wuji1 commands (right arm) in this simulator: check of the model
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R, RotationSpline, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cross_dex.handson.skills.paired import demo as DM  # noqa: E402
from cross_dex.handson.skills.paired.cem import Space, cem  # noqa: E402
from cross_dex.handson.skills.paired.follow import ObjectFollower, StageClock, between  # noqa: E402
from cross_dex.handson.skills.paired.hand import HAND, PadHand, geom_points, joint_names  # noqa: E402
from cross_dex.handson.skills.paired.ik import contact_ik  # noqa: E402
from cross_dex.handson.skills.paired.se3 import T7, T7w, ease, inv, mul, row, to7  # noqa: E402
from cross_dex.handson.skills.paired.sim import ArmHandSim, TaskScene  # noqa: E402

DATA = Path(os.environ.get('T45_PAIRED_DATA', '/workspace/datasets/handson/paired/t45'))
STATES = Path(os.environ.get('T45_STATES', '/workspace/datasets/handson/physx_wuji1/physx_wuji1_states'))
EEF = Path(os.environ.get('T45_EEF52', '/workspace/datasets/handson/physx_wuji1/eef52'))
SCENE = DATA / 'mjcf' / 't45_scene_mj.xml'
HEAD = np.array([0, 0, -.10])          # spoon head point of the benchmark (spoon frame)
TOP = .89
BASE = dict(right=((-.75, -.065, 1.34), (.7071067812, .7071067812, 0, 0)), left=((-.75, .065, 1.34), (-.7071067812, .7071067812, 0, 0)))


def write_scene():
    H = pickle.load(open(DATA / 'hull45.pkl', 'rb'))
    s = mujoco.MjSpec()
    s.modelname = 't45_paired'
    w = s.worldbody
    t = w.add_body(name='table', pos=[-.15, 0, TOP - .03])
    t.add_geom(name='table_top', type=mujoco.mjtGeom.mjGEOM_BOX, size=[.42, .70, .03])
    for sd, (p, q) in BASE.items():
        w.add_body(name=f'base_{sd}', pos=p, quat=q)
    for name, body, sc, mass in (('dutch_oven', 'pot', .78, 2.8), ('spoon', 'spoon', 1., .08)):
        b = w.add_body(name=body, pos=[0, 0, 2.])
        b.add_freejoint(name=f'{body}_root')
        V = [np.asarray(v) * sc for cs in H[name].values() for v in cs]
        vol = sum(ConvexHull(v).volume for v in V)
        for i, v in enumerate(V):
            m = s.add_mesh(name=f'{body}_{i}')
            m.uservert = v[ConvexHull(v).vertices].ravel().tolist()
            b.add_geom(name=f'{body}_hull{i}', type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'{body}_{i}', density=mass / vol)
    s.compile()
    SCENE.write_text(s.to_xml())
    print('wrote', SCENE)


class T45(TaskScene):
    scene_xml = str(SCENE)
    obj, obj_joint = 'spoon', 'spoon_root'
    free = dict(pot=('pot', 'pot_root'))
    hyp0 = dict(mu=1.1, mass=1., trig=1., kp=1., com=0.)

    def configure(self, s, h, robot):
        super().configure(s, h, robot)
        for g in s.body('spoon').geoms:
            g.density *= h['mass']


class T45L(T45):
    """left arm: the pot is the object"""
    obj, obj_joint = 'pot', 'pot_root'
    free = dict(spoon=('spoon', 'spoon_root'))


def make_sim(hand, h=None, side='right', sub=4):
    xml = [f for f in sorted((DATA / 'mjcf').glob(f'rokae_{hand}_{side}_isaac_*.xml')) if 'scene' not in f.name][0]
    return ArmHandSim((T45 if side == 'right' else T45L)(), hand, h, side=side, robot_xml=str(xml), sub=sub)


def load(ep, side='right'):
    o, k = ('spoon', 'pot') if side == 'right' else ('dutch_oven', 'spoon')
    h = DM.load_demo(STATES, f'e{ep:06d}', obj=('body', '/' + o), others={k: ('body', '/' + ('dutch_oven' if k == 'pot' else k))}, table='/dutch_oven', side=side)
    h['table'] = np.tile([-.15, 0, TOP - .03, 1, 0, 0, 0], (len(h['obj']), 1))
    f = EEF / f'e{ep:06d}.npz'
    if f.exists():
        h['cmd'] = np.load(f)['actions'][:, slice(0, 26) if side == 'right' else slice(26, 52)]
    return h


# ------------------------------------------------------------------ geometry
_H, _SIM = {}, {}


def planes(name):
    """facet planes (A, b) of every convex piece, A x + b <= 0 inside; body frame"""
    if name not in _H:
        H = pickle.load(open(DATA / 'hull45.pkl', 'rb'))[name]
        sc = .78 if name == 'dutch_oven' else 1.
        _H[name] = []
        for v in (np.asarray(v) * sc for cs in H.values() for v in cs):
            e = ConvexHull(v).equations
            _H[name].append((np.unique(e.round(6), axis=0), v.min(0) - .002, v.max(0) + .002))
    return _H[name]


def hull_depth(name, L):
    """signed distance-like depth of points (body frame) to the union of convex pieces (only exact near / inside them)"""
    o = np.full(len(L), .01)
    for e, lo, hi in planes(name):
        k = np.flatnonzero(((L > lo) & (L < hi)).all(1))
        if len(k):
            o[k] = np.minimum(o[k], (L[k] @ e[:, :3].T + e[:, 3]).max(1))
    return o


def snap(p, d):
    """surface point and outward normal of the spoon where the ray p + t d leaves it (d: unit direction, spoon frame)"""
    best = (-1, None)
    for e, _lo, _hi in planes('spoon'):
        nd, c = e[:, :3] @ d, e[:, :3] @ p + e[:, 3]
        t0, t1, n1 = -np.inf, np.inf, None
        for a, b, n in zip(nd, c, e[:, :3]):
            if abs(a) < 1e-9:
                if b > 1e-6:
                    t0 = np.inf
                continue
            t = -b / a
            if a > 0 and t < t1:
                t1, n1 = t, n
            elif a < 0:
                t0 = max(t0, t)
        if t1 > t0 and t1 > best[0]:
            best = (t1, n1)
    return None if best[1] is None else (p + best[0] * d, best[1])


# ------------------------------------------------------------------ demo parameters
def runs(x):
    """[(start, end)] of the True runs"""
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(x, int), 0]))
    return list(zip(e[::2], e[1::2]))


def start_of(h):
    """(spoon xy, pot xy, spoon heading) at the start"""
    a = T7(h['obj'][0])[1].apply([0, 0, 1.])
    return h['obj'][0, :2], h['others']['pot'][0, :2], np.arctan2(a[1], a[0])


def extract(h):
    """all skill parameters of one demo: pick contacts (thumb against fingers across the bowl / neck), spoon path to the pot, release pose,
    hand path to the standing handle, handle contacts, stirring circle, stage lengths"""
    im = _SIM.setdefault('author', make_sim('wuji1'))
    S, P, n = h['obj'], h['others']['pot'], len(h['obj'])
    T = [T7(s) for s in S]
    rel = DM.rel_palm(h)
    hd = np.array([p + r.apply(HEAD) for p, r in T]) - P[:, :3]
    ct = [DM.touch(im, h, i, dmax=.0025) for i in range(n)]
    nf = np.array([len({k[0] for k in c if k[0]}) for c in ct])
    L = int(np.argmax(S[:, 2] > S[0, 2] + .01))
    # stirring: the head keeps turning about the pot axis inside the valid ring
    ang, rad = np.unwrap(np.arctan2(hd[:, 1], hd[:, 0])), np.linalg.norm(hd[:, :2], axis=1)
    w = np.degrees(np.abs(ang[45:] - ang[:-45]))
    ring = (rad < .07) & (hd[:, 2] < .13)
    st = next((i for i in range(L + 10, n - 45) if w[i] > 150 and nf[i] >= 2 and ring[i:i + 45].mean() > .9), None)
    if st is None:
        return dict(id=h['id'], ok1=False, ok2=False, why='no stirring', start=start_of(h))
    held = nf >= 2
    free = [r for r in runs(~held[:st]) if r[1] - r[0] >= 5 and r[0] > L and ring[r[1] - 1]]
    o = dict(id=h['id'], n=n, L=L, st=st, ok1=False, ok2=False)
    o['start'] = start_of(h)
    # pick contacts: frames about the lift with the thumb against another fingertip, spoon still flat
    A = {}
    for i in range(max(0, L - 8), min(n, L + 8)):
        tip = {k[0]: v for k, v in ct[i].items() if k[0] and k[1] == 4}
        if 1 in tip and abs(T[i][1].as_matrix()[2, 0]) < .55:
            f = [k for k in tip if k > 1 and tip[k][1][0] * tip[1][1][0] < 0]
            if f and abs(tip[1][2][0]) > .5:
                for k in [1] + f:
                    A.setdefault(k, []).append((i, tip[k][1]))
    if 1 in A and any(k > 1 and len(v) >= 2 for k, v in A.items()):
        i1 = A[1][len(A[1]) // 2][0]
        z = {k: float(np.median([p[2] for _i, p in v])) for k, v in A.items() if len(v) >= 2 or k == 1}
        o.update(ok1=True, pick=dict(side=float(np.sign(np.median([p[0] for _i, p in A[1]]))), z=z, palm=rel[i1], frame=i1))
        ap, _t, a = DM.approach(rel, i1)
        o['pick']['approach'], o['pick']['near'] = ap, a
    # release and the hand's way to the handle
    if free:
        rl, reg = free[0][0] - 1, free[-1][1]
        o.update(rl=rl, reg=reg, drop=(T[rl][0] - P[rl, :3], T[rl][1]), drop_head=hd[rl], settle=(T[reg - 2][0] - P[reg - 2, :3], T[reg - 2][1]),
                 via=[(T[k][0] - P[0, :3], T[k][1]) for k in (int(round(L + (rl - L) * f)) for f in (1 / 3, 2 / 3))],
                 in_pot=bool(rad[reg - 2] < .06 and hd[reg - 2, 2] < .09))
        G = {}
        for i in range(reg, min(reg + 25, n)):
            for k, v in ct[i].items():
                if k[0] and k[1] == 4 and abs(v[2][2]) < .7:
                    G.setdefault(k[0], []).append(v)
        G = {k: (np.median([x[1] for x in v], 0), np.mean([x[2] for x in v], 0)) for k, v in G.items() if len(v) >= 5}
        if 1 in G and G[1][0][2] > -.03:
            t = G[1][1] * [1, 1, 0]
            t /= np.linalg.norm(t)
            f = [k for k in G if k > 1 and G[k][1] @ t < -.2 and G[k][0][2] > -.035]
            if f:
                ax = np.eye(3)[int(np.argmax(np.abs(t[:2])))]
                i2 = min(reg + 8, n - 1)
                ap, _t, a = DM.approach(rel, i2)
                o.update(ok2=o['in_pot'], grip=dict(dir=ax * np.sign(t @ ax), z={k: float(G[k][0][2]) for k in [1] + f}, palm=rel[i2], approach=ap, near=a, frame=i2,
                                                    world=(h['palm'][i2, :3] - P[i2, :3], T7(h['palm'][i2])[1])))
    s = slice(st, n)
    v = np.degrees(np.diff(ang[s]))
    ax = np.mean([r.apply([0, 0, 1.]) for _p, r in T[st:]], 0)
    good = np.abs(v) > 1.5
    o['stir'] = dict(rho=float(np.median(rad[s])), dz=float(np.median(hd[s, 2])), dir=float(np.sign(ang[-1] - ang[st])), deg=float(np.median(np.abs(v[good]))) if good.any() else 4.,
                     axis=ax / np.linalg.norm(ax), tilt=float(np.degrees(np.arccos(np.clip(ax[2] / np.linalg.norm(ax), -1, 1)))), n=n - st)
    return o


def replay(eps):
    im = make_sim('wuji1')
    for e in eps:
        h = load(e)
        im.set(h['arm'][0], h['hand'][0], h['obj'][0], {k: v[0] for k, v in h['others'].items()}, h['table'][0][2])
        o = [im.state()]
        for c in h['cmd'][1:]:
            im.step(c); o.append(im.state())
        z, za = np.array([x['obj'][2] for x in o]) - o[0]['obj'][2], h['obj'][:len(o), 2] - h['obj'][0, 2]
        ep = [1e3 * np.linalg.norm(x['palm'][:3] - p[:3]) for x, p in zip(o, h['palm'])]
        i = np.arange(0, len(o), max(1, len(o) // 14))
        print(e, 'n', len(o), 'max rise sim %.3f author %.3f' % (z.max(), za.max()), 'palm err mm med %.1f max %.1f' % (np.median(ep), np.max(ep)),
              '\n   z sim', (1e3 * z[i]).round().astype(int).tolist(), '\n   z aut', (1e3 * za[i]).round().astype(int).tolist(), flush=True)


# ------------------------------------------------------------------ parameters of one layout, contact IK
UP = np.array([0, 0, 1.])


def quarter(k):
    """k quarter turns about the axis of the handle (y 0..8 mm)"""
    r, c = R.from_euler('z', 90 * k, degrees=True), np.array([0, .004, 0])
    return c - r.apply(c), r


V_LIN, V_ROT = .013, .07                                         # hand speed limits, m and rad per frame
HYPS = [dict(mu=1.4 * m, mass=a, kp=k) for m, a, k in ((1.0, 1, 1), (1.1, 1, 1), (.85, 1, 1), (1.2, 1.2, 1), (.95, .8, .9), (.75, 1, 1), (1.0, 1, .8), (1.0, 1.3, 1.1))]   # about the benchmark's 1.0 dynamic / 1.2 static
SPACE1 = Space([  # name, start, sigma, low, high
    ('off0', 0, .006, -.025, .025), ('off1', -.004, .006, -.03, .03), ('off2', 0, .008, -.03, .03), ('rot0', 0, .08, -.35, .35), ('rot1', 0, .08, -.35, .35),
    ('rot2', 0, .08, -.35, .35), ('sq', .020, .006, .005, .05), ('thz', 0, .006, -.02, .02), ('fiz', 0, .006, -.02, .02), ('cy', -.001, .002, -.006, .004), ('dn', .006, .003, -.008, .026), ('dnt', .002, .003, -.006, .022), ('lag', 0, .12, -.5, .5), ('soft', .15, .06, .03, .5), ('cz', 0, .010, -.04, .03),
    ('open', .028, .005, .015, .045), ('hop', .04, .015, .0, .10), ('via0', 0, .012, -.05, .05), ('via1', 0, .012, -.05, .05), ('via2', .01, .012, -.03, .07),
    ('back', .08, .015, .05, .14), ('drop0', 0, .008, -.03, .03), ('drop1', 0, .008, -.03, .03), ('drop2', 0, .012, -.05, .04), ('yaw', 0, .12, -.6, .6), ('slow', 1., .15, .7, 1.8), ('stand', 0, 0, 0, 1)])
SPACE2 = Space([
    ('off0', 0, .006, -.025, .025), ('off1', 0, .006, -.025, .025), ('off2', 0, .008, -.03, .03), ('rot0', 0, .1, -.4, .4), ('rot1', 0, .1, -.4, .4),
    ('rot2', 0, .1, -.4, .4), ('sq', .018, .004, .012, .035), ('thz', 0, .006, -.03, .008), ('fiz', 0, .006, -.03, .008), ('open', .028, .005, .015, .04),
    ('v0', 0, .02, -.08, .08), ('v1', 0, .02, -.08, .08), ('v2', .03, .02, -.03, .12), ('rho', .030, .002, .0265, .038),
    ('dz', .062, .006, .045, .082), ('deg', 5.5, .5, 4., 7.5), ('soft', .13, .04, .09, .4), ('slow2', 1.5, .15, 1.2, 2.2), ('lead', 2.5, .7, 0, 5), ('tilt', .9, .15, .3, 1.3)])


def donors(ep, D):
    """(pick demo, drop + handle demo): the layout's own demo where the part can be read, else the demo with the closest start layout"""
    s = lambda e: np.r_[D[e]['start'][0], D[e]['start'][1], .1 * D[e]['start'][2]]  # noqa: E731
    near = lambda k: min((e for e in D if D[e][k]), key=lambda e: np.linalg.norm(s(e) - s(ep)))  # noqa: E731
    return (ep if D[ep]['ok1'] else near('ok1')), (ep if D[ep]['ok2'] else near('ok2'))


def contacts(sel, thz=0., fiz=0., cy=0., cz=0.):
    """{finger 0-4: (point, normal)} on the spoon of a pick / handle grasp description"""
    C = {}
    for k, z in sel['z'].items():
        d = sel['d'] if k == 1 else -sel['d']
        r = snap(np.array([0, sel['y'] + cy, z + cz + (thz if k == 1 else fiz)]), d)
        if r is not None:
            n = r[1] * [1, 0, 1] if sel.get('flat') else r[1]      # lying spoon: press from the side, not from under the bowl's edge
            C[k - 1] = r[0], n / np.linalg.norm(n)
    return C


def sel_pick(p):
    z = dict(p['z'])
    f = sorted(k for k in z if k > 1)
    if not f:
        z[2], z[3] = z[1] - .009, z[1] + .009
    if len(f) == 1:             # one fingertip seen: middle (or index) beside it, 18 mm along the spoon
        k = 3 if f[0] == 2 else 2
        z[k] = z[f[0]] + .018 * (1 if k > f[0] else -1)
    if 3 not in z and 4 in z:   # thumb, index and middle finger do the pick for every hand
        z[3] = z.pop(4)
    if 2 not in z and 3 in z:
        z[2] = z[3] - .018
    z = {k: v for k, v in z.items() if k <= 3}
    up = float(np.clip(-.064 - np.mean(list(z.values())), -.02, 0))     # pinches on the sloping neck slip: up to 2 cm towards the bowl's widest part
    z = {k: v + up for k, v in z.items()}
    return dict(z=z, d=np.array([p['side'], 0, 0.]), y=.008, flat=True)


def sel_grip(g):
    z = dict(g['z'])
    f = sorted(k for k in z if k > 1)
    if len(f) == 1:
        k = 3 if f[0] == 2 else 2
        s = np.sign(z[1] - z[f[0]]) or 1.
        z[k] = z[f[0]] + .02 * s
    z = {k: v for k, v in z.items() if k <= 3 or len(z) <= 3}
    a, b = (z.get(2), z.get(3))
    if a is not None and b is not None and abs(a - b) < .021:        # index and middle finger side by side on the handle, not through each other
        m, h = .5 * (a + b), .0105 * (np.sign(a - b) or 1.)
        z[2], z[3] = m + h, m - h
    up = max(0., .025 - min(z.values()))          # above the rim of the pot; the palm moves along
    return dict(z={k: float(min(v + up, .088)) for k, v in z.items()}, d=np.asarray(g['dir'], float), y=.004), up


# joint postures of the author's hand (median of 150 demos at the lift, in the middle of the stirring, left hand on the rim; thumb, index, middle,
# ring, little: base flexion, sideways, middle joint, end joint; joints bent backwards set to 0): start and pull of the contact IK, and the
# posture of fingers that touch nothing
NAT = dict(pick=[1.35, -.06, 0, 0, 1.03, -.12, 0, .35, 1.15, -.23, .09, .43, 1., -.17, .23, .44, .63, -.18, .22, .68],
           grip=[1.45, .1, .02, 0, 1.1, -.14, .02, .45, 1.17, -.28, .19, .6, 1.05, -.17, .5, .63, .65, -.15, .4, 1.],
           left=[.8, -.05, .11, 0, .43, .14, 0, .02, .49, .12, 0, .04, .38, .06, .13, .14, .1, .05, .07, .14])


def nat_of(im, stage):
    """NAT for this hand: sign of the fingers' sideways joints against the author's hand from natural.py (the one place for it; right Wuji2 and Sharpa
    turn the other way, taken over without it they closed the fingers into each other). Each finger 0.05 rad further out than its neighbour:
    2 mm of clearance"""
    from cross_dex.handson.skills.paired.natural import abd_sign
    q = np.array(NAT[stage], float)
    if im.hand != 'wuji1':
        q[5::4] = abd_sign(im.hand, im.side) * q[5] + .05 * np.arange(4)
    return q


def ik_nat(im, H, C, palm, obj, depth, nat, prior, q0, starts=2, gap=.002):
    """contact IK that starts from and stays near the author's joint posture of that stage; fingers without contact take that posture"""
    keep = H.neutral
    H.neutral = np.clip(nat_of(im, nat), H.lo, H.hi)
    try:
        G = contact_ik(im, H, C, palm, np.asarray(obj, float), TOP, depth, prior=prior, q0=q0, starts=starts, max_nfev=40, table_gap=gap, q_scale=np.tile([.5, .22, .4, .5], 5), follow_from=5,
                       extra=lambda q: np.r_[coll(im).residual(q), max(0., overlap(im, q)[1] - .038) / .004])
    finally:
        H.neutral = keep
    f0, n = max(G['hold']), np.clip(nat_of(im, nat), H.lo, H.hi)
    for f in range(f0 + 1, 5):          # fingers without contact lie beside the last one that has some: bent as it is, neither splayed from it nor through it
        k = slice(4 * f, 4 * f + 4)
        if nat == 'pick':
            G['q'][k] = np.r_[n[k][:2] + [.8, .9] * (G['q'][4 * f0:4 * f0 + 2] - n[4 * f0:4 * f0 + 2]), n[k][2:]]
        else:
            G['q'][k] = G['q'][4 * f0:4 * f0 + 4] + [0, n[4 * f + 1] - n[4 * f0 + 1], 0, 0]
        G['q'][k] = np.clip(G['q'][k], np.maximum(H.lo[k], [0., -9, 0, 0]), H.hi[k])
    return G


def together(H, q, qg, hold):
    """posture q (opened, squeezed) in which all holding fingers but the thumb bend by the same amount from the grasp qg and keep their sideways
    angle: they stay beside each other as in the grasp. Moved fingertip by fingertip, index and middle finger went through each other"""
    q, F = q.copy(), [f for f in hold if f]
    for i in (0, 2, 3):
        d = np.mean([q[4 * f + i] - qg[4 * f + i] for f in F])
        for f in F:
            q[4 * f + i] = np.clip(qg[4 * f + i] + d, max(H.lo[4 * f + i], 0.), H.hi[4 * f + i])
    for f in F:
        q[4 * f + 1] = qg[4 * f + 1]
    return q


def beside(H, q, qg, hold):
    """idle outer fingers move with the last holding finger from the grasp qg to the posture q (opened, squeezed)"""
    q, f0 = q.copy(), max(hold)
    for f in range(f0 + 1, 5):
        k = slice(4 * f, 4 * f + 4)
        q[k] = np.clip(qg[k] + (1. if f0 < 3 else np.array([.7, 1., 0, 0])) * (q[4 * f0:4 * f0 + 4] - qg[4 * f0:4 * f0 + 4]), np.maximum(H.lo[k], [0., -9, 0, 0]), H.hi[k])
    return q


def coll(im):
    from cross_dex.handson.skills.paired import collide
    return collide.hand_collision(im.hand, im.side)


def overlap(im, q=None):
    """(deepest overlap of two fingers or of a finger with the palm, negative = clearance; widest gap of two neighbouring fingertips), m"""
    M, D = im.M, im.D
    q = D.qpos[im.QH].copy() if q is None else q
    if not hasattr(im, 'tips'):
        im.tips = [max((b for b, f in im.FB.items() if f == k), key=lambda b: M.body(b).name) for k in range(2, 6)]
    keep = D.qpos[im.QH].copy()
    D.qpos[im.QH] = q
    mujoco.mj_kinematics(M, D)
    gap = float(np.linalg.norm(np.diff(D.xpos[im.tips], axis=0), axis=1).max())
    D.qpos[im.QH] = keep
    mujoco.mj_kinematics(M, D)
    return -float(coll(im).distance(q).min()), gap


class Clean:
    """hand commands without fingers through each other (as t47_clean.Cleaner, with the pairs chosen): nearest command whose links are 1 mm apart,
    warm-started from the last correction. While something is pinched the thumb pairs are left out: the object is between them, and taking them
    apart would take the grip force away. With the measured hand given: thumb and finger closer than 5 mm have lost the object (the handle is 7 mm
    thick), then they are kept apart too: emptied hands used to close 13-16 mm through each other"""

    def __init__(s, im):
        s.C, s.d, s.lo, s.hi = coll(im), np.zeros(20), *im.M.jnt_range[[im.M.joint(n).id for n in joint_names(im.hand, im.side)]].T

    def __call__(s, q, pinch, seen=None):
        if pinch and seen is not None:
            d = s.C.distance(np.asarray(seen, float))
            pinch = min(x for x, (a, b) in zip(np.ravel(d), s.C_pairs()) if a == 0 and b < 5) > .005
        m = np.array([not (pinch and a == 0 and b < 5) for a, b in s.C_pairs()])
        x = np.clip(q + .9 * s.d, s.lo, s.hi)
        for _ in range(8):
            d, J = s.C._one(x, True)
            r = np.maximum(.001 - d, 0) / .001 * m
            c = float(r @ r)
            if c <= 0:
                break
            g = -2 * (r / .001) @ J
            x = np.clip(x - np.clip(.7 * c / (float(g @ g) + 1e-12) * g, -.06, .06), s.lo, s.hi)
        s.d = x - q
        return x

    @staticmethod
    def C_pairs():
        from cross_dex.handson.skills.paired.collide import PAIRS
        return PAIRS


PINCH = ('close', 'carry', 'stir', 'hold')


def together(H, q, qg, hold):
    """posture q (opened, squeezed) in which all holding fingers but the thumb bend by the same amount from the grasp qg and keep their sideways
    angle: they stay beside each other as in the grasp. Moved fingertip by fingertip, index and middle finger went through each other"""
    q, F = q.copy(), [f for f in hold if f]
    for i in (0, 2, 3):
        d = np.mean([q[4 * f + i] - qg[4 * f + i] for f in F])
        for f in F:
            q[4 * f + i] = np.clip(qg[4 * f + i] + d, max(H.lo[4 * f + i], 0.), H.hi[4 * f + i])
    for f in F:
        q[4 * f + 1] = qg[4 * f + 1]
    return q


def beside(H, q, qg, hold):
    """idle outer fingers follow the base joints of the last holding finger from the grasp qg to the posture q (opened, squeezed)"""
    q, f0 = q.copy(), max(hold)
    for f in range(f0 + 1, 5):
        k = slice(4 * f, 4 * f + 2)
        q[k] = np.clip(qg[k] + [.7, 1.] * (q[4 * f0:4 * f0 + 2] - qg[4 * f0:4 * f0 + 2]), np.maximum(H.lo[k], [0., -9]), H.hi[k])
    return q


GAP = .001      # fingers keep this distance from each other (m)


def overlap(im, q=None, where=False):
    """(deepest penetration of a finger into another one or into the palm, negative down to -2 mm = clearance; widest gap of two neighbouring
    fingertips), m. All links but the first one of each finger, all finger pairs. The simulators do not collide the fingers with each other, a
    real hand does. q: hand joints, default: the state of the sim"""
    M, D = im.M, im.D
    if q is not None:
        keep = D.qpos[im.QH].copy()
        D.qpos[im.QH] = q
        mujoco.mj_kinematics(M, D)
    if not hasattr(im, 'FG'):
        im.FG, im.ft = {f: [] for f in range(6)}, np.zeros(6)
        for g in range(M.ngeom):
            b = M.geom_bodyid[g]
            if b in im.FB and M.geom_contype[g] and not M.body(b).name.endswith('link1'):
                im.FG[im.FB[b]].append(g)
            elif b == im.PALM and M.geom_contype[g]:
                im.FG[0].append(g)
        im.tips = {f: max(v, key=lambda g: M.geom_bodyid[g]) for f, v in im.FG.items() if f}
        end = lambda g: M.body(M.geom_bodyid[g]).name[-1] in '34'  # noqa: E731
        im.PAIRS = [(g, h, a, b) for a in range(6) for b in range(a + 1, 6) for g in im.FG[a] for h in im.FG[b] if a or end(h)]
        im.PA = np.array([(g, h) for g, h, _a, _b in im.PAIRS])
    X, r = D.geom_xpos, M.geom_rbound
    near = np.flatnonzero(np.linalg.norm(X[im.PA[:, 0]] - X[im.PA[:, 1]], axis=1) < r[im.PA[:, 0]] + r[im.PA[:, 1]] + .002)
    d = [(mujoco.mj_geomDistance(M, D, *im.PAIRS[k][:2], .002, im.ft), k) for k in near]
    pen, k = max([(-x, k) for x, k in d], default=(-.002, None))
    Y = np.array([X[im.tips[f]] for f in range(2, 6)])
    gap = float(np.linalg.norm(np.diff(Y, axis=0), axis=1).max())
    if q is not None:
        D.qpos[im.QH] = keep
        mujoco.mj_kinematics(M, D)
    return (pen, gap) if not where else (pen, gap, None if k is None else im.PAIRS[k][2:])


def opened(H, q, hold, N, d):
    """joints with every holding fingertip moved d (m) along its outward normal N[f] (palm frame) by the joints at the finger's base alone, as the
    author opens the hand: moving the fingertip itself outwards by IK curled thumbs and bent single fingers up or backwards"""
    q, J = q.copy(), H.fk(q, True)[2]
    for f in hold:
        g = [J[f][:, 4 * f + i] @ N[f] for i in (0, 1)]
        i = int(f == 0 and abs(g[1]) > 1.3 * abs(g[0]))
        lo = H.lo[4 * f + i] if f == 0 else max(H.lo[4 * f], 0.)
        q[4 * f + i] = np.clip(q[4 * f + i] + np.sign(g[i]) * min(.38 if f == 0 else .45, d / max(abs(g[i]), .03)), lo, H.hi[4 * f + i])
    return q


def ik(im, H, sel, palm, obj7, pot, starts=5, prior=(.025, .3)):
    P0 = T7(pot)
    O = T7(obj7)

    d_in = REACH_IN.get(im.hand, 0.)       # solve for fingertips this far inside the surface, so that the squeeze has room to move

    def depth(L):
        w = P0[1].inv().apply(O[0] + O[1].apply(L) - P0[0])
        return np.minimum(hull_depth('spoon', L) + d_in, hull_depth('dutch_oven', w))
    C = {f: (p - n * d_in, n) for f, (p, n) in contacts(sel).items()}
    return ik_nat(im, H, C, palm, obj7, depth, 'pick' if sel.get('flat') else 'grip', prior, im._q0, starts, .0005 if sel.get('flat') else .002)


def follow_arm(im, q, Ts):
    """arm joints after following the palm poses with the control law's damped-least-squares steps (kinematics only)
    -> (joints, largest error at the given poses m + 0.1 rad, smallest distance to a joint limit on the way)"""
    M, m, worst = im.M, 9., 0.
    if not hasattr(im, 'K'):
        im.K = mujoco.MjData(M)
    D = im.K
    q = np.array(q, float)
    D.qpos[im.QA] = q
    mujoco.mj_kinematics(M, D)
    for T in Ts:
        A = D.xpos[im.PALM].copy(), R.from_matrix(D.xmat[im.PALM].reshape(3, 3))
        n = frames(A, T, 4)
        for i in range(n + 8):
            G = between(A, T, min(1, (i + 1) / n))
            mujoco.mj_comPos(M, D)
            mujoco.mj_jacBody(M, D, im.jp, im.jr, im.PALM)
            J = np.vstack([im.jp, im.jr])[:, im.VA]
            e = np.r_[G[0] - D.xpos[im.PALM], (G[1] * R.from_matrix(D.xmat[im.PALM].reshape(3, 3)).inv()).as_rotvec()]
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + .04 ** 2 * np.eye(6), e), im.LO, im.HI)
            D.qpos[im.QA] = q
            mujoco.mj_kinematics(M, D)
            m = min(m, np.minimum(q - im.LO, im.HI - q).min())
        worst = max(worst, np.linalg.norm(G[0] - D.xpos[im.PALM]) + .1 * (G[1] * R.from_matrix(D.xmat[im.PALM].reshape(3, 3)).inv()).magnitude())
    return q, float(worst), float(m)


def turn_z(a, T):
    """pose relative to the pot, turned about the vertical through the pot by a (rad)"""
    z = R.from_euler('z', a)
    return z.apply(T[0]), z * T[1]


def cost_len(A, B):
    """frames between two poses at the hand's speed limits"""
    return max(np.linalg.norm(B[0] - A[0]) / V_LIN, (B[1] * A[1].inv()).magnitude() / V_ROT)


def carry_poses(O0, via, drop, yaw, pot, shift=np.zeros(3)):
    """spoon poses of the carry: off the table first, the demo's way-points, the drop. A drop turned by yaw turns the way-points with it
    step by step"""
    V = [(p + pot[:3] + shift, R.from_euler('z', yaw * (i + 1) / (len(via) + 1)) * r) for i, (p, r) in enumerate(via)]
    return [O0, (O0[0] + .15 * (V[0][0] - O0[0]) * [1, 1, 0] + UP * .06, O0[1])] + V + [(drop[0] + pot[:3], drop[1])]


class EvenPath:
    """smooth path through poses at an even speed (measured at the speed limits); n: frames it takes at that speed"""

    def __init__(s, poses):
        X = np.cumsum([0] + [max(cost_len(a, b), 1.) for a, b in zip(poses, poses[1:])])
        X = X / X[-1]
        s.cs, s.rs = CubicSpline(X, np.array([p[0] for p in poses]), bc_type='clamped'), RotationSpline(X, R.concatenate([p[1] for p in poses]))
        s.x = np.linspace(0, 1, 81)
        P = [(s.cs(x), s.rs(x)) for x in s.x]
        s.l = np.cumsum([0] + [cost_len(a, b) + 1e-6 for a, b in zip(P, P[1:])])
        s.n = s.l[-1]

    def __call__(s, u):
        x = np.interp(u * s.n, s.l, s.x)
        return s.cs(x), s.rs(x)


def pick_ik(im, H, sel, palm, obj7, pot, q0, drop, via, turns=(0, -20, 20, -40, 40), yaws=(0, 25, -25, 50, -50, 80, -80)):
    """contact IK of the pick from the demo palm turned about the world vertical by `turns` (deg), and the direction in which the spoon is
    let down (demo's drop pose turned about the pot by `yaws`): the arm has to follow above - grasp - lift - drop from joints q0"""
    O, best = T7(obj7), None
    c = np.array([0, 0, np.mean(list(sel['z'].values()))])
    for a in turns:
        r = R.from_rotvec(np.radians(a) * O[1].inv().apply(UP))
        G = ik(im, H, sel, (c + r.apply(palm[0] - c), r * palm[1]), obj7, pot, starts=2)
        T = mul(O, G['palm'])
        q, e, m = follow_arm(im, q0, [(T[0] + UP * .07, T[1]), T])
        for y in yaws:
            d = turn_z(np.radians(y), drop)
            w = EvenPath(carry_poses(O, via, d, np.radians(y), pot))
            qd, e2, m2 = follow_arm(im, q, [mul(w(u), G['palm']) for u in (.2, .4, .6, .8, 1.)])
            c1 = G['cost'] + (e + e2) / .002 + 30 * max(0, .15 - min(m, m2)) / .15 + abs(a) / 10 + abs(y) / 15
            if best is None or c1 < best['score']:
                best = dict(G, score=c1, q_drop=qd, turn=a, yaw=np.radians(y), arm_err=e, drop_err=e2, margin=min(m, m2))
        if best['score'] < 8:
            break
    return best


REACH_IN = dict(sharpa=.005)
DIRS = np.random.default_rng(0).normal(size=(400, 3))      # hand surfaces are reduced to their extreme points in these directions
TIP = .006      # the pick uses a point nearer to the fingertip than the pad centre: the spoon lies on the table, 8 mm above it at most


DEEP = dict(sharpa=.008)     # hand parameter: the handle is held this much farther in on the end link; pinched at the very tips it crept out while stirring
H_SHIFT = dict(sharpa=True)     # hand parameter: move the stirring circle when a sector stays empty
DROP_TILT = (35., 60.)       # range of the handle's tilt (deg from upright) there
DROP_Z, DOWN = (.10, .12), 0.      # height of the bowl over the pot's middle where the replanned way ends (rim at .072), last straight part down
WIDE = dict(sharpa=(.3, .3))       # hand parameter: how much further (rad) fingers and thumb open when the spoon is let go
REACH_MORE = dict(sharpa=True)      # hand parameter: wider choice of handle grasps when the usual ones are out of reach
IDLE_LIKE = dict(sharpa=True)       # hand parameter: idle fingers of a two-finger handle grasp take the index finger's bend
LEFT_LATE = dict(sharpa=True)       # hand parameter: the left hand takes the pot only once the right one holds the handle
DROP_FIX = dict(sharpa=30)     # hand parameter: most steps spent on bringing the bowl over the place where it is let go
LITTLE = dict(sharpa=1.)     # hand parameter: how far (0-1) the little finger takes over the bend of the ring finger in the pick
THUMB_OPEN = dict(sharpa=35)      # hand parameter: bend (deg, both end joints) of the thumb of the open hand; the author's stays below 33
FIRM = dict(sharpa=.010)     # hand parameter: smallest squeeze (m) of the handle


def tip_hand(im, d):
    """PadHand whose contact points are shifted d towards the fingertips"""
    old = HAND[im.hand]
    try:
        HAND[im.hand] = dict(old, pad=[tuple(np.array(p) + d * np.array(old['distal'])) for p in old['pad']])
        return PadHand(im)
    finally:
        HAND[im.hand] = old


def reduce(h, im):
    """add everything between the last arm joint and the palm (it can hit the table too); keep only extreme surface points"""
    M = im.M
    for b in range(M.nbody):
        if M.body(b).name.startswith(('attachment', 'link7', f'{im.side}_wuji2_wrist')) and b not in h.G:
            h.G[b] = [i for i in range(M.ngeom) if M.geom_bodyid[i] == b and M.geom_contype[i]]
            h.pts.update({g: h._thin(geom_points(M, g)) for g in h.G[b]})
    h.pts = {g: (v if len(v) <= 300 else v[np.unique(np.argmax(v @ DIRS.T, 0))]) for g, v in h.pts.items()}
    return h


def sim_of(hand, m=0):
    """(sim, PadHand) of a hand under hypothesis m, one per process"""
    if (hand, m) not in _SIM:
        im = make_sim(hand, HYPS[m])
        H = tip_hand(im, -DEEP[hand]) if DEEP.get(hand) else PadHand(im)
        H.tip = tip_hand(im, TIP)
        reduce(H, im), reduce(H.tip, im)
        _SIM[hand, m] = (im, H)
    return _SIM[hand, m]


def context(hand, h):
    im, H = sim_of(hand)
    q0 = np.zeros(20)
    im.set(h['arm'][0], q0, h['obj'][0], {k: v[0] for k, v in h['others'].items()}, h['table'][0][2])
    im._q0 = im.D.qpos.copy()
    return im, H, dict(im.state(), hand_t=q0)


def plan(a):
    """demo parameters + contact IK of one layout for one hand -> dict (pickled; used by tune and serve)"""
    hand, ep, rd = a if len(a) == 3 else (*a, 0)
    D = pickle.load(open(DATA / 'params.pkl', 'rb'))
    e1, e2 = donors(ep, D)
    if rd:              # another try of a layout that failed: drop and handle grasp (from round 3 also the pick) of the rd-th closest other demo
        s = lambda e: np.r_[D[e]['start'][0], D[e]['start'][1], .1 * D[e]['start'][2]]  # noqa: E731
        o = lambda k: sorted((e for e in D if D[e][k] and e != ep), key=lambda e: np.linalg.norm(s(e) - s(ep)))  # noqa: E731
        e2 = o('ok2')[rd - 1]
        e1 = o('ok1')[rd - 3] if rd >= 3 else e1
    h = load(ep)
    im, H, st0 = context(hand, h)
    p1, p2 = D[e1], D[e2]
    pot = h['others']['pot'][0]
    G1 = pick_ik(im, H.tip, sel_pick(p1['pick']), p1['pick']['palm'], h['obj'][0], pot, h['arm'][0], p2['drop'], p2['via'], turns=(0, -20, 20, -40, 40) if not rd else (0, -20, 20, -40, 40, -60, 60, -80, 80))
    st = turn_z(G1['yaw'], p2['settle'])
    O = (st[0] + pot[:3], st[1])
    s0 = np.r_[D[ep]['start'][0], D[ep]['start'][1]]
    near = sorted((e for e in D if D[e]['ok2'] and e != e2), key=lambda e: np.linalg.norm(np.r_[D[e]['start'][0], D[e]['start'][1]] - s0))
    G2, s2, app, ww, src, good = [], [], [], [], [], 99.
    for e in [e2] + near[:5]:       # own grasp of the handle first; other demos only while the arm cannot reach it
        g = D[e]['grip']
        base, up = sel_grip(g)
        for k in range(4):          # the grasp of the handle, turned about the handle by quarter turns and about the pinch axis: same pinch
            for a in (0, -35, 35):
                t, c = quarter(k), np.array([0, .004, np.mean(list(base['z'].values()))])
                r = R.from_rotvec(np.radians(a) * base['d'])
                pl = mul(t, (c + r.apply(g['palm'][0] + [0, 0, up] - c), r * g['palm'][1]))
                w = R.from_euler('z', .5 * G1['yaw']) * D[e]['settle'][1] * g['palm'][1]            # the demo's palm orientation in the world
                T = mul(O, pl)
                dg = (T[1] * w.inv()).magnitude()
                _q, er, m = follow_arm(im, G1['q_drop'], [(T[0] + UP * .06, T[1]), T])
                if e != e2 and (dg > 1.8 or er > .08):
                    continue
                q = dict(base, d=t[1].apply(base['d']), k=k, a=a)
                G = ik(im, H, q, pl, to7(O), pot, starts=2, prior=(.03, .4))
                T = mul(O, G['palm'])
                _q, er, m = follow_arm(im, G1['q_drop'], [(T[0] + UP * .06, T[1]), T])
                good = min(good, 99. if dg > 1.8 else er / .004 + 6 * max(0, .2 - m) / .2 + G['cost'] / 4)
                G2.append(G), s2.append(q), app.append((t[1] * r).apply(g['approach'])), ww.append(w), src.append(e)
        if good < 7:
            break
    if not G2:
        raise RuntimeError('no reachable handle grasp')
    return dict(ep=ep, hand=hand, donors=(e1, e2), p1=p1, p2=p2, G1=G1, G2=G2, s1=sel_pick(p1['pick']), s2=s2, app=app, ww=ww, src=src, grip_score=float(good), st0=st0)


CARRY = ('via0', 'via1', 'via2', 'drop0', 'drop1', 'drop2', 'yaw')


def build_lib(hand, dirs, out):
    """grasps that already work: pick and handle grasp (palm and contacts in the spoon frame, tuned offsets included) of every solved layout.
    The spoon lies flat in every layout, so a pick that works in one works in every layout in which the arm reaches it"""
    L = []
    for d in dirs:
        for f in sorted(Path(d).glob('*_r*.json')):
            j = json.loads(f.read_text())
            if min(j['good']) < 6:
                continue
            P, (t1, t2) = pickle.load(open(plan_file(f.parent, j['ep'], j['round']), 'rb')), j['ths']
            im, H = sim_of(hand)
            reset(im, P['st0'])
            o = roll(im, Pick(H, P, t1, P['st0']))
            st = dict(im.state(), hand_t=o[-1]['hand_t'])
            k = Stir(H, P, t2, st).kq
            g = Grasp(None, P['G2'][k], P['s2'][k], t2, fingers=False)
            L.append(dict(ep=j['ep'], good=j['good'], J=j['J'], p1=P['p1'], p2=P['p2'], donor2=P['donors'][1], yaw=P['G1']['yaw'], G1=P['G1'], s1=P['s1'], th1=t1, pick_from=P.get('pick_from', P['donors'][0]),
                          G2=dict(P['G2'][k], palm=g.T), s2=P['s2'][k], app=P['app'][k], th2=t2))
    pickle.dump(L, open(out, 'wb'))
    return L


def plan_lib(hand, ep, rd, L, top=4):
    """plan of a layout from the library: the spoon's way, drop and stirring of its own demo; of the working picks the one nearest to its
    demo's hand orientation that carries the spoon through in the simulator; handle grasps of its demo and of the library"""
    D = pickle.load(open(DATA / 'params.pkl', 'rb'))
    e1, e2 = donors(ep, D)
    h = load(ep)
    near = lambda k: sorted((e for e in D if D[e][k] and e != ep), key=lambda e: start_dist(D, ep, e))  # noqa: E731
    if rd:
        e2 = near('ok2')[rd - 1]
    im, H, st0 = context(hand, h)
    pot, O, own, p2 = h['others']['pot'][0], T7(h['obj'][0]), D[e1]['pick']['palm'], D[e2]
    C, zero = [], {k: 0. for k in CARRY}
    for n, b in enumerate(L):
        g = Grasp(None, b['G1'], b['s1'], b['th1'], fingers=False)
        T = mul(O, g.T)
        q, e, m = follow_arm(im, h['arm'][0], [(T[0] + UP * .07, T[1]), T])
        dev = (g.T[1] * own[1].inv()).magnitude()
        # where the spoon goes: this layout's demo (its drop turned about the pot if the arm needs it), else the way of the solved layout
        W = [(0, e2, D[e2], np.radians(y), zero) for y in (0, 25, -25, 50, -50, 80, -80)] + [(1, b['donor2'], b['p2'], b['yaw'], {k: b['th1'].get(k, 0.) for k in CARRY})]
        for way, e_d, p, y, off in W:
            d = turn_z(y + off['yaw'], p['drop'])
            d = (d[0] + [off['drop0'], off['drop1'], off['drop2']], d[1])
            w = EvenPath(carry_poses(O, p['via'], d, y + off['yaw'], pot, np.array([off['via0'], off['via1'], off['via2']])))
            qd, e_, m_ = follow_arm(im, q, [mul(w(u), g.T) for u in (.25, .5, .75, 1.)])
            C.append(((e + e_) / .004 + 6 * max(0, .15 - min(m, m_)) / .15 + dev / .35 + (abs(np.degrees(y)) / 25 if not way else 4 + 20 * start_dist(D, ep, b['ep'])),
                      n, way, e_d, p, y, off, qd, min(m, m_), e, e_))
    C.sort(key=lambda c: c[0])
    best, used = None, [0, 0]
    for c, n, way, e_d, p, y, off, qd, m, e, e_ in C:
        if used[way] >= (top if not way else top + 2):
            continue
        used[way] += 1
        b = L[n]
        P = dict(ep=ep, hand=hand, donors=(e1, e_d), p1=b['p1'], p2=p, s1=b['s1'], st0=st0, pick_from=b['pick_from'], lib_pick=b['ep'], lib_way=way,
                 G1=dict(b['G1'], yaw=y, q_drop=qd, margin=m, arm_err=e, drop_err=e_))
        t1 = {**TH1, **b['th1'], **off}
        r = [job((k, 0, t1, dict(P, G2=[]), None)) for k in (0, 2, 3)]
        J = np.mean([x[0] for x in r]) + .5 * min(c, 10)
        if not way and all(x[1].get('inpot', 9) == 0 for x in r):
            J -= 100                    # the layout's own demo wins whenever its way works
        if best is None or J < best[0]:
            best = (J, P, t1, b['th2'])
    P, p2 = best[1], best[1]['p2']
    st = turn_z(P['G1']['yaw'], p2['settle'])
    Os, g2, w = (st[0] + pot[:3], st[1]), p2['grip'], None
    base, up = sel_grip(g2)
    w = R.from_euler('z', .5 * P['G1']['yaw']) * p2['settle'][1] * g2['palm'][1]
    G2, s2, app, src = [], [], [], []
    for k in range(4):
        t = quarter(k)
        q = dict(base, d=t[1].apply(base['d']), k=k, a=0)
        G2.append(ik(im, H, q, mul(t, (g2['palm'][0] + [0, 0, up], g2['palm'][1])), to7(Os), pot, starts=2, prior=(.03, .4)))
        s2.append(q), app.append(t[1].apply(g2['approach'])), src.append(e2)
    for b in L:                         # working handle grasps; near duplicates once
        if all((b['G2']['palm'][1] * G['palm'][1].inv()).magnitude() > .25 or np.linalg.norm(b['G2']['palm'][0] - G['palm'][0]) > .02 for G in G2[4:]):
            G2.append(b['G2']), s2.append(b['s2']), app.append(b['app']), src.append(b['ep'])
    P.update(G2=G2, s2=s2, app=app, ww=[w] * len(G2), src=src, grip_score=0., lib=True)
    P['x0'] = [best[2], {**TH2, **best[3]}]
    return P


WAYS = dict(sharpa=True)      # hand parameter: plan_ways instead of plan_lib


def plan_ways(hand, ep, rd, L, top=5):
    """like plan_lib with few working picks: the way into the pot and the drop are taken from the author demo (own one first, then by start
    distance) that leaves the arm in a posture from which a working handle grasp can be reached. rd: skips the rd best ways"""
    D = pickle.load(open(DATA / 'params.pkl', 'rb'))
    h = load(ep)
    im, H, st0 = context(hand, h)
    pot, O = h['others']['pot'][0], T7(h['obj'][0])
    picks = [b for i, b in enumerate(L) if all(b['G1'] is not c['G1'] and not np.allclose(b['G1']['palm'][0], c['G1']['palm'][0]) for c in L[:i])]
    C = []
    for b in picks:
        g = Grasp(None, b['G1'], b['s1'], b['th1'], fingers=False)
        T = mul(O, g.T)
        q, e0, m0 = follow_arm(im, h['arm'][0], [(T[0] + UP * .07, T[1]), T])
        for d in (x for x in D if D[x]['ok2']):
            for y in (0., -.5, .5, -1., 1.):
                p = D[d]
                w = EvenPath(carry_poses(O, p['via'], turn_z(y, p['drop']), y, pot))
                a, e, m = follow_arm(im, q, [mul(w(u), g.T) for u in (.25, .5, .75, 1.)])
                bk = w(1.)[1].apply(b['p1']['pick']['approach']) + 1.5 * UP
                C.append(((e0 + e) / .004 + 6 * max(0, .15 - min(m0, m)) / .15 + (0 if d == ep else .5 + 4 * start_dist(D, ep, d)) + abs(y), d, y, b, a, mul(w(1.), g.T), bk / np.linalg.norm(bk), e, m))
    C.sort(key=lambda c: c[0])
    S = []
    for c, d, y, b, a, Td, bk, e, m in C[:40]:
        st = turn_z(y, D[d]['settle'])
        Os, W0 = (st[0] + pot[:3], st[1]), (Td[0] + .08 * bk, Td[1])
        a1, _e, _m = follow_arm(im, a, [W0])
        r = 99.
        for x in L:
            g2 = Grasp(None, x['G2'], x['s2'], x['th2'], fingers=False)
            for f in (None, quarter(2)):
                T2 = mul(Os, g2.T if f is None else mul(f, g2.T))
                mid = between(W0, T2, .5)
                _a, e1, m1 = follow_arm(im, a1, [(mid[0] + UP * .04, mid[1]), T2])
                r = min(r, e1 / .004 + 6 * max(0, .2 - m1) / .2)
        S.append((c + r, d, y, b, a, e, m))
    S.sort(key=lambda c: c[0])
    G2, s2, app, src = [], [], [], []
    for x in L:                         # the working handle grasps and their half turns
        if all((x['G2']['palm'][1] * G['palm'][1].inv()).magnitude() > .1 or np.linalg.norm(x['G2']['palm'][0] - G['palm'][0]) > .01 for G in G2):
            f = quarter(2)
            for k, t in ((0, (np.zeros(3), R.identity())), (2, f)):
                C2 = {n: (mul(t, (q, R.identity()))[0], t[1].apply(v)) for n, (q, v) in x['G2']['C'].items()}
                G2.append(dict(x['G2'], palm=mul(t, x['G2']['palm']), C=C2)), s2.append(dict(x['s2'], d=t[1].apply(x['s2']['d']))), app.append(t[1].apply(x['app'])), src.append(x['ep'])
    best, seen = None, []
    for c, d, y, b, a, e, m in S:
        if d in seen[rd * top:] or len(seen) >= (rd + 1) * top:
            continue
        seen.append(d)
        if len(seen) <= rd * top:
            continue
        p = D[d]
        w = R.from_euler('z', .5 * y) * p['settle'][1] * p['grip']['palm'][1]
        P = dict(ep=ep, hand=hand, donors=(ep, d), p1=b['p1'], p2=p, s1=b['s1'], st0=st0, pick_from=b['pick_from'], lib_pick=b['ep'], lib_way=2, G2=G2, s2=s2, app=app, ww=[w] * len(G2),
                 src=src, grip_score=0., lib=True, G1=dict(b['G1'], yaw=y, q_drop=a, margin=m, arm_err=0., drop_err=e))
        t1 = {**TH1, **b['th1'], **{k: 0. for k in CARRY}}
        r = [job((k, 0, t1, P, None)) for k in (0, 1, 3)]
        J = np.mean([x[0] for x in r]) + .5 * c
        if best is None or J < best[0]:
            best = (J, P, t1, b['th2'])
    P = best[1]
    P['x0'] = [best[2], {**TH2, **best[3], **dict(dz=.065, sq=.010, soft=.12, slow2=1.5)}]     # a light pinch, as it held in PhysX
    return P


MOVE = np.array([.015, .015, .015, .35, .2, .2, .015, .015, .015])     # unit of deviation from the demo: drop (m), turn about the pot, tilt (rad), way-points (m)
UPRIGHT = dict(sharpa=.75)           # hand parameter: largest vertical share of the pinch axis on the way. In PhysX the Sharpa hand kept the spoon in all
#                                      first picks below .83 and lost it in most above .86 (12-25, 21 layouts); the MuJoCo model does not show it
CAP = dict(wuji2=5, sharpa=10)       # layouts that may take their way into the pot from the same demo


def way_of(ep):
    """way into the pot read from the spoon's motion alone, also when the hand's letting go is not seen in the contacts: lift, two
    way-points, the pose in which it is let go (else: in which its head has come down into the pot), where it stands before the stirring"""
    d = pickle.load(open(DATA / 'params.pkl', 'rb'))[ep]
    if d.get('in_pot') and d['drop'][1].apply(UP)[2] > .4 and np.linalg.norm(d['drop_head'][:2]) < .07:       # else the contacts were misread
        return dict({k: d[k] for k in ('drop', 'settle', 'via')}, read='release')
    if 'st' not in d:
        return None
    h = load(ep)
    S, P, L, st = h['obj'], h['others']['pot'], d['L'], d['st']
    T = [T7(x) for x in S]
    hd, up = np.array([p + r.apply(HEAD) for p, r in T]) - P[:, :3], np.array([r.apply(UP)[2] for _p, r in T])
    ok = [i for i in range(L + 5, min(st + 46, len(T))) if np.linalg.norm(hd[i, :2]) < .06 and hd[i, 2] < .10 and up[i] > .25]
    if not ok:
        return None
    # let go once the author has tipped the handle up: a spoon let go while it lies flat stays on the rim (seen in the strips, 3 of 12 tries)
    i = next((i for i in ok if up[i] > .5 and hd[i, 2] < .09), None) or max(ok, key=lambda i: up[i])
    j = min((k for k in range(i, min(i + 21, len(T)))), key=lambda k: hd[k, 2])
    return dict(drop=(T[i][0] - P[i, :3], T[i][1]), settle=(T[j][0] - P[j, :3], T[j][1]), read='entry',
                via=[(T[k][0] - P[0, :3], T[k][1]) for k in (int(round(L + (i - L) * f)) for f in (1 / 3, 2 / 3))])


def moved(w, x):
    """the demo's way with drop, tilt and way-points moved by x (the turn about the pot is kept apart: G1['yaw'])"""
    t = R.from_rotvec([x[4], x[5], 0])
    return dict(w, drop=(w['drop'][0] + x[:3], t * w['drop'][1]), via=[(p + x[6:9], R.from_rotvec([x[4] * f, x[5] * f, 0]) * r) for f, (p, r) in zip((1 / 3, 2 / 3), w['via'])])


def upright(p, faces=False):
    """largest vertical share of the pinch axis on a way: across the lying spoon's bowl, or through its broad faces if it was stood up first
    (then without the first third of the way, in which the spoon still turns from the pose it was picked up in)"""
    return float(max(abs(p(u)[1].apply([0, 1., 0] if faces else [1., 0, 0])[2]) for u in np.linspace(.35 if faces else 0, 1, 13)))


def straight(w, O):
    """the way without the author's turning of the spoon inside the hand: demo's drop and way-point positions, the spoon turns evenly"""
    a = O[1]
    r = (w['drop'][1] * a.inv()).as_rotvec()
    return dict(w, via=[(p, R.from_rotvec(r * f) * a) for f, (p, _r) in zip((1 / 3, 2 / 3), w['via'])])


def claim(out, donor, ep, cap):
    """one of the cap places of a demo as donor of a way; its own layout always has one"""
    u = out / 'use'
    u.mkdir(exist_ok=True)
    for k in ['own'] if donor == ep else range(cap - 1):
        f = u / f'{donor}_{k}'
        try:
            with open(f, 'x') as fh:
                fh.write(str(ep))
            return True
        except FileExistsError:
            if f.read_text() == str(ep):
                return True
    return False


def free_place(out, donor, cap):
    return len(list((out / 'use').glob(f'{donor}_[0-9]*'))) < cap - 1


def own_pick(hand, ep, D, L, w, log=print):
    """the own demo's pick for this hand: of the picks that work with it the ones nearest to the demo's, moved along the spoon to the demo's
    pinch point and turned about it towards the demo's palm, as far as the spoon still stays in the hand (share f) -> library-like entry"""
    h = load(ep)
    im, H, st0 = context(hand, h)
    p1, O, B = D[ep], T7(h['obj'][0]), []
    o, z1 = p1['pick']['palm'], float(np.mean(list(sel_pick(p1['pick'])['z'].values())))
    lim = lambda k, v: float(np.clip(v, SPACE1.lo[SPACE1.index(k)[0]], SPACE1.hi[SPACE1.index(k)[0]]))  # noqa: E731
    for i, b in enumerate(L):
        g = Grasp(None, b['G1'], b['s1'], {**TH1, **b['th1']}, fingers=False).T
        z = float(np.mean(list(b['s1']['z'].values()))) + b['th1'].get('cz', 0.)
        B.append(((g[1] * o[1].inv()).magnitude() / .35 + abs(z1 - z) / .01, i, b, g, z))
    pot = h['others']['pot'][0]
    v = pot[:3] - O[0]
    v = v * [1, 1, 0] / np.linalg.norm(v[:2]) * .08         # the test: lift the flat spoon 15 cm, 8 cm towards the pot; the way itself is judged later
    w = dict(drop=(O[0] + v + UP * .15 - pot[:3], O[1]), settle=(O[0] - pot[:3], O[1]), via=[(O[0] + v * f + UP * (.06 + .09 * f) - pot[:3], O[1]) for f in (1 / 3, 2 / 3)])
    for _c, _i, b, g, z in sorted(B, key=lambda c: c[:2])[:3]:
        r = o[1] * g[1].inv()
        for f in (1., .7, .4):
            dz, q = f * float(np.clip(z1 - z, -.02, .02)), R.from_rotvec(f * r.as_rotvec())
            c = np.array([0, 0, z])
            T = c + [0, 0, dz] + q.apply(g[0] - c), q * g[1]
            v, u = T[0] - b['G1']['palm'][0], (b['G1']['palm'][1].inv() * T[1]).as_rotvec()
            t = {**TH1, **b['th1'], **{k: 0. for k in CARRY}, 'cz': lim('cz', b['th1'].get('cz', 0.) + dz)}
            t.update({k: lim(k, x) for k, x in zip(('off0', 'off1', 'off2', 'rot0', 'rot1', 'rot2'), (*v, *u))})
            T = Grasp(None, b['G1'], b['s1'], t, fingers=False).T
            _q, e, m = follow_arm(im, h['arm'][0], [(mul(O, T)[0] + UP * .07, mul(O, T)[1]), mul(O, T)])
            if e > .012 or m < .02:
                continue
            P = dict(ep=ep, hand=hand, donors=(ep, ep), p1=b['p1'], p2=dict(w, stir=p1['stir']), s1=b['s1'], st0=st0, G1=dict(b['G1'], yaw=0.), G2=[])
            n = 0
            for i, m_ in enumerate((0, 2, 3, 5)):
                d = job((m_, 0, t, P, None))[1]
                n += bool(d) and d['keep'] < 2. and d['lift'] < 1. and d['slip'] < 5. and d['grip'] < 1.
                if n <= i:
                    break
            if n == 4:
                log(ep, 'own pick from', b['ep'], 'share', f, 'holds', n, 'left mm %.0f deg %.0f' % (1e3 * np.linalg.norm(T[0] - o[0]), np.degrees((T[1] * o[1].inv()).magnitude())), flush=True)
                return dict(b, ep=b['ep'], G1=dict(b['G1'], moved=f), th1=t, pick_from=ep, base=b['ep'])
    log(ep, 'own pick: none holds', flush=True)
    return None


def plan_own(hand, ep, rd, L, out, log=print):
    """plan of a layout with its own demo first: the way into the pot of its own demo, moved as little as the arm needs (deviation is part
    of the cost); only if that fails in the simulator the way of the closest other demos, each for at most CAP layouts. Picks: the working
    ones, the nearest to the own demo's hand first. Handle grasps: own demo's and the working ones. rd: skips the first rd donors that work"""
    D = pickle.load(open(DATA / 'params.pkl', 'rb'))
    h = load(ep)
    im, H, st0 = context(hand, h)
    pot, O = h['others']['pot'][0], T7(h['obj'][0])
    own1 = D[ep]['pick']['palm'] if D[ep]['ok1'] else None
    A, w0 = [], way_of(ep)
    mine = own_pick(hand, ep, D, L, w0, log) if hand not in UPRIGHT and w0 and D[ep]['ok1'] and 'stir' in D[ep] else None
    for b in ([mine] if mine else []) + L:
        if any(np.allclose(b['G1']['palm'][0], c[0]['G1']['palm'][0]) and np.allclose(b['G1']['palm'][1].as_quat(), c[0]['G1']['palm'][1].as_quat()) for c in A if c[0] is not mine):
            continue
        g = Grasp(None, b['G1'], b['s1'], {**TH1, **b['th1']}, fingers=False)
        T = mul(O, g.T)
        q, e, m = follow_arm(im, h['arm'][0], [(T[0] + UP * .07, T[1]), T])
        dev = (g.T[1] * own1[1].inv()).magnitude() / .35 + np.linalg.norm(g.T[0] - own1[0]) / .03 if own1 is not None else 0.
        A.append((b, g, q, e / .004 + 6 * max(0, .15 - m) / .15, .3 * dev))
    G2, s2, app, src = [], [], [], []
    for b in L:                         # working handle grasps and their half turns
        for f in (None, quarter(2)) if WAYS.get(hand) else (None,):
            t = f or (np.zeros(3), R.identity())
            pl = mul(t, b['G2']['palm'])
            if all((pl[1] * G['palm'][1].inv()).magnitude() > .2 or np.linalg.norm(pl[0] - G['palm'][0]) > .02 for G in G2):
                G2.append(dict(b['G2'], palm=pl, cost=b['G2']['cost'] + 6 * (b['ep'] != ep), C={n: (mul(t, (q, R.identity()))[0], t[1].apply(v)) for n, (q, v) in b['G2']['C'].items()}))
                s2.append(dict(b['s2'], d=t[1].apply(b['s2']['d']))), app.append(t[1].apply(b['app'])), src.append(b['ep'])

    def way(d, w, its=70):
        """(cost, x, pick) of the least moved way of demo d the arm can follow, handle included"""
        if w is None:
            return []

        def cost(x, a, k=None):
            b, g, q, c0, dv = a
            v = moved(w, x)
            dr = turn_z(x[3], v['drop'])
            p = EvenPath(carry_poses(O, v['via'], dr, x[3], pot))
            gh = b.get('held') or g.T           # the palm on the spoon once it is lifted (stood up: measured in the simulator)
            qd, e, m = follow_arm(im, q, [mul(p(u), gh) for u in ((.25, .5, .75, 1.) if not b.get('held') else (.4, .7, 1.))])
            c = c0 + dv + e / .004 + 6 * max(0, .15 - m) / .15 + .5 * float(np.sum((x / MOVE) ** 2))
            if hand in UPRIGHT and not b.get('held'):           # measured for pinches across the bowl only
                c += 60 * max(0., upright(p, bool(b.get('held'))) - UPRIGHT[hand])
            if c > 60:
                return c, None, qd, e, m
            st = turn_z(x[3], w['settle'])
            Os, Td = (st[0] + pot[:3], st[1]), mul(p(1.), gh)
            bk = p(1.)[1].apply(b['p1']['pick']['approach']) + 1.5 * UP
            W0 = (Td[0] + .08 * bk / np.linalg.norm(bk), Td[1])
            q1, _e, _m = follow_arm(im, qd, [W0])
            r = (99., None)
            for j in range(len(G2)) if k is None else (k,):
                T2 = mul(Os, G2[j]['palm'])
                mid = between(W0, T2, .5)
                _q, e1, m1 = follow_arm(im, q1, [(mid[0] + UP * .04, mid[1]), T2])
                r = min(r, (e1 / .004 + 6 * max(0, .2 - m1) / .2, j))
            return c + min(r[0], 20.), r[1], qd, e, m
        C = []
        for a in A:
            for y in (0, 25, -25, 50, -50):
                x = np.zeros(9)
                x[3] = np.radians(y)
                C.append((cost(x, a, 0)[0] - min(20., 20.), x, a))
        C.sort(key=lambda c: c[0] - 1e3 * (c[2][0] is mine))
        o, seen = [], []
        rng = np.random.default_rng(0)
        for _c, x, a in C:
            if sum(a[0] is z for z in seen) >= 1 or len(seen) >= 3:
                continue
            seen.append(a[0])
            f, k = cost(x, a)[:2]
            sg = MOVE * .6
            for it in range(its):                    # (1+1) evolution: few evaluations, stays near the demo
                z = x + sg * rng.normal(size=9)
                z = np.clip(z, -3 * MOVE, 3 * MOVE)
                fz, _k = cost(z, a, k)[:2]
                x, f, sg = (z, fz, sg * 1.25) if fz < f else (x, f, sg * .95)
                if it % 30 == 29:
                    f, k = cost(x, a)[:2]
            o.append((f, x, a))
        return sorted(o, key=lambda c: c[0] - 1e3 * (c[2][0] is mine))          # the own pick first
    cap, skip, best = CAP[hand], rd, None
    near = sorted((e for e in D if e != ep and 'stir' in D[e]), key=lambda e: start_dist(D, ep, e))
    n = 0
    for d in [ep] + near:
        if d != ep and not free_place(out, d, cap):
            continue
        n += 1
        if n > 9:
            break
        w0 = way_of(d)
        V = [(w0, 70, ''), (straight(w0, O), 120, 'straight')] if w0 and d == ep else [(w0, 70, '')]
        for w1, x, f, a, turn in ((w1, x, f, a, t) for w1, i, t in V for f, x, a in way(d, w1, i)):
            b, g, q, c0, dv = a
            w = moved(w1, x)
            p2 = dict(stir=(D[ep] if 'stir' in D[ep] else D[d])['stir'], drop=w['drop'], via=w['via'], settle=w['settle'], read=w['read'])
            dr = turn_z(x[3], w['drop'])
            p = EvenPath(carry_poses(O, w['via'], dr, x[3], pot))
            qd, e, m = follow_arm(im, q, [mul(p(u), b.get('held') or g.T) for u in (.25, .5, .75, 1.)])
            own = D[ep].get('grip')
            ow = own['world'][1] if own else R.from_euler('z', .5 * x[3]) * w['settle'][1] * G2[0]['palm'][1]
            P = dict(ep=ep, hand=hand, donors=(b['pick_from'], d), p1=b['p1'], p2=p2, s1=b['s1'], st0=st0, pick_from=b['pick_from'], lib_pick=b['ep'], held=b.get('held'), pick_share=b['G1'].get('moved', 0.), lib_way=3,
                     G1=dict(b['G1'], yaw=float(x[3]), q_drop=qd, margin=m, arm_err=c0, drop_err=e), G2=G2, s2=s2, app=app, src=src, ww=[ow] * len(G2), grip_score=0., lib=True,
                     way=dict(demo=d, read=w['read'], turn=turn or 'demo', cost=round(float(f), 2), drop_mm=round(1e3 * float(np.linalg.norm(x[:3])), 1), yaw_deg=round(float(np.degrees(x[3])), 1),
                              tilt_deg=round(float(np.degrees(np.linalg.norm(x[4:6]))), 1), via_mm=round(1e3 * float(np.linalg.norm(x[6:9])), 1)))
            t1 = {**TH1, **b['th1'], **{k: 0. for k in CARRY}}
            r = [job((k, 0, t1, P, None)) for k in (0, 2, 3)]
            good = sum(z[1].get('_ok', False) for z in r)
            J = np.mean([z[0] for z in r]) + .3 * min(f, 20) - 10 * good + 3 * (d != ep)
            if hand in UPRIGHT:
                P['way']['upright'] = round(upright(p, bool(b.get('held'))), 2)
                J += 100 * max(0., P['way']['upright'] - UPRIGHT[hand] - .05) if not b.get('held') else 0.
            log(ep, 'way', d, 'own' if d == ep else '', P['way'], 'pick', b['ep'], 'ok', good, 'in pot', sum(z[1].get('inpot', 9) == 0 for z in r), 'J %.1f' % J, flush=True)
            if own1 is not None:        # how far the hand's grasp of the lying spoon is from the own demo's (spoon frame)
                P['pick_diff'] = dict(mm=round(1e3 * float(np.linalg.norm(g.T[0] - own1[0])), 1), deg=round(float(np.degrees((g.T[1] * own1[1].inv()).magnitude())), 1))
            P['stir_from'] = ep if 'stir' in D[ep] else d
            t2 = {**TH2, **(b['th2'] or L[0]['th2'])}
            t2.update(rho=float(np.clip(p2['stir']['rho'], .0275 if hand not in UPRIGHT else .033, .034 if hand not in UPRIGHT else .036)), **(dict(dz=.065, sq=.010, soft=.12, slow2=1.5) if WAYS.get(hand) and not b.get('held') else {}))
            if best is None or J < best[0]:
                best = (J, P, t1, t2, good)
            if good >= 2 and (b is mine or best[4] >= 2):
                break
        if best and best[4] >= 2 and best[1]['donors'][1] == d:
            if skip or not claim(out, d, ep, cap):
                skip, best = max(0, skip - 1), None
                continue
            break
    else:
        d = None
    if best is None:
        raise RuntimeError('no way works')
    if best[4] < 2:
        claim(out, best[1]['donors'][1], ep, cap)
    P = best[1]
    if D[ep]['ok2'] and hand != 'sharpa':          # the own demo's handle grasp by contact IK, in the four quarter turns
        g2, st = D[ep]['grip'], turn_z(P['G1']['yaw'], P['p2']['settle'])
        base, up = sel_grip(g2)
        N = []
        for k in range(4):
            t = quarter(k)
            q = dict(base, d=t[1].apply(base['d']), k=k, a=0)
            N.append((ik(im, H, q, mul(t, (g2['palm'][0] + [0, 0, up], g2['palm'][1])), to7((st[0] + pot[:3], st[1])), pot, starts=2, prior=(.03, .4)), q, t[1].apply(g2['approach'])))
        P.update(G2=[x[0] for x in N] + G2, s2=[x[1] for x in N] + s2, app=[x[2] for x in N] + app, src=[ep] * 4 + src, ww=[P['ww'][0]] * (4 + len(G2)))
    P['x0'] = [best[2], best[3]]
    return P


# ------------------------------------------------------------------ skill
def frames(A, B, lo=1, slow=1.):
    return int(max(lo, slow * np.linalg.norm(B[0] - A[0]) / V_LIN, slow * (B[1] * A[1].inv()).magnitude() / V_ROT))


SQUEEZE = dict(wuji2='ik', wuji1='ik', sharpa='step')       # hand parameter: how a squeeze is commanded, see Grasp
SOFT = dict(sharpa=True)     # hand parameter: use th['soft'], the largest lead (rad) of a finger command over the measured joint while gripping = torque limit / kp


def soft(H, q, st, e):
    """Sharpa's light, stiffly driven fingers hit the spoon with 15-75 N where the other hand presses with 5 N: limit the drive torque
    by keeping the command close to the measured joints"""
    m = st.get('hand_q', st['hand'])
    return q if not SOFT.get(H.im.hand) else m + np.clip(q - m, -e, e)


def reach_near(H, c, q0, qref, fs, w):
    """H.reach finger by finger with the damping that comes closest to the target: near a singular thumb posture little damping
    throws the fingertip sideways"""
    q = q0.copy()
    for f in fs:
        best = None
        for v in (w, .008, .015, .03):
            a = H.reach(c, q, qref, [f], w=v, it=12 if best is None else 40)
            e = np.linalg.norm(H.fk(a)[0][f] - c[f])
            if best is None or e < best[0] - 5e-4:
                best = (e, a)
            if best[0] < .0012:
                break
        q[4 * f:4 * f + 4] = best[1][4 * f:4 * f + 4]
    return q


class Grasp:
    """finger targets of a contact grasp whose palm was moved by the tuned offsets"""

    def __init__(s, H, G, sel, th, up=np.zeros(3), fingers=True):
        if 'sq' in sel:          # squeeze (m) and order of closing found for this very grasp (t45_hold.py); the tuned value scales it around 0.02
            th = dict(th, sq=float(np.clip(sel['sq'] * th['sq'] / .02, .006, .04)))
        s.H, s.G = H, G          # up: direction (object frame) in which the open fingertips are also lifted
        s.T = (G['palm'][0] + [th['off0'], th['off1'], th['off2']], G['palm'][1] * R.from_rotvec([th['rot0'], th['rot1'], th['rot2']]))
        if not fingers:
            return
        C, TI = contacts(sel, th['thz'], th['fiz'], th.get('cy', 0.), th.get('cz', 0.)), inv(s.T)

        def q_at(d, q0, w, dn=0.):
            c = np.zeros((5, 3))
            for f in G['hold']:
                p, n = C.get(f, G['C'][f])
                c[f] = TI[0] + TI[1].apply(p + n * (H.r[f] + d) + up * (max(0, d) * .5 - dn))
            q = reach_near(H, c, q0, G['q'], G['hold'], w)
            return q
        s.qg = q_at(0, G['q'], .012)

        def press(d):
            """one linear step of every fingertip d (m) into its contact from the touching posture (never jumps to another posture when the
            thumb cannot get there)"""
            q = s.qg.copy()
            _c, _a, J = H.fk(q, True)
            for f in G['hold']:
                p, n = C.get(f, G['C'][f])
                k = slice(4 * f, 4 * f + 4)
                Jf = J[f][:, k]
                v = TI[1].apply(-n * d - up * (th.get('dn', 0.) if f else th.get('dnt', 0.)))
                m = v / (np.linalg.norm(v) + 1e-9)
                W = 5 * np.eye(3) - 4 * np.outer(m, m)              # sideways motion of the fingertip counts five times: it would squirt the spoon out
                A = W @ Jf
                q[k] = np.clip(q[k] + np.clip(np.linalg.solve(A.T @ A + .008 ** 2 * np.eye(4), A.T @ W @ v), -.7, .7), H.lo[k], H.hi[k])
            return q
        step = SQUEEZE[H.im.hand] == 'step'
        s.qs = press(th['sq']) if step else q_at(-th['sq'], s.qg, .004, th.get('dn', 0.))      # pick: squeeze low, under the widest part
        K = [s.qg]
        N = {f: TI[1].apply(C.get(f, G['C'][f])[1]) for f in G['hold']}
        for f in (.33, .66, 1.):
            K.append(opened(H, s.qg, G['hold'], N, th['open'] * f))
        if H.im.hand in THUMB_OPEN and sel.get('flat'):
            for q in K[1:]:
                q[2:4] *= min(1., np.radians(56) / max(q[2] + q[3], 1e-6))
        if H.im.hand in THUMB_OPEN and not sel.get('flat'):         # open hand: straight thumb as the author's, whatever bend the grasp itself needs
            for q, m in zip(K[1:], np.radians([75, 55, THUMB_OPEN[H.im.hand]])):
                q[2:4] *= min(1., m / max(q[2] + q[3], 1e-6))
        s.lag = sel.get('lag', th.get('lag', 0.))
        s.qo, h = K[-1], press(.5 * th['sq']) if step else q_at(-.5 * th['sq'], s.qg, .008, .5 * th.get('dn', 0.))
        side = (lambda x: x) if sel.get('flat') else (lambda x: together(H, x, s.qg, G['hold']))       # the pick's three fingers were tuned as they are
        K, h, s.qs = [beside(H, side(x), s.qg, G['hold']) for x in K], *(beside(H, side(x), s.qg, G['hold']) for x in (h, s.qs))
        if IDLE_LIKE.get(H.im.hand) and not sel.get('flat') and max(G['hold']) == 1:
            for q in (*K, h, s.qs):             # pinch of thumb and index: the other fingers bent as the index; left straighter they went ahead of it into handle and pot
                for f in (2, 3, 4):
                    q[[4 * f, 4 * f + 2, 4 * f + 3]] = np.clip(q[[4, 6, 7]], H.lo[[4 * f, 4 * f + 2, 4 * f + 3]], H.hi[[4 * f, 4 * f + 2, 4 * f + 3]])
        w = sel.get('little', LITTLE.get(H.im.hand, 0.)) if sel.get('flat') else 0.
        for q in (*K, h, s.qs) if w else ():        # pick: the idle little finger bends with the ring finger; left straight it was pushed back by table and spoon
            q[[16, 18, 19]] += w * (q[[12, 14, 15]] - q[[16, 18, 19]])
        s.qo = K[-1]
        s.K = np.array(K[::-1] + [h, s.qs])           # closing: fingertips move straight towards the contact points



def closing(g, u):
    """finger targets at closing phase u in 0..1; g.lag > 0: the thumb leads the fingers by that share of the phase, < 0: the fingers lead"""
    def at(u):
        x = min(max(u, 0.), 1.) * (len(g.K) - 1)
        i = min(int(x), len(g.K) - 2)
        return g.K[i] + (g.K[i + 1] - g.K[i]) * (x - i)
    if not g.lag:
        return at(u)
    a, w = abs(g.lag), 1 - abs(g.lag)
    q, t = at((u - a) / w if g.lag > 0 else u / w), at(u / w if g.lag > 0 else (u - a) / w)
    q[:4] = t[:4]
    return q


def trap(u, a=.3, b=.15):
    """0 -> 1 with a linear speed ramp up over a and down over b"""
    u, v = min(max(u, 0.), 1.), 1 / (1 - a / 2 - b / 2)
    if u < a:
        return v * u * u / (2 * a)
    if u < 1 - b:
        return v * (u - a / 2)
    return 1 - v * (1 - u) ** 2 / (2 * b)


class Aim:
    """asks for more than the remaining error (no integral: nothing winds up while a fingertip rests on the table);
    wait() holds the clock until the hand is there"""

    def __init__(s, gain=1., tol=(.006, .10), hold=14):
        s.g, s.tol, s.left = gain, tol, hold

    def __call__(s, T, W_):
        d, a = T[0] - W_[0], (T[1] * W_[1].inv()).as_rotvec()
        s.e = np.linalg.norm(d), np.linalg.norm(a)
        return T[0] + s.g * d * min(1, .03 / (s.e[0] + 1e-9)), R.from_rotvec(s.g * a * min(1, .3 / (s.e[1] + 1e-9))) * T[1]

    def wait(s):
        if s.left > 0 and (s.e[0] > s.tol[0] or s.e[1] > s.tol[1]):
            s.left -= 1
            return True
        return False


def steeper(d, lim):
    """drop pose d (position relative to the pot, rotation) with the handle at most lim (rad) from upright, bowl at the same place"""
    a = d[1].apply(UP)
    t, x = np.arccos(np.clip(a[2], -1, 1)), np.cross(a, UP)
    if t <= lim:
        return d
    q = R.from_rotvec(x / (np.linalg.norm(x) + 1e-9) * (t - lim)) * d[1]
    return d[0] + d[1].apply(HEAD) - q.apply(HEAD), q


def hand_points(H, q):
    """surface points (palm frame) of the hand with these finger joints"""
    M, D = H.M, H.D
    D.qpos[H.QH] = q
    mujoco.mj_kinematics(M, D)
    V = [((H.pts[g] @ D.geom_xmat[g].reshape(3, 3).T + D.geom_xpos[g] - D.xpos[H.P]) @ D.xmat[H.P].reshape(3, 3)) for b in H.G for g in H.G[b]]
    return np.concatenate([v[np.unique(np.argmax(v @ DIRS[:60].T, 0))] for v in V])


BOWL = HEAD + np.array([[x, y, z] for x in (-.03, 0, .03) for y in (-.006, .006) for z in (-.035, 0, .035)])       # points of the spoon's bowl (spoon frame)


# how a released spoon comes to rest in the pot against the pose of its release: (further round the pot, turn about the handle, tilt from upright; deg),
# share. Seven clusters of 43 PhysX drops of the Sharpa hand (v42, v43)
REST = ((26, 83, 33, .16), (-11, 26, 26, .12), (38, -77, 38, .12), (64, 12, 36, .16), (15, 29, 40, .16), (44, 36, 53, .09), (39, 92, 43, .19))


def settled(d, pot, lean, twist, tilt):
    """pose at rest in the pot of a spoon let go at pose d (position relative to the pot, rotation), see REST; bowl about 11 mm off the middle and
    29 mm above the pot's origin"""
    a = R.from_euler('z', np.radians(lean)).apply(d[1].apply(UP))
    b = a * [1, 1, 0] / (np.linalg.norm(a[:2]) + 1e-9)
    a = b * np.sin(np.radians(tilt)) + UP * np.cos(np.radians(tilt))
    u = d[1].apply(UP)
    x = np.cross(u, a)
    q = R.from_rotvec(x / (np.linalg.norm(x) + 1e-9) * np.arctan2(np.linalg.norm(x), u @ a)) * d[1] * R.from_euler('z', np.radians(twist))
    return pot + UP * .029 - .011 * b - q.apply(HEAD), q


def replan_drop(H, arm, O, rel, via, drop, yaw, pot, v, off, hand, after=None, n=160):
    """way and drop for the spoon as it really lies in the hand (rel: palm in the spoon frame; it differs from the planned one by up to 74 deg): turned
    about the pot's axis, tilted up, and rolled about the handle (all the same for the drop) until the arm can follow; the spoon turns evenly on the way.
    Let go nearly flat it falls back over the rim (handle over 77 deg from upright: 14 of 19 failed drops, 4 of 18 good ones)"""
    rng = np.random.default_rng(0)

    def at(x):
        d = steeper(turn_z(yaw + x[0], drop), np.radians(x[2]))
        q = d[1] * R.from_euler('z', x[1])
        hd = d[0] + off + d[1].apply(HEAD)              # bowl let go over the middle of the pot and above its rim: 52 mm beside it stayed on the rim, lower ones pushed the pot
        hd = np.r_[hd[:2] * min(1., .02 / (np.linalg.norm(hd[:2]) + 1e-9)), np.clip(hd[2], *DROP_Z)]
        d = (hd - q.apply(HEAD), q)
        V = [turn_z(x[0] * (i + 1) / (len(via) + 1), (q + v, r))[0] + pot + UP * x[3] for i, (q, r) in enumerate(via)]
        X = [O[0], O[0] + .15 * (V[0] - O[0]) * [1, 1, 0] + UP * (.06 + x[3])] + V + [d[0] + pot + UP * .8 * x[3], d[0] + pot]     # x[3]: how much higher than the demo
        L = np.cumsum([0] + [np.linalg.norm(b - a) for a, b in zip(X, X[1:])])
        turn = Slerp([0, 1], R.concatenate([O[1], d[1]]))
        p = EvenPath([(q, turn(max(0., (l - L[1]) / (L[-1] - L[1])))) for q, l in zip(X, L)])
        T = [mul(p(u), rel) for u in (.3, .55, .8, 1.)]
        _q, e, m = follow_arm(H.im, arm, T)
        c = e / .004 + 6 * max(0, .12 - m) / .12 + 1. * abs(x[0]) + .8 * (O[1].inv() * d[1]).magnitude() + max(0, .15 - T[-1][0][2] + pot[2]) / .005
        if c > 15:
            c += 64
        else:                   # the hand clear of the pot's rim near the end
            # and hand and bowl clear of it on the whole way: they came in low beside the pot and tipped it over (12-25, 12 of 16 failed drops)
            for u in (.3, .4, .5, .6, .7, .8, .9, 1.):
                S = p(u)
                t = mul(S, rel)
                w = np.concatenate([t[0] + t[1].apply(pts), S[0] + S[1].apply(BOWL)] if u < .85 else [t[0] + t[1].apply(pts)])
                c += 2 * min(4., max(0, .012 - hull_depth('dutch_oven', P0[1].inv().apply(w - P0[0])).min()) / .006)
            c += 6 * x[3]
        A.append((c, x, d, p, e, m, _q, T[-1]))
        return A[-1]
    A = []
    P0, pts, pot = T7(pot), hand_points(H, hand), np.asarray(pot, float)[:3]
    best = min((at(x) for x in [np.array([0., r, DROP_TILT[1] - 5., .05]) for r in np.radians([0, 40, -40, 80, -80, 120, -120, 180])] + [np.array([rng.uniform(-1.8, 1.8), rng.uniform(-np.pi, np.pi), rng.uniform(*DROP_TILT), rng.uniform(0, .12)]) for _ in range(n // 2)]), key=lambda b: b[0])
    for k in range(n // 2):
        w = .6 * (1 - 2 * k / n) + .08
        b = at(best[1] + rng.normal(size=4) * [w, w, 6 * w, .04 * w])
        if DROP_TILT[0] - 5 <= b[1][2] <= DROP_TILT[1] + 2 and 0 <= b[1][3] <= .14 and abs(b[1][0]) < 2.2 and b[0] < best[0]:
            best = b
    if after is None:
        return best
    # and the handle has to be within reach afterwards: with a grasp score above 13 the hand stopped short of it in 8 of 9 tries, below 11 in 4 of 14
    S = []
    for b in sorted(A, key=lambda b: b[0]):
        if b[0] > best[0] + 8 or len(S) >= 9:
            break
        if all(abs(b[1][0] - o[1][0]) > .3 or abs((b[1][1] - o[1][1] + np.pi) % (2 * np.pi) - np.pi) > .45 for o in S):
            S.append(b)
    r = []
    for b in S:
        g = [(min(after(settled(b[2], pot, *k[:3]), b[6], (b[7][0] + .08 * UP, b[7][1])), 30.), k[3]) for k in REST]
        r.append(b[0] + sum(c * w for c, w in g) + 25 * sum(w for c, w in g if c > 11))
    i = int(np.argmin(r))
    return S[i][:6] + (r[i], r[0])


class Pick:
    """approach, reach, close across the bowl / neck, carry over the pot along the demo's way-points, let go"""

    def __init__(s, H, P, th, st0):
        s.P, s.th, s.k, s.H = P, th, 0, H
        s.O0, pot = T7(st0['obj']), np.asarray(st0['pot'], float)
        s.start, s.h0 = T7w(st0['palm']), np.asarray(st0['hand'], float).copy()
        g = s.g = Grasp(H.tip, P['G1'], P['s1'], th, np.array([0, 1., 0]))
        ap = P['p1']['pick']['approach']
        s.gr = mul(s.O0, g.T)
        s.pre = mul(s.O0, (g.T[0] + .06 * ap, g.T[1]))
        s.pre = (s.pre[0] + UP * th['hop'], s.pre[1])
        q = P['p2']
        v = np.array([th['via0'], th['via1'], th['via2']])
        d = turn_z(P['G1']['yaw'] + th['yaw'], q['drop'])
        goal = (d[0] + pot[:3] + [th['drop0'], th['drop1'], th['drop2']], d[1])
        s.path = EvenPath(carry_poses(s.O0, q['via'], (goal[0] - pot[:3], goal[1]), P['G1']['yaw'] + th['yaw'], pot, v))
        s.goal, s.slack = goal, 15
        s.clock = StageClock(dict(approach=frames(s.start, s.pre, 18), reach=int(np.clip(P['p1']['pick']['frame'] - P['p1']['pick']['near'], 10, 20)), close=10 if not th.get('stand') else 22,
                                  carry=int(max(24, 1.15 * s.path.n * th['slow'])), open=6, back=max(8, int(th['back'] / .010))))
        s.a1, s.b1, s.O1, s.left = ap, None, None, 10
        s.via, s.wait, s.pot0 = (q['via'], P['G1']['yaw'] + th['yaw'], v), 35, pot
        s.F, s.Tl, s.aim = ObjectFollower(), None, Aim()
        s.fix, s.fi = DROP_FIX.get(H.im.hand, 0), np.zeros(3)

    def act(s, st):
        n, u = s.clock(s.k)
        s.k += 1
        O, W_, g = T7(st['obj']), T7w(st['palm']), s.g
        if n == 'approach':
            v = ease(u)
            T, q = between(s.start, s.pre, v), s.h0 + (g.qo - s.h0) * min(1, 1.3 * v)
        elif n == 'reach':
            s.gr, q = between(s.pre, mul(O, g.T), ease(u / .8)), g.qo
            T = s.aim(s.gr, W_)
            s.k -= int(u >= 1 and s.aim.wait())
        elif n == 'close':
            T, q = s.aim(s.gr, W_), closing(g, u)
            if s.th.get('stand') and u >= 1 and s.wait > 0:
                # as in a third of the author's demos: squeezed on the table the spoon turns up on its edge between thumb and fingers and is then
                # held by its broad faces. Lift only when it stands (measured) and is still held, not after a fixed time
                s.wait -= 1
                if not (abs(O[1].apply([1., 0, 0])[2]) >= s.th['stand'] and float(np.sum(st.get('force', 1.))) > .5):
                    s.k -= 1
        elif n == 'carry':
            if s.th.get('stand') and s.F.rel is None:     # the way starts from the pose the spoon really has now
                s.path = EvenPath(carry_poses(O, s.via[0], (s.goal[0] - s.pot0[:3], s.goal[1]), s.via[1], s.pot0, s.via[2]))
                if DROP_FIX.get(g.H.im.hand) and 'hand_q' in st:        # only where the pose in the hand is the real one (PhysX)
                    th = s.th
                    b = replan_drop(g.H, st['arm'], O, mul(inv(O), W_), s.via[0], s.P['p2']['drop'], s.via[1], s.pot0, s.via[2], np.array([th['drop0'], th['drop1'], th['drop2']]), g.qo,
                                    lambda Os, q, W: choose(s.H, s.P, {**TH2, **((s.P.get('x0') or [0, 0])[1] or {})}, Os, W, q, T7(s.pot0), False)[0])
                    s.rc = b[0]
                    s.path, s.goal = b[3], (b[2][0] + s.pot0[:3], b[2][1])
                    s.clock = StageClock(dict(s.clock.N, carry=int(max(24, 1.15 * s.path.n * th['slow']))))
            s.F.update(mul(inv(O), W_))
            v = trap(u)
            T, q = s.F.palm(s.path(v)), g.qs
            if np.linalg.norm(T[0] - W_[0]) > .045 and s.slack > 0:       # the arm is behind: wait for it
                s.slack -= 1
                s.k -= 1
            if u >= 1 and s.fix > 0 and float(np.sum(st.get('force', 1.))) > .05:
                # still held at the end of the way, but the bowl is not where it is to be let go: the arm cannot make the wanted turn of the hand
                # with the spoon as it really lies in it (28-78 mm behind, 7 of 7 such drops failed). Give up the turn, bring the bowl there
                e = s.goal[0] + s.goal[1].apply(HEAD) - O[0] - O[1].apply(HEAD)
                if np.linalg.norm(e[:2]) > .018 or e[2] < -.03:
                    s.fix -= 1
                    s.k -= 1
                    s.fi = np.clip(s.fi + .3 * e, -.06, .06)
                    T = (W_[0] + e * min(1., .04 / (np.linalg.norm(e) + 1e-9)) + s.fi, T[1] * R.from_rotvec(min(1., (30 - s.fix) / 8) * (T[1].inv() * W_[1]).as_rotvec()))
            s.Tl = T
        elif n == 'open':
            T, q = s.Tl, g.qs + (s.wide() - g.qs) * ease(u)
        else:                       # back off the way the hand came and up, until the spoon has come to rest against the rim
            if s.b1 is None:
                d = s.path(1.)[1].apply(s.a1) + 1.5 * UP
                s.b1 = (s.Tl[0] + s.th['back'] * d / np.linalg.norm(d), s.Tl[1])
            T, q = between(s.Tl, s.b1, ease(u)), s.wide()
            still = s.O1 is not None and np.linalg.norm(O[0] - s.O1[0]) < .001 and (O[1] * s.O1[1].inv()).magnitude() < .01
            if u >= 1 and not still and s.left > 0:
                s.left -= 1
                s.k -= 1
        s.O1 = O
        return row(T, soft(g.H, q, st, s.th.get('soft', .15)) if n in ('close', 'carry') else q), n

    def wide(s):
        """open hand for letting go: the fingers stretch further at the base than for the pick, a spoon caught in the half open hand went up with it"""
        q, w = s.g.qo.copy(), WIDE.get(s.g.H.im.hand, (0., 0.))
        q[4::4] = np.maximum(q[4::4] - w[0], np.minimum(q[4::4], .05))
        q[0] -= w[1]
        return np.clip(q, s.g.H.lo, s.g.H.hi)

    @property
    def last(s):
        return s.k >= s.clock.total


def open_hand(H, G, sel):
    """surface points (palm frame) of the hand opened around the handle, with the nominal parameters"""
    return hand_points(H, Grasp(H, G, sel, TH2).qo)


def clear(pts, T, O, pot):
    """smallest distance (m, at most .01; < 0 inside) of hand points to the spoon and the pot with the palm at T"""
    w = T[0] + T[1].apply(pts)
    return min(hull_depth('spoon', O[1].inv().apply(w - O[0])).min(), hull_depth('dutch_oven', pot[1].inv().apply(w - pot[0])).min())


def spin(sel, T, a):
    """the hand turned by a (rad) about the pinch axis: the fingertips stay where they are on the handle"""
    c, r = np.array([0, .004, np.mean(list(sel['z'].values()))]), R.from_rotvec(a * np.asarray(sel['d']))
    return c + r.apply(T[0] - c), r * T[1]


def stir_turn(P, th, O):
    """world rotation that brings the spoon from its present to the demo's tilt while stirring starts"""
    a, ax = O[1].apply(UP), (P['p2'] if 'stir' in P['p2'] else P['p1'])['stir']['axis']
    x = np.cross(a, ax)
    return x / (np.linalg.norm(x) + 1e-9) * min(np.arctan2(np.linalg.norm(x), a @ ax), .6) * th['tilt']


def stir_palms(P, th, O, T, zg, pot, n=6):
    """palm poses at n points of the stirring circle if the handle is held as at T"""
    t = R.from_rotvec(stir_turn(P, th, O))
    p0, b = O[0] + O[1].apply([0, .004, zg]), t.apply(O[1].apply(UP)) * (zg - HEAD[2])
    hd = O[0] + O[1].apply(HEAD) - pot
    f0, d = np.arctan2(hd[1], hd[0]), (P['p2'] if 'stir' in P['p2'] else P['p1'])['stir']['dir']
    return [(pot + [th['rho'] * np.cos(f), th['rho'] * np.sin(f), th['dz']] + b + t.apply(T[0] - p0), t * T[1])
            for f in f0 + d * np.linspace(.6, 2 * np.pi, n)]


def choose(H, P, th, O, start, arm, pot, more=True):
    """which of the handle grasps, and how far the hand is turned about the pinch axis: the arm can follow the whole way from its present
    joints, near the demo's palm, the open hand clear of spoon and pot -> (score, index, approach, turn)"""
    best, P['hp'] = None, P.get('hp') or {}

    def score(k, a, dz=0.):
        G, sel, w = P['G2'][k], P['s2'][k], P['ww'][k]
        g = Grasp(H, G, sel, th, fingers=False)
        ap = R.from_rotvec(a * np.asarray(sel['d'])).apply(P['app'][k])
        g.T = spin(sel, g.T, a)
        g.T = (g.T[0] + [0, 0, dz], g.T[1])
        T = [mul(O, (g.T[0] + d * ap, g.T[1])) for d in (.07, 0.)]
        dg = (T[1][1] * w.inv()).magnitude()
        mid = between(start, T[0], .5)
        mid = (mid[0] + [th['v0'], th['v1'], th['v2']], mid[1])
        c = dg / .5 + G['cost'] / 6 + 4 * abs(sel['d'][0])           # a pinch on the 8 mm edges squirts the handle out: prefer its broad faces
        if best is not None and c > best[0]:
            return None
        q, e, m = follow_arm(H.im, arm, [mid] + T)
        c += e / .004 + 6 * max(0, .2 - m) / .2
        if best is not None and c > best[0]:
            return None
        _q, e2, m2 = follow_arm(H.im, q, stir_palms(P, th, O, T[1], np.mean(list(sel['z'].values())), pot[0]))      # and then all the way round
        c += .5 * e2 / .004 + 6 * max(0, .2 - m2) / .2
        if best is None or c < best[0]:
            if k not in P['hp']:
                P['hp'][k] = open_hand(H, G, sel)
            for X in (mid, between(mid, T[0], .5), T[0], between(T[0], T[1], .5), T[1]):      # the open hand on its way
                c += 4 * min(1.5, max(0, .004 - clear(P['hp'][k], X, O, pot)) / .006)
        return (c + 40 * abs(dz), k, ap, a, dz), e
    # while a layout is tuned the same grasps are compared hundreds of times: after eight states only those that were among the best two of any
    R4 = P.get('short')
    E, S4 = {}, {}
    for k in (range(len(P['G2'])) if R4 is None or R4['n'] < 8 else sorted(R4['K'])):
        r = score(k, 0.)
        if r:
            E[k], S4[k] = r[1], r[0][0]
            best = r[0] if best is None or r[0][0] < best[0] else best
    if R4 is not None and R4['n'] < 8:
        R4['n'] += 1
        R4['K'] |= set(sorted(S4, key=S4.get)[:2])
    if best[0] > 4:
        for k in sorted(E, key=E.get)[:8] if R4 is None or R4['n'] < 8 else sorted(S4, key=S4.get)[:2]:
            z = np.array(list(P['s2'][k]['z'].values()))         # fingertips above and below the axis move sideways: they have to stay on the face
            am = np.arcsin(min(1., (.006 if abs(P['s2'][k]['d'][0]) < .5 else .003) / max(np.abs(z - z.mean()).max(), 1e-3)))
            for a in (-am, am, -.5 * am, .5 * am):
                r = score(k, a)
                best = r[0] if r and r[0][0] < best[0] else best
    if more and best[0] > 8 and REACH_MORE.get(H.im.hand) and R4 is None:        # out of reach as it leans: other places along the handle, the hand turned further about the pinch
        for k in sorted(E, key=E.get)[:4]:
            z = np.array(list(P['s2'][k]['z'].values()))
            am = np.arcsin(min(1., .0085 / max(np.abs(z - z.mean()).max(), 1e-3)))
            for dz in (0., .015, .03, -.01):
                if .02 < z.mean() + dz < .085:
                    for a in np.linspace(-am, am, 7):
                        r = score(k, a, dz)
                        best = r[0] if r and r[0][0] < best[0] else best
    return best


class Stir:
    """hand from the bowl to the handle of the spoon standing in the pot, close, stir"""

    def __init__(s, H, P, th, st0):
        s.P, s.th, s.k = P, th, 0
        O, s.start, s.h0 = T7(st0['obj']), T7w(st0['palm']), np.asarray(st0['hand_t'], float).copy()
        s.pot = np.asarray(st0['pot'], float)[:3].copy()
        s.c, s.kq, s.ap, a, dz = choose(H, P, th, O, s.start, st0['arm'], T7(st0['pot']))
        g = s.g = Grasp(H, P['G2'][s.kq], P['s2'][s.kq], th)
        s.T2 = spin(P['s2'][s.kq], g.T, a)
        s.T2 = (s.T2[0] + [0, 0, dz], s.T2[1])
        s.pre = s.at(O, .07)
        mid = between(s.start, s.pre, .5)
        s.mid = (mid[0] + [th['v0'], th['v1'], th['v2']], mid[1])
        v = th.get('slow2', 1.)
        n1, n2 = frames(s.start, s.mid, 5, v), frames(s.mid, s.pre, 5, v)
        c = P['p2']['stir'] if 'stir' in P['p2'] else P['p1']['stir']
        s.dir, s.deg = c['dir'], float(min(c['deg'], th['deg']))
        s.ax = c['axis']
        s.clock = StageClock(dict(move=n1 + n2, reach=int(12 * v), close=10, stir=int(950 / s.deg) + 60))
        X = [0, n1 / (n1 + n2), 1]
        ps = [s.start, s.mid, s.pre]
        s.cs, s.rs = CubicSpline(X, np.array([p[0] for p in ps])), RotationSpline(X, R.concatenate([p[1] for p in ps]))
        s.more = 0
        s.jj, s.err, s.Tc, s.sec, s.wide, s.calm = 0., 0., None, {}, 0., 0.
        s.O_pre, s.F, s.c0, s.aim = O, ObjectFollower(max_slip=(.06, 1.5)), None, Aim()      # a pinched handle turns between the fingers

    def at(s, O, back=0.):
        return mul(O, (s.T2[0] + back * s.ap, s.T2[1]))

    @staticmethod
    def sector(a):
        return int((a % (2 * np.pi)) / (np.pi / 3)) % 6

    def goal(s, j):
        """where the spoon's head should be at stirring time j (frames)"""
        O, hd, ph0 = s.c0
        r0, e = np.linalg.norm(hd[:2]), ease(j / 14)
        ph = ph0 + s.dir * np.radians(s.deg) * (max(j - 6, 0) + 6 * min(j / 6, 1) ** 2 / 2 if j > 0 else 0)
        more = min(.010, max(0., s.deg * j - 740) / 360 * .010)     # turned far enough but not done: the circle is off centre and misses a sector -> wider
        if s.deg * j > 330:                     # after one round: wider where the head was not far enough from the axis during the last round
            k = s.sector(ph + s.dir * np.radians(20))
            s.wide = s.wide + .25 * ((.010 if j - s.sec.get(k, -1e3) > 400 / s.deg else 0.) - s.wide)
            more = max(more, s.wide)
        if H_SHIFT.get(s.g.H.im.hand) and s.deg * j - s.turned > 330 and s.deg * j > 600:       # every further round: circle moved towards the sectors missed in it
            s.turned = s.deg * j
            for k in range(6):
                if j - s.sec.get(k, -1e3) > 360 / s.deg:
                    s.shift = np.clip(s.shift + .012 * np.array([np.cos((k + .5) * np.pi / 3), np.sin((k + .5) * np.pi / 3), 0]), -.036, .036)
        if j < s.calm:
            more = min(0., -.003)
        r, z = r0 + (s.th['rho'] + s.dr + more - r0) * e, hd[2] + (s.th['dz'] - hd[2]) * e
        return s.pot + s.off + s.shift + [r * np.cos(ph), r * np.sin(ph), z]

    def act(s, st):
        n, u = s.clock(s.k)
        s.k += 1
        O, W_, g = T7(st['obj']), T7w(st['palm']), s.g
        s.err = s.err if s.Tc is None else .7 * s.err + .3 * float(np.linalg.norm(W_[0] - s.Tc[0]))
        if n == 'move':
            v = .4 * u + .6 * ease(u)
            T, q = (s.cs(v), s.rs(v)), s.h0 + (g.qo - s.h0) * ease(u / .6)
            T = between(T, mul(mul(s.at(O, .07), inv(s.pre)), T), ease(u))      # the spoon may still have moved
        elif n == 'reach':
            s.gr, q = between(s.pre, s.at(O), ease(u / .8)), g.qo
            T = s.aim(s.gr, W_)
            s.k -= int(u >= 1 and s.aim.wait())
        elif n == 'close':
            T, q = s.aim(s.gr, W_), closing(g, u)
        elif st.get('wait'):            # handle in the fingers: hold it still until the left hand has the pot
            T, q = s.aim(s.gr, W_), g.qs
            s.k -= 1
        else:
            # stirring time runs slower while the arm is behind its command: a lagging arm makes the circle wander (radius 11-52 mm instead of 25-38)
            s.jj = s.jj + float(np.clip(1.5 - s.err / .045, .75, 1.)) if s.c0 is not None else 1.
            j = s.jj
            if s.c0 is None:
                hd = O[0] + O[1].apply(HEAD) - s.pot
                s.c0 = (O, hd, np.arctan2(hd[1], hd[0]))
                s.dr, s.off = 0., np.zeros(3)
                s.shift, s.turned = np.zeros(3), 340.
                a = O[1].apply(UP)
                x = np.cross(a, s.ax)
                s.turn = x / (np.linalg.norm(x) + 1e-9) * min(np.arctan2(np.linalg.norm(x), a @ s.ax), .6)
                s.W0, s.br, s.zg0 = None, np.zeros(3), None
            # steer the pinched point of the handle: where it has to be for the head to run on the circle with the demo's tilt. The wrist
            # turns with the spoon only at the beginning; later the spoon may turn between the fingers when the bowl rubs along the wall
            hd = O[0] + O[1].apply(HEAD)
            if s.W0 is None:
                s.W0, s.a0 = W_[1], O[1].apply(UP)
                s.pinch = W_[1].inv().apply(O[0] + O[1].apply([0, .004, np.mean(list(s.P['s2'][s.kq]['z'].values()))]) - W_[0])     # where the handle really is in the hand
            u = (hd - np.asarray(st['pot'][:3], float))[:2]
            if .0262 < np.linalg.norm(u) < .12:
                s.sec[s.sector(np.arctan2(u[1], u[0]))] = j
            zg = float(np.clip(O[1].inv().apply(W_[0] + W_[1].apply(s.pinch) - O[0])[2], -.05, .1))
            g0 = s.goal(j)
            if j > 6:
                s.off = np.clip(s.off + .05 * (g0 - s.off - hd), [-.03, -.03, -.003], [.03, .03, .006])
            if j > 14:
                s.dr = float(np.clip(s.dr + .05 * (s.th['rho'] - np.linalg.norm((hd - s.pot)[:2])), -.006, .015))
            tn = R.from_rotvec(s.turn * s.th['tilt'] * ease(j / 25))
            x = np.cross(O[1].apply(UP), tn.apply(s.a0))                # the handle does not turn freely in the pinch: bring its tilt back slowly
            s.br = s.br + .06 * x
            s.br *= min(1, .7 / (np.linalg.norm(s.br) + 1e-9))
            Rp = R.from_rotvec(s.br) * tn * s.W0
            s.zg0 = zg if s.zg0 is None else s.zg0
            a = tn.apply(s.a0)
            b = a * [zg - HEAD[2], zg - HEAD[2], s.zg0 - HEAD[2]]       # height from the first grip: a hand that follows a handle sliding up would push it further
            T, q = (s.goal(j + s.th['lead']) + b - Rp.apply(s.pinch), Rp), g.qs
            p = np.asarray(st['pot'][:3], float)
            if np.linalg.norm(p - s.pot) > .0025 or float(st.get('force', 0.)) > 45:        # the pot gives way: no widening for a while
                s.calm = j + 40
            s.pot = s.pot + .12 * (p - s.pot)
            s.Tc = T
        return row(T, soft(g.H, q, st, s.th.get('soft', .10)) if n in ('close', 'stir') else q), n

    @property
    def last(s):
        return s.k >= s.clock.total


class Clear:
    """the hand ran into the spoon or the pot on its way to the handle: open, straight up, then plan again"""

    def __init__(s, sk, st):
        s.k, s.W, s.q = 0, T7w(st['palm']), sk.g.qo

    def act(s, st):
        s.k += 1
        return row((s.W[0] + UP * .09 * ease(s.k / 12), s.W[1]), s.q), 'clear'

    @property
    def last(s):
        return s.k >= 14


class Chain:
    """pick, then stir. The author's demos also take the spoon again when it slips: a pick that left the spoon on the table and a handle
    that slipped out of the hand are repeated from the measured state (retries: number of either, in the log)"""

    def __init__(s, H, P, ths, st0, tries=(2, 3), limit=628):
        s.limit = limit
        s.H, s.P, s.ths, s.tries, s.i, s.n, s.empty = H, P, ths, tries, 0, [0, 0], 0
        s.t = s.dead = 0    # control steps so far; steps in which nothing can be done any more
        s.sk, s.z0 = Pick(H, P, ths[0], st0), float(st0['obj'][2])

    def act(s, st):
        s.t += 1
        d = dict(st, hand_t=s.cmd[6:26]) if s.sk.k else st
        O = T7(st['obj'])
        hd = O[0] + O[1].apply(HEAD) - np.asarray(st['pot'][:3])
        pot = T7(st['pot'])
        s.pot0 = getattr(s, 'pot0', pot)
        if s.t > 1 and (not np.linalg.norm(hd) < .8 or not np.linalg.norm(pot[0] - s.pot0[0]) < .15 or not (pot[1] * s.pot0[1].inv()).apply(UP)[2] > .8):
            s.t = s.limit               # thrown off the table or the pot overturned: nothing left to do (planning a way to a spoon metres away hung the planner)
            return s.cmd, 'clear'
        inpot = np.linalg.norm(hd[:2]) < .075 and hd[2] < .10 and O[1].apply(UP)[2] > .4
        if s.i == 0 and s.sk.last:
            if inpot or s.n[0] >= s.tries[0]:
                s.i, s.sk = 1, Stir(s.H, s.P, s.ths[1], d)
            else:
                s.n[0] += 1
                s.sk = Pick(s.H, s.P, s.ths[0], dict(d, hand=d['hand_t']))
        elif s.i == 1 and isinstance(s.sk, Clear):
            if s.sk.last:
                s.sk = Stir(s.H, s.P, s.ths[1], d)
        elif s.i == 1 and 'force' in st and s.sk.k < s.sk.clock.b[2]:
            s.empty = s.empty + 1 if float(st['force']) > 12 else 0
            if s.empty >= 3 and s.n[1] < s.tries[1]:
                s.n[1] += 1
                s.empty, s.sk = 0, Clear(s.sk, st)
        elif s.i == 1 and 'force' in st:
            j = s.sk.k - s.sk.clock.b[3]
            s.empty = s.empty + 1 if j > 6 and float(st['force']) < .05 else 0
            if s.empty >= 6 and inpot and s.n[1] < s.tries[1]:
                s.n[1] += 1
                if j < 45:          # slipped out at once: the same grasp would slip again (seen in the strips), take the next best one
                    k = s.sk.kq
                    s.P = dict(s.P, G2=[dict(g, cost=g['cost'] + 30 * (i == k)) for i, g in enumerate(s.P['G2'])])
                s.empty, s.sk = 0, Stir(s.H, s.P, s.ths[1], d)
        if s.i == 1 and isinstance(s.sk, Stir) and s.sk.last:
            s.sk.k -= 1                     # keep stirring: the benchmark ends the episode once the task is done
            s.sk.more += 1
        s.cmd, n = s.sk.act(st)
        s.cl = getattr(s, 'cl', None) or Clean(s.H.im)
        s.cmd[6:26] = s.cl(s.cmd[6:26], n in PINCH, st.get('hand_q') if isinstance(s.sk, Stir) else None)
        gone = s.i == 1 and float(st.get('force', 1.)) < .05 and (not inpot or s.n[1] >= s.tries[1])      # out of the pot, or no try left
        s.dead = s.dead + 1 if gone and n in ('stir', 'clear') else 0
        return s.cmd, n

    @property
    def last(s):
        return s.t >= s.limit or s.dead >= 45                   # length of the author's longest demo


# ------------------------------------------------------------------ rollouts, cost, tuning (MuJoCo)
class Meter:
    """the benchmark's stirring metrics"""

    def __init__(s):
        s.prev, s.acc, s.sec, s.anchor, s.good = None, 0., set(), None, 0

    def __call__(s, st, held):
        O, p = T7(st['obj']), np.asarray(st['pot'][:3])
        r = O[0] + O[1].apply(HEAD) - p
        rad, a = np.linalg.norm(r[:2]), np.arctan2(r[1], r[0])
        ok = .025 <= rad <= .12 and abs(r[2]) <= .16
        if ok and held:
            if s.anchor is None:
                s.anchor = p.copy()
            if s.prev is not None:
                d = DM.wrap(a - s.prev)
                s.acc += d if abs(d) <= np.radians(35) else 0
            s.prev = a
            s.sec.add(int((a + np.pi) / (2 * np.pi) * 6) % 6)
        s.drift = 0. if s.anchor is None else float(np.linalg.norm(p - s.anchor))
        s.good = s.good + 1 if len(s.sec) >= 6 and abs(np.degrees(s.acc)) > 650 and s.drift < .025 and held else 0
        return rad, r[2]


def rest(im, obj0):
    """the lying spoon stays as recorded until the hand touches it. With this and friction 1.3-1.6 the replayed commands of 16 Sharpa tries end as in
    PhysX in 94 % (held or lost), before in 38 %"""
    return im.keep_until_touched(obj0)


def roll(im, sk, settle=0):
    o, m = [], Meter()
    obj0, lies, cl = im.state()['obj'].copy(), isinstance(sk, Pick), Clean(im)
    kept = inv(sk.P['held']) if lies and sk.th.get('stand') and sk.P.get('held') else None
    SV = im.M.jnt_dofadr[im.M.joint('spoon_root').id]
    while not sk.last:
        c, n = sk.act(im.state())
        c[6:26] = cl(c[6:26], n in PINCH, None if lies else im.state()['hand'])
        im.step(c)
        lies = lies and rest(im, obj0)
        if kept is not None and (n == 'carry' or n == 'close' and sk.k >= sk.clock.b[2] + 20):
            # this simulator cannot judge the standing-up pick (it flips the spoon at once or loses it, PhysX does neither): the pick was chosen in
            # PhysX, here the spoon stays in the hand as measured there, and what is judged is the way, the drop and the reach of the handle
            T = mul(T7w(im.state()['palm']), kept)
            im.D.qpos[im.SQ:im.SQ + 7], im.D.qvel[SV:SV + 6] = to7(T), 0
            mujoco.mj_forward(im.M, im.D)
        f = im.forces()[0]
        x = dict(im.state(), f=f, cmd=c, tag=n, hand_t=c[6:26], bump=hand_pot(im))
        if isinstance(sk, Stir):
            x['rad'], x['hz'] = m(x, f.sum() > .1 and n == 'stir')
            x['deg'], x['drift'], x['done'] = abs(np.degrees(m.acc)), m.drift, m.good >= 12
        o.append(x)
        if x.get('done'):
            break
        t = [y['f'].sum() for y in o[-10:] if y['tag'] == n]
        if n in ('carry', 'stir') and len(t) == 10 and max(t) < .02 and sum(y['tag'] == n for y in o) > 14:
            break                       # nothing in the hand
        if n == 'stir' and sum(y['tag'] == n for y in o) > 60 and x['deg'] - o[-45]['deg'] < 25:
            break                       # stuck
    return o


def hand_pot(im):
    """hand touching the pot"""
    p = im.FREE['pot'][0]
    B = im.M.geom_bodyid[im.D.contact.geom[:im.D.ncon]]
    return any((a == p and (b in im.FB or b == im.PALM)) or (b == p and (a in im.FB or a == im.PALM)) for a, b in B)


SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
_C = {}


def nrm(th, k, s):
    return np.linalg.norm([th[a] for a in k]) / s


def cost1(o, sk, st0, P):
    """pick: spoon stands in the pot after the hand has let go and backed off, small slip, near the demo grasp"""
    ca = [x for x in o if x['tag'] == 'carry']
    e, z = o[-1], o[0]['obj'][2]
    O = T7(e['obj'])
    hd = O[0] + O[1].apply(HEAD) - e['pot'][:3]
    ax, st = O[1].apply(UP), turn_z(P['G1']['yaw'], P['p2']['settle'])[1].apply(UP)
    up = max(x['obj'][2] for x in ca) - z
    r = lambda x: mul(inv(T7w(x['palm'])), T7(x['obj']))  # noqa: E731
    cl = [x for x in o if x['tag'] == 'close'][-1]
    A, B = r(cl), r(ca[-1])
    slip = np.linalg.norm(A[0] - B[0]) / .01 + (A[1] * B[1].inv()).magnitude() / .2
    push = np.linalg.norm(cl['obj'][:2] - st0['obj'][:2])
    inpot = np.linalg.norm(hd[:2]) < .06 and hd[2] < .07 and ax[2] > .55
    pm = np.linalg.norm(e['pot'][:3] - st0['pot'][:3])
    pe = np.mean([np.linalg.norm(x['palm'][:3] - x['cmd'][:3]) for x in o if x['tag'] in ('close', 'carry')])
    late = sum(x['f'].sum() > .1 for x in o if x['tag'] == 'back')
    th = sk.th
    f = np.mean([x['f'] for x in o if x['tag'] == 'close'][-3:] + [x['f'] for x in ca[:4]], 0)
    fixed = bool(th.get('stand') and P.get('held'))
    keep = 1. if fixed else np.mean([x['f'][1] > .1 and x['f'][2:].sum() > .1 for x in ca] + [0] * max(0, sk.clock.N['carry'] - len(ca)))
    c = dict(hands=0 if fixed else hands(o, sk.g.H.im), late=min(.5 * late, 4), keep=8 * (1 - keep), lift=10 * (1 - min(1, up / .08)), grip=0 if fixed else 4 * (f[1] < .1) + 4 * (f[2:].sum() < .1), inpot=10 * (not inpot), over=min(5, np.linalg.norm(hd[:2]) / .04),
             axis=min(6, 2 * np.arccos(np.clip(ax @ st, -1, 1)) / .3), slip=0 if fixed else min(slip, 8), push=0 if fixed else min(push / .01, 5), pot=min(pm / .004, 6),
             bump=min(.3 * sum(x['bump'] for x in o), 5), track=min(pe / .02, 3), slow=2 * (th['slow'] - .7), speed=.3 * float(np.linalg.norm(o[-1]['obj'][:3] - o[-3]['obj'][:3]) > .002),
             human=.3 * nrm(th, ('off0', 'off1', 'off2'), .01) + .3 * nrm(th, ('rot0', 'rot1', 'rot2'), .15) + .2 * nrm(th, ('via0', 'via1', 'via2'), .02) + .2 * nrm(th, ('drop0', 'drop1', 'drop2'), .015))
    return sum(c.values()), dict(c, _ok=bool(inpot and up > .08 and pm < .02), _tilt=float(np.degrees(np.arccos(ax[2]))), _hd=(1e3 * hd).round().tolist(), _steps=len(o))


def hands(o, im, n=12):
    """cost of fingers through each other (measured hand, whole rollout with its transitions) or splayed beyond the author's 99 % (47 mm)"""
    X = np.array([overlap(im, o[i]['hand']) for i in np.linspace(0, len(o) - 1, n).astype(int)])
    return float(min(8, max(0., X[:, 0].max()) / .001) + min(4, 2 * np.maximum(0., X[:, 0]).mean() / .001) + min(6, max(0., X[:, 1].max() - .042) / .004))


def cost2(o, sk, st0, P):
    s = [x for x in o if x['tag'] == 'stir']
    e, cl = o[-1], [x for x in o if x['tag'] == 'close'][-1]
    th = sk.th
    deg, done = max(x['deg'] for x in s), bool(e['done'])
    b = s[20:] or s
    r = lambda x: mul(inv(T7w(x['palm'])), T7(x['obj']))  # noqa: E731
    A, B = r(s[min(5, len(s) - 1)]), r(e)
    slip = np.linalg.norm(A[0] - B[0]) / .015 + (A[1] * B[1].inv()).magnitude() / .3
    push = np.linalg.norm(cl['obj'][:3] - st0['obj'][:3])
    pm = max(np.linalg.norm(x['pot'][:3] - st0['pot'][:3]) for x in o)
    al = np.array([x['arm'] for x in s])
    im = sk.g.H.im
    lim = float(np.clip(.10 - np.minimum(al - im.LO, im.HI - al).min(1), 0, .10).mean() / .10)
    way = [x for x in o if x['tag'] in ('move', 'reach')]
    touch = sum(x['f'].sum() > .3 or x['bump'] for x in way[4:])
    miss = np.linalg.norm(cl['palm'][:3] - cl['cmd'][:3])
    c = dict(hands=hands(o, im), touch=min(.5 * touch, 8), miss=min(miss / .02, 5), turn=12 * (1 - min(deg, 690) / 690), done=6 * (not done), ring=4 * np.mean([max(0, .0275 - x['rad']) / .004 for x in b]), slip=min(slip, 6), push=min(push / .03, 4),
             pot=min(pm / .004, 8), weak=3 * max(0., 1 - np.mean([x['f'].sum() for x in b]) / 12), bump=min(.2 * sum(x['bump'] for x in o), 6), hold=3 * np.mean([(x['f'] > .05).sum() < 2 for x in b]), limit=2 * lim, steps=len(o) / 60,
             human=.3 * nrm(th, ('off0', 'off1', 'off2'), .01) + .3 * nrm(th, ('rot0', 'rot1', 'rot2'), .2) + .1 * nrm(th, ('v0', 'v1', 'v2'), .03)
             + .5 * abs(th['dz'] - np.clip(P['p2']['stir']['dz'], .045, .082)) / .015)
    return sum(c.values()), dict(c, _ok=done and pm < .02, _deg=float(deg), _pot=float(1e3 * pm), _rad=float(1e3 * np.median([x['rad'] for x in b])), _steps=len(o))


JIT = np.random.default_rng(7).normal(size=(8, 6)) * [.003, .003, .05, .003, .003, .05]      # hypotheses 3-7 also start with the objects a little displaced


def jitter(p, d):
    """pose7 moved by (dx, dy) and turned by d[2] about the vertical"""
    q = R.from_euler('z', d[2]) * T7(p)[1]
    return to7((np.asarray(p[:3], float) + [d[0], d[1], 0], q))


def reset(im, st0, m=0):
    d = JIT[m] if m >= 3 else np.zeros(6)
    im.set(st0['arm'], st0['hand'], jitter(st0['obj'], d[:3]), dict(pot=jitter(st0['pot'], d[3:])), TOP - .03, hand_t=st0['hand_t'])


def job(a):
    """one rollout of part i under hypothesis m"""
    m, i, th, P, th1 = a
    im, H = sim_of(P['hand'], m)
    st0 = P['st0']
    try:
        if i == 0:
            reset(im, st0, m)
            st0 = dict(im.state(), hand_t=st0['hand_t'])
            sk = Pick(H, P, th, st0)
            o = roll(im, sk)
            n = len(o)
            c, d = cost1(o, sk, st0, P)
            if d['_ok']:                # a drop from which the hand can take the handle
                st = im.state()
                d['next'] = 0. if not P['G2'] else min(choose(H, P, TH2, T7(st['obj']), T7w(st['palm']), st['arm'], T7(st['pot']))[0] / 5, 5)
                c, d['_ok'] = c + d['next'], d['next'] < 3.
            else:
                c, d['next'] = c + 5, 5
            return c, dict(d, _steps=n)
        key = (P['hand'], m, P['ep'], json.dumps(th1))
        if key not in _C:
            _C.clear() if len(_C) > 40 else None
            reset(im, st0, m)
            o = roll(im, Pick(H, P, th1, dict(im.state(), hand_t=st0['hand_t'])))
            v = np.empty(mujoco.mj_stateSize(im.M, SPEC))
            mujoco.mj_getState(im.M, im.D, v, SPEC)
            _C[key] = (v, dict(im.state(), hand_t=o[-1]['hand_t']), im.M.body_pos[im.TB].copy(), len(o))
        v, st, tb, n1 = _C[key]
        im.M.body_pos[im.TB] = tb
        mujoco.mj_setState(im.M, im.D, v, SPEC)
        mujoco.mj_forward(im.M, im.D)
        mujoco.mj_setState(im.M, im.D, v, SPEC)
        sk = Stir(H, P, th, st)
        c, d = cost2(roll(im, sk), sk, dict(st, pot=st0['pot'] if m < 3 else jitter(st0['pot'], JIT[m][3:])), P)
        return c, dict(d, _total=n1 + d['_steps'])
    except (np.linalg.LinAlgError, ValueError):
        return 99., {}


TH1, TH2 = SPACE1.asdict(SPACE1.x0), SPACE2.asdict(SPACE2.x0)


def plan_like(hand, ep, ref, rd):
    """plan of one hand started from another hand's tuned solution of the same layout (ref: its directory): same demo parts, same contact
    points, contact IK near that hand's palm poses, which the common arm can reach. None if there is no good solution"""
    f = ref / f'{ep}_r{rd}.json'
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    if min(d['good']) < 5:
        return None
    Q, (t1, t2) = pickle.load(open(plan_file(ref, ep, rd), 'rb')), d['ths']
    im, H = sim_of(hand)
    h = load(ep)
    st0 = context(hand, h)[2]
    pot = h['others']['pot'][0]

    def near(H, G, sel, th, obj7):
        g = Grasp(None, G, sel, th, fingers=False)
        q = dict(sel, z={k: v + th.get('cz', 0.) + (th['thz'] if k == 1 else th['fiz']) for k, v in sel['z'].items()})
        return ik(im, H, q, g.T, obj7, pot, starts=3, prior=(.012, .15)), q
    G1, s1 = near(H.tip, Q['G1'], Q['s1'], t1, h['obj'][0])
    G1 = dict({k: Q['G1'][k] for k in ('yaw', 'turn', 'margin', 'arm_err', 'drop_err')}, **G1)
    st = turn_z(G1['yaw'], Q['p2']['settle'])
    r = [near(H, G, q, t2, to7((st[0] + pot[:3], st[1]))) for G, q in zip(Q['G2'], Q['s2'])]
    P = dict(Q, hand=hand, st0=st0, G1=G1, s1=s1, G2=[x[0] for x in r], s2=[x[1] for x in r], like=str(ref.name))
    P.pop('hp', None)
    zero = ('off0', 'off1', 'off2', 'rot0', 'rot1', 'rot2', 'thz', 'fiz', 'cz', 'cy')
    P['x0'] = [dict({k: v for k, v in t.items() if k not in zero + ('sq', 'dn', 'dnt', 'lag')}) for t in (t1, t2)]
    return P


def start_dist(D, a, b):
    """distance of two start layouts: spoon relative to the pot (m), pot position (half weight), spoon heading (0.1 m per rad)"""
    (sa, pa, ha), (sb, pb, hb) = D[a]['start'], D[b]['start']
    return float(np.linalg.norm(np.r_[(sa - pa) - (sb - pb), .5 * (pa - pb), .1 * DM.wrap(ha - hb)]))


def warm(out, i, space, run, ep, n=6):
    """starts of the search: solutions of the layouts that start closest to this one (parameters are relative to the contact IK, so they
    carry over), best on this layout first; [] if there are none"""
    D, B = pickle.load(open(DATA / 'params.pkl', 'rb')), {}
    for f in [*out.glob('*_r*.json'), *(out / 'bank').glob('*.json')]:
        d = json.loads(f.read_text())
        if len(d['good']) > i and d['good'][i] >= (5 if i == 0 else 3) and d['ths'][i]:
            x = np.clip([d['ths'][i].get(k, x) for k, x in zip(space.keys, space.x0)], space.lo, space.hi)
            B[(start_dist(D, ep, d['ep']), -d['good'][i], d['J'][i], f.name)] = x
    X = [space.x0] + [B[k] for k in sorted(B)[:n]]
    c = [x[0] for x in run([(0, x) for x in X])]
    return [X[k] for k in np.argsort(c)] if B else []


def search(run, space, budget, ok, seed, x0, log, enough):
    """cem in blocks of three rounds: stop as soon as the choice passes `enough` of the hypotheses"""
    best, ev, n = None, 0, budget[0]
    for x in x0[:2]:                # a solution of a neighbour may pass as it is
        r = run([(h, x) for h in range(len(HYPS))])
        ev += len(HYPS)
        J = np.array([c[0] for c in r])
        r = dict(x=x, J=float(J.mean() + .5 * J.std()), good=[bool(ok(c[1])) for c in r], info=[c[1] for c in r])
        if best is None or (sum(r['good']), -r['J']) > (sum(best['good']), -best['J']):
            best = r
    if best is not None:
        log(f"warm: good {sum(best['good'])}/{len(HYPS)} J {best['J']:.1f}")
        if sum(best['good']) >= enough:
            return dict(best, evals=ev)
    x0 = best['x'] if best is not None else None
    for b in range(0, n, 3):
        r = cem(run, space, min(3, n - b), budget[1], len(HYPS), ok, seed=seed + 100 * b, x0=x0, log=log, top=5)
        ev += r['evals']
        if best is None or (sum(r['good']), -r['J']) > (sum(best['good']), -best['J']):
            best = r
        x0 = best['x']
        log(f"block {b // 3}: good {sum(r['good'])}/{len(HYPS)} J {r['J']:.1f}")
        if sum(best['good']) >= enough:
            break
    return dict(best, evals=ev)


def plan_file(out, ep, rd):
    return out / f"{ep}_plan{rd or ''}.pkl"


START = dict(sharpa=dict(off1=-.004, sq=.028, thz=-.008, fiz=.005, cy=-.002, dn=.004, dnt=.006, lag=.1, soft=.19))       # hand parameter: other start values of the pick search


def tune_one(a):
    hand, ep, rd, out, budget = a
    for k, v in START.get(hand, {}).items():
        SPACE1.x0[SPACE1.index(k)[0]] = v
    t = time.time()
    SPACE2.lo[SPACE2.index('sq')[0]] = FIRM.get(hand, .012)
    f = out / f'{ep}_r{rd}.json'
    try:
        g = plan_file(out, ep, rd)
        lib = out / 'lib.pkl'
        P = pickle.load(open(g, 'rb')) if g.exists() else plan_own(hand, ep, rd, pickle.load(open(lib, 'rb')), out) if lib.exists() else (hand != 'wuji2' and plan_like(hand, ep, out.parent / 'wuji2', rd)) or plan((hand, ep, rd))
        pickle.dump(P, open(g.with_suffix('.tmp'), 'wb'))
        g.with_suffix('.tmp').rename(g)
        P['short'] = dict(n=0, K=set())
        t1 = time.time() - t
        L = tune_left(hand, ep, pickle.load(open(DATA / 'params.pkl', 'rb')), out)
        ok = lambda d: d.get('_ok', False)  # noqa: E731
        f1 = lambda L: [job((m, 0, SPACE1.asdict(x), P, None)) for m, x in L]  # noqa: E731
        lib = P.get('lib')
        x1 = [np.array([P['x0'][0].get(k, v) for k, v in zip(SPACE1.keys, SPACE1.x0)])] if 'x0' in P else warm(out, 0, SPACE1, f1, ep)
        if lib:                 # the pick itself works: search around it, mostly where the spoon goes
            fix = 0. if P['x0'][0].get('stand') else .4         # a pick chosen in PhysX itself stays as it is, only the way is tuned
            SPACE1.sg = np.array([g * (1. if k in CARRY + ('back', 'slow') else fix) for k, g in zip(SPACE1.keys, SPACE1.sg)])
        r = search(f1, SPACE1, budget[:2], ok, rd, x1, lambda x: print(ep, 'pick', x, f'{time.time() - t:.0f}s', flush=True), 6)
        th1 = SPACE1.asdict(r['x'])
        (out / f'{ep}_part1.json').write_text(json.dumps(th1))

        def f2(L):
            """during the search every candidate is judged on two physics hypotheses: the spoon comes to rest differently in each"""
            o = []
            for m, x in L:
                c = job((m, 1, SPACE2.asdict(x), P, th1))
                if m == 0 and c[0] < 30:
                    e = job((2, 1, SPACE2.asdict(x), P, th1))
                    c = (.5 * c[0] + .5 * e[0], dict(c[1], _ok=c[1].get('_ok', False) and e[1].get('_ok', False)))
                o.append(c)
            return o
        if not sum(r['good']):          # nothing lifts in this simulator: keep the best pick and a neighbour's stirring for a try in PhysX
            x = (warm(out, 1, SPACE2, lambda L: [(0., {})] * len(L), ep) or [SPACE2.x0])[-1]
            if P.get('x0') and P['x0'][1]:
                x = np.array([P['x0'][1].get(k, v) for k, v in zip(SPACE2.keys, SPACE2.x0)])
            d = dict(ep=ep, hand=hand, round=rd, donors=P['donors'], pick_from=P.get('pick_from'), lib_pick=P.get('lib_pick'), way=P.get('way'), pick_diff=P.get('pick_diff'), pick_share=P.get('pick_share'), stir_from=P.get('stir_from'), ths=[th1, SPACE2.asdict(x)], J=[round(r['J'], 2), 99.], good=[0, 0], evals=r['evals'], wall_s=round(time.time() - t))
            f.with_suffix('.tmp').write_text(json.dumps(d))
            f.with_suffix('.tmp').rename(f)
            return f"FAILED {ep} pick J {r['J']:.1f} ik {P['G1']['cost']:.1f} turn {P['G1']['turn']} total {d['wall_s']}s"
        if hand in FIRM:        # its handle grasps were searched for holding strength (t45_hold.py): only fine changes of the grasp itself here
            SPACE2.sg = np.array([g * (.3 if k[:3] in ('off', 'rot', 'thz', 'fiz') else 1.) for k, g in zip(SPACE2.keys, SPACE2.sg)])
        x2 = warm(out, 1, SPACE2, f2, ep)
        if P.get('x0') and P['x0'][1]:
            x = np.array([P['x0'][1].get(k, v) for k, v in zip(SPACE2.keys, SPACE2.x0)])
            x2 = [x] + x2 if not x2 or f2([(0, x)])[0][0] < 30 else x2[:1] + [x]
        q = search(f2, SPACE2, budget[2:], ok, rd, x2, lambda x: print(ep, 'stir', x, f'{time.time() - t:.0f}s', flush=True), 5)
        mean = lambda I: {k: round(float(np.mean([x.get(k, 0) for x in I])), 1) for k in I[0] if k[0] != '_' and np.mean([x.get(k, 0) for x in I]) > .4}  # noqa: E731
        d = dict(ep=ep, hand=hand, round=rd, pick_from=P.get('pick_from'), lib_pick=P.get('lib_pick'), lib_way=P.get('lib_way'), way=P.get('way'), pick_diff=P.get('pick_diff'), pick_share=P.get('pick_share'), stir_from=P.get('stir_from'), grip=dict(src=sorted(set(P['src'])), n=len(P['src']), score=round(P['grip_score'], 1)), left=dict(donor=L['donor'], good=L['good'], J=round(L['J'], 2)), donors=P['donors'], ths=[th1, SPACE2.asdict(q['x'])], J=[round(r['J'], 2), round(q['J'], 2)], good=[sum(r['good']), sum(q['good'])],
                 evals=r['evals'] + q['evals'], steps=[x.get('_total') for x in q['info']], terms=[mean(r['info']), mean(q['info'])], ik=[P['G1']['cost']] + [g['cost'] for g in P['G2']], wall_s=round(time.time() - t))
        # the demos stir lower (head 58 mm above the pot's base) than the tuned circles run: a lower one is tried first where it holds
        t2 = d['ths'][1]
        lo = dict(t2, dz=float(np.clip(P['p2']['stir']['dz'], .045, .055)))
        if t2['dz'] - lo['dz'] > .006 and sum(q['good']) >= 5:
            g = sum(bool(ok(job((m, 1, lo, P, th1))[1])) for m in range(len(HYPS)))
            d.update(good_low=g, low=[th1, lo] if g >= sum(q['good']) - 1 else None)
        f.with_suffix('.tmp').write_text(json.dumps(d))
        f.with_suffix('.tmp').rename(f)
        return f"TUNED {ep} donors {P['donors']} ok hyps {d['good']} J {d['J']} steps {d['steps']} ik cost {np.round(d['ik'], 1).tolist()} terms {d['terms']} evals {d['evals']} plan {t1:.0f}s total {d['wall_s']}s"
    except Exception:
        import traceback
        return f'ERR {ep} ' + traceback.format_exc()[-900:]


def tune_all(a):
    a.out.mkdir(parents=True, exist_ok=True)
    B = tuple(int(x) for x in a.budget.split(','))
    if a.eps.startswith('@'):           # @file:key = list in the order of t45_layouts.json
        f, k = a.eps[1:].split(':')
        a.eps = ','.join(str(x) for x in json.loads(Path(f).read_text())[k])
    L = [(a.hand, int(x), a.round, a.out, B) for x in a.eps.split(',') if not (a.out / f'{int(x)}_r{a.round}.json').exists()]
    with mp.get_context('fork').Pool(a.jobs, maxtasksperchild=1) as po:
        for m in po.imap_unordered(tune_one, L, chunksize=1):
            print(m, flush=True)
    print('TUNE DONE', a.hand, flush=True)


# ------------------------------------------------------------------ left hand: thumb and fingers span the rim of the pot from above
SPACEL = Space([('off0', 0, .006, -.03, .03), ('off1', 0, .006, -.03, .03), ('off2', 0, .006, -.03, .03), ('rot0', 0, .08, -.35, .35), ('rot1', 0, .08, -.35, .35),
                ('rot2', 0, .08, -.35, .35), ('sq', .024, .004, .003, .03), ('open', .025, .006, .012, .04), ('dn', .004, .004, -.004, .016)])


def rim(a, z=.100, up=.35):
    """outer rim point of the pot at world angle a (pot upright), normal outwards and a little up"""
    d = np.array([np.cos(a), np.sin(a), 0.])
    A = R.from_quat([.7071068, 0, 0, .7071068]).inv()          # the pot's own frame is y-up
    o, u = A.apply([0, 0, z]), A.apply(d)
    best = 0.
    for e, _l, _h in planes('dutch_oven'):
        nd, c = e[:, :3] @ u, e[:, :3] @ o + e[:, 3]
        t = -c / np.where(np.abs(nd) < 1e-9, 1e-9, nd)
        t1, t0 = t[nd > 0].min(), t[nd < 0].max() if (nd < 0).any() else -9
        if t1 > t0:
            best = max(best, min(t1, .080))         # the ears start farther out
    n = d + up * UP
    return best * d + UP * z, n / np.linalg.norm(n)


def left_demo(h):
    """rim angles of the author's thumb and fingertips, palm relative to the pot, first frame of the hold"""
    im = _SIM.setdefault('authorL', make_sim('wuji1', side='left'))
    n, P = len(h['obj']), h['obj']
    c = [DM.touch(im, h, i, dmax=.002) for i in range(0, n, 2)]
    r = runs([len(x) > 0 for x in c])
    if not r:
        return None
    a, b = r[-1]
    K = {}
    for i in range(min(a + 4, b - 1), min(b, a + 25)):
        for k, v in c[i].items():
            if k[0] and k[1] == 4:
                K.setdefault(k[0], []).append(T7(P[2 * i])[1].apply(v[1]))
    K = {k: np.median(v, 0) for k, v in K.items() if len(v) > 6}
    i = min(n - 1, 2 * a + 12)
    ang = {k: float(np.arctan2(v[1], v[0])) for k, v in K.items()}
    f = [k for k in ang if k in (2, 3)]
    ok = 1 in ang and bool(f) and all(np.radians(60) < DM.wrap(ang[1] - ang[k]) < np.radians(170) for k in f) and K[1][2] > .08
    return dict(ok=ok, ang=ang, palm=(h['palm'][i, :3] - P[i, :3], T7(h['palm'][i])[1]), frame=2 * a)


def plan_left(hand, ep, D):
    """contact IK of the left hand on the rim; donor: the demo with the closest start layout where thumb and a finger are seen"""
    s = lambda e: np.r_[D[e]['start'][0], D[e]['start'][1]]  # noqa: E731
    for e in sorted(D, key=lambda e: np.linalg.norm(s(e) - s(ep)))[:60]:
        d = left_demo(load(e, 'left'))
        if d and d['ok']:
            break
    h = load(ep, 'left')
    key = (hand, 'L', 0)
    if key not in _SIM:
        im = make_sim(hand, HYPS[0], side='left')
        _SIM[key] = im, reduce(PadHand(im), im)
    im, H = _SIM[key]
    im.set(h['arm'][0], np.zeros(20), h['obj'][0], {k: v[0] for k, v in h['others'].items()}, h['table'][0][2])
    im._q0 = im.D.qpos.copy()
    st0 = dict(im.state(), hand_t=np.zeros(20))
    pot = h['obj'][0]
    # thumb against index finger across the rim; the other fingers lie beside the index, bent as it is (author: parallel). With a contact of its own
    # the middle finger crossed over the index
    ang = {1: d['ang'][1], 2: d['ang'][2] if 2 in d['ang'] else d['ang'][3] + np.radians(-16)}
    q, C = T7(pot)[1].inv(), {}
    for k, a in ang.items():
        p, n = rim(a)
        C[k - 1] = q.apply(p), q.apply(n)
    best = None
    for a in (0, 20, -20, 40, -40):
        r = R.from_euler('z', a, degrees=True)
        pl = (q.apply(r.apply(d['palm'][0])), q * r * d['palm'][1])
        G = ik_nat(im, H, C, pl, pot, lambda L: hull_depth('dutch_oven', L), 'left', (.03, .3), im._q0)
        T = mul(T7(pot), G['palm'])
        _q, e1, m = follow_arm(im, h['arm'][0], [(T[0] + UP * .08, T[1]), T])
        c = G['cost'] + e1 / .002 + 20 * max(0, .1 - m) / .1 + abs(a) / 10
        if best is None or c < best['score']:
            best = dict(G, score=c, turn=a, arm_err=e1, margin=m)
        if best['score'] < 8:
            break
    return dict(donor=e, G=best, ang=ang, st0=st0, frame=d['frame'])


class Left:
    """over the rim, down, close, hold (the palm stays where it closed)"""

    def __init__(s, H, L, th, st0):
        s.k, G = 0, L['G']
        s.G, s.h0, s.start = G, np.asarray(st0['hand_t'], float), T7w(st0['palm'])
        pot = T7(st0['obj'])
        T = (G['palm'][0] + pot[1].inv().apply([th['off0'], th['off1'], th['off2']]), G['palm'][1] * R.from_rotvec([th['rot0'], th['rot1'], th['rot2']]))
        TI, up = inv(T), pot[1].inv().apply(UP)

        def q_at(d, q0, w, dn=0.):
            c = np.zeros((5, 3))
            for f in G['hold']:
                p, n = G['C'][f]
                c[f] = TI[0] + TI[1].apply(p + n * (H.r[f] + d) - up * dn)
            return reach_near(H, c, q0, G['q'], G['hold'], w)
        s.qg = q_at(0, G['q'], .012)
        s.qs = q_at(-th['sq'], s.qg, .004, th['dn'])
        s.qo = opened(H, s.qg, G['hold'], {f: TI[1].apply(G['C'][f][1]) for f in G['hold']}, th['open'])
        s.qo, s.qs = (beside(H, together(H, x, s.qg, G['hold']), s.qg, G['hold']) for x in (s.qo, s.qs))
        s.gr = mul(pot, T)
        s.relax = 2
        s.pre = (s.gr[0] + UP * .07, s.gr[1])
        s.clock, s.aim = StageClock(dict(approach=frames(s.start, s.pre, 15), reach=12, close=10, hold=100000)), Aim(hold=8)

    def act(s, st):
        n, u = s.clock(s.k)
        s.k += 1
        W_ = T7w(st['palm'])
        if n == 'approach':
            T, q = between(s.start, s.pre, ease(u)), s.h0 + (s.qo - s.h0) * min(1, 1.3 * ease(u))
        elif n == 'reach':
            T, q = s.aim(between(s.pre, s.gr, ease(u / .8)), W_), s.qo
            s.k -= int(u >= 1 and s.aim.wait())
        else:
            if n == 'hold' and s.relax:         # the arm stood 2 cm behind its command and pressed on the rim; when the thumb was knocked off, the
                s.relax -= 1                    # fingers then pushed the pot away. Only the fingers pinch: the arm holds where it is
                s.gr = between(s.gr, W_, .25)
            T, q = s.gr, s.qo + (s.qs - s.qo) * (u if n == 'close' else 1.)
        return row(T, q), n


def jobL(a):
    """approach, close and 40 frames of holding under hypothesis m: once touched, the pot must stay touched and stay in place"""
    m, th, hand, L = a
    key = (hand, 'L', m)
    if key not in _SIM:
        im = make_sim(hand, HYPS[m], side='left')
        _SIM[key] = im, reduce(PadHand(im), im)
    im, H = _SIM[key]
    st0 = L['st0']
    im.set(st0['arm'], st0['hand'], st0['obj'], dict(spoon=st0['spoon']), TOP - .03, hand_t=st0['hand_t'])
    sk, cl = Left(H, L, th, st0), Clean(im)
    F, n = [], 0
    while sk.k < sk.clock.b[3] + 40 and n < 200:
        c, t = sk.act(im.state())
        c[6:26] = cl(c[6:26], t in PINCH)
        im.step(c)
        F.append(im.forces()[0])
        n += 1
    F, st = np.array(F), im.state()
    f = F.sum(1)
    i = int(np.argmax(f > .05)) if (f > .05).any() else len(f)
    lost = int((f[i:] < .05).sum()) if i < len(f) else 40
    mv = np.linalg.norm(st['obj'][:3] - st0['obj'][:3])
    both = 2 - (F[-10:, 1].mean() > .1) - (F[-10:, 2:].sum(1).mean() > .1)
    d = dict(lost=min(.5 * lost, 12), both=4 * both, move=min(mv / .003, 8), force=min(max(0, f[-10:].mean() - 25) / 10, 4),
             human=.3 * nrm(th, ('off0', 'off1', 'off2'), .01) + .3 * nrm(th, ('rot0', 'rot1', 'rot2'), .15))
    return sum(d.values()), dict(d, _ok=lost == 0 and both == 0 and mv < .006, _f=float(f[-10:].mean()), _n=int(sk.clock.b[3]))


def tune_left(hand, ep, D, out, log=None):
    """<ep>_left.pkl: contact IK, donor and tuned offsets of the left hand"""
    f = out / f'{ep}_left.pkl'
    if f.exists():
        return pickle.load(open(f, 'rb'))
    L = plan_left(hand, ep, D)
    r = cem(lambda X: [jobL((m, SPACEL.asdict(x), hand, L)) for m, x in X], SPACEL, 5, 40, 4, lambda d: d['_ok'], log=log)
    L.update(th=SPACEL.asdict(r['x']), J=r['J'], good=sum(r['good']), info=r['info'][0])
    pickle.dump(L, open(f, 'wb'))
    return L


def left_hand(hand):
    im = make_sim(hand, HYPS[0], side='left')
    return reduce(PadHand(im), im)


def again(ths, n):
    """parameters of the n-th repeated try: the same ones give exactly the same failure in a fresh process; slower, firmer, other stirring tilt"""
    if not n:
        return ths
    t1, t2 = dict(ths[0]), dict(ths[1])
    t1['slow'] = min(1.8, t1['slow'] * (1 + .12 * n))
    t2.update(sq=min(.034, t2['sq'] + .003 * n), soft=min(.4, t2['soft'] * (1 + .15 * n)), slow2=min(2.2, t2['slow2'] * (1 + .1 * n)), deg=max(4., t2['deg'] * (1 - .06 * n)),
              tilt=float(np.clip(t2['tilt'] + (.2 if n % 2 else -.2), .3, 1.3)))
    return [t1, t2]


def serve(a):
    """JSON lines: {op: start, ep, round, st} / {op: act, st} -> {cmd, stage, last}. st: obj, pot (pose7), palm (pose6), hand (20)"""
    out = sys.stdout
    sys.stdout = sys.stderr
    im, H = sim_of(a.hand)
    sk = lf = HL = None
    held = waited = 0
    for line in sys.stdin:
        r = json.loads(line)
        try:
            st = {k: np.asarray(v, float) for k, v in r['st'].items()}
            if r['op'] == 'start':
                P = pickle.load(open(plan_file(a.out, r['ep'], r['round']), 'rb'))
                d = json.loads((a.out / f"{r['ep']}_r{r['round']}.json").read_text())
                n = int(r.get('again') or 0)
                ths = again(d['low'] if r.get('variant') == 'low' and d.get('low') else d['ths'], n)
                if n > 1:           # and not with the handle grasps that failed before
                    P['G2'] = [dict(g, cost=g['cost'] + 30 * (e in (r.get('avoid') or []))) for g, e in zip(P['G2'], P['src'])]
                sk, lf = Chain(H, P, ths, st, limit=r.get('limit', 628)), None
                held = waited = 0
                L = pickle.load(open(a.out / f"{r['ep']}_left.pkl", 'rb'))
                HL = left_hand(a.hand) if HL is None else HL
                o = dict(ok=True, donors=d['donors'], good=d['good'])
            else:
                if LEFT_LATE.get(a.hand) and sk.i == 1 and isinstance(sk.sk, Stir):
                    # a pot touched once and lost again fails the try (22 of 50 failures, none of 22 successes), mostly knocked by the right hand on its
                    # way to the handle: the left hand waits above the rim until the right one holds the handle, that one then waits for the left
                    b = sk.sk.clock.b[3]
                    held = held + 1 if sk.sk.k >= b and float(st.get('force', 1.)) > .05 else 0
                    st['wait'] = bool(sk.sk.k >= b and held and waited < 80 and (lf is None or lf.k <= lf.clock.b[3] + 1))
                    waited += int(st['wait'])
                c, n = sk.act(st)
                o = dict(cmd=c.tolist(), stage=n, last=bool(sk.last), retries=sk.n, grip_from=int(sk.P['src'][sk.sk.kq]) if isinstance(sk.sk, Stir) else None)
                if sk.i == 1:                      # the left hand comes while the right hand takes the handle, as in the demos
                    sl = dict(obj=st['pot'], palm=st['palm_l'], hand_t=st['hand_l'])
                    lf = Left(HL, L, L['th'], sl) if lf is None else lf
                    k = lf.k
                    cl, nl = lf.act(sl)
                    if LEFT_LATE.get(a.hand) and k == lf.clock.b[1] - 1 and not held and waited < 80:
                        lf.k = k
                    CL = Clean(HL.im) if lf.k <= 1 else CL
                    cl[6:26] = CL(cl[6:26], nl in PINCH)
                    o.update(cmd_l=cl.tolist(), stage_l=nl)
        except Exception:
            import traceback
            o = dict(error=traceback.format_exc()[-1500:])
        out.write(json.dumps(o) + '\n')
        out.flush()


def _params(e):
    try:
        return extract(load(e))
    except Exception as x:
        return dict(id=e, ok1=False, ok2=False, why=repr(x))


def params_all(a):
    """demo parameters of all 300 author episodes -> <DATA>/params.pkl"""
    with mp.get_context('fork').Pool(a.jobs) as po:
        r = {x['id']: x for x in po.imap_unordered(_params, range(5600, 5900))}
    pickle.dump(r, open(DATA / 'params.pkl', 'wb'))
    v = list(r.values())
    q = lambda f, c=lambda x: True: np.percentile([f(x) for x in v if c(x)], [10, 50, 90]).round(1).tolist()  # noqa: E731
    print('demos', len(v), 'stir found', sum('stir' in x for x in v), 'pick ok', sum(x['ok1'] for x in v), 'handle ok', sum(x['ok2'] for x in v), 'both', sum(x['ok1'] and x['ok2'] for x in v))
    print('why', [x.get('why') for x in v if 'why' in x][:5])
    print('thumb side', np.unique([x['pick']['side'] for x in v if x['ok1']], return_counts=True), 'thumb z', q(lambda x: 1e3 * x['pick']['z'][1], lambda x: x['ok1']))
    print('drop head z', q(lambda x: 1e3 * x['drop_head'][2], lambda x: 'rl' in x), 'grip thumb z', q(lambda x: 1e3 * x['grip']['z'][1], lambda x: x['ok2']))
    print('frames lift', q(lambda x: x['L'], lambda x: 'rl' in x), 'lift->release', q(lambda x: x['rl'] - x['L'], lambda x: 'rl' in x), 'release->grip', q(lambda x: x['reg'] - x['rl'], lambda x: 'rl' in x), 'grip->stir', q(lambda x: x['st'] - x['reg'], lambda x: 'rl' in x), 'stir', q(lambda x: x['stir']['n'], lambda x: 'stir' in x))
    print('stir rho', q(lambda x: 1e3 * x['stir']['rho'], lambda x: 'stir' in x), 'dz', q(lambda x: 1e3 * x['stir']['dz'], lambda x: 'stir' in x), 'deg/frame', q(lambda x: x['stir']['deg'], lambda x: 'stir' in x), 'tilt', q(lambda x: x['stir']['tilt'], lambda x: 'stir' in x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['scene', 'replay', 'params', 'tune', 'left', 'serve', 'lib'])
    ap.add_argument('--eps', default='')
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--hand', default='wuji2')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--round', type=int, default=0)
    ap.add_argument('--budget', default='9,60,6,40', help='rounds and samples of the pick, then of the stirring part')
    a = ap.parse_args()
    if a.mode == 'scene':
        return write_scene()
    if a.mode == 'lib':         # --eps: directories with solved layouts, comma separated; writes <out>/lib.pkl
        L = build_lib(a.hand, a.eps.split(','), a.out / 'lib.pkl')
        return print('library', [(b['ep'], b['pick_from'], b['good']) for b in L])
    if a.mode == 'left':
        a.out.mkdir(parents=True, exist_ok=True)
        D = pickle.load(open(DATA / 'params.pkl', 'rb'))
        with mp.get_context('fork').Pool(a.jobs, maxtasksperchild=1) as po:
            for e, L in zip(a.eps.split(','), po.starmap(tune_left, [(a.hand, int(e), D, a.out) for e in a.eps.split(',')], chunksize=1)):
                print(e, 'left donor', L['donor'], 'cost %.1f J %.2f good %d/4' % (L['G']['cost'], L['J'], L['good']), {k: round(v, 1) if isinstance(v, float) else v for k, v in L['info'].items()}, flush=True)
        return
    if a.mode == 'serve':
        return serve(a)
    if a.mode == 'tune':
        return tune_all(a)
    if a.mode == 'params':
        return params_all(a)
    replay([int(x) for x in a.eps.split(',')])


if __name__ == '__main__':
    main()
