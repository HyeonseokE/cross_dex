"""t37 scrub bottle with paired-demo skills (cross_dex/handson/skills/paired): each layout uses the author demo of the SAME layout.

Follows the evodex paired-demo method (METHOD_KO.md) and the t50 example (t50_paired.py). Read from the author's Wuji1 demo:
which fingertip touches the brush where (brush frame), the author's brush path relative to the bottle from the closure to the
end of the scrub, stage frames. The motion is made by the skill: approach -> reach -> close (contact IK fingers) -> move (the
brush follows the author's brush-in-bottle path; palm = brush goal x measured palm-in-brush) -> open -> retreat.

Simplifications in MuJoCo (stated in the result files): one arm (right); the bottle is static at its start pose (the author's
left hand only braces it); the scrub predicate is approximated (bands by bristle height while the bristles touch the bottle,
path length in contact, order, release). PhysX (t37_aspire.py grasp_mode 'paired') is the judge.

  tune   python t37_paired.py tune --hand wuji2 --eps 5965,5904 --out <dir> --jobs 8
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cross_dex.handson.skills.paired import demo as DM  # noqa: E402
from cross_dex.handson.skills.paired.cem import Space, cem  # noqa: E402
from cross_dex.handson.skills.paired.follow import ObjectFollower, StageClock  # noqa: E402
from cross_dex.handson.skills.paired.hand import PadHand  # noqa: E402
from cross_dex.handson.skills.paired.ik import arm_track, contact_ik, table_top  # noqa: E402
from cross_dex.handson.skills.paired.se3 import T7, T7w, ease, inv, mul, row, to7  # noqa: E402
from cross_dex.handson.skills.paired.sim import ArmHandSim, TaskScene  # noqa: E402

DATA = Path(os.environ.get('T37_PAIRED_DATA', '/workspace/datasets/handson/paired/t37'))
STATES = Path(os.environ.get('T37_STATES', '/workspace/datasets/handson/physx_wuji1/physx_wuji1_states'))
BRISTLE = np.array([-0.088, 0.0, 0.0])
BOTTLE_R = 0.0347
COM_X, GX_MAX = .05, .035     # brush centre of mass along its axis (asset inertia); largest shift of the author's contacts
BANDS = (0.060, 0.125, 0.190)
# task colliders (taskdev/.../generate_asset_layer.py)
BRUSH_COL = (('bristles', (-0.0555, 0, 0), 0.0765, 0.0135), ('ferrule', (-0.0025, 0, 0), 0.0310, 0.0140),
             ('handle', (0.1013, 0, 0), 0.1788, 0.0132))
BOTTLE_COL = (('body', (0, 0, 0.1025), 0.2050, 0.0347), ('shoulder', (0, 0, 0.22065), 0.0313, 0.0270),
              ('cap', (0, 0, 0.2431), 0.0136, 0.0128))
HYPS = [dict(mu=m, mass=a) for m, a in ((.6, 1), (.5, 1), (.7, 1), (.4, 1), (.6, 1.4), (.6, .7), (.8, 1), (.5, 1.4))]   # centred on mu .6 (t43: MuJoCo .6 matches PhysX)
SPACE = Space([  # name, start, sigma, low, high
    ('off0', 0, .006, -.025, .025), ('off1', 0, .006, -.025, .025), ('off2', 0, .006, -.025, .025),
    ('rot0', 0, .08, -.35, .35), ('rot1', 0, .08, -.35, .35), ('rot2', 0, .08, -.35, .35),
    ('sq', .006, .003, .0, .02), ('open', .025, .006, .012, .04), ('hop', .05, .015, .02, .10),
    ('slow_a', 1., .2, .6, 2.), ('slow_l', 1.5, .4, 1., 4.), ('slow_s', 1.5, .4, 1., 4.), ('press', .004, .003, -.004, .015), ('zoff', 0, .008, -.03, .03),
    ('c0', .0, .3, 0., 1.), ('lift0', .0, .01, 0., .04)])   # carry: skip c0 of the author's close->lift regrip; straight lift first


# closed-loop defaults (th overrides them): grip force window per holding finger (N), per-finger squeeze step / limit (m),
# scrub contact force window (N), radial steps (m / step), no-contact radius of the bristle point while it is brought in,
# bristle height window in which the first contact is made (inside the lowest band), allowed bristle lag behind the goal (m),
# extra control steps the scrub may wait
FB = dict(fb=1, grip_fb=0, f_min=2.5, f_max=18., f_on=1.5, grip_step=.0005, grip_max=.015, fs_lo=.15, fs_hi=1.2, rad_in=.0008, rad_out=.0012, rad_lim=.03,
          r_guard=.080, jm_ok=-1., jm_bad=-1., rot_rate=.03, free=0., level=0, roll=1, roll_rate=.05, roll_max=180, psi_max=45, psi_rate=.03, m_want=.2, back=.025, z_lo=.040, z_hi=.075, lag=.015, extra=60, top_n=70, top_z=.192, path_min=.10)


def scrub_force(im):
    """normal force between the brush and the bottle"""
    f, tot = np.zeros(6), 0.
    for i in range(im.D.ncon):
        c = im.D.contact[i]
        if {im.M.geom_bodyid[c.geom1], im.M.geom_bodyid[c.geom2]} == {im.SP, im.task.bottle_body}:
            mujoco.mj_contactForce(im.M, im.D, i, f); tot += abs(f[0])
    return tot


def sim_state(im, bottle):
    return dict(im.state(), bottle=bottle, ff=im.forces()[0], fs=scrub_force(im))


def th_of(x):
    return dict(zip(SPACE.keys, map(float, x)))


def cyl_depth(cols, axis):
    """signed distance (< 0 inside) to a union of capped cylinders along axis 0 (x) or 2 (z), object frame"""
    def f(L):
        out = []
        for _n, c, h, r in cols:
            d = L - np.asarray(c, float)
            a = d[:, axis]; rad = np.linalg.norm(np.delete(d, axis, 1), axis=1)
            dr, da = rad - r, np.abs(a) - h / 2
            out.append(np.where((dr > 0) | (da > 0), np.hypot(np.maximum(dr, 0), np.maximum(da, 0)), np.maximum(dr, da)))
        return np.min(out, 0)
    return f


BRUSH_DEPTH = cyl_depth(BRUSH_COL, 0)
TABLE_DZ = .005     # the brush rests on the sink floor (z .895); the cached MJCF table top is at .890


# ------------------------------------------------------------------ scene
class T37(TaskScene):
    scene_xml = str(DATA / 'mjcf' / 't37_scrub_bottle_scene_isaac.xml')
    obj, obj_joint = 'hs005_brush', 'hs005_brush_joint'
    fixed = dict(bottle='hs005_bottle')
    hyp0 = dict(mu=.9, mass=1., kp=1., com=0.)

    def configure(self, s, h, robot):
        keep = lambda n: robot(n) or n in ('world', 'table') or n.startswith('rokae_center') or n.startswith('head_')  # noqa: E731
        for b in list(s.bodies):            # the cached scene carries another task's objects: drop them
            if b.name and not keep(b.name) and b.parent is not None and b.parent.name == 'world':
                s.delete(b)
        bb = s.worldbody.add_body(name='hs005_brush')
        bb.add_freejoint(name='hs005_brush_joint')
        q = [math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0]
        for n, c, hh, r in BRUSH_COL:
            # T37_CAPS=1: capsule handle (smooth contacts; finger hulls on a MuJoCo cylinder chatter and throw the brush out of a held state)
            cap = os.environ.get('T37_CAPS') == '1' and n == 'handle'
            bb.add_geom(name=f'brush_{n}', type=mujoco.mjtGeom.mjGEOM_CAPSULE if cap else mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, hh / 2 - (r if cap else 0), 0], pos=list(c), quat=q, contype=1, conaffinity=1)
        bb.add_geom(name='brush_foot', type=mujoco.mjtGeom.mjGEOM_BOX, size=[.0155, .002, .0005], pos=[-.0025, 0, -.0135], contype=1, conaffinity=1)
        bb.explicitinertial = True
        bb.mass, bb.ipos, bb.inertia = .11 * h['mass'], [.05, 0, 0], [1.2e-5, 7.4e-4, 7.4e-4]
        bo = s.worldbody.add_body(name='hs005_bottle')
        for n, c, hh, r in BOTTLE_COL:
            bo.add_geom(name=f'bottle_{n}', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, hh / 2, 0], pos=list(c), contype=1, conaffinity=1)
        super().configure(s, h, robot)
        s.joint('hs005_brush_joint').damping = [.002, 0, 0]    # Isaac rigid-body damping, roughly
        cd = int(h.get('condim', 4))      # 3: point contacts without torsional friction (PhysX-like: a two-finger pinch is a hinge)
        if cd != 4:
            for x in s.geoms:
                if x.contype or x.conaffinity:
                    x.condim = cd

    def after(self, M, h):
        self.bristle_geom = M.geom('brush_bristles').id
        self.bottle_body = M.body('hs005_bottle').id


def make_sim(hand, h=None):
    xml = None if hand == 'wuji1' else str(sorted((DATA / 'mjcf').glob(f'rokae_{hand}_right_isaac_*.xml'))[0])
    h = dict(h or {}); h.setdefault('condim', int(os.environ.get('T37_CONDIM', 4)))
    return ArmHandSim(T37(), hand, h, robot_xml=xml)


_SIM = {}


def sim_of(hand, m=0):
    if (hand, m) not in _SIM:
        im = make_sim(hand, HYPS[m] if m is not None else None)
        _SIM[hand, m] = (im, PadHand(im))
    return _SIM[hand, m]


def load(did):
    return DM.load_demo(STATES, f'e{did:06d}', obj=('body', 'Brush'), others=dict(bottle=('body', 'Bottle')), table='table/table')


def bristle_in_bottle(Bo, Br):
    return Bo[1].inv().apply(Br[0] + Br[1].apply(BRISTLE) - Bo[0])


def stages(h):
    """author frames: close (fingers closed before the lift), lift, s0/s1 (bristles on the bottle inside a band), release"""
    s, n = h['obj'], len(h['obj'])
    z = s[:, 2] - s[0, 2]
    lift = int(np.argmax(z > .02)) if (z > .02).any() else n // 3
    cr = h['hand'][:, [0, 2, 4, 6, 8, 10]].mean(1); cr = (cr - cr.min()) / (np.ptp(cr) + 1e-9)   # closure proxy
    mv = np.linalg.norm(s[:, :3] - s[0, :3], axis=1)
    close = max(int(np.argmax(mv > .002)) - 2, 1)
    on = []
    for t in range(lift, n):
        p = bristle_in_bottle(T7(h['others']['bottle'][t]), T7(s[t]))
        if abs(math.hypot(p[0], p[1]) - BOTTLE_R) <= .035 and any(abs(p[2] - c) <= .035 for c in BANDS):
            on.append(t)
    s0 = on[0] if on else min(lift + 30, n - 1); s1 = on[-1] if on else min(s0 + 40, n - 1)
    held = np.where(cr >= .5 * cr[lift:s1 + 1].max())[0]
    rel = int(held[held >= s1][0]) if (held >= s1).any() else s1
    return dict(close=close, lift=lift, s0=s0, s1=s1, release=rel, n=n)


def extract(h):
    im = _SIM.setdefault('author', make_sim('wuji1'))
    t = stages(h)
    fr = range(t['lift'] + 2, max(t['s0'], t['lift'] + 6))
    C = DM.hold_contacts(im, h, fr)
    rel = DM.rel_palm(h)
    bo = [T7(x) for x in h['others']['bottle']]
    path = [mul(inv(bo[i]), T7(h['obj'][i])) for i in range(len(bo))]       # brush in the bottle frame, every frame
    g0 = max(t['close'] - 15, 1)
    return dict(id=h['id'], t=dict(t, g0=g0), contacts=C, palm=rel[t['close'] + 2], palm_lift=rel[t['lift'] + 2], path=path,
                app=[T7(h['palm'][i]) for i in range(g0 + 1)], arm_close=h['arm'][t['close']])


def grasp_ik(im, H, P, brush):
    C = {}
    for (f, l, part), (gap, p, n) in P['contacts'].items():
        if f and part == 'body' and l == max(k[1] for k in P['contacts'] if k[0] == f and k[2] == 'body') and gap < .004:
            C[f - 1] = (np.array(p, float), n / np.linalg.norm(n))
    # the pinch is a hinge in PhysX: move the author's contacts along the handle (same fingers, same directions) so that they
    # straddle the brush's centre of mass (x = COM_X) and gravity does not swing the brush in the hand
    xs = [C[f][0][0] for f in C if f in (0, 1, 2)] or [COM_X]
    gx = float(np.clip(COM_X - np.mean(xs), 0., GX_MAX)) if os.environ.get('T37_GX') == 'com' else float(os.environ.get('T37_GX', 0.))
    for f in C:
        C[f][0][0] += gx
    if os.environ.get('T37_PINCH') == 'align' and 0 in C and 1 in C:      # thumb straight across the index: no couple about the pinch
        xm = .5 * (C[0][0][0] + C[1][0][0]); C[0][0][0] = C[1][0][0] = xm
    G = contact_ik(im, H, C, (P['palm'][0] + [gx, 0, 0], P['palm'][1]), brush, im._top, BRUSH_DEPTH, q0=im._q0, follow_from=3)
    G['gx'] = gx
    return G


def grasp_ik3(im, H, P, brush, sp=.010, tight=.002, x_lo=-.004):
    """three-finger pinch as in most author demos (thumb against index + middle): the author's distal contacts of these
    fingers, with the thumb kept between the two others along the handle (at least sp on each side; a contact the author
    did not have is mirrored from the other finger) and tight position targets, so that the grasp is not a two-point hinge"""
    D = {}
    for (f, l, part), (gap, p, n) in P['contacts'].items():
        if f in (1, 2, 3) and part == 'body' and l == max(k[1] for k in P['contacts'] if k[0] == f and k[2] == 'body') and gap < .006:
            D[f] = (np.array(p, float), np.array(n, float) / np.linalg.norm(n))
    if 1 not in D or (2 not in D and 3 not in D):
        return None
    xt = D[1][0][0]
    for a_, b_ in ((2, 3), (3, 2)):
        if a_ not in D:                                     # mirror the missing finger about the thumb
            p, n = D[b_]; D[a_] = (np.array([2 * xt - p[0], p[1], p[2]]), n.copy())
    sg = 1. if D[3][0][0] >= D[2][0][0] else -1.            # middle on the handle side of the index (or the other way round)
    xi, xm = D[2][0][0], D[3][0][0]
    if sg * (xt - xi) < sp:
        xi = xt - sg * sp
    if sg * (xm - xt) < sp:
        xm = xt + sg * sp
    sh = max(max(0., x_lo - min(xi, xm, xt)), float(np.clip(COM_X - xt, 0., GX_MAX)))   # off the ferrule; thumb at the centre of mass
    D[2][0][0], D[3][0][0] = xi + sh, xm + sh; D[1][0][0] = xt + sh
    C = {f - 1: D[f] for f in (1, 2, 3)}
    pts = {f: (p + n * H.r[f], tight) for f, (p, n) in C.items()}
    G = contact_ik(im, H, C, P['palm'], brush, im._top, BRUSH_DEPTH, hold=[0, 1, 2], points=pts, q0=im._q0, follow_from=3, starts=8)
    G['g3'] = dict(sp=sp, x=[float(C[f][0][0]) for f in (0, 1, 2)])
    return G


_COL = {}


def grasp_wrap(im, H, P, brush, hand, sp=.019, rh=.0132, e=None, sg=None, starts=8):
    """Grip seen in the author's wrist camera: the handle lies across the inner side of the bent index, middle, ring (and little)
    finger, the thumb presses from the opposite side between index and middle. Contacts are built on the handle cylinder from
    the author's own finger side and index position; the IK keeps the fingers 1 mm clear of each other and the palm
    (collide.py) and stays near the author's joint pose retargeted to this hand (rt_ref, hold frame)."""
    from cross_dex.handson.skills.paired import collide as CO
    D = {}
    for (f, l, part), (gap, p, n) in P['contacts'].items():
        if f and part == 'body' and l == max(k[1] for k in P['contacts'] if k[0] == f and k[2] == 'body') and gap < .008:
            D[f] = (np.array(p, float), np.array(n, float) / np.linalg.norm(n))
    side = [D[f][1] for f in (2, 3, 4, 5) if f in D] or ([-D[1][1]] if 1 in D else [])
    if not side and e is None:
        return None
    if e is None:
        e = np.mean(side, 0); e[0] = 0.; e /= max(np.linalg.norm(e), 1e-9)
    xi = D[2][0][0] if 2 in D else (D[1][0][0] if 1 in D else COM_X)
    if sg is None:
        sg = 1. if (3 in D and 2 in D and D[3][0][0] >= D[2][0][0]) or 2 not in D or 3 not in D else -1.
    elif sg < 0:
        xi = max(xi, COM_X + sp)                                        # index on the handle-end side: row runs towards the head
    xs = np.array([xi + sg * sp * k for k in range(4)])                 # index .. little along the handle
    xs += max(0., .018 - xs.min()) - max(0., xs.max() - .178)           # on the wooden handle, off the ferrule
    xs += float(np.clip(COM_X - xs[:3].mean(), -.02, .02))              # three main fingers around the centre of mass
    xs += max(0., .018 - xs.min()) - max(0., xs.max() - .178)
    C = {k + 1: (np.array([xs[k], 0., 0.]) + e * rh, e.copy()) for k in range(4)}
    C[0] = (np.array([.5 * (xs[0] + xs[1]), 0., 0.]) - e * rh, -e)
    if hand not in _COL:
        _COL[hand] = CO.hand_collision(hand)
    col = _COL[hand]
    neu = H.neutral.copy()
    try:
        f = Path(os.environ.get('T37_RTREF', '/workspace/datasets/handson/rt_ref/t37')) / hand / f"e{int(P['id']):06d}.npz"
        qa = np.load(f)['right_q2'][min(P['t']['lift'] + 2, P['t']['n'] - 1)].astype(float)
        H.neutral = np.clip(qa, H.lo, H.hi)
        G = contact_ik(im, H, C, P['palm'], brush, im._top, BRUSH_DEPTH, hold=[0, 1, 2, 3], points={4: (C[4][0] + C[4][1] * H.r[4], .004)},
                       q0=im._q0, follow_from=5, starts=starts, q_scale=.8, extra=lambda q: 2. * col.residual(q, margin=.001))
    finally:
        H.neutral = neu
    d = col.distance(G['q'])
    G['wrap'] = dict(x=[float(v) for v in xs], overlap_mm=float(-1e3 * min(0., d.min())), clear_mm=float(1e3 * d.min()),
                     dev=float(np.abs(G['q'] - np.clip(qa, H.lo, H.hi)).max()))
    return G


def grasp_top(im, H, P, brush, hand):
    """Four fingers in a row on one side of the lying handle, thumb opposite, taken where the brush LIES: the author's holding
    palm cannot be reached there by the arm for any roll about the brush (arm error 15..39, joint margin 0), the author gets to
    it by turning the brush in the hand after the lift. Palm prior: the author's palm at the first touch, turned about its own
    normal axis (through the grasp centre) until the handle lies across the fingers; only turns the arm can follow are solved."""
    O, qa0, up = T7(brush), im._q0[im.QA].copy(), np.array([0, 0, .05])
    pb, Rb = P['palm']                                           # palm in the brush frame at the first touch
    c0, _ = H.fk(np.clip(H.neutral, H.lo, H.hi)); kn = c0[4] - c0[1]; kn /= np.linalg.norm(kn)      # index -> little, palm frame
    ctr = np.array([COM_X, 0., 0.]); upb = O[1].inv().apply([0, 0, 1.]); eh = np.cross([1., 0, 0], upb); eh /= np.linalg.norm(eh)
    cand = []
    for psi in (0, 20, -20, 40, -40, 60, -60, 80, -80):
        Rq = Rb * R.from_rotvec([math.radians(psi), 0, 0]) * Rb.inv()        # about the palm's x axis, expressed in the brush frame
        palm = (ctr + Rq.apply(pb - ctr), Rq * Rb)
        W = mul(O, palm); E, M, _ = arm_track(im, [(W[0] + up, W[1]), W], qa0)
        ax = palm[1].inv().apply([1., 0, 0])                     # brush axis in the palm frame
        cand.append((float(E.max()), float(M.min()), float(ax @ kn), psi, palm))
    ok = [c for c in cand if c[0] < 1.5 and c[1] > .05] or sorted(cand, key=lambda c: c[0] - 5 * min(c[1], .1))[:2]
    ok = sorted(ok, key=lambda c: -abs(c[2]))[:2]
    best = None
    for E_, M_, cs, psi, palm in ok:
        for th_ in (20, 160, 50, 130):
            e = math.cos(math.radians(th_)) * eh + math.sin(math.radians(th_)) * upb
            G = grasp_wrap(im, H, dict(P, palm=palm), brush, hand, e=e, sg=1. if cs >= 0 else -1., starts=5)
            W = mul(O, G['palm']); E, M, _ = arm_track(im, [(W[0] + up, W[1]), W], qa0)
            G['arm'] = (float(E.max()), float(M.min())); G['top'] = dict(psi=psi, e_deg=th_, across=round(abs(cs), 2))
            J = G['cost'] + 3. * max(0., G['arm'][0] - .5) + 8. * max(0., .05 - G['arm'][1]) / .05
            if best is None or J < best[0]:
                best = (J, G)
    best[1]['roll_g'] = 0
    return best[1]


def grasp_hold(im, H, P, brush, rolls=(0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180)):
    """Contact IK about the author's HOLDING pose: the palm prior is the author's palm in the brush frame while the brush is
    held (lift + 2; the pose at the first touch is up to 140 deg / 20 cm away from it, the author turns the brush into the
    grip while closing). The brush is a body of revolution, so the whole grasp (contacts + palm) may be rolled about the
    brush axis to clear the table where the brush lies: the roll with the smallest IK cost is taken (small rolls first)."""
    if os.environ.get('T37_WRAP_PALM') == 'touch':
        return grasp_top(im, H, P, brush, os.environ['T37_WRAP'])
    if int(os.environ.get('T37_HOLD', 1)) == 0:
        return (grasp_ik3(im, H, P, brush) if int(os.environ.get('T37_G3', 0)) else None) or grasp_ik(im, H, P, brush)
    best = None
    O, qa0, up = T7(brush), im._q0[im.QA].copy(), np.array([0, 0, .05])

    def arm_ok(palm):
        # the arm must bring the palm onto the grasp where the brush LIES (pre-grasp 5 cm above, then down): a roll whose palm
        # cannot be reached leaves the hand hanging at a wrist limit several cm off the brush (seen in PhysX, e005965)
        W = mul(O, palm)
        E, M, _ = arm_track(im, [(W[0] + up, W[1]), W], qa0)
        return float(E.max()), float(M.min())
    if os.environ.get('T37_WRAP'):
        pre = {d: arm_ok((R.from_rotvec([math.radians(d), 0, 0]).apply(P['palm_lift'][0]), R.from_rotvec([math.radians(d), 0, 0]) * P['palm_lift'][1])) for d in rolls}
        ok = [d for d in rolls if pre[d][0] < 1.5 and pre[d][1] > .03]
        rolls = (ok or sorted(rolls, key=lambda d: pre[d][0] - 5 * min(pre[d][1], .1)))[:4]
    for d in rolls:
        Rx = R.from_rotvec([math.radians(d), 0, 0])
        P2 = dict(P, contacts={k: (g, Rx.apply(p), Rx.apply(n)) for k, (g, p, n) in P['contacts'].items()},
                  palm=(Rx.apply(P['palm_lift'][0]), Rx * P['palm_lift'][1]))
        G = (grasp_wrap(im, H, P2, brush, os.environ['T37_WRAP']) if os.environ.get('T37_WRAP') else None) \
            or (grasp_ik3(im, H, P2, brush) if int(os.environ.get('T37_G3', 0)) else None) or grasp_ik(im, H, P2, brush)
        J = G['cost'] + .3 * abs(math.radians(d))
        if os.environ.get('T37_WRAP'):
            G['arm'] = arm_ok(G['palm']); J += 3. * max(0., G['arm'][0] - .5) + 8. * max(0., .05 - G['arm'][1]) / .05
        if best is None or J < best[0]:
            best = (J, G, d)
    best[1]['roll_g'] = best[2]
    return best[1]


# ------------------------------------------------------------------ skill
class Skill:
    def __init__(s, H, P, G, th, st0):
        s.H, s.P, s.G, s.th, s.k, s.live_bottle = H, P, G, th, 0, False
        t = P['t']
        s.O0, s.Bo = T7(st0['obj']), T7(st0['bottle'])
        s.T = (G['palm'][0] + [th['off0'], th['off1'], th['off2']], G['palm'][1] * R.from_rotvec([th['rot0'], th['rot1'], th['rot2']]))
        s.start = T7w(st0['palm']); s.h0 = np.asarray(st0['hand'], float).copy(); TI = inv(s.T)

        def q_at(d, q0, w=.012):
            c = np.zeros((5, 3))
            for f in G['hold']:
                p, n = G['C'][f]; c[f] = TI[0] + TI[1].apply(p + n * (H.r[f] + d))
            return H.reach(c, q0, G['q'], G['hold'], w=w)
        s.qg = q_at(0, G['q']); s.qs = q_at(-th['sq'], s.qg, .004); s.qo = q_at(th['open'], s.qg, .008)
        up = s.O0[1].inv().apply([0, 0, 1.])
        s.pre = mul(s.O0, (s.T[0] + th['hop'] * up, s.T[1]))
        dist = np.linalg.norm(s.pre[0] - s.start[0])
        nl = int(max(10, (t['s0'] - t['close']) * th['slow_l'])); ns = int(max(10, (t['s1'] - t['s0']) * th['slow_s']))
        s.N = dict(approach=int(t['g0'] * th['slow_a']), reach=20, close=10,
                   carry=nl, scrub=ns, open=10, retreat=15)
        s.clock = StageClock(s.N); s.b = s.clock.b; s.F = ObjectFollower(max_slip=(th.get('slip_m', .12), th.get('slip_r', 1.7))); s.Tl = None
        s.c = dict(FB, **{k: th[k] for k in FB if k in th}); s.TI, s.q_at = TI, q_at
        s.d = {f: float(th['sq']) for f in G['hold']}; s.qh = s.qs.copy()          # per-finger squeeze depth, hold command
        s.sub, s.rad, s.dzt, s.wait, s.pr, s.path, s.viol, s.lastbp, s.dbg = 'enter', None, 0., 0, 0, 0., False, None, ''
        s.on, s.Rg, s.jm, s.phi, s.phi_t, s.topk, s.rolls = None, None, 1., 0., 0., 0, []
        s.theta, s.Rt, s.armq = None, None, None
        s.since, s.psi, s.psi_t, s.backk = 0, 0., 0., 0
        s.rwait = 0
        za = bristle_in_bottle((np.zeros(3), R.identity()), P['path'][t['s0']])[2]   # author bristle height at s0 (bottle frame)
        s.dz0 = float(np.clip(za, s.c['z_lo'], s.c['z_hi']) - za)

    # -- closed loop on forces (st['ff']: palm, thumb .. pinky on the brush; st['fs']: brush on the bottle)
    def hold_q(s, st):
        """every holding finger keeps at least f_min on the brush: only the fingers that lost it are closed further"""
        ff = st.get('ff')
        if ff is None or not s.c['grip_fb']:
            return s.qs.copy()
        c, H, G = s.c, s.H, s.G
        if s.on is None:                      # the fingers that carry the brush when the hold starts; the others keep their pose
            s.on = [f for f in G['hold'] if ff[f + 1] > c['f_on']]
        for f in s.on:
            if ff[f + 1] < c['f_min']:
                s.d[f] = min(s.d[f] + c['grip_step'], c['grip_max'])
            elif ff[f + 1] > c['f_max']:
                s.d[f] = max(s.d[f] - c['grip_step'], 0.)
        tg = np.zeros((5, 3))
        for f in G['hold']:
            p, n = G['C'][f]; tg[f] = s.TI[0] + s.TI[1].apply(p + n * (H.r[f] - s.d[f]))
        s.qh = H.reach(tg, s.qh, G['q'], G['hold'], it=5, w=.004)
        return s.qh.copy()

    def bristle(s, T):
        p = bristle_in_bottle(s.Bo, T)
        return math.hypot(p[0], p[1]), p[2], p

    def shift(s, G, rad, dz):
        """brush goal moved away from the bottle axis by rad (at the bristle point) and up by dz, in the bottle frame"""
        g = mul(inv(s.Bo), G); bp = g[0] + g[1].apply(BRISTLE); e = np.array([bp[0], bp[1], 0.]); e /= np.linalg.norm(e) + 1e-9
        return mul(s.Bo, (g[0] + e * rad + [0, 0, dz], g[1]))

    def pick_roll(s, arm, frames):
        """The brush and the bottle are bodies of revolution: turning the hand about the brush axis (phi) and the whole
        author path about the bottle axis (psi) keeps the scrub the same. Pick the smallest (psi, phi) with which the arm
        follows the path away from its joint limits (the env's own damped IK, kinematics only), given the brush pose
        measured in the hand."""
        if s.F.rel is None:
            return
        c, best = s.c, None
        for dp in sorted(range(-int(c['psi_max']), int(c['psi_max']) + 1, 15), key=abs):
            for d in sorted(range(-int(c['roll_max']), int(c['roll_max']) + 1, 30), key=abs):
                ph, ps = math.radians(d), math.radians(dp)
                E, M, _ = arm_track(s.H.im, [mul(s.goal(u, phi=ph, psi=ps), s.F.rel) for u in frames], arm)
                J = float(E.max() + 8. * max(0., c['m_want'] - M.min()) / c['m_want'] + abs(ph) * .5 + abs(ps) * 1.5)
                if best is None or J < best[0] - 1e-9:
                    best = (J, ph, ps, float(E.max()), float(M.min()))
        s.phi_t, s.psi_t = best[1], best[2]
        s.rolls.append([round(math.degrees(best[2])), round(math.degrees(best[1])), round(best[3], 1), round(best[4], 2)])

    def level_pick(s, O):
        best = None
        for psi in sorted((0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180), key=abs):
            Rt = R.from_rotvec([0, 0, math.radians(psi)]) * O[1]
            ab = (s.Bo[1].inv() * Rt).apply([-1., 0, 0]); al = math.atan2(ab[1], ab[0])
            for th in (al + math.pi / 2, al - math.pi / 2):
                J, E_, M_ = abs(psi) / 30., 0., 0.
                if s.F.rel is not None and s.armq is not None:
                    poses = []
                    for z in (.06, .125, .19):
                        bp = s.Bo[0] + s.Bo[1].apply([.055 * math.cos(th), .055 * math.sin(th), z])
                        poses.append(mul((bp - Rt.apply(BRISTLE), Rt), s.F.rel))
                    E, M, _ = arm_track(s.H.im, poses, s.armq)
                    E_, M_ = float(E.max()), float(M.min())
                    J = E_ + 8. * max(0., s.c['m_want'] - M_) / s.c['m_want'] + abs(math.radians(psi)) * 1.
                if best is None or J < best[0] - 1e-9:
                    best = (J, th, Rt, psi, E_, M_)
        s.theta, s.Rt = best[1], best[2]
        s.rolls.append(['level', best[3], round(math.degrees(best[1])), round(best[4], 1), round(best[5], 2)])

    def orient(s, A, O):
        """the bristle point of the author's brush pose A with an orientation the arm can hold: it turns toward the author's
        while the arm has joint margin and back toward the measured one near a joint limit (the brush pivots in the hand)"""
        c = s.c
        s.Rg = O[1] if s.Rg is None else s.Rg
        if c['level']:
            # The brush keeps the attitude it has in the hand: the palm only translates and turns about the vertical (a pinch
            # is a hinge; turning it against gravity swings the brush). Brush and bottle are bodies of revolution, so the
            # bristles touch side-on with the brush axis tangent to the bottle; the yaw and the side are picked once, by
            # which the arm can follow from where it is (the env's damped IK, kinematics only).
            if s.theta is None:
                s.level_pick(O)
            d = (s.Rt * s.Rg.inv()).as_rotvec(); a = np.linalg.norm(d)
            if a > 1e-6:
                s.Rg = R.from_rotvec(d * min(1., c['rot_rate'] / a)) * s.Rg
            q = inv(s.Bo); pb = q[0] + q[1].apply(A[0] + A[1].apply(BRISTLE)); r_ = math.hypot(pb[0], pb[1])
            bp = s.Bo[0] + s.Bo[1].apply([r_ * math.cos(s.theta), r_ * math.sin(s.theta), pb[2]])
            return bp - s.Rg.apply(BRISTLE), s.Rg
        if c['free']:                                         # only the bristle point is commanded: the brush keeps whatever
            d = (O[1] * s.Rg.inv()).as_rotvec()               # orientation it has in the hand (the palm translates, no chase)
            s.Rg = R.from_rotvec(d * c['free']) * s.Rg
            return A[0] + A[1].apply(BRISTLE) - s.Rg.apply(BRISTLE), s.Rg
        tgt = A[1] if s.jm > c['jm_ok'] else O[1] if s.jm < c['jm_bad'] else None
        if tgt is not None:
            d = (tgt * s.Rg.inv()).as_rotvec(); a = np.linalg.norm(d)
            if a > 1e-6:
                s.Rg = R.from_rotvec(d * min(1., c['rot_rate'] / a)) * s.Rg
        return A[0] + A[1].apply(BRISTLE) - s.Rg.apply(BRISTLE), s.Rg

    def track(s, O, fs):
        """the task's ordered-band bookkeeping on the measured brush (same rule as the predicate; left hand assumed on)"""
        r, z, bp = s.bristle(O); b = int(np.argmin([abs(z - c) for c in BANDS]))
        if fs > 1e-6 and abs(z - BANDS[b]) <= .035 and abs(r - BOTTLE_R) <= .035:
            if b == s.pr or (s.pr > 0 and b == s.pr - 1):
                if s.lastbp is not None:
                    s.path += min(float(np.linalg.norm(bp - s.lastbp)), .02)
                s.pr += int(b == s.pr and s.pr < 3); s.lastbp = bp
            else:
                s.viol, s.lastbp = True, None
        else:
            s.lastbp = None

    def scrub_fb(s, O, u, fs):
        """scrub with contact feedback: (enter) bring the bristle point in at the lowest band's height until it touches,
        (climb) the author's brush path with the radial offset regulated on the contact force, waiting when the bristles
        lag behind, (top) finish the upper band / the path length if the author's path did not. -> goal, hold the clock"""
        c, t = s.c, s.P['t']
        if s.sub == 'enter':
            # servo on the MEASURED bristle point (the arm may lag by centimetres): height into the lowest band first, then
            # the radius comes in until the bristles touch
            A = s.orient(s.goal(t['s0']), O); ra, za, _ = s.bristle(A); mr, mz, _ = s.bristle(O)
            zd = float(np.clip(za, c['z_lo'], c['z_hi']))
            if s.rad is None:
                s.rdes, s.er, s.ez, s.rad = max(mr, c['r_guard']), 0., 0., 0.
            ready = abs(zd - mz) < .012
            if ready:
                s.rdes -= .004 if s.rdes > .10 else c['rad_in'] * 1.5
            s.ez = float(np.clip(s.ez + .25 * (zd - mz), -.06, .06)); s.er = float(np.clip(s.er + .25 * (s.rdes - mr), -.06, .06))
            s.rad, s.dz0 = (s.rdes - ra) + s.er, (zd - za) + s.ez
            s.wait += int(s.rdes < .10)
            if ready and fs > c['fs_lo']:
                s.sub = 'climb'
            elif s.rdes < BOTTLE_R - .005 or s.wait > c['extra']:
                s.sub = 'back'                                # no contact in the lowest band: leave without touching higher
            return s.shift(A, s.rad, s.dz0), True
        if s.sub == 'climb':
            A = s.orient(s.goal(t['s0'] + (t['s1'] - t['s0']) * u), O)
            s.rad += c['rad_out'] if fs > c['fs_hi'] else -c['rad_in'] if fs < c['fs_lo'] else 0.
            s.rad = float(np.clip(s.rad, -c['rad_lim'], .04))
            G = s.shift(A, s.rad, s.dz0 * (1 - u))
            lag = s.bristle(G)[1] - s.bristle(O)[1]
            hold = ((lag > c['lag'] or fs < 1e-6) and s.wait < c['extra']) or s.pr == 0
            if s.pr == 0 and s.wait >= c['extra'] + 20:
                s.sub = 'back'
            s.wait += int(s.pr == 0)
            s.wait += int(hold)
            if u >= 1 - 1e-9 and not hold:
                s.sub = 'top' if (s.pr < 3 or s.path < c['path_min']) else 'back'
            return G, hold or s.sub != 'climb'
        if s.sub == 'back':                                   # done: off the bottle before the fingers open
            A = s.orient(s.goal(t['s1'] if s.pr else t['s0']), O); s.backk += 1; n_ = 6
            s.dzt = s.dzt if s.pr else s.dz0
            return s.shift(A, s.rad + c['back'] * min(1., s.backk / n_), s.dzt), s.backk < n_
        A = s.orient(s.goal(t['s1']), O)                      # top: up into the upper band, then small strokes inside it
        s.rad += c['rad_out'] if fs > c['fs_hi'] else -c['rad_in'] if fs < c['fs_lo'] else 0.
        s.rad = float(np.clip(s.rad, -c['rad_lim'], .04))
        za = s.bristle(A)[1]; zt = c['top_z'] + (.012 * math.sin(s.topk * .35) if s.pr == 3 else 0.)
        s.dzt += float(np.clip(zt - (za + s.dzt), -.003, .003))
        s.topk += 1
        if (s.pr == 3 and s.path >= c['path_min']) or s.topk >= c['top_n']:
            s.sub = 'back'
        return s.shift(A, s.rad, s.dzt), True

    def goal(s, u_frame, press=0., phi=None, psi=None):
        """brush goal: the author's brush-in-bottle pose at (fractional) frame u, in the live bottle frame; press moves the
        bristle toward the bottle axis, zoff along it"""
        P = s.P['path']; i = int(np.clip(math.floor(u_frame), 0, len(P) - 1)); j = min(i + 1, len(P) - 1); w = u_frame - i
        p = P[i][0] * (1 - w) + P[j][0] * w; r = Slerp([0, 1], R.concatenate([P[i][1], P[j][1]]))(w)
        bp = p + r.apply(BRISTLE); d = -np.array([bp[0], bp[1], 0.]); d /= np.linalg.norm(d) + 1e-9
        p = p + d * press + [0, 0, s.th['zoff'] * (press != 0.)]
        Rz = R.from_rotvec([0, 0, s.psi if psi is None else psi])      # the bottle is a body of revolution too
        return mul(s.Bo, (Rz.apply(p), Rz * r * R.from_rotvec([s.phi if phi is None else phi, 0, 0])))

    def act(s, st):
        n, u = s.clock(s.k); O, W_, q = T7(st['obj']), T7w(st['palm']), s.qs.copy(); t = s.P['t']
        fb = bool(s.c['fb']) and 'fs' in st; fs = float(st.get('fs', 0.)); hold = False
        if 'arm' in st:
            s.armq = np.asarray(st['arm'], float)
            s.jm = float(np.minimum(st['arm'] - s.H.im.LO, s.H.im.HI - st['arm']).min())
            s.jl = int(np.argmin(np.minimum(st['arm'] - s.H.im.LO, s.H.im.HI - st['arm']))) + 1
        if s.live_bottle and 'bottle' in st:
            s.Bo = T7(st['bottle'])
        if n == 'approach':
            # the author's palm path (same layout), bent at the end onto the pre-grasp pose
            v = ease(u); q = s.h0 + (s.qo - s.h0) * v
            A = s.P['app']; x = u * (len(A) - 1); i = int(x); j = min(i + 1, len(A) - 1); w = x - i
            Ta = (A[i][0] * (1 - w) + A[j][0] * w, Slerp([0, 1], R.concatenate([A[i][1], A[j][1]]))(w))
            b = ease((u - .5) / .5); E = (s.pre[0] - A[-1][0], s.pre[1] * A[-1][1].inv())
            T = (Ta[0] + E[0] * b, R.from_rotvec(E[1].as_rotvec() * b) * Ta[1])
        elif n == 'reach':
            v = ease(u); e = mul(O, s.T)
            T = (s.pre[0] + (e[0] - s.pre[0]) * v, Slerp([0, 1], R.concatenate([s.pre[1], e[1]]))(v)); q = s.qo + (s.qg - s.qo) * ease((u - .6) / .4)
            # the arm may lag the pre-grasp turn: the last reach step waits (bounded) until the palm is on the grasp pose
            pe, pa = float(np.linalg.norm(W_[0] - e[0])), float((W_[1].inv() * e[1]).magnitude())
            s.dbg = 'reach pt %.0fmm %.0fdeg jm %.2f j%d w %d' % (1e3 * pe, math.degrees(pa), s.jm, getattr(s, 'jl', 0), s.rwait)
            if s.k + 1 >= s.b[s.clock.names.index('reach') + 1] and (pe > .006 or pa > .09) and s.rwait < int(s.th.get('reach_wait', 0)):
                hold = True; s.rwait += 1
        elif n == 'close':
            s.gr = mul(O, s.T) if u <= 1 / s.N['close'] + 1e-9 else s.gr; T = s.gr; q = s.qg + (s.qs - s.qg) * ease(u)
        elif n in ('carry', 'scrub'):
            c0 = t['close'] + s.th.get('c0', 0.) * (t['lift'] - t['close'])
            uf = c0 + (t['s0'] - c0) * u if n == 'carry' else t['s0'] + (t['s1'] - t['s0']) * u
            first = s.k == s.b[s.clock.names.index(n)] and not (n == 'scrub' and s.wait)
            if n == 'carry' and first:
                s.Fa = mul(O, inv(s.goal(c0)))                   # re-anchor: author path starts at the measured closure pose
            s.F.update(mul(inv(O), W_), .3)
            s.since += 1
            again = n == 'scrub' and s.jm < .05 and s.since >= 10 and len(s.rolls) < 12      # the brush pivoted further in the hand
            if fb and s.c['roll'] and 'arm' in st and (first or again or (n == 'carry' and s.k == s.b[s.clock.names.index('carry')] + s.N['carry'] // 2)):
                s.since = 0
                s.pick_roll(st['arm'], [t['s0'], (t['s0'] + t['s1']) / 2, t['s1']] if n == 'scrub' else [(c0 + t['s0']) / 2, t['s0'], (t['s0'] + t['s1']) / 2, t['s1']])
            s.phi += float(np.clip(s.phi_t - s.phi, -s.c['roll_rate'], s.c['roll_rate']))
            s.psi += float(np.clip(s.psi_t - s.psi, -s.c['psi_rate'], s.c['psi_rate']))
            G = s.goal(uf, s.th['press'] if n == 'scrub' and not fb else 0.)
            if fb:
                s.track(O, fs); q = s.hold_q(st)
                if n == 'scrub':
                    G, hold = s.scrub_fb(O, u, fs)
            if n == 'scrub' and getattr(s, 'hybrid', False) and not fb:
                if s.Fs is None:                                 # hybrid entry: blend from the measured pose onto the author path
                    s.Fs = mul(O, inv(G)); s.Rk = O[1]
                # orientation: only rot_w of the way to the author's (our grip holds the brush differently); the bristle point
                # still follows the author's bristle path in the bottle frame
                Rg = Slerp([0, 1], R.concatenate([s.Rk, G[1]]))(s.th.get('rot_w', 1.))
                G = (G[0] + G[1].apply(BRISTLE) - Rg.apply(BRISTLE), Rg)
                v = ease(min(1., u / s.th.get('blend', .35))); A = (O[0] if s.k == s.b[s.clock.names.index('scrub')] else s.A0[0], s.Rk)
                s.A0 = A
                G = (A[0] + (G[0] - A[0]) * v, Slerp([0, 1], R.concatenate([A[1], G[1]]))(v))
            if n == 'carry':
                v = ease(u); A = mul(s.Fa, G)
                G = (A[0] + (G[0] - A[0]) * v + [0, 0, s.th.get('lift0', 0.) * min(1., u / .3) * (1 - v)],
                     Slerp([0, 1], R.concatenate([A[1], G[1]]))(v))
                if fb:      # the bristle point stays outside the band radius until the scrub brings it in at the lowest band
                    G = s.shift(G, 0., s.dz0 * v); rg = s.bristle(G)[0]
                    G = s.shift(G, max(s.c['r_guard'] - rg, 0.), 0.)
            s.lastG = G
            T = s.F.correct(s.F.palm(G), W_)
            if fb:
                r_, z_, _ = s.bristle(O)
                Tp = s.F.palm(G)
                s.dbg = '%s rad %+.3f pr %d path %.3f w %d og %.0fmm %.0fdeg pt %.0fmm %.0fdeg jm %.2f j%d roll %.0f %s' % (
                    s.sub[:2], s.rad or 0., s.pr, s.path, s.wait, 1e3 * np.linalg.norm(O[0] - G[0]), np.degrees((O[1].inv() * G[1]).magnitude()),
                    1e3 * np.linalg.norm(W_[0] - Tp[0]), np.degrees((W_[1].inv() * Tp[1]).magnitude()), s.jm, getattr(s, 'jl', 0), math.degrees(s.phi), [round(math.degrees(s.psi))] + s.rolls[-1:])
        elif n == 'open':
            s.Tl = W_ if s.Tl is None else s.Tl; T = s.Tl; q = s.qh + (s.qo - s.qh) * ease(u)
        else:
            T = (s.Tl[0] + [0, 0, .08 * ease(u)], s.Tl[1]); q = s.qo
        s.k += int(not hold)
        return row(T, q), n

    @property
    def last(s):
        return s.k >= s.b[-1]

    @property
    def steps_left(s):
        return int(s.b[-1] - s.k)


def context(hand, h):
    im, H = sim_of(hand)
    q0 = np.zeros(20)
    im.set(h['arm'][0], q0, h['obj'][0], dict(bottle=h['others']['bottle'][0]), h['table'][0][2] + TABLE_DZ)
    im._q0 = im.D.qpos.copy(); im._top = table_top(im)
    return im, H, dict(im.state(), bottle=h['others']['bottle'][0], table_z=h['table'][0][2], hand_t=q0)


def _roll(im, sk, st0):
    o = []
    task = im.task
    for _i in range(int(sk.b[-1]) + 400):
        if sk.last:
            break
        c, n = sk.act(sim_state(im, st0['bottle'])); im.step(c)
        touch = any({im.M.geom_bodyid[a], im.M.geom_bodyid[b]} == {im.SP, task.bottle_body}
                    for a, b in im.D.contact.geom[:im.D.ncon])
        o.append(dict(im.state(), f=im.forces()[0], cmd=c, tag=n, touch=touch))
    return o


def score(o, sk, st0):
    """approximate scrub predicate + similarity; returns cost, terms, info"""
    Bo = T7(st0['bottle']); prog, viol, path, last, cov_at = 0, False, 0., None, None
    held = [x for x in o if x['tag'] in ('carry', 'scrub')]
    drop = next((i for i, x in enumerate(held) if np.linalg.norm(x['obj'][:3] - x['palm'][:3]) > .20 or x['f'].sum() < .02), None)
    err = []
    for i, x in enumerate(o):
        Br = T7(x['obj']); p = bristle_in_bottle(Bo, Br)
        if x['tag'] == 'scrub':
            ks = sum(1 for y in o[:i + 1] if y['tag'] == 'scrub')
            uf = sk.P['t']['s0'] + (sk.P['t']['s1'] - sk.P['t']['s0']) * ks / sk.N['scrub']
            A = sk.P['path'][min(int(round(uf)), sk.P['t']['s1'])]; Me = mul(inv(Bo), Br)
            err.append((np.linalg.norm(Me[0] - A[0]), np.degrees((Me[1] * A[1].inv()).magnitude())))
        if x['touch'] and x['tag'] in ('carry', 'scrub'):
            b = int(np.argmin([abs(p[2] - c) for c in BANDS]))
            if abs(p[2] - BANDS[b]) < .0325:
                if b == prog and prog < 3:
                    prog += 1
                elif b < prog - 1:
                    viol = True
            if last is not None:
                path += np.linalg.norm(p - last)
            last = p
        else:
            last = None
        if prog == 3 and path > .08 and cov_at is None:
            cov_at = i
    e = o[-1]; clear = np.linalg.norm(e['palm'][:3] - e['obj'][:3]) > .06 and not e['touch']
    pe = np.mean([a for a, _ in err]) if err else .1; re = np.mean([b for _, b in err]) if err else 90.
    th = sk.th; nm = lambda k, s: np.linalg.norm(np.array(k) / s)  # noqa: E731
    c = dict(drop=12 * (drop is not None), band=5 * (3 - prog), path=4 * min(1, max(0, .09 - path) / .03), viol=6 * viol,
             release=3 * (not clear), pose=min(pe / .02 + re / 20, 8),
             length=.5 * (len(o) / (sk.P['t']['n'] * 1.6)),
             human=.3 * nm([th['off0'], th['off1'], th['off2']], .01) + .3 * nm([th['rot0'], th['rot1'], th['rot2']], .15))
    return sum(c.values()), c, dict(prog=prog, path=round(path, 3), viol=viol, drop=drop, clear=bool(clear), steps=len(o),
                                    pose_cm=round(100 * pe, 1), pose_deg=round(re, 1), cov_at=cov_at)


def job(a):
    hand, m, P, G, th, h0 = a
    try:
        im, H = sim_of(hand, m)
        im.set(h0['arm'], np.zeros(20), h0['obj'], dict(bottle=h0['bottle']), h0['table_z'])
        st0 = dict(im.state(), bottle=h0['bottle'])
        sk = Skill(H, P, G, th, st0)
        o = _roll(im, sk, st0)
        c = score(o, sk, st0)
        return c[0], dict(c[1], **{'_' + k: v for k, v in c[2].items()})
    except (np.linalg.LinAlgError, ValueError) as e:
        return 99., dict(err=str(e))


OK = lambda d: d.get('_prog', 0) == 3 and d.get('_path', 0) > .085 and not d.get('_viol', True) and d.get('_drop', 1) is None and d.get('_clear', False)  # noqa: E731


def prep(a):
    warnings.filterwarnings('ignore'); hand, did = a; h = load(did); P = extract(h)
    im, H, st0 = context(hand, h)
    G = grasp_hold(im, H, P, h['obj'][0])
    h0 = dict(arm=h['arm'][0], obj=h['obj'][0], bottle=h['others']['bottle'][0], table_z=h['table'][0][2] + TABLE_DZ)
    return did, P, G, h0


def prep_safe(a):
    try:
        return prep(a)
    except Exception as e:  # noqa: BLE001
        return a[1], None, repr(e)[:300], None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['tune', 'check', 'serve', 'prep'])
    ap.add_argument('--hand', required=True); ap.add_argument('--eps', required=True); ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--jobs', type=int, default=8); ap.add_argument('--iters', type=int, default=10); ap.add_argument('--n', type=int, default=64)
    a = ap.parse_args()
    if a.cmd == 'serve':
        return serve(a)
    a.out.mkdir(parents=True, exist_ok=True)
    os.nice(10)
    if a.cmd == 'prep':                       # parameters read from the demo + contact IK only (no search): start values
        eps = [int(x) for x in a.eps.split(',')] if ',' in a.eps or '-' not in a.eps else list(range(int(a.eps.split('-')[0]), int(a.eps.split('-')[1]) + 1))
        with mp.get_context('fork').Pool(a.jobs) as po:
            for did, P, G, h0 in po.imap_unordered(prep_safe, [(a.hand, d) for d in eps]):
                if P is None:
                    print('PREP FAIL', did, G, flush=True); continue
                gi = dict(cost=round(G['cost'], 2), gap=G['gap'], tan=G['tan'], pen=round(G['pen'], 2), hold=[f + 1 for f in G['hold']], gx=G.get('gx'), roll_g=G.get('roll_g'), wrap=G.get('wrap'), arm=G.get('arm'), top=G.get('top'))
                pickle.dump(dict(P=P, G=G, h0=h0), open(a.out / f'e{did:06d}_{a.hand}.pkl', 'wb'))
                (a.out / f'e{did:06d}_{a.hand}.json').write_text(json.dumps(dict(ep=did, hand=a.hand, th=th_of(SPACE.x0), ik=gi, t=P['t'], note='prep only: demo parameters + contact IK, no search'),
                                                                            default=lambda v: v.tolist() if hasattr(v, 'tolist') else str(v)))
                print('PREP', did, 'hold', gi['hold'], 'gx', gi['gx'] and round(gi['gx'], 3), 'roll_g', gi['roll_g'], 'arm', gi['arm'], 'top', gi['top'], 'wrap', gi['wrap'], 'cost', gi['cost'], 'tan', [round(v, 1) for v in gi['tan'].values()], 'pen', gi['pen'], flush=True)
        return
    for did in [int(x) for x in a.eps.split(',')]:
        t0 = time.time()
        _, P, G, h0 = prep((a.hand, did))
        gi = dict(cost=round(G['cost'], 2), gap=G['gap'], tan=G['tan'], pen=round(G['pen'], 2), hold=[f + 1 for f in G['hold']])
        print('E', did, 't', P['t'], 'ik', gi, flush=True)
        if a.cmd == 'check':
            print('contacts', {k: (round(1e3 * v[0], 1), np.round(v[1], 3).tolist()) for k, v in P['contacts'].items()})
            im, H = sim_of(a.hand, 0)
            im.set(h0['arm'], np.zeros(20), h0['obj'], dict(bottle=h0['bottle']), h0['table_z'])
            st0 = dict(im.state(), bottle=h0['bottle']); sk = Skill(H, P, G, th_of(SPACE.x0), st0)
            print('bodies', [im.M.body(i).name for i in range(im.M.nbody) if not im.M.body(i).name.startswith(('right_', 'link', 'base'))])
            o = []
            for i in range(int(sk.b[-1])):
                c, n = sk.act(dict(im.state(), bottle=st0['bottle'])); im.step(c)
                o.append(dict(im.state(), f=im.forces()[0], cmd=c, tag=n, touch=False))
                if n in ('carry', 'scrub') and i % 6 == 0:
                    Ob = T7(o[-1]['obj']); Gg = sk.lastG; bp = bristle_in_bottle(T7(st0['bottle']), Ob); gp = bristle_in_bottle(T7(st0['bottle']), Gg)
                    print('  g', i, n, 'obj-goal cm %.1f deg %.0f' % (100 * np.linalg.norm(Ob[0] - Gg[0]), np.degrees((Ob[1] * Gg[1].inv()).magnitude())),
                          'bristle r/z %.3f %.3f goal %.3f %.3f' % (math.hypot(bp[0], bp[1]), bp[2], math.hypot(gp[0], gp[1]), gp[2]))
                if i in (70, 85, 95):
                    print(i, n, 'cmd', np.round(c[:6], 3).tolist(), 'palm', np.round(im.state()['palm'], 3).tolist())
                if i in (30, 45, 55):
                    print(i, 'contacts', sorted({(im.M.body(im.M.geom_bodyid[a]).name, im.M.body(im.M.geom_bodyid[b]).name) for a, b in im.D.contact.geom[:im.D.ncon]}),
                          'arm', np.round(im.state()['arm'], 2).tolist(), 'author arm at close', np.round(P['arm_close'], 2).tolist())
            for i, x in enumerate(o):
                if i % 8 == 0 or (i and x['tag'] != o[i - 1]['tag']):
                    print(i, x['tag'], 'bz %.3f' % x['obj'][2], 'f', np.round(x['f'], 1).tolist(), 'palm-cmd mm %.0f' % (1e3 * np.linalg.norm(x['palm'][:3] - x['cmd'][:3])),
                          'pb cm %.1f' % (100 * np.linalg.norm(x['palm'][:3] - x['obj'][:3])), 'touch', int(x['touch']))
            print('check', json.dumps(score(o, sk, st0)[1:], default=str)); continue
        with mp.get_context('fork').Pool(a.jobs) as po:
            r = cem(lambda L: po.map(job, [(a.hand, m, P, G, th_of(x), h0) for m, x in L], chunksize=1), SPACE, a.iters, a.n, len(HYPS), OK,
                    log=lambda s: print('  ', s, flush=True))
        th = th_of(r['x'])
        res = dict(ep=did, hand=a.hand, th=th, J=r['J'], good=r['good'], info=[{k: v for k, v in i.items()} for i in r['info']], evals=r['evals'],
                   ik=gi, palm=dict(p=G['palm'][0].tolist(), rotvec=G['palm'][1].as_rotvec().tolist()), q=G['q'].tolist(),
                   t=P['t'], sec=round(time.time() - t0), note='MuJoCo, one arm, static bottle, approximate scrub predicate')
        pickle.dump(dict(P=P, G=G, h0=h0), open(a.out / f'e{did:06d}_{a.hand}.pkl', 'wb'))
        (a.out / f'e{did:06d}_{a.hand}.json').write_text(json.dumps(res, default=lambda v: v.tolist() if hasattr(v, 'tolist') else str(v)))
        print('DONE', did, 'J', round(r['J'], 2), 'good', sum(r['good']), '/', len(r['good']), 'info0', json.dumps(r['info'][0], default=str), flush=True)


def serve(a):
    """JSON lines for the PhysX runner (t37_aspire.py grasp_mode 'paired'):
    {op: start, ep, st} / {op: act, st} -> {cmd (26: palm xyz, rotvec, 20 fingers), stage, last}.
    st: obj (brush pose7 wxyz), bottle (pose7), palm (pose6), hand (20)"""
    out = sys.stdout; sys.stdout = sys.stderr; H = sim_of(a.hand)[1]; sk = None
    fix = lambda d: {k: np.asarray(v, float) for k, v in d.items()}  # noqa: E731
    for line in sys.stdin:
        r = json.loads(line)
        try:
            st = fix(r['st'])
            if r['op'] == 'start':
                f = a.out / f"e{int(r['ep']):06d}_{a.hand}"
                D = pickle.load(open(f'{f}.pkl', 'rb')); th = json.loads(Path(f'{f}.json').read_text())['th']; th.update(r.get('th') or {})
                sk = Skill(H, D['P'], D['G'], th, st); sk.live_bottle = True
                if r.get('stage'):                    # hybrid: the caller did everything before this stage itself
                    i = sk.clock.names.index(r['stage']); sk.k = int(sk.b[i]); sk.hybrid, sk.Fs = True, None
                o = dict(ok=True, n=int(sk.b[-1]), ns=int(sk.N['scrub']))
            else:
                c, n = sk.act(st); o = dict(cmd=c.tolist(), stage=n, last=bool(sk.last), dbg=sk.dbg)
        except Exception:
            import traceback
            o = dict(error=traceback.format_exc()[-1500:])
        out.write(json.dumps(o) + '\n'); out.flush()


if __name__ == '__main__':
    main()
