"""t50_water_plant with paired-demo skills (cross_dex/handson/skills/paired): every layout uses the author demo of the SAME layout.

Task part of the port of amp7 evodex skills/{demo_params,t50_skill,multi,tune_multi,tune_all,round4,serve_multi}.py (Wuji2 there);
hands are arguments here. Read from the demo: which finger touches the bottle where, palm pose, approach direction, bottle pose at
the pull and two way-points about the plant, press point, moves on the table before the last lift, stage lengths. The motion is
made by the skill (approach, reach, close, [slide], carry, press, hold; turns on the table: approach .. slide, open, retreat).

  tune   python t50_paired.py tune --hand sharpa --eps 9130,9585 --out <dir> --jobs 8 [--round 0|1|2..]   (MuJoCo, CPU)
  serve  python t50_paired.py serve --hand sharpa --out <dir>     JSON lines; used by t50_skill.py method "paired" (PhysX)
"""
import argparse
import json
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
from cross_dex.handson.skills.paired.follow import ObjectFollower, StageClock, ViaPath  # noqa: E402
from cross_dex.handson.skills.paired.hand import PadHand  # noqa: E402
from cross_dex.handson.skills.paired.ik import arm_track, contact_ik, table_top  # noqa: E402
from cross_dex.handson.skills.paired.se3 import T7, T7w, W2R, ease, inv, mul, row, table_pose, to7  # noqa: E402
from cross_dex.handson.skills.paired.sim import ArmHandSim, TaskScene  # noqa: E402

DATA = Path(os.environ.get('T50_PAIRED_DATA', '/workspace/datasets/handson/paired/t50'))
STATES = Path(os.environ.get('T50_STATES', '/workspace/datasets/handson/physx_wuji1/physx_wuji1_states'))
NOZ = np.array([0, .076, .072])
TURN_N = (16, 8, 6, 8); TURN_V = (.010, .055)   # frames for reach/close/open/retreat, speed (m, rad per frame) of a turn
OFF = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (.707, .707), (.707, -.707), (-.707, .707), (-.707, -.707)]
HYPS = [dict(mu=m, mass=a, trig=t) for m, a, t in ((.9, 1, 1), (1.0, 1, 1), (.8, 1, 1), (.6, 1, 1), (.45, 1, 1), (.9, 1.4, 1), (.9, .7, 1), (.8, 1.2, 1.5))]
TH0 = dict(off=(0, 0, 0), rot=(0, 0, 0), sq=.006, th=(0, 0), fi=(0, 0), open=.028, ix=(0, 0), press=.020, hop=.05, slow=1., via=(0, 0, 0), aim=(0, 0, 0))
SPACE = Space([  # name, start, sigma, low, high
    ('off0', 0, .008, -.03, .03), ('off1', 0, .012, -.04, .04), ('off2', 0, .008, -.03, .03),
    ('rot0', 0, .1, -.4, .4), ('rot1', 0, .1, -.4, .4), ('rot2', 0, .1, -.4, .4), ('sq', .010, .005, .002, .035),
    ('th0', 0, .006, -.02, .02), ('th1', 0, .012, -.04, .04), ('fi0', 0, .004, -.02, .01), ('fi1', 0, .012, -.04, .04),
    ('ix0', 0, .003, -.006, .01), ('ix1', 0, .006, -.02, .02), ('press', .02, .006, -.005, .035), ('slow', 1., .25, .7, 2.2),
    ('open', .028, .005, .015, .035), ('via0', 0, .012, -.04, .04), ('via1', 0, .012, -.04, .04), ('via2', 0, .012, -.03, .04),
    ('hop', .05, .02, .03, .14), ('aim0', 0, .05, -.2, .2), ('aim1', 0, .05, -.2, .2), ('aim2', 0, .05, -.2, .2)])
TURN_OFF = ('ix0', 'ix1', 'press', 'via0', 'via1', 'via2', 'aim0', 'aim1', 'aim2')   # not used by a turn


def th_of(x):
    return dict(off=tuple(x[:3]), rot=tuple(x[3:6]), sq=float(x[6]), th=tuple(x[7:9]), fi=tuple(x[9:11]), ix=tuple(x[11:13]), press=float(x[13]),
                slow=float(x[14]), open=float(x[15]), via=tuple(x[16:19]), hop=float(x[19]), aim=tuple(x[20:23]))


def widen():
    """wider search for layouts that failed (evodex round4)"""
    S, i = SPACE, SPACE.index
    S.lo[i('via0', 'via1')], S.hi[i('via0', 'via1')], S.lo[i('via2')], S.hi[i('via2')] = -.10, .10, -.05, .10
    S.lo[i('rot0', 'rot1', 'rot2')], S.hi[i('rot0', 'rot1', 'rot2')], S.lo[i('aim0', 'aim1', 'aim2')], S.hi[i('aim0', 'aim1', 'aim2')] = -.6, .6, -.35, .35
    S.sg[i('via0', 'via1', 'via2')], S.sg[i('rot0', 'rot1', 'rot2')], S.sg[i('aim0', 'aim1', 'aim2')] = .03, .16, .09


# ------------------------------------------------------------------ scene, demo
class T50(TaskScene):
    scene_xml = str(DATA / 'mjcf' / 't50_water_plant_scene_isaac.xml')
    obj, obj_joint, aux_joint, aux_body = 'link_2', 'spray_root', 'joint_0', 'link_0'
    fixed = dict(plant='plant')

    def configure(self, s, h, robot):
        j = s.joint('joint_0')
        j.stiffness, j.damping, j.frictionloss = [0, 0, 0], [.002, 0, 0], .015
        a = s.add_actuator(name='a_trig', target='joint_0', trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=.2 * 57.3, kv=.1 * 57.3)
        a.forcelimited, a.forcerange = 1, [-.08 * h['trig'], .08 * h['trig']]
        super().configure(s, h, robot)
        b = s.body('link_2')
        b.mass *= h['mass']
        b.ipos = np.array(b.ipos) + [0, h['com'], 0]


def make_sim(hand, h=None):
    xml = None if hand == 'wuji1' else str(sorted((DATA / 'mjcf').glob(f'rokae_{hand}_right_isaac_*.xml'))[0])
    return ArmHandSim(T50(), hand, h, robot_xml=xml)


_SIM = {}


def sim_of(hand, m=0):
    """(sim, PadHand) of a hand under hypothesis m, one per process"""
    if (hand, m) not in _SIM:
        im = make_sim(hand, HYPS[m] if m is not None else None)
        _SIM[hand, m] = (im, PadHand(im))
    return _SIM[hand, m]


def load(did):
    return DM.load_demo(STATES, f'e{did:06d}', others=dict(plant=('body', 'plant/plant')))


def extract(h):
    """all skill parameters of one demo"""
    im = _SIM.setdefault('author', make_sim('wuji1'))
    s = h['obj']; z = s[:, 2] - s[0, 2]; n = len(s); mv = np.linalg.norm(s[:, :3] - s[0, :3], axis=1)
    pull = int(np.argmax(h['trig'] > .3)); lift = DM.last_lift(h, pull); press = pull
    while press > lift and h['trig'][press] > .02:
        press -= 1
    rel = DM.rel_palm(h); hold = max(press - 3, lift + 3)
    contacts = DM.hold_contacts(im, h, range(hold - 4, hold + 1))
    ap, turn, a = DM.approach(rel, lift)
    alt = None                      # the hand moved on the bottle between lift and pull: the grasp at the lift is a second candidate
    if np.linalg.norm(rel[lift][0] - rel[hold][0]) > .04 or (rel[lift][1].inv() * rel[hold][1]).magnitude() > .5:
        alt = dict(contacts=DM.hold_contacts(im, h, range(lift, min(lift + 5, n))), palm=rel[lift])
    pl, g = h['others']['plant'][0], T7(s[pull])
    mv_, f0 = DM.table_moves(im, h, lift, rel), 0
    for t in mv_['turns']:
        t['ap_via'] = DM.palm_way(h, f0, max(f0 + 1, t['frames'][0] - 8)); f0 = t['frames'][1]
    return dict(id=h['id'], **mv_, alt=alt, ap_via=DM.palm_way(h, f0, max(f0 + 1, a)), via=DM.via_points(h, lift, max(press, pull - 12), pl[:3]), contacts=contacts,
                palm=rel[hold], palm_lift=rel[lift], approach=ap, approach_rot=turn, goal=(g[0] - pl[:3], g[1]),
                press={k: v for k, v in DM.touch(im, h, min(pull + 2, n - 1)).items() if k[2] == 'trigger'}, lift_h=float(z[lift:pull].max()),
                t=dict(near=a, contact=int(np.argmax(mv > .002)), lift=lift, press=press, pull=pull, n=n), hold=hold)


# ------------------------------------------------------------------ task geometry
def hit(spray, plant):
    """same rays as the benchmark's water test (cone spread .25; soil disc r .135 at +2 cm, plant axis r .12)"""
    p, Rm = T7(spray); n = p + Rm.apply(NOZ); f = Rm.apply([0, 0, 1.])
    up = np.array([0, 0, 1.]) if abs(f[2]) <= .9 else np.array([1., 0, 0])
    r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(r, f); c = 0
    for a, b in OFF:
        d = f + .25 * (a * r + b * u); d /= np.linalg.norm(d); s = False
        if d[2] < -1e-6:
            t = (plant[2] + .02 - n[2]) / d[2]; s = t > 0 and np.linalg.norm((n + t * d)[:2] - plant[:2]) <= .135
        t = np.dot(plant[:3] - n, d); s |= bool(t > 0 and np.linalg.norm(plant[:3] - n - t * d) <= .12); c += s
    return c / 9


def on_trigger(p):
    """keep the press point on the trigger: the lever spans x -4..12 mm and y -11..85 mm; near its edges the pad slides off"""
    return np.array([np.clip(p[0], .001, .008), np.clip(p[1], -.002, .026), p[2]])


def press_pt(P):
    v = [x[1] for k, x in P['press'].items() if k[0] == 2]
    return on_trigger(v[0] if v else np.array([.004, .02, .043]))


def pad_dz(H):
    """the trigger heights below were set for the Wuji2 index pad (7.94 mm thick): shift by the pad thickness difference"""
    return H.r[1] - R_W2


R_W2 = None
HOVER = dict(wuji2=.088, wuji1=.066, sharpa=.066)   # index pad height in front of the trigger (bottle z); wuji1 and sharpa abduct only ~0.4 rad


def index_hover(P, H):
    p = press_pt(P)
    return np.array([p[0], p[1], HOVER[H.im.hand] + pad_dz(H)])


BOTTLE = lambda L: np.max([L[:, 0] - .024, -.024 - L[:, 0], L[:, 2] - .016, -.032 - L[:, 2], L[:, 1] - .0], 0)  # noqa: E731  handle part


def grasp_ik(im, H, P, spray, main=True, prior=(.02, .25)):
    C = {}
    for (f, l, part), (gap, p, n) in P['contacts'].items():
        if f and part == 'body' and l == max(k[1] for k in P['contacts'] if k[0] == f and k[2] == 'body') and gap < .003:
            C[f - 1] = (np.r_[np.clip(p[0], -.012, .006), p[1:]] if abs(n[0]) < .7 else p, n)   # bottle lies on the table (+x is down): room below the pad
    if main and not any(k > 1 for k in C):   # held with thumb and index only; the index has to pull here, so middle and ring take its side
        zt = C[0][0][2] if 0 in C else -.032; y = C[0][0][1] if 0 in C else -.02
        F, sg = (.016, 1.) if zt < 0 else (-.032, -1.)
        C.setdefault(0, (np.array([-.004, y, -.032]), np.array([0, 0, -1.])))
        C[2] = (np.array([-.002, min(y, -.01) - .008, F]), np.array([0, 0, sg])); C[3] = (np.array([-.002, min(y, -.01) - .030, F]), np.array([0, 0, sg]))
    return contact_ik(im, H, C, P['palm'], spray, im._top, BOTTLE, hold=[f for f in C if f != 1 or not main],
                      points={1: (index_hover(P, H), .004)} if main else None, prior=prior if main else (.04, .25),
                      follow_from=2 if main else 1, q0=im._q0)


def turn_demo(P, t):
    """pseudo demo parameters for a turn: opposing grasp across the bottle with the hand orientation the person used for turning"""
    pal = t['palm']; fz = np.sign(pal[1].apply([0, 0, 1])[2]) or 1.; ay = pal[1].apply([0, 1, 0])[1]
    F, B = (.016, -.032) if fz > 0 else (-.032, .016); n = np.array([0, 0, 1.])
    C = {(1, 4, 'body'): (0., np.array([-.004, t['y'], B]), -fz * n)}
    for f, o in ((2, .022), (3, 0.), (4, -.022)):
        C[(f, 4, 'body')] = (0., np.array([-.004, t['y'] + o * np.sign(ay) * (abs(ay) > .3), F]), fz * n)
    a, z = np.array([0, 0, -fz * .3]), pal[1].apply([0, 0, 1])
    pa = (np.array([min(pal[0][0], -.085), t['y'] - .055 * z[1], -.008 - .055 * z[2]]), pal[1])
    return dict(P, contacts=C, palm=pa, approach=a / np.linalg.norm(a) * .3, press={})


# ------------------------------------------------------------------ skill
def blend_way(start, way, end):
    """way-points of the author's palm (first = its start, last = where it came near) shifted so the path runs start -> end"""
    A, B = mul(start, inv(way[0])), mul(end, inv(way[-1])); o = [start]
    for i, w in enumerate(way[1:-1], 1):
        u = i / (len(way) - 1); a, b = mul(A, w), mul(B, w)
        o.append((a[0] * (1 - u) + b[0] * u, Slerp([0, 1], R.concatenate([a[1], b[1]]))(u)))
    return o + [end]


class Skill:
    def __init__(s, H, P, G, th, st0, turn=None):
        """P: demo parameters, G: contact IK solution, th: tuned parameters around them; st0: state at the start of this part"""
        s.H, s.P, s.G, s.turn = H, P, G, turn
        s.th = th = dict(TH0, **th); s.k = 0; s.O0 = T7(st0['obj']); pl = s.pl = np.asarray(st0['plant'], float)
        spin = lambda v, f: (R.from_euler('z', P.get('spin', 0.) * f).apply(v[0]), R.from_euler('z', P.get('spin', 0.) * f) * v[1])  # noqa: E731
        go = spin(P['goal'], 1.); s.goal = (pl[:3] + go[0], R.from_rotvec(th['aim']) * go[1]); s.wait = 0
        s.hmin = min(4 / 9, hit(to7(s.goal), pl) - 1 / 9) - 1e-6
        s.T = (G['palm'][0] + th['off'], G['palm'][1] * R.from_rotvec(th['rot']))
        t = P['t']; s.start = T7w(st0['palm']); s.h0 = np.asarray(st0['hand'], float).copy(); TI = inv(s.T)
        C = {f: (p + (np.array([*th['th'], 0]) if f == 0 else np.array([*th['fi'], 0])), n) for f, (p, n) in G['C'].items()}

        def q_at(d, q0, w=.012):
            """fingers with every holding pad d outside its contact point"""
            c = np.zeros((5, 3))
            for f in G['hold']:
                p, n = C[f]; c[f] = TI[0] + TI[1].apply(p + n * (H.r[f] + d))
            q = H.reach(c, q0, G['q'], G['hold'], w=w)
            for f in range(1 if turn else 2, 5):
                if f not in G['hold']:
                    g = min((k for k in G['hold'] if k > (0 if turn else 1)), key=lambda k: abs(k - f)); q[4 * f:4 * f + 4] = q[4 * g:4 * g + 4]
            return q
        if turn:
            s.qg = q_at(0, G['q']); s.qs = q_at(-th['sq'], s.qg, .004); s.qo = q_at(th['open'], s.qg, .008)
        else:
            ip = on_trigger(index_hover(P, H) + [*th['ix'], 0]); c = np.zeros((5, 3)); c[1] = TI[0] + TI[1].apply(ip)
            s.qg = H.reach(c, q_at(0, G['q']), G['q'], [1]); s.qs = q_at(-th['sq'], s.qg, .004); s.qs[4:8] = s.qg[4:8]
            s.qo = q_at(th['open'], s.qg, .008); s.qo[4:8] = np.clip(s.qg[4:8] - [.35, 0, .3, .2], H.rlo[4:8], H.hi[4:8])
        up = s.O0[1].inv().apply([0, 0, 1.]); s.pre = mul(s.O0, (s.T[0] + .08 * P['approach'] + th['hop'] * up, s.T[1])); s.gr = mul(s.O0, s.T)
        dist = np.linalg.norm(s.pre[0] - s.start[0]); near = max(24, min(45, t['lift'] - t['near'])); rot = (s.pre[1] * s.start[1].inv()).magnitude(); s.ap = None
        w = (turn or P).get('ap_via') if th.get('ap', P.get('use_ap')) else None
        if w:       # the author's own way in (keeps the arm on the author's elbow branch), bent to end at our pre-grasp
            W = blend_way(s.start, w, s.pre); s.ap = ViaPath(W, end=1.)
            dist = sum(np.linalg.norm(b[0] - a[0]) for a, b in zip(W, W[1:])); rot = sum((b[1] * a[1].inv()).magnitude() for a, b in zip(W, W[1:]))
        N = dict(approach=int(max(22, dist / .012, rot / .06)), reach=near, close=12,
                 carry=int(max(30, min(80, t['press'] - t['lift']), th['slow'] * np.linalg.norm(s.goal[0] - s.O0[0]) / .007,
                               th['slow'] * (s.goal[1] * s.O0[1].inv()).magnitude() / .033)), press=max(16, min(25, t['pull'] - t['press'])), hold=45)
        s.O1 = s.O0
        if turn or P.get('slide'):   # table targets are given relative to the demo's start pose, also after earlier turns
            O00 = T7(st0['obj0']) if 'obj0' in st0 else s.O0
            s.O1 = table_pose(O00, np.array(turn['target'], float) + [th['via'][0], th['via'][1], 0] if turn else P['slide'])
            ns = int(max(12 if turn else 20, np.linalg.norm(s.O1[0] - s.O0[0]) / (TURN_V[0] if turn else .006),
                         (s.O1[1] * s.O0[1].inv()).magnitude() / (TURN_V[1] if turn else .03)) * th['slow'])
            N = dict(approach=N['approach'], reach=TURN_N[0], close=TURN_N[1], slide=ns, open=TURN_N[2], retreat=TURN_N[3]) if turn else \
                dict(approach=N['approach'], reach=N['reach'], close=12, slide=ns, carry=N['carry'], press=N['press'], hold=N['hold'])
        s.clock = StageClock(N); s.N, s.b = N, s.clock.b; s.F = ObjectFollower(); s.ix = 0.; s.Tl = None
        s.path = ViaPath([s.O1] + [(pl[:3] + v[0] + th['via'], v[1]) for v in (spin(w, (i + 1) / 3) for i, w in enumerate(P['via']))] + [s.goal])

    def slide(s, u):
        v = ease(u / .9); up = .004 * min(1, u / .15, max(0, (1 - u) / .12)) if s.turn else .004 * min(1, u / .15)
        p = s.O0[0] + (s.O1[0] - s.O0[0]) * v; p[2] = s.O0[0][2] + up
        return p, Slerp([0, 1], R.concatenate([s.O0[1], s.O1[1]]))(v)

    def act(s, st):
        n, u = s.clock(s.k); O, W_, q = T7(st['obj']), T7w(st['palm']), s.qs.copy()
        if n == 'approach':
            v = ease(u); q = s.h0 + (s.qo - s.h0) * v
            T = s.ap(u) if s.ap else (s.start[0] + (s.pre[0] - s.start[0]) * v + [0, 0, .03 * np.sin(np.pi * v)], Slerp([0, 1], R.concatenate([s.start[1], s.pre[1]]))(v))
        elif n == 'reach':
            v, vz, w = ease(u / .6), ease((u - .3) / .5), ease((u - .75) / .25); e = mul(O, s.T)
            T = (s.pre[0] + (e[0] - s.pre[0]) * np.array([v, v, vz]), Slerp([0, 1], R.concatenate([s.pre[1], e[1]]))(v)); q = s.qo + (s.qg - s.qo) * w
        elif n == 'close':
            T = s.gr = mul(s.O0, s.T) if s.F.rel is None and u <= 1 / s.N['close'] + 1e-9 else s.gr; q = s.qg + (s.qs - s.qg) * ease(u)
        elif n == 'open':
            s.Tl = W_ if s.Tl is None else s.Tl; T = s.Tl; q = s.qs + (s.qo - s.qs) * ease(u)
        elif n == 'retreat':
            T = (s.Tl[0] + [0, 0, .09 * ease(u)], s.Tl[1]); q = s.qo
        else:
            s.F.update(mul(inv(O), W_), .35 if n in ('press', 'hold') else .2)
            T = s.F.palm(s.slide(u) if n == 'slide' else s.path(u if n == 'carry' else 1.))
            if n in ('press', 'hold') or (n == 'carry' and u > .8):
                T = s.F.correct(T, W_)
            first = n == 'press' and s.k == s.b[s.clock.names.index('press')]
            aimed = n in ('carry', 'slide') or hit(st['obj'], s.pl) >= s.hmin
            if n == 'press' and s.wait < 45 and st['trig'] < .25 and (not aimed or first and (
                    np.linalg.norm(O[0] - s.goal[0]) > .015 or (O[1] * s.goal[1].inv()).magnitude() > .10)):
                s.wait += 1; s.k -= 1; u = 0. if first else u   # a pull with a bad aim ends the episode: correct the aim first
            if n in ('press', 'hold'):
                if n == 'hold' and st['trig'] < .36 and aimed:
                    s.ix = min(s.ix + .0012, .03)
                v = ease(u) if n == 'press' else 1.; p = on_trigger(press_pt(s.P) + [*s.th['ix'], 0]); z0 = HOVER[s.H.im.hand]; z = z0 + (s.th['press'] - z0) * v - s.ix + pad_dz(s.H)
                I = inv(s.F.rel); c = np.zeros((5, 3)); c[1] = I[0] + I[1].apply([p[0], p[1], z]); q[4:8] = s.H.reach(c, s.qg, s.qg, [1], it=20, w=.006)[4:8]
        s.k += 1
        return row(T, q), n


class Multi:
    """turn(s) on the table + final grasp-and-spray, chained; each part starts from the measured state"""

    def __init__(s, H, parts, ths, st0):
        s.H, s.parts, s.ths, s.o0, s.i = H, parts, ths, np.asarray(st0.get('obj0', st0['obj']), float), -1
        s.next(st0)

    def next(s, st):
        s.i += 1; _k, P, G, t = s.parts[s.i]; s.sk = Skill(s.H, P, G, s.ths[s.i], dict(st, obj0=s.o0), turn=t)

    def act(s, st):
        if s.sk.k >= s.sk.b[-1] and s.i < len(s.parts) - 1:
            s.next(st)
        c, n = s.sk.act(st)
        return c, (f't{s.i}:{n}' if s.parts[s.i][0] == 'turn' else n)

    @property
    def last(s):
        return s.sk.k >= s.sk.b[-1] and s.i == len(s.parts) - 1


# ------------------------------------------------------------------ imagination
def context(hand, h):
    """(sim at the start pose, H, st0)"""
    im, H = sim_of(hand); z = h['table'][0][2]; q0 = np.zeros(20)
    im.set(h['arm'][0], q0, h['obj'][0], {k: v[0] for k, v in h['others'].items()}, z); im._q0 = im.D.qpos.copy(); im._top = table_top(im)
    st0 = dict(im.state(), plant=h['others']['plant'][0], table_z=z, hand_t=q0, obj0=np.asarray(h['obj'][0], float))
    return im, H, st0


def ik_part(a):
    """contact IK of one part with the bottle at pose O"""
    hand, h, P, O, main, prior = a; im, H, st0 = context(hand, h); q = to7(O)
    im.set(st0['arm'], np.zeros(20), q, dict(plant=st0['plant']), st0['table_z']); im._q0 = im.D.qpos.copy()
    return grasp_ik(im, H, P, q, main, prior)


SPINS = {0: [0], 1: [0, 15, -15, 30, -30], 2: [0, 15, -15, 30, -30, 45, -45, 60, -60]}   # deg; the plant is round: the author's
# pouring pose may be turned about it, LAST resort: rounds 0-9 and 40+ keep the author's pose, 10-19 allow 30 deg, 20-29 60 deg
SPIN_LEVEL = 0
BAND = (-50., 52.)          # rounds 40-41; 42+ use (-30, 40): at the edges the grasp often failed (approach out of reach near -50)
# headings (deg) at which the v74 grasp + paired carry (t50_skill v113) works
PRIORS = [(.02, .25), (.012, .10), (.008, .04), (.04, .45)]


def reachable_ik(hand, h, J, P):
    """per part: contact IK with several freedoms around the author's palm pose, keep the grasp the arm can carry to its goal"""
    im, H, st0 = context(hand, h); q, parts, P0 = st0['arm'], [], P
    st = dict(st0)
    for k, Pj, O, t in J:
        best = None
        cand = [(Pj, prior) for prior in PRIORS] + ([(dict(Pj, **Pj['alt']), prior) for prior in PRIORS[:2]] if k == 'main' and Pj.get('alt') else [])
        if k == 'turn':        # hand directions about the vertical (bottle x): the author's, then turned / reversed ones, best two by arm reach
            C = []
            for a in np.radians([0, 25, -25, 50, -50, 180, 155, -155, 130, -130]):
                Pt = dict(turn_demo(P0, dict(t, palm=(t['palm'][0], R.from_euler('x', a) * t['palm'][1]))), use_ap=Pj.get('use_ap'))
                e, m, _q = arm_track(im, [mul(O, Pt['palm']), mul(table_pose(T7(st0['obj0']), np.array(t['target'], float)), Pt['palm'])], q)
                C.append((3 * min(e.max(), 10) + 2 * np.clip(.10 - m, 0, .10).mean() / .10 + abs(DM.wrap(a)) / np.radians(60), len(C), Pt))
            cand = [(c[2], prior) for c in sorted(C, key=lambda c: c[:2])[:2] for prior in PRIORS[:2]]
        for Pc, prior in cand:
            G = ik_part((hand, h, Pc, O, k == 'main', prior if k == 'main' else (.04, prior[1])))
            for spin in (np.radians(SPINS[SPIN_LEVEL]) if k == 'main' else (0.,)):
                Ps = dict(Pc, spin=spin); sk = Skill(H, Ps, G, {}, dict(st, obj=to7(O)), turn=t)
                use = [mul(sk.slide(u), sk.T) for u in np.linspace(0, 1, 5)] if k == 'turn' or Pj.get('slide') else []
                use += [mul(sk.path(u), sk.T) for u in np.linspace(.1, 1, 8)] if k == 'main' else []
                way = [sk.ap(u) for u in np.linspace(.1, .95, 8)] if sk.ap else []
                E, M, q1 = arm_track(im, way + [sk.pre, sk.gr] + use, q); E, M = E[len(way):], M[len(way):]
                s = 3 * min(E[1:].max(), 10) + 2 * np.clip(.10 - M[1:], 0, .10).mean() / .10 + .15 * min(G['cost'], 40) + abs(spin) / np.radians(30)
                if best is None or s < best[0]:
                    best = (s, G, q1, float(E[1:].max()), float(M[1:].min()), prior, Ps)
        Pj = best[6]; best[1]['arm'] = dict(err_cm=best[3], margin=best[4], prior=best[5], spin_deg=float(np.degrees(Pj['spin'])), alt=Pj['palm'] is not J[-1][1]['palm'] and k == 'main')
        parts.append((k, Pj, best[1], t)); q = best[2]
        D = H.D; D.qpos[im.QA] = q; mujoco.mj_kinematics(im.M, D); st = dict(st, palm=np.r_[D.xpos[im.PALM], R.from_matrix(D.xmat[im.PALM].reshape(3, 3)).as_rotvec()])
    return parts


def turn_only(hand, h, P):
    """rounds 40+: only the turn(s) on the table, then t50_skill's v74 grasp + paired carry. The author's turns when they end
    inside BAND; otherwise the last (or a new) turn is extended just enough to reach it. -> parts, dict(author, ours) in deg"""
    head = lambda q: np.degrees(np.arctan2(*q.as_matrix()[1::-1, 2]))  # noqa: E731  spray axis (+z)
    O0 = T7(h['obj'][0]); y0 = head(O0[1]); T = [dict(t) for t in P['turns']]
    au = np.degrees(T[-1]['target'][2]) if T else 0.; y = (y0 + au + 180) % 360 - 180
    add = 0. if BAND[0] <= y <= BAND[1] else min((b - y for b in BAND), key=lambda d: abs((d + 180) % 360 - 180))
    add = (add + 180) % 360 - 180
    if not T:
        T = [dict(palm=P['palm'], y=-.055, target=(0., 0., 0.), frames=(0, 1), ap_via=P['ap_via'])]
    e = np.array(T[-1]['target'], float); e[2] += np.radians(add); T[-1]['target'] = tuple(e)
    parts = plan_parts(hand, h, dict(P, turns=T), 'half' if abs(np.degrees(e[2])) > 100 and len(T) == 1 else 'as', reach=True, main=False)
    return parts, dict(author=float(au), ours=float(au + add), heading0=float(y0), heading1=float(y0 + au + add))


def plan_parts(hand, h, P, mode='as', po=None, prior=(.02, .25), reach=False, main=True):
    """[(kind, P, G, turn)] with the IK of every part at the bottle pose expected there. mode (evodex round4): 'as' the person's
    turns; 'half' two halves, each with the hand direction nearest to the comfortable yaw; 'flip' the turn with the hand reversed"""
    O00 = T7(h['obj'][0]); J, prev = [], np.zeros(3); yaw0 = np.degrees(DM.yaw_y(O00[1])); ang = lambda a: (a + 180) % 360 - 180  # noqa: E731
    for t in P['turns']:
        e = np.array(t['target'], float); d = e - prev; d[2] = DM.wrap(d[2]); m = 2 if mode == 'half' and abs(d[2]) > np.radians(60) else 1
        for j in range(m):
            a, b = prev + d * j / m, prev + d * (j + 1) / m; tj = dict(t) if mode == 'as' else dict(t, target=tuple(b)); ym = yaw0 + np.degrees((a[2] + b[2]) / 2)
            if mode == 'flip' or (mode == 'half' and abs(ang(ym + 180 - 75)) < abs(ang(ym - 75))):
                tj['palm'] = (t['palm'][0], R.from_euler('x', np.pi) * t['palm'][1])
            if j:
                tj.pop('ap_via', None)      # the author's way in belongs to the first half
            J.append(('turn', turn_demo(P, tj), table_pose(O00, a) if j or any(prev) else O00, tj))
        prev = e
    if main:
        J.append(('main', P, table_pose(O00, prev) if any(prev) else O00, None))
    if reach:
        for x in [P] + [j[1] for j in J]:
            x['use_ap'] = True
        return reachable_ik(hand, h, J, P)
    G = (po.map if po else lambda f, x, **k: list(map(f, x)))(ik_part, [(hand, h, Pj, O, k == 'main', prior) for k, Pj, O, _t in J], chunksize=1)
    return [(k, Pj, g, t) for (k, Pj, _O, t), g in zip(J, G)]


def _roll(im, sk, st):
    o = []
    for _i in range(int(sk.b[-1])):
        c, n = sk.act(dict(im.state(), plant=st['plant'], table_z=st['table_z'])); im.step(c)
        o.append(dict(im.state(), f=im.forces(), cmd=c, tag=n, bump=im.touches(im.FIX['plant'])))
        if n in ('press', 'hold') and sum(1 for x in o[-16:] if x['trig'] > .32 and x['tag'] in ('press', 'hold')) >= 16:
            break
    return o


SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
_C = {}


def prefix(hand, m, parts, ths, st0):
    """sim state after the already tuned parts under hypothesis m (cached in each worker)"""
    key = (hand, m, json.dumps([np.asarray(st0['obj0']).tolist(), ths]))
    im, H = sim_of(hand, m)
    if key not in _C:
        im.set(st0['arm'], st0['hand'], st0['obj'], dict(plant=st0['plant']), st0['table_z'], hand_t=st0['hand_t']); st = dict(st0)
        for (_k, P, G, t), th in zip(parts, ths):
            o = _roll(im, Skill(H, P, G, th, st, turn=t), st); st = dict(o[-1], plant=st0['plant'], table_z=st0['table_z'], hand_t=o[-1]['cmd'][6:26], obj0=st0['obj0'])
        v = np.empty(mujoco.mj_stateSize(im.M, SPEC)); mujoco.mj_getState(im.M, im.D, v, SPEC)
        if len(_C) > 40:
            _C.clear()
        _C[key] = (v, st, {k: (im.M.body_pos[b].copy(), im.M.body_quat[b].copy()) for k, b in (('plant', im.FIX['plant']), ('table', im.TB))})
    v, st, B = _C[key]
    for k, b in (('plant', im.FIX['plant']), ('table', im.TB)):
        im.M.body_pos[b], im.M.body_quat[b] = B[k]
    mujoco.mj_setState(im.M, im.D, v, SPEC); mujoco.mj_forward(im.M, im.D); mujoco.mj_setState(im.M, im.D, v, SPEC)
    return im, H, st


def reach_mm(sk, rel):
    """how far the index pad stays from the pressed trigger with this in-hand pose"""
    p = on_trigger(press_pt(sk.P) + [*sk.th['ix'], 0]); g = np.array([p[0], p[1], .032 + pad_dz(sk.H)]); I = inv(rel); c = np.zeros((5, 3)); c[1] = I[0] + I[1].apply(g)
    q = sk.H.reach(c, sk.qg, sk.qg, [1], it=25, w=.004)
    return 1e3 * float(np.linalg.norm(rel[1].apply(sk.H.fk(q)[0][1]) + rel[0] - g))


def cost(o, sk, st0):
    pl = np.asarray(st0['plant'], float); z0 = st0['obj'][2]; th = sk.th; nm = lambda k, s: np.linalg.norm(np.array(k) / s)  # noqa: E731
    ca = [x for x in o if x['tag'] == 'carry']; pr = [x for x in o if x['tag'] in ('press', 'hold')]; cl = [x for x in o if x['tag'] == 'close']; e = ca[-1]
    up = max(x['obj'][2] for x in ca) - z0; g = [x['f'][0].sum() for x in pr]; Hh = [hit(x['obj'], pl) for x in pr]
    good = sum(1 for x, h, f in zip(pr, Hh, g) if x['trig'] > .32 and h >= 2 / 9 and f > .3)
    r = lambda x: mul(inv(T7w(x['palm'])), T7(x['obj'])); A, B, E = r(cl[-1]), r(e), r(pr[-1])  # noqa: E731
    sl = np.linalg.norm(A[0] - B[0]) / .01 + (A[1] * B[1].inv()).magnitude() / .2; s2 = np.linalg.norm(E[0] - B[0]) / .015 + (E[1] * B[1].inv()).magnitude() / .3
    f = np.mean([x['f'][0] for x in ca[-8:]], 0); miss = sum(1 for x, h in zip(pr, Hh) if x['trig'] > .25 and h < 1 / 9)
    tp = next((x for x in pr if x['trig'] > .3), pr[-1]); gd = (1e3 * np.linalg.norm(tp['obj'][:3] - sk.goal[0]), np.degrees((W2R(tp['obj']) * sk.goal[1].inv()).magnitude()))
    push = np.linalg.norm(cl[0]['obj'][:2] - st0['obj'][:2]); im = sk.H.im; hm = np.min([h for x, h in zip(pr, Hh) if x['trig'] > .15] or [0.])
    tb = max([x['trig'] for x in o if x['tag'] in ('approach', 'reach', 'close', 'slide')]); re = reach_mm(sk, mul(inv(T7(e['obj'])), T7w(e['palm'])))
    al = np.array([x['arm'] for x in pr]); lim = float(np.clip(.10 - np.minimum(al - im.LO[:7], im.HI[:7] - al).min(1), 0, .10).mean() / .10)
    c = dict(reach=min(re / 4, 5), margin=5 * max(0, 1 - hm / .5), touchtrig=6 * min(1, max(0, tb - .05) / .1), limit=2 * lim, aim=.3 * nm(th['aim'], .08),
             lift=12 * (up < .05), water=8 * (1 - min(good, 14) / 14), pull=4 * min(1, max(0, .42 - max(x['trig'] for x in pr)) / .1),
             early=4 * min(1, max(0, max(x['trig'] for x in ca) - .15) / .1), miss=.5 * min(miss, 8), slip=min(sl, 14), slip2=.5 * min(s2, 6),
             goal=min(gd[0] / 20 + gd[1] / 10, 10), push=min(push / .02, 4), bump=min(.6 * sum(x['bump'] for x in o), 8),
             fingers=.5 * sum(1 for k in sk.G['hold'] if f[k + 1] < .05),
             human=.3 * nm(th['off'], .01) + .3 * nm(th['rot'], .15) + .2 * nm(np.r_[th['th'], th['fi']], .01) + .2 * nm(th['via'], .01))
    return sum(c.values()), c, dict(up=up, good=good, trig=max(x['trig'] for x in pr), hit=float(np.mean(Hh[-8:])), f=f, goal_mm=gd[0], goal_deg=gd[1], steps=len(o))


def turn_cost(o, sk):
    O = T7(o[-1]['obj']); a = (O[1] * sk.O1[1].inv()).as_euler('ZYX'); nm = np.linalg.norm
    d = dict(xy=1e3 * nm(O[0][:2] - sk.O1[0][:2]), yaw=abs(np.degrees(a[0])), tilt=np.degrees(nm(a[1:])), dz=1e3 * abs(O[0][2] - sk.O1[0][2]),
             touch=float(o[-1]['f'][0].sum()), bump=sum(x['bump'] for x in o),
             palm=np.mean([1e3 * nm(x['palm'][:3] - x['cmd'][:3]) for x in o if x['tag'] in ('close', 'slide')]))
    cl = nm(sk.O1[0][:2] - sk.pl[:2]); th = sk.th
    return 3 * max(0, .21 - cl) / .05 + .15 * nm(np.array(th['via'])[:2]) / .01 + min(d['xy'] / 8, 8) + min(d['yaw'] / 5, 10) + min(d['tilt'] / 4, 6) + min(d['dz'] / 5, 4) \
        + 2 * (d['touch'] > .05) + 6 * min(1, max(0, max(x['trig'] for x in o) - .05) / .1) + min(.5 * d['bump'], 6) + min(d['palm'] / 15, 3) \
        + .3 * nm(np.array(th['off']) / .01) + .3 * nm(np.array(th['rot']) / .15), d


def job(a):
    """one rollout of part i under hypothesis m"""
    hand, m, i, th, parts, ths, st0 = a
    try:
        im, H, st = prefix(hand, m, parts[:i], ths, st0); k, P, G, t = parts[i]; sk = Skill(H, P, G, th, st, turn=t); o = _roll(im, sk, st)
        if k == 'turn':
            return turn_cost(o, sk)
        c = cost(o, sk, st)
        return c[0], dict(c[1], **{'_' + a: b for a, b in c[2].items()})
    except (np.linalg.LinAlgError, ValueError):
        return 99., {}


OK = dict(turn=lambda d: d.get('xy', 99) < 12 and d.get('yaw', 99) < 8 and d.get('touch', 1) < .05, main=lambda d: d.get('_good', 0) >= 14)


def tune(po, hand, parts, st0, seed=0, budget=((7, 96), (10, 120))):
    ths, J, good, ev, r = [], [], [], 0, None
    for i, p in enumerate(parts):
        it, n = budget[p[0] == 'main']; act = np.array([p[0] == 'main' or k not in TURN_OFF for k in SPACE.keys])
        r = cem(lambda L: po.map(job, [(hand, m, i, th_of(x), parts, ths, st0) for m, x in L], chunksize=1), SPACE, it, n, len(HYPS), OK[p[0]], seed=seed, active=act)
        ths.append({k: np.asarray(v, float).tolist() for k, v in th_of(r['x']).items()}); J.append(round(r['J'], 2)); good.append(sum(r['good'])); ev += r['evals']
    return dict(ths=ths, J=J, good=good, evals=ev, steps=[int(x.get('_steps', 0)) for x in r['info']],
                terms={k: round(float(np.mean([x.get(k, 0) for x in r['info']])), 1) for k in r['info'][0] if k[0] != '_' and np.mean([x.get(k, 0) for x in r['info']]) > .5})


def prep(a):
    warnings.filterwarnings('ignore'); hand, did = a; h = load(did)
    return did, h, extract(h)


class Serial:
    map = staticmethod(lambda f, L, chunksize=1: [f(x) for x in L])


def tune_one(a):
    hand, did, rd, out = a; t = time.time(); f = out / f'{did}_r{rd}.json'
    if (out / 'ok' / str(did)).exists():
        return f'SKIP {did} r{rd}: PhysX success already'
    if rd >= 2:
        widen()
    global SPIN_LEVEL, BAND
    BAND = (-30., 40.) if rd >= 42 else (-50., 52.)
    SPIN_LEVEL = {1: 1, 2: 2}.get(rd // 10, 0)
    try:
        _d, h, P = prep((hand, did)); turn = None
        if rd >= 40:
            f0 = W2R(h['obj'][0]).as_matrix()[:2, 2]; y0 = np.degrees(np.arctan2(f0[1], f0[0]))
            if BAND[0] <= y0 <= BAND[1] and not P['turns']:
                return f'SKIP {did} r{rd}: no turn needed'
            parts, turn = turn_only(hand, h, P)
        else:
            parts = plan_parts(hand, h, P, {3: 'half', 4: 'flip'}.get(rd % 10, 'as'), reach=rd >= 2)
        t1 = time.time() - t; st0 = context(hand, h)[2]
        r = tune(Serial, hand, parts, st0, seed=rd, budget=((8, 110), (12, 140)) if rd >= 2 else ((7, 96), (10, 120)))
        pickle.dump(parts, open(f.with_suffix('.pkl'), 'wb')); r.update(id=did, hand=hand, round=rd, turn_only=turn, spin_deg=float(np.degrees(parts[-1][1].get('spin', 0.))), parts=[p[0] for p in parts], wall_s=round(time.time() - t))
        f.with_suffix('.tmp').write_text(json.dumps(r)); f.with_suffix('.tmp').rename(f); g = parts[-1][2]
        return f"TUNED {did} r{rd} {r['parts']} J {r['J']} ok hyps {r['good']} steps {r['steps']} costs {r['terms']} IK cost {g['cost']:.1f} arm {[(round(p[2]['arm']['err_cm'], 1), round(p[2]['arm']['margin'], 2), p[2]['arm']['prior'], round(p[2]['arm']['spin_deg'])) for p in parts if 'arm' in p[2]]} ik {t1:.0f}s total {time.time() - t:.0f}s"
    except Exception:
        import traceback
        return f'ERR {did} ' + traceback.format_exc()[-700:]


def setup(hand):
    global R_W2
    R_W2 = json.loads((Path(__file__).resolve().parents[1] / 'skills' / 'paired' / 'drives' / 'pad_ref.json').read_text())['wuji2_index_r']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['tune', 'serve'])
    ap.add_argument('--hand', required=True); ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--eps', default=''); ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--rounds', default='', help='e.g. 0,2,3,4: next round only for layouts without <out>/ok/<ep>')
    ap.add_argument('--slow', default='', help='lo,hi of the slow factor (shorter episodes)')
    ap.add_argument('--round', type=int, default=0, help='0: first try; 1: other seed; 2-4: wider search with turns as shown / halved / hand reversed')
    a = ap.parse_args(); warnings.filterwarnings('ignore'); setup(a.hand); a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == 'serve':
        return serve(a)
    if a.round >= 2 and not a.rounds:
        widen()
    if a.slow:
        i = SPACE.index('slow')
        SPACE.lo[i], SPACE.hi[i] = (float(x) for x in a.slow.split(','))
        SPACE.x0[i] = SPACE.hi[i]
    rounds = [int(r) for r in a.rounds.split(',')] if a.rounds else [a.round]     # several rounds: a layout stops once PhysX succeeded
    L = [(a.hand, int(x), r, a.out) for r in rounds for x in a.eps.split(',') if not (a.out / f'{int(x)}_r{r}.json').exists()]
    with mp.get_context('fork').Pool(a.jobs, maxtasksperchild=1) as po:      # one layout per process
        for m in po.imap_unordered(tune_one, L, chunksize=1):
            print(m, flush=True)
    print('TUNE DONE', a.hand, flush=True)


def st0_of(a):
    return context(*a)[2]


def serve(a):
    """JSON lines: {op: start, did, round, st} / {op: act, st} -> {cmd, stage, last}. st: obj, plant, palm (pose6), hand, trig, table_z"""
    out = sys.stdout; sys.stdout = sys.stderr; H = sim_of(a.hand)[1]; sk = None
    fix = lambda d: {k: (float(v) if k in ('table_z', 'trig') else np.asarray(v, float)) for k, v in d.items()}  # noqa: E731
    for line in sys.stdin:
        r = json.loads(line)
        try:
            st = fix(r['st'])
            if r['op'] == 'start':
                f = a.out / f"{r['did']}_r{r['round']}"; sk = Multi(H, pickle.load(open(f'{f}.pkl', 'rb')), json.loads(Path(f'{f}.json').read_text())['ths'], st); o = dict(ok=True)
            else:
                c, n = sk.act(st); o = dict(cmd=c.tolist(), stage=n, last=bool(sk.last), goal=to7(sk.sk.goal).tolist())
        except Exception:
            import traceback
            o = dict(error=traceback.format_exc()[-1500:])
        out.write(json.dumps(o) + '\n'); out.flush()


if __name__ == '__main__':
    main()
