"""t43 paired-demo skill at run time (numpy / scipy only; the same class runs in MuJoCo for tuning and in PhysX).

plan (t43_paired.py tune): palm T in the scissors frame F at the insertion, hand shapes qo (open), qg (pads at the demo's
insertion points, hinge as it lies on the table), qs (grip at the demo's holding hinge, squeezed), stage steps, scissors
way-points + cut pose of the paired demo, fingertip targets of the cut. Stages: approach -> reach -> close -> carry -> cut.
The hinge / cut count are read only to decide when a stroke has ended."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cross_dex.handson.skills.hand_ik import HandChain  # noqa: E402
from cross_dex.handson.skills.paired.follow import ObjectFollower, StageClock, ViaPath  # noqa: E402
from cross_dex.handson.skills.paired.se3 import T7, T7w, ease, inv, mul, row  # noqa: E402

HINGE_P = np.array([-0.0038435, 0.004882, -0.00021])
# author finger COMMANDS while cutting (t43_post.AUTHOR_TIPS): thumb tip in F, index / middle tips in the moving half
TIPS = dict(open=dict(thumb=[-.042, -.045, -.025], index=[.070, -.045, -.015], middle=[.080, -.075, .015]),
            close=dict(thumb=[.010, -.040, -.025], index=[.002, -.075, -.020], middle=[.015, -.100, -.005]))


def m2f(p, h):
    """point of the moving half -> scissors frame F at hinge h"""
    return R.from_rotvec([0, 0, h]).apply(np.asarray(p, float) - HINGE_P) + HINGE_P


def pose(a):
    a = np.asarray(a, float)
    return a[:3], R.from_rotvec(a[3:6])


class Skill43:
    def __init__(s, plan, chain, st0):
        s.p, s.chain = plan, chain if isinstance(chain, HandChain) else HandChain(chain)
        s.O0, s.start, s.h0 = T7(st0['obj']), T7w(st0['palm']), np.asarray(st0['hand'], float).copy()
        s.T = pose(plan['T']); s.k = 0; s.F = ObjectFollower(max_slip=(.02, .9)); s.g = mul(s.O0, s.T)
        up = s.O0[1].inv().apply([0, 0, 1.])
        s.pre = mul(s.O0, (s.T[0] + plan['back'] * np.asarray(plan['approach']) + plan['hop'] * up, s.T[1]))
        s.q = {k: np.asarray(plan[k], float) for k in ('qo', 'qg', 'qs')}
        d = np.linalg.norm(s.pre[0] - s.start[0]); a = (s.pre[1] * s.start[1].inv()).magnitude()
        N = dict(plan['N']); N['approach'] = int(max(N['approach'], d / .016, a / .07))
        s.clock = StageClock(dict(N, cut=200)); s.N = s.clock.N
        s.yaw = np.arctan2(s.O0[1].as_matrix()[1, 0], s.O0[1].as_matrix()[0, 0]); Y = (s.O0[0], R.from_euler('z', s.yaw))
        s.way = [mul(Y, pose(w)) for w in plan['way']]
        s.q['qd'] = np.asarray(plan.get('qd', plan['qs']), float)
        s.path = None; s.cut = None; s.done = False; s.wait = s.wait2 = 0; s.pw = None; s.C = ObjectFollower(max_corr=(.03, .3))

    def act(s, st):
        """st: obj (wxyz7), palm (xyz + rotvec), h, cuts, phase (native counter: 0/1 wants open, 2 wants closed)"""
        n, u = s.clock(s.k); O, W = T7(st['obj']), T7w(st['palm']); s.k += 1; q = s.q
        if n == 'approach':
            v = ease(u)
            T = (s.start[0] + (s.pre[0] - s.start[0]) * v + [0, 0, .03 * np.sin(np.pi * v)], Slerp([0, 1], R.concatenate([s.start[1], s.pre[1]]))(v))
            return row(T, s.h0 + (q['qo'] - s.h0) * v), n
        if n == 'reach':        # lateral first, then down into the rings; the scissors pose is re-read until the last third
            v, vz = ease(u / .6), ease((u - .25) / .6)
            if u < .7:
                s.g = mul(O, s.T)
            T = (s.pre[0] + (s.g[0] - s.pre[0]) * np.array([v, v, vz]), Slerp([0, 1], R.concatenate([s.pre[1], s.g[1]]))(v))
            d = s.g[0] - W[0]; e = np.linalg.norm(d[:2]) + .06 * (s.g[1] * W[1].inv()).magnitude()
            if u >= 1 - 1e-9 and e > .005 and s.wait < 18:      # close only once the arm has really arrived (tips in the rings)
                s.wait += 1; s.k -= 1
            if u > .6:      # integral correction; downwards at most 4 mm (the tips may rest on the table)
                T = s.C.correct(T, W, .15); s.C.bi[2] = max(s.C.bi[2], -.004)
            return row(T, q['qo'] + (q['qg'] - q['qo']) * ease((u - .7) / .3)), n
        if n == 'close':
            return row(s.C.correct(s.g, W, 0.), q['qg'] + (q['qs'] - q['qg']) * ease(u)), n
        s.F.update(mul(inv(O), W), .25); s.O_, s.W_ = O, W
        if s.path is None:
            s.path = ViaPath([O] + s.way, end=1.)
        T = s.F.palm(s.path(u if n == 'carry' else 1.))
        if n == 'carry':
            e = np.linalg.norm(T[0] - W[0]) + .06 * (T[1] * W[1].inv()).magnitude(); still = s.pw is not None and np.linalg.norm(W[0] - s.pw) < .0015; s.pw = W[0].copy()
            if u >= 1 - 1e-9 and e > .02 and not still and s.wait2 < 25:      # start to cut once the arm has arrived (or stands at a limit)
                s.wait2 += 1; s.k -= 1
            s.last_q = q['qs'] + (q['qd'] - q['qs']) * ease((u - .35) / .5); return row(T, s.last_q), n
        return row(s.hold_pose(T), s.stroke(st, inv(s.F.rel), O, W)), n

    def hold_pose(s, T):
        """palm fixed while cutting (the scissors swing in the hand; the author's palm hardly follows)"""
        if s.cut is None:
            s.palm_cut = T if np.linalg.norm(T[0] - W[0]) < .03 else W      # out of reach: stay where the arm stands
        g = s.p['cut'].get('kz', 0.)
        if g and s.cut is not None:      # the scissors creep up the fingers with every stroke: draw the palm back along the ring axis
            e = float(np.clip(s.depth(s.O_, s.W_, s.cut['q']).mean() - s.p['cut'].get('z0', .025), -.01, .03))
            s.palm_cut = (s.palm_cut[0] + g * e * s.O_[1].apply([0, 0, 1.]), s.palm_cut[1])
        return s.palm_cut

    def depth(s, O, W, q):
        """depth of the thumb and index tips through the ring plane (m, along -z of F) from the measured scissors and the hand"""
        G = mul(inv(O), W); t = s.chain
        return np.array([-(G[0] + G[1].apply(t.tip(i, q)))[2] for i in (0, 1)])

    def shapes(s, O, W, z=None):
        """fingertip targets in the scissors frames -> hand shapes at the measured palm-in-scissors pose"""
        G = mul(inv(O), W); Gi = inv(G); c = s.p['cut']; out = []
        for k, h in (('open', .9), ('close', 0.)):
            t = {f: np.array(v, float) for f, v in TIPS[k].items()}
            if k == 'open':
                for f in ('thumb', 'index'):
                    t[f] = np.array(TIPS['close'][f]) + c['amp'] * (t[f] - np.array(TIPS['close'][f]))
            for f in t:
                t[f][2] += c['dz']
                if z is not None:          # the scissors have slid along the fingers: same strokes at the present depth
                    t[f][2] = -float(np.clip(z[0] if f == 'thumb' else z[1], .008, .07)) + (t[f][2] - TIPS[k][f][2] - c['dz'])
            if not c.get('middle', True):
                t.pop('middle')
            tg = {i: (lambda x: Gi[0] + Gi[1].apply(x))(t[f] if f == 'thumb' else m2f(t[f], h)) for i, f in enumerate(('thumb', 'index', 'middle')) if f in t}
            out.append(s.chain.solve(tg, s.q['qd']))
        return dict(zip(('open', 'close'), out))

    def stroke(s, st, _i, O, W):
        c = s.p['cut']
        if s.cut is None:
            s.cut = dict(sh=s.shapes(O, W), to='open', k=0, q0=np.asarray(s.last_q, float), q=np.asarray(s.last_q, float), x=0.)
        z = s.cut; op = z['to'] == 'open'; h = st['h']; ramp = c['ramp']
        ok = h >= .54 if op else h <= .18
        if (ok and z['k'] >= (0 if op else c['dwell'])) or (z['k'] >= ramp + c['stall'] and not ok):
            z.update(to='close' if op else 'open', k=0, q0=z['q'].copy(), x=0.); op = not op; ok = False
            if c.get('live') and (op or c['live'] > 1):
                z['sh'] = s.shapes(O, W, s.depth(O, W, z['q']))
        if z['k'] >= ramp and not ok:
            z['x'] = min(.3, z['x'] + .1)
        a, b = (z['sh']['close'], z['sh']['open']) if op else (z['sh']['open'], z['sh']['close'])
        g = a + ((1. if op else c.get('scl', 1.)) + z['x']) * (b - a); z['k'] += 1
        z['q'] = z['q0'] + min(1., z['k'] / ramp) * (g - z['q0'])
        return z['q']
