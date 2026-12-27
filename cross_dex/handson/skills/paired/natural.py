"""Naturalness of the fingers against the author's Wuji1 demos (reads recorded states only; no physics, never edits a recording).

Every hand has the same 20 joints (thumb cmc flexion, cmc abduction, mcp, ip; other fingers mcp flexion, abduction, pip, dip). canon() brings them to
the author's sign and zero, then each frame is compared with the author's frames of the SAME task, side, phase and finger.
Phases (from geometry, the same for every task): approach (no finger on an object) / close (touching, tool not moved yet) / hold / act (moving part
of the tool pushed) / release (after the last touch).
Items (value = degrees beyond the author's range, held for HOLD frames; per episode the worst finger):
  hyper    a joint (mcp, pip, dip; thumb mcp, ip) bent backwards, further than the author does; tag: which
  pipdip   (pip, dip) pair far from every pair of the author (distance to the nearest author frame): tag 'distal only', 'pip only'
  idle     finger without contact: 'sticks out' / 'over-curled' against the author's curl, or bent very differently from its neighbours ('unlike neighbours')
  spread   neighbouring fingers 'splayed' or 'crossed' (sideways gap of the tips), mm beyond the author
  pierce   finger-finger or finger-palm penetration, mm beyond the author
  overlap  absolute depth in mm (not relative to the author) of fingers in each other (palm: in the palm; Wuji1's palm is a plain box, thumbs sink into it): worst step, its finger pair, share of steps over
           1 mm; two-handed tasks also hand against hand and fingers against the arms (collide.py)
  limit    share of the episode in which some flexion joint sits within 1 deg of its limit (fraction, not degrees)
  push     command minus the joint reached one step later (blocked finger pushed on)
           (author commands of t45 are the measured joints themselves: the flag level is never below 10 deg)
  jump     largest one-step joint change, deg/step;   accel: largest change of it, deg/step^2
'fix' = above the level of FIX (chosen from pictures). A flag = the episode value is above the 99th percentile of the author's own episodes (each author episode is scored without itself). Flags only
pick episodes to look at (natural_view.py); the judgement is made from the pictures.

  build  natural.py author --task t50 [--side right] [--ids 9100:9200]              -> <NATURAL>/t50_right.pkl   (once; ~5 min on 8 cores)
  score  natural.py score --task t50 --hand sharpa [--side right] [--csv out.csv] <episode> [...]
         <episode>: states file e000003 (.npz) of a dataset, a raw dir (raw.npz + raw.json), a rollout dir (rollout.npz), or a dataset dir (all)
"""
import argparse
import csv
import importlib
import json
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from cross_dex.handson.skills.paired import collide as CO  # noqa: E402
from cross_dex.handson.skills.paired.hand import HAND, joint_names  # noqa: E402
from cross_dex.handson.skills.paired.sim import ArmHandSim  # noqa: E402

ROOT = Path(os.environ.get('HANDSON_DATA', '/workspace/datasets/handson'))
STATES = ROOT / 'physx_wuji1' / 'physx_wuji1_states'
NATURAL = Path(os.environ.get('NATURAL_DIR', ROOT / 'paired' / 'natural'))
FING = ('thumb', 'index', 'middle', 'ring', 'pinky')
PHASES = ('approach', 'close', 'hold', 'act', 'release')
ITEMS = ('hyper', 'pipdip', 'idle', 'spread', 'pierce', 'limit', 'push', 'jump', 'accel')
HOLD = 5                    # frames an oddity has to last (1/6 s)
TOUCH = .003                # m, finger counts as touching
DEG = 180 / np.pi
# 'has to be fixed' levels, set 12-25 on t50 by looking at 6 episodes per item from mild to severe next to the author (deg, deg, mm, mm, deg/step).
# 12-25 07:00: 'unlike neighbours' of the index counts only when it is also bent > 5 deg further back than the author's (pictures of 6 of 21 cases: straight
# index over the lever, three fingers closed = the author's trigger pose).
# pipdip, limit, push, accel are reported only: bent fingers the author does not use looked normal; a bad pair is a backward joint and counts in hyper.
OVERLAP_MM, OVERLAP_NOTE = 5., 3.   # 12-25 10:50 (user): largest absolute overlap of an executed posture that passes; above OVERLAP_NOTE it is only marked
#                                   (column over3). Plans still aim at 0 mm + 1 mm clearance.
FIX = dict(hyper=10., idle=60., spread=12., pierce=5., jump=50.)
# obj / others: name in the MuJoCo scene -> (kind, name suffix in the PhysX record, key in a rollout.npz); act: joint of the moving part, 'on' value
TASKS = dict(
    t37=dict(hands=2, cls='t37_paired.T37', ids=(5900, 6000), obj=('body', 'Brush', 'brush'), others=dict(bottle=('body', 'Bottle', 'bottle'))),
    t43=dict(cls='t43_paired.T43', ids=(12200, 12300), obj=('art', '', 'fixed'), others={}, act=('hinge', .05)),
    t45=dict(hands=2, cls='t45_paired.T45', ids=(5600, 5700), obj=('body', '/spoon', 'spoon'), others=dict(pot=('body', '/dutch_oven', 'pot')), table=.86),
    t47=dict(cls='t47_paired.T47', ids=(16800, 16900), obj=('art', '', 'arts'), others=dict(wood=('body', 'ycb05_wood_block', 'bodies')), act=('dof', .001)),
    t50=dict(cls='t50_paired.T50', ids=(9100, 9200), obj=('art', '', 'spray'), others=dict(plant=('body', 'plant/plant', 'plant')), act=('trigger', .02),
             scenery=('plant',)))            # scenery: not held, touching it is no contact


# ------------------------------------------------------------------ hands
def abd_sign(hand, side='right'):
    """factor that turns this hand's finger abduction into the author's (Wuji1 of the same side), and back. Checked by turning one joint at a time: the
    right Wuji1 turns towards the thumb for +, right Wuji2 / Sharpa away from it; all three left hands turn the same way (away for +)"""
    return -1. if side == 'right' and hand != 'wuji1' else 1.


class HandModel:
    """The task scene with this hand; frame() gives the contacts with objects and the finger points of one recorded frame"""

    def __init__(self, task, hand, side='right'):
        t = TASKS[task]
        mod, cls = t['cls'].split('.')
        m = importlib.import_module('cross_dex.handson.scripted.' + mod)
        xml = [f for f in sorted((m.DATA / 'mjcf').glob(f'rokae_{hand}_{side}_isaac_*.xml')) if 'scene' not in f.name][0]
        im = self.im = ArmHandSim(getattr(m, cls)(), hand, side=side, robot_xml=None if hand == 'wuji1' and side == 'right' and task != 't45' else str(xml))
        M = im.M
        self.hand, self.side, self.table = hand, side, t.get('table')
        self.lim = M.jnt_range[[M.joint(n).id for n in joint_names(hand, side)]]
        self.L = np.array([[M.body(f'{side}_finger{f}_link{k}').id for k in (1, 2, 3, 4)] for f in range(1, 6)])
        self.pad = np.array(HAND[hand]['pad'], float)
        fl = im.FB
        self.link = {b: int(M.body(b).name[-1]) for b in fl}
        rob = {b for b in range(M.nbody) if M.body(b).name.startswith(side + '_') or M.body(b).name.endswith('_' + side)}
        self.rob = rob
        self.skip = {b for b in range(M.nbody) if M.body(b).name in ('world', 'table') + t.get('scenery', ())} | {0}
        for g in range(M.ngeom):
            b = M.geom_bodyid[g]
            if (M.geom_contype[g] or M.geom_conaffinity[g]) and (b in fl or b == im.PALM):
                M.geom_contype[g], M.geom_conaffinity[g] = 5, 4                 # also fingers against each other (natural.py itself measures them with collide.py)
            if b not in rob:
                M.geom_margin[g] = TOUCH
        for b in range(M.nbody):            # broad phase works with values gathered per body at compile time
            k = range(M.body_geomadr[b], M.body_geomadr[b] + M.body_geomnum[b])
            if M.body_geomnum[b]:
                M.body_contype[b], M.body_conaffinity[b] = np.bitwise_or.reduce(M.geom_contype[k]), np.bitwise_or.reduce(M.geom_conaffinity[k])
                M.body_margin[b] = max(M.geom_margin[k])

    def pose(self, e, i):
        self.im.set(e['arm'][i], e['q'][i], e['obj'][i], {k: v[i] for k, v in e['others'].items()}, self.table if self.table else e['table'][i] if e.get('table') is not None else None,
                    trig=e['part'][i] / self.im.task.aux_scale if e.get('part') is not None and self.im.TQ is not None else 0.)

    def points(self):
        """(5, 5, 3): four link origins and the pad of every finger, palm frame"""
        D, P = self.im.D, self.im.PALM
        X = np.concatenate([D.xpos[self.L], np.array([D.xpos[b] + D.xmat[b].reshape(3, 3) @ p for b, p in zip(self.L[:, 3], self.pad)])[:, None]], 1)
        return (X - D.xpos[P]) @ D.xmat[P].reshape(3, 3)

    def frame(self, e, i):
        self.pose(e, i)
        M, D, im = self.im.M, self.im.D, self.im
        touch = np.zeros(5, bool)
        n = D.ncon
        for (a, b), d in zip(M.geom_bodyid[D.contact.geom[:n]], D.contact.dist[:n]):
            fa, fb = im.FB.get(a), im.FB.get(b)
            f, o = (fa, b) if fa is not None else (fb, a)
            if f is not None and o not in self.rob and o not in self.skip and d < TOUCH:
                touch[f - 1] = True
        return touch, self.points()


def thumb_dir(X):
    """direction of the thumb metacarpal (link 2 -> 3) in the palm frame as two angles (deg): (forward of the palm, towards the fingers)"""
    d = X[..., 0, 2, :] - X[..., 0, 1, :]
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    return np.stack([np.arcsin(np.clip(d[..., 0], -1, 1)), np.arctan2(d[..., 2], d[..., 1])], -1) * DEG


def canon(hand, q, X, side='right'):
    """(T,5,4) deg in the author's convention. The two thumb base joints have different axes and zeros in every hand: replaced by thumb_dir()"""
    C = q.reshape(-1, 5, 4) * DEG
    C[:, 1:, 1] *= abd_sign(hand, side)
    C[:, 0, :2] = thumb_dir(X)
    return C


# ------------------------------------------------------------------ recordings -> one format
def _hand_ix(names, hand, side):
    if names:
        return [names.index(f'joint{k}_{side}') for k in range(1, 8)], [names.index(n) for n in joint_names(hand, side)]
    return list(range(7)), [7 + 5 * k + f for f in range(5) for k in range(4)]     # Isaac order: joint k of all fingers after each other


def _both(q, root, hand, names=None):
    ix = {s: _hand_ix(names[s] if names else None, hand, s) for s in ('right', 'left')}
    return dict(arm={s: q[:, i, ix[s][0]] for i, s in enumerate(('right', 'left'))}, q={s: q[:, i, ix[s][1]] for i, s in enumerate(('right', 'left'))}, root=root)


_ROOT = {}


def author_root(task):
    """base poses of the two arms (the same in every episode of a task)"""
    if task not in _ROOT:
        _ROOT[task] = load_author(task, TASKS[task]['ids'][0])['both']['root']
    return _ROOT[task]


def _physx(z, m, task, hand, side, act):
    t = TASKS[task]
    s = m.get('robot_sides', ['right', 'left']).index(side)
    ia, ih = _hand_ix(m['robot_joint_names'][side], hand, side)
    q, rb = z['physx_robot_joint_position'][:, s], m['rigid_body_names']

    def get(r):
        if r[0] == 'art':
            return z['physx_task_articulation_root_state'][:, 0, :7]
        return z['physx_task_rigid_body_state'][:, [i for i, n in enumerate(rb) if n.endswith(r[1])][0], :7]
    tb = [i for i, n in enumerate(rb) if n.endswith('/table')]
    e = dict(arm=q[:, ia], q=q[:, ih], obj=get(t['obj']), others={k: get(v) for k, v in t['others'].items()}, cmd=act,
             table=z['physx_task_rigid_body_state'][:, tb[0], 2] if tb else None)
    if t.get('hands') == 2 and m.get('robot_sides', ['right', 'left']) == ['right', 'left']:
        e['both'] = _both(z['physx_robot_joint_position'], {x: z['physx_robot_root_state'][0, i, :7] for i, x in enumerate(('right', 'left'))}, hand, m['robot_joint_names'])
    if t.get('act') and z['physx_task_articulation_dof_position'].size:
        d = z['physx_task_articulation_dof_position'][:, 0, 0]
        e['on'], e['part'] = np.abs(d - d[0]) > t['act'][1], d
    return e


def _actions(p, side):
    if not Path(p).exists():
        return None
    if str(p).endswith('.npz'):
        A = np.load(p)['actions']
    else:
        import pyarrow.parquet as pq
        A = np.array(pq.read_table(p, columns=['action'])['action'].to_pylist())
    return A[:, 6:26] if side == 'right' else A[:, 32:52]


def load_author(task, ep, side='right'):
    sys.path.insert(0, str(Path(__file__).resolve().parents[5] / 'handson' / 'scripts' / 'physx_wuji1'))
    from states import read_episode
    m, z = read_episode(str(STATES), f'e{ep:06d}')
    w = ROOT / 'physx_wuji1'
    act = next((a for a in (_actions(p, side) for p in (w / f'lerobot_{task}/episode_{ep:06d}.parquet', w / f'eef52/e{ep:06d}.npz')) if a is not None), None)
    return dict(_physx(z, m, task, 'wuji1', side, act), name=f'author {ep}', hand='wuji1', side=side)


def load(task, hand, path, side='right'):
    p = Path(path)
    if p.is_dir() and (p / 'raw.npz').exists():
        z = np.load(p / 'raw.npz')
        a = z['command_hand'] if 'command_hand' in z else None
        e = _physx(z, json.loads((p / 'raw.json').read_text()), task, hand, side, None if a is None or a.ndim != 3 else a[:, 0 if side == 'right' else 1])
        name = p.name
    elif p.is_dir():
        z, t, s = np.load(p / 'rollout.npz', allow_pickle=True), TASKS[task], 0 if side == 'right' else 1
        ia, ih = _hand_ix(None, hand, side)
        q, T = z['q'], len(z['q'])
        assert q.ndim == 3, f'{p}: joints {q.shape}, need (T, 2, 27)'

        def get(r):
            v = z[r[2]]
            return v if v.ndim == 2 else v[:, [str(n).endswith(r[1]) for n in z['body_names' if r[0] == 'body' else 'art_names']].index(True)]
        e = dict(arm=q[:, s, ia], q=q[:, s, ih], obj=get(t['obj']), others={k: get(v) for k, v in t['others'].items()}, table=None,
                 cmd=z['action'][:, 6:26] if s == 0 else z['action'][:, 32:52])
        if t.get('hands') == 2:
            e['both'] = _both(q, author_root(task), hand)
        if t.get('act') and t['act'][0] in z.files:
            d = z[t['act'][0]].reshape(T, -1)[:, 0]
            e['on'], e['part'] = np.abs(d - d[0]) > t['act'][1], d
        name = f'{p.parent.name}/{p.name}'
    else:
        p = p.with_suffix('')
        m = json.loads(p.with_suffix('.json').read_text())
        e = _physx(np.load(p.with_suffix('.npz')), m, task, hand, side,
                   _actions(p.parent.parent / f"data/chunk-000/episode_{int(p.name[1:]):06d}.parquet", side))
        name = p.name
    return dict(e, name=name, hand=hand, side=side, path=str(path))


# ------------------------------------------------------------------ frame quantities
_HM, _BOTH = {}, {}


def measure(task, e):
    """frame quantities of one episode: C (T,5,4) canonical deg, touch, pen (mm), gap (T,3) sideways tip gaps mm, phase, push, dq"""
    k = (task, e['hand'], e['side'])
    if k not in _HM:
        _HM[k] = HandModel(*k)
    H = _HM[k]
    T = len(e['q'])
    R = [H.frame(e, i) for i in range(T)]
    touch, X = np.array([r[0] for r in R]), np.array([r[1] for r in R])
    over = np.maximum(-CO.hand_collision(e['hand'], e['side']).distance(e['q']), 0) * 1e3                 # (T,15) mm
    pen = np.array([over[:, [i for i, p in enumerate(CO.PAIRS) if f in p]].max(1) for f in range(5)]).T
    two = None
    if e.get('both'):
        b = e['both']
        if e['hand'] not in _BOTH:
            _BOTH[e['hand']] = CO.Both(e['hand'])
        two = [_BOTH[e['hand']].measure({s: b['arm'][s][i] for s in b['arm']}, {s: b['q'][s][i] for s in b['q']}, b['root']) for i in range(T)]
    q = e['q'] * DEG
    lat = X[:, 1:, 4, 1] * (1 if e['side'] == 'right' else -1)
    base = X[:, 1:, 0, 1] * (1 if e['side'] == 'right' else -1)
    s = np.sign(np.median(base[:, 0] - base[:, 3]))                 # index side positive
    gap = s * (lat[:, :-1] - lat[:, 1:]) * 1e3
    any_ = touch.any(1)
    t0, t1 = (int(np.argmax(any_)), T - int(np.argmax(any_[::-1]))) if any_.any() else (T, T)
    d = np.linalg.norm(e['obj'][:, :3] - e['obj'][0, :3], axis=1)
    ph = np.zeros(T, int)
    ph[t0:] = np.where(np.maximum.accumulate(d)[t0:] > .01, 2, 1)
    if 'on' in e:
        ph[(ph == 2) & e['on']] = 3
    ph[t1:] = 4
    push = np.zeros((T, 5, 4))
    if e.get('cmd') is not None:
        push[:-1] = np.abs(e['cmd'][:T - 1] * DEG - q[1:]).reshape(-1, 5, 4)
    dq = np.zeros((T, 5, 4)); dq[1:] = np.diff(q, axis=0).reshape(-1, 5, 4)
    lim = H.lim * DEG
    at = ((q < lim[:, 0] + 1) | (q > lim[:, 1] - 1)).reshape(T, 5, 4)[:, :, [0, 2, 3]].any(2)
    return dict(name=e['name'], hand=e['hand'], C=canon(e['hand'], e['q'], X, e['side']), touch=touch, pen=pen, gap=gap, phase=ph, push=push.max(2), dq=dq, limit=at, over=over, two=two)


def back(C):
    """(T,5,3) deg behind the straight pose: mcp (thumb: 0, its base has no straight pose), pip / thumb mcp, dip / ip"""
    b = np.maximum(-C[..., [0, 2, 3]], 0)
    b[..., 0, 0] = 0
    return b


def curl(C):
    """total bend of a finger; the thumb without its base (another joint layout in every hand)"""
    return C[..., 0] * [0, 1, 1, 1, 1] + C[..., 2] + C[..., 3]


def unlike(C):
    """|curl - mean curl of the neighbours| (T,5); the thumb has none"""
    c, u = curl(C), np.zeros(C.shape[:2])
    for f in range(1, 5):
        u[:, f] = np.abs(c[:, f] - np.mean([c[:, g] for g in (f - 1, f + 1) if 1 <= g <= 4], 0))
    return u


def held(v, n=HOLD):
    """(value, frame) of the largest level kept for n frames in a row"""
    if len(v) < n:
        return 0., 0
    w = np.lib.stride_tricks.sliding_window_view(v, n).min(1)
    k = int(w.argmax())
    return float(w[k]), k + n // 2


class Author:
    """frame ranges per phase and finger, author trees of (pip, dip), flags thresholds"""

    def __init__(self, ms):
        self.ms, P = ms, len(PHASES)
        cat = lambda f: np.concatenate([f(m) for m in ms])  # noqa: E731
        self.C, self.ph, self.touch = cat(lambda m: m['C']), cat(lambda m: m['phase']), cat(lambda m: m['touch'])
        self.ep = np.concatenate([np.full(len(m['C']), i) for i, m in enumerate(ms)])
        U, pen, gap, push = cat(lambda m: unlike(m['C'])), cat(lambda m: m['pen']), cat(lambda m: m['gap']), cat(lambda m: m['push'])
        cu = curl(self.C)
        self.r = {}
        for p in range(P):
            s = self.ph == p
            if s.sum() < 100:               # phase the author hardly has: compare with the whole episode
                s = np.ones(len(s), bool)
            q = lambda x, a: np.quantile(x, a, axis=0)  # noqa: E731
            free = [s & ~self.touch[:, f] if (s & ~self.touch[:, f]).sum() > 100 else s for f in range(5)]
            self.r[p] = dict(hyper=q(back(self.C[s]), .995), pen=q(pen[s], .995), gap=(q(gap[s], .005), q(gap[s], .995)), push=q(push[s], .995),
                             curl=np.array([(np.quantile(cu[g, f], .005), np.quantile(cu[g, f], .995)) for f, g in enumerate(free)]),
                             unlike=np.array([np.quantile(U[g, f], .995) for f, g in enumerate(free)]),
                             med=np.array([np.median(self.C[g, f], 0) for f, g in enumerate(free)]), mask=s)
        self.tree = {}
        self.thr = {}
        S = [self.score(m, i) for i, m in enumerate(ms)]
        self.own = {k: np.array([s[k]['v'] for s in S]) for k in ITEMS}
        self.thr = {k: max(float(np.quantile(v, .99)), dict(limit=.02, push=10.).get(k, 1e-3)) for k, v in self.own.items()}

    def near(self, p, f, x, skip=None):
        """distance (deg) of (pip, dip) pairs to the author's in this phase; skip: author episode left out"""
        k = (p, f, skip)
        if k not in self.tree:
            s = self.r[p]['mask'] & (self.ep != (-1 if skip is None else skip))
            t = cKDTree(self.C[s, f, 2:])
            if skip is not None:
                return t.query(x)[0]
            self.tree[k] = t
        return self.tree[k].query(x)[0]

    def score(self, m, skip=None):
        C, ph, T = m['C'], m['phase'], len(m['C'])
        cu, U = curl(C), unlike(C)
        z = {k: np.zeros((T, 5)) for k in ('hyper', 'pipdip', 'out', 'over', 'unlike', 'splay', 'cross', 'pierce', 'push')}
        for p in np.unique(ph):
            s, r = ph == p, self.r[p]
            z['hyper'][s] = (back(C[s]) - r['hyper']).max(2)
            z['pierce'][s] = m['pen'][s] - r['pen']
            z['push'][s] = m['push'][s] - r['push']
            z['splay'][s, 1:4], z['cross'][s, 1:4] = m['gap'][s] - r['gap'][1], r['gap'][0] - m['gap'][s]
            for f in range(5):
                z['pipdip'][s, f] = self.near(p, f, C[s, f, 2:], skip)
                fr = ~m['touch'][s, f]
                z['out'][s, f], z['over'][s, f] = fr * (r['curl'][f, 0] - cu[s, f]), fr * (cu[s, f] - r['curl'][f, 1])
                z['unlike'][s, f] = fr * (U[s, f] - r['unlike'][f])
                if f == 1:                                   # a straight index beside a closed fist is the author's own trigger pose: counts only when it is bent back
                    z['unlike'][s, f] *= z['hyper'][s, f] > 5
        out = {}

        def worst(k, tags):
            b = dict(v=0., frame=0, finger='', tag='')
            for n, tag in tags:
                for f in range(5):
                    v, i = held(z[n][:, f])
                    if v > b['v']:
                        b = dict(v=v, frame=i, finger=FING[f], tag=tag, phase=PHASES[ph[i]])
            out[k] = b
        worst('hyper', [('hyper', 'backwards')]); worst('pipdip', [('pipdip', 'pair')])
        worst('idle', [('out', 'sticks out'), ('over', 'over-curled'), ('unlike', 'unlike neighbours')])
        worst('spread', [('splay', 'splayed to next'), ('cross', 'crossed with next')]); worst('pierce', [('pierce', 'penetrates')]); worst('push', [('push', 'pushed on')])
        b = out['hyper']
        if b['v'] > 0:
            f, i = FING.index(b['finger']), b['frame']
            x = back(C[i])[f]; j = int((x - self.r[ph[i]]['hyper'][f]).argmax())
            b['tag'] = f"{('mcp', 'pip', 'dip')[j] if f else ('', 'mcp', 'ip')[j]} -{x[j]:.0f} deg"
        b = out['pipdip']
        if b['v'] > 0:
            f, i = FING.index(b['finger']), b['frame']
            d = C[i, f, 2:] - self.r[ph[i]]['med'][f][2:]
            b['tag'] = f"{'distal only' if C[i, f, 3] > C[i, f, 2] else 'pip only'} (pip {C[i, f, 2]:.0f} dip {C[i, f, 3]:.0f}; author median {C[i, f, 2] - d[0]:.0f} {C[i, f, 3] - d[1]:.0f})"
        L = m['limit'].mean(0); f = int(L.argmax())
        out['limit'] = dict(v=float(L[f]), frame=int(np.argmax(m['limit'][:, f])), finger=FING[f], tag='at limit', phase='')
        for k, a in (('jump', np.abs(m['dq'])), ('accel', np.abs(np.diff(m['dq'], axis=0, prepend=0 * m['dq'][:1])))):
            a = a.copy(); a[:2] = 0
            i, f, j = np.unravel_index(a.argmax(), a.shape)
            out[k] = dict(v=float(a[i, f, j]), frame=int(i), finger=FING[f], tag=f'joint {j + 1}', phase=PHASES[ph[i]])
        for k, a, b in (('overlap', 0, 10), ('palm', 10, 15)):
            ov = m['over'][:, a:b]
            i, j = np.unravel_index(ov.argmax(), ov.shape)
            out[k] = dict(v=float(ov.max()), frame=int(i), finger=CO.NAMES[a + j], tag=f"{100 * (ov.max(1) > 1).mean():.0f} % of steps > 1 mm", phase=PHASES[ph[i]], share=float((ov.max(1) > 1).mean()))
        for n, k in enumerate(('hands', 'arms')):
            if m['two']:
                d = np.array([-1e3 * x[n][0] for x in m['two']]); i = int(d.argmax())
                out[k] = dict(v=float(max(d[i], 0)), frame=i, finger=m['two'][i][n][1], tag='', phase='', share=float((d > 1).mean()))
        for k in ('overlap', 'palm', 'hands', 'arms'):
            if k in out:
                out[k].update(flag=False, fix=out[k]['v'] > OVERLAP_MM, times=out[k]['v'] / OVERLAP_MM)
        for k, b in out.items():
            if k not in ITEMS:
                continue
            b['flag'] = bool(self.thr) and b['v'] > self.thr[k]
            b['fix'] = k in FIX and b['v'] > FIX[k]
            b['times'] = b['v'] / self.thr[k] if self.thr else 0.        # how many times the flag level: sorts episodes
        return out


# ------------------------------------------------------------------ command line
def _job(a):
    kind, task, hand, side, p = a
    return measure(task, load_author(task, p, side) if kind == 'author' else load(task, hand, p, side))


def expand(paths):
    for p in paths:
        s = sorted(Path(p).glob('*_states/e*.npz')) if Path(p).is_dir() else []
        yield from [x.with_suffix('') for x in s] if s else [p]


def author(task, side='right'):
    return pickle.load(open(NATURAL / f'{task}_{side}.pkl', 'rb'))


def score_all(task, hand, paths, side='right', jobs=8):
    A, P = author(task, side), list(expand(paths))
    with mp.get_context('spawn').Pool(min(jobs, len(P))) as pool:
        for p, m in zip(P, pool.imap(_job, [('x', task, hand, side, str(p)) for p in P])):
            yield str(p), m, A.score(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('author', 'score'))
    ap.add_argument('--task', required=True, choices=TASKS)
    ap.add_argument('--hand', default='wuji1')
    ap.add_argument('--side', default='right')
    ap.add_argument('--ids')
    ap.add_argument('--csv')
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('episodes', nargs='*')
    a = ap.parse_intermixed_args()
    if a.cmd == 'author':
        ids = range(*(map(int, a.ids.split(':')) if a.ids else TASKS[a.task]['ids']))
        with mp.get_context('spawn').Pool(a.jobs) as pool:
            ms = pool.map(_job, [('author', a.task, 'wuji1', a.side, i) for i in ids], chunksize=4)
        A = Author(ms)
        NATURAL.mkdir(parents=True, exist_ok=True)
        pickle.dump(A, open(NATURAL / f'{a.task}_{a.side}.pkl', 'wb'))
        print(f'{len(ms)} author episodes, frames per phase', dict(zip(PHASES, np.bincount(A.ph, minlength=5))))
        S = [A.score(m, i) for i, m in enumerate(ms)]
        print('author episodes above the fix level', sum(any(s[k]['fix'] for k in FIX) for s in S), '(without overlap)', {k: sum(s[k]['fix'] for s in S) for k in FIX}, '| outside 99 % in any item', sum(any(s[k]['flag'] for k in ITEMS) for s in S))
        for k in ('overlap', 'palm', 'hands', 'arms'):
            v = [x[k]['v'] for x in S if k in x]
            if v:
                print(f'author {k} mm: median {np.median(v):.1f}, 99 % {np.quantile(v, .99):.1f}, largest {max(v):.1f}; episodes over 2 / 3 / 5 mm:', *[int((np.array(v) > y).sum()) for y in (2, 3, 5)])
        print('flag above', {k: round(v, 3) for k, v in A.thr.items()}, '\nauthor median', {k: round(float(np.median(v)), 3) for k, v in A.own.items()})
        return
    rows, n, over = [], {k: 0 for k in ITEMS}, dict(overlap=[], palm=[], hands=[], arms=[])
    for p, m, s in score_all(a.task, a.hand, a.episodes, a.side, a.jobs):
        fl = [k for k in ITEMS if s[k]['flag']]
        for k in ITEMS:
            n[k] += s[k]['flag']
        rows.append(dict(episode=m['name'], path=p, frames=len(m['C']), fix=' '.join(k for k in s if s[k]['fix']), over3=int(any(s[k]['v'] > OVERLAP_NOTE for k in ('overlap', 'palm', 'hands', 'arms') if k in s)), flags=' '.join(fl),
                         **{f'{k}{x}': (round(s[k]['v'], 3) if x == '' else s[k].get(x[1:], '')) for k in ITEMS for x in ('', '_frame', '_finger', '_phase', '_tag')}))
        for k in ('overlap', 'palm', 'hands', 'arms'):
            if k in s:
                rows[-1].update({f'{k}_mm': round(s[k]['v'], 2), f'{k}_pair': s[k]['finger'], f'{k}_step': s[k]['frame'], f'{k}_share': round(s[k]['share'], 3)})
                over[k].append(s[k]['v'])
        print(m['name'], len(m['C']), '|', ' '.join(f"{k} {s[k]['v']:.1f} mm {s[k]['finger']} f{s[k]['frame']} {s[k]['tag']};" for k in ('overlap', 'palm', 'hands', 'arms') if k in s), '|', 'FIX ' + rows[-1]['fix'] if rows[-1]['fix'] else 'ok', '|', '; '.join(f"{k} {s[k]['v']:.2f} f{s[k]['frame']} {s[k]['finger']} {s[k].get('phase', '')} {s[k]['tag']}" for k in fl), flush=True)
    for k, v in over.items():
        if v:
            print(f'{k} mm: median {np.median(v):.1f}, 99 % {np.quantile(v, .99):.1f}, largest {max(v):.1f}; episodes over 2 / 3 / 5 mm:', *[int((np.array(v) > x).sum()) for x in (2, 3, 5)])
    print('pass', sum(not r['fix'] for r in rows), '| of these marked for 3-5 mm overlap', sum(r['over3'] and not r['fix'] for r in rows), '| to collect again', sum(bool(r['fix']) for r in rows), 'of', len(rows))
    print('above a limit', sum(bool(r['fix']) for r in rows), 'of', len(rows), {k: sum(k in r['fix'].split() for r in rows) for k in (*FIX, 'overlap', 'palm', 'hands', 'arms')})
    print('outside author 99 %', sum(bool(r['flags']) for r in rows), 'of', len(rows), n)
    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    if __package__ is None:                     # pickled classes must live in the importable module, not in __main__
        from cross_dex.handson.skills.paired import natural
        natural.main()
    else:
        main()
