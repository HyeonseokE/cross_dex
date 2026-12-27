"""One grasp per hand for every layout: the hand's way onto the bottle (from C0 steps before the first touch to the lift) and the grasp itself, relative to
the bottle, are taken from one PhysX success in which the index works the trigger and three fingers hold (template); the layout's own recording gives the
turns on the table, the way of the bottle from the lift to the pull, and the pull time. Output: replay list for t50_skill.py (method replay, replay_track).
  python t50_canon.py --hand sharpa --template <run folder> --out <dir> --list <json> [--dq '{"13": .1}'] [index ...]"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[3])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import t50_lever as LV  # noqa: E402
from cross_dex.handson.skills.paired import natural as N, natural_fix as F  # noqa: E402
from cross_dex.handson.skills.paired.collide import hand_collision  # noqa: E402
from cross_dex.handson.scripted.t50_paired import hit  # noqa: E402

HAND = sys.argv[sys.argv.index('--hand') + 1] if '--hand' in sys.argv else 'sharpa'
DATA = Path(f'/workspace/datasets/handson/physx_{HAND}_t50_100_final')
BASE = '/workspace/experiments/black1/RSS2027/handson/scripted_collect/t50/natfix/w1base'      # wuji1 (trial): only the start pose of the robot; turns come from own successes (turn_src.json)
if HAND == 'wuji1':
    DATA = Path(BASE)
LAY = Path('/workspace/experiments/black1/RSS2027/handson/scripted_collect/t50/author/author_layouts_500.json')
TURN = LAY.parent.parent / 'natfix' / dict(sharpa='sharpa_0', wuji2='wuji2_i', wuji1='none')[HAND]
GOAL = '--goal' in sys.argv
BEND = dict(sharpa=(-1, 7, 2), wuji2=(1, 4, -1), wuji1=(1, 4, -1))      # turn of the bottle by the pull (deg, bottle axes)
VF, WF, HF = .018, .090, .20      # the author's free hand (97 %: .020 m, .096 rad, .23 rad per step)
PUSH = float(sys.argv[sys.argv.index('--push') + 1]) if '--push' in sys.argv else 1.5
SEG = float(sys.argv[sys.argv.index('--seg') + 1]) if '--seg' in sys.argv else 1.4
FAST = '--slow-turn' not in sys.argv
TSRC = None                     # recording whose turn on the table is taken over (new layouts only)
C0, VMAX, WMAX = 22, .016, .075          # steps of approach taken over; speed limits of added motion, m and rad per step


def T7(p):
    p = np.atleast_2d(p)
    m = np.tile(np.eye(4), (len(p), 1, 1))
    m[:, :3, :3], m[:, :3, 3] = R.from_quat(p[:, [4, 5, 6, 3]]).as_matrix(), p[:, :3]
    return m


def Tv(a):
    m = np.tile(np.eye(4), (len(a), 1, 1))
    m[:, :3, :3], m[:, :3, 3] = R.from_rotvec(a[:, 3:6]).as_matrix(), a[:, :3]
    return m


def vec(m):
    return np.concatenate([m[..., :3, 3], R.from_matrix(m[..., :3, :3]).as_rotvec()], -1)


def ease(n):
    u = np.arange(1, n + 1) / n
    return u * u * (3 - 2 * u)


def soft(n, e=.2):
    """0..1 at even speed, slow only over the first and last part e"""
    u = np.arange(1, n + 1) / n
    v = np.where(u < e, u * u / (2 * e), np.where(u > 1 - e, 1 - e - (1 - u) ** 2 / (2 * e), u - e / 2))
    return v / v[-1]


def blend(a, b, u):
    """pose from a to b at u (n,)"""
    m = np.tile(np.eye(4), (len(u), 1, 1))
    m[:, :3, 3] = a[:3, 3] + (b[:3, 3] - a[:3, 3]) * u[:, None]
    m[:, :3, :3] = Slerp([0, 1], R.from_matrix([a[:3, :3], b[:3, :3]]))(u).as_matrix()
    return m


def clean(q, hc, margin=.001, it=60):
    """command posture with fingers apart: smallest change that brings every pair to the margin"""
    q0, q = q.copy(), q.copy()
    for _ in range(it):
        c, g = hc.cost(q, margin)
        if c < 1e-3:
            break
        q = q - .25 * c * g / (g @ g + 1e-9) + .02 * (q0 - q)
    return q


def template(d):
    """rel: palm command in the frame of the bottle, hand commands, first touch, lift, and the index joints over the trigger angle during the pull"""
    d, _, sh = str(d).partition('@')                    # <run folder>@dx:dy:dz mm: the same grasp with the hand moved in the frame of the bottle
    if d.endswith('.npz'):                              # <natural_fix --to folder>/e000003.npz: the plan itself (contacts of another hand's recording), not yet run
        F_, act = np.load(d), np.load(Path(d).with_name(f'act_{int(Path(d).stem[1:]):03d}.npz'))
        z = np.load(str(F_['src']) + '.npz')
        e = N.load('t50', 'wuji2', str(F_['src']))
        m = N.measure('t50', e)
        n_ = len(act['action'])
        tc = T7(z['physx_tcp_state'][:n_, 0, :7]) @ F_['off'][np.minimum(np.arange(n_), len(F_['off']) - 1)]
        q_ = R.from_rotvec(act['action'][:, 3:6]).as_quat()[:, [3, 0, 1, 2]]
        z = dict(physx_task_articulation_root_state=z['physx_task_articulation_root_state'][:n_], physx_tcp_state=np.concatenate([tc[:, :3, 3], R.from_matrix(tc[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]], 1)[:, None],
                 command_tcp_pose=np.concatenate([act['action'][:, :3], q_], 1)[:, None])
        e = dict(e, q=e['q'][:n_], cmd=act['action'][:, 6:26], part=e['part'][:n_])
        m = dict(m, touch=m['touch'][:n_])
    else:
        z = np.load(Path(d) / 'raw.npz')
        e = N.load('t50', HAND, str(d))
        m = N.measure('t50', e)
    o = T7(z['physx_task_articulation_root_state'][:, 0, :7])
    n = len(e['q'])
    P, h = T7(z['command_tcp_pose'][:, 0]), e['cmd'].astype(float)
    free = np.flatnonzero(~m['touch'].any(1))
    lift = int(np.argmax(o[:, 2, 3] > o[0, 2, 3] + .008))
    t0 = int(free[free < lift].max()) + 1
    k = LV.pull_start(e['part'])
    # the arm lags its command while it moves: in the hold the measured palm is the honest grasp; before, the command
    M = T7(z['physx_tcp_state'][:, 0, :7])
    rel = np.linalg.inv(o[:n]) @ P[:n]
    hold = np.arange(lift + 2, k - 6) if k - lift > 14 else np.arange(max(t0, lift - 4), max(lift, k - 1) + 1)     # some pull right after the lift
    G = np.linalg.inv(o[hold]) @ M[hold]
    g = np.eye(4)
    g[:3, 3], g[:3, :3] = np.median(G[:, :3, 3], 0), R.from_matrix(G[:, :3, :3]).mean().as_matrix()
    if sh:
        m_ = np.eye(4)
        m_[:3, 3] = np.array([float(x) for x in sh.split(':')]) / 1e3
        rel, g = m_[None] @ rel, m_ @ g
    ix = {}
    if (f_ := Path(d + '.real.npy')).exists():          # palm in bottle as it really came out in PhysX (closing turns the bottle on the table): the index is solved for it
        ix = dict(ix=(m_ if sh else np.eye(4)) @ np.load(f_))
    return dict(**ix, rel=rel, hand=h, t0=t0, lift=lift, pull=k, grasp=g, hold=np.median(h[hold], 0), press=(e['part'][k + 1:], h[k:n - 1, 4:8]))


def index_front(C, H, G, theta, hover, q0, y0=.024):
    """index joints with which the whole fingertip lies in front of the lever and well over it, for the grasp G; (joints, (mm short in front, mm over the
    lever edge, mm along the lever), index of the fingertip point that leads)"""
    lo, hi = np.maximum(H.lim[4:8, 0], [-.17, -9, -.10, -.10]) + .02, H.lim[4:8, 1] - .02

    def f(q):
        h = torch.zeros(1, 20)
        h[0, 4:8] = torch.tensor(np.clip(q, lo, hi), dtype=torch.float32)
        with torch.no_grad():
            b = C(h)[0][0, 1, 3].numpy() @ G[:3, :3].T + G[:3, 3]
        n = int(b[:, 2].argmin())
        z, y, x = b[n, 2], b[n, 1], b[:, 0].max()
        e = np.array([z - (LV.front(np.clip(y, .006, .045), theta)[2] + hover), min(0, x - .009), .15 * (y - y0)])
        return 1e6 * e @ e + 2 * ((np.clip(q, lo, hi) - q0) ** 2).sum() + 1e3 * ((q - np.clip(q, lo, hi)) ** 2).sum(), (e[0], x, y), n
    R_ = min((minimize(lambda q: f(q)[0], x, method='Nelder-Mead', options=dict(maxiter=500, xatol=1e-3, fatol=1e-2)) for x in (q0, [.1, 0, .1, .2], [.3, .1, .3, .4])), key=lambda v: v.fun)
    _c, e, n = f(R_.x)
    return np.clip(R_.x, lo, hi), 1e3 * np.array(e), n


def front_index(T, C, H):
    """template with the index waiting in front of the lever and its postures over the trigger angle"""
    q, e, n = index_front(C, H, T.get('ix', T['grasp']), 0., LV.HOVER, T['hold'][4:8])
    th, Q = np.array([0., .1, .2, .3, .4, .5]), []
    x = q
    for a in th:
        x, _e, m = index_front(C, H, T.get('ix', T['grasp']), a, -.001, x)
        Q.append(x)
        n = m if a == .2 else n
    T.update(wait=q, press=(th, np.array(Q)), miss=e, point=n)
    return T


def aim_margin(w, plant, bend):
    """author's bottle pose at the pull turned as little as possible so that the water still lands when the pull turns the bottle by bend (deg, bottle axes)
    and some degrees either way; the author's own pose is often at the edge of the plant"""
    q = R.from_matrix(w[:3, :3])
    P = [R.from_rotvec(np.radians(np.array(bend) * f + e)) for f in (.5, 1.) for e in ([0, 0, 0], [7, 0, 0], [-7, 0, 0], [0, 7, 0], [0, -7, 0])]

    def score(c):
        n = q * c
        return np.mean([hit(np.r_[w[:3, 3], (n * x).as_quat()[[3, 0, 1, 2]]], plant) for x in P])
    best = (score(R.identity()), 0., R.identity())
    for a in (3, 6, 9, 12, 15, 20):
        if best[0] > .97:
            break
        for h in np.arange(0, 2 * np.pi, np.pi / 6):
            c = R.from_rotvec(np.radians(a) * np.array([np.cos(h), np.sin(h), 0]))
            v = score(c)
            if v > best[0] + .03:
                best = (v, a, c)
    m = w.copy()
    m[:3, :3] = (q * best[2]).as_matrix()
    return m, best[:2]


def goal_pose(d):
    """(bottle pose to pull at, its frame in the demo) from the author's episode of the layout"""
    pl = d['others']['plant'][0][:3]
    W_ = [t for t in range(len(d['part'])) if d['part'][t] > .3] or [len(d['part']) - 1]
    ka = max(W_, key=lambda t: (hit(d['obj'][t], pl) > .6, -t))                 # first frame with the trigger in and the water on the plant
    return aim_margin(T7(d['obj'][ka])[0], pl, BEND[HAND])[0], ka


def from_author(ep, rest=None):
    """a layout without a recording of this hand: start of the robot from another recording (always the same), bottle at rest until the lift, then the
    author's own way of the bottle from the last lift to the pull; the difference of the resting poses (the author may have pushed the bottle) fades out"""
    z = np.load(DATA / f'physx_{HAND}_states/e000000.npz')
    a0 = np.array(pq.read_table(DATA / 'data/chunk-000/episode_000000.parquet', columns=['action'])['action'].to_pylist()[:1], float)
    d = N.load_author('t50', ep)
    w, ka = goal_pose(d)
    o = T7(d['obj'])
    first = o[0] if rest is None else rest
    k = min(LV.pull_start(d['part']), ka)
    lift = int(np.flatnonzero(o[:k, 2, 3] <= o[0, 2, 3] + .010).max()) if (o[:k, 2, 3] <= o[0, 2, 3] + .010).any() else 0
    n = max(28, k - lift)                                                       # not faster than 28 steps from the table to the pull
    x = np.linspace(lift, k, n)
    q = Slerp(np.arange(len(o)), R.from_matrix(o[:, :3, :3]))(x).as_matrix()
    c = np.array([np.interp(x, np.arange(len(o)), o[:, b, 3]) for b in range(3)]).T
    u = np.clip(np.linspace(0, 1, n) / .8, 0, 1)
    u = u * u * (3 - 2 * u)
    out = []
    A0, A1 = (first[:3, :3] @ q[0].T, first[:3, 3] - c[0]), (w[:3, :3] @ q[-1].T, w[:3, 3] - c[-1])
    for t in range(n):
        m = np.eye(4)
        m[:3, :3] = R.from_rotvec(R.from_matrix(A0[0]).as_rotvec() * (1 - u[t])).as_matrix() @ R.from_rotvec(R.from_matrix(A1[0]).as_rotvec() * u[t]).as_matrix() @ q[t]
        m[:3, 3] = c[t] + A0[1] * (1 - u[t]) + A1[1] * u[t]
        out.append(m)
    o = np.concatenate([first[None], np.array(out), np.repeat(np.array(out)[-1:], 14, 0)])
    th = np.r_[0., np.zeros(n - 1), np.interp(np.arange(15), [0, 7], [.06, .45])]
    P0 = z['physx_tcp_state'][0, 0, :7]
    a = np.repeat(a0, len(o), 0)
    a[:, :6] = vec(T7(P0))[0]
    return dict(reference_wuji1_episode=ep), z, a, o, th


def native(i):
    """recording of layout 0-99 with the natural finger commands of its turns"""
    if HAND == 'wuji1':                                                          # a run of our own that turned the bottle
        d = json.load(open(DATA / 'turn_src.json'))[str(i)]
        z = np.load(d + '/raw.npz')
        c, h = z['command_tcp_pose'][:, 0], z['command_hand'][:, 0]
        a = np.concatenate([c[:, :3], R.from_quat(c[:, [4, 5, 6, 3]]).as_rotvec(), h, np.zeros((len(c), 26))], 1)
        m = N.measure('t50', N.load('t50', HAND, d))
        n = min(len(a), len(m['touch']))
        return None, z, a[:n], T7(z['physx_task_articulation_root_state'][:n, 0, :7]), z['physx_task_articulation_dof_position'][:n, 0, 0], m['touch'][:n].any(1)
    j = next(x for x in map(json.loads, open(DATA / 'source_manifest.jsonl')) if x['episode_index'] == i)
    z = np.load(DATA / f'physx_{HAND}_states/e{i:06d}.npz')
    a = np.array(pq.read_table(DATA / j['data_path'], columns=['action'])['action'].to_pylist(), float)
    f = Path(TURN) / f'e{i:06d}.npz'
    f = Path(TURN).with_name(f'{HAND}_t') / f.name if (Path(TURN).with_name(f'{HAND}_t') / f.name).exists() else f
    if f.exists():
        a[:, 6:26] = np.load(f)['hand']
    m = N.measure('t50', N.load('t50', HAND, str(DATA / f'physx_{HAND}_states/e{i:06d}')))
    return j, z, a, T7(z['physx_task_articulation_root_state'][:, 0, :7]), z['physx_task_articulation_dof_position'][:, 0, 0], m['touch'].any(1)


def shorten(P, h, o, touch, keep):
    """time of a turn: ways of the free hand run along the same path at the author's speed (VF m, WF rad, fingers HF rad per step), slow at both ends; standing
    still with the hand on the bottle (palm, fingers and bottle at rest) lasts 2 steps at most; pushing runs PUSH times faster. -> frame positions"""
    n = len(P)
    ang = lambda M: np.array([(R.from_matrix(a[:3, :3]).inv() * R.from_matrix(b[:3, :3])).magnitude() for a, b in zip(M[:-1], M[1:])])
    dp, dw = np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1), ang(P)
    dh = np.abs(np.diff(h, axis=0)).max(1)
    db = np.linalg.norm(np.diff(o[:, :3, 3], axis=0), axis=1) + .05 * ang(o)
    x, t, still = [], 0, 0
    while t < n:
        if not touch[t]:
            e = t
            while e < n and not touch[e]:
                e += 1
            c = np.r_[0, np.cumsum(np.maximum.reduce([dp / VF, dw / WF, dh / HF])[t:e - 1])]
            m = int(np.ceil(1.25 * c[-1])) + 2
            x += list(t + np.interp(soft(m) * c[-1], c + 1e-9 * np.arange(len(c)), np.arange(e - t))) if m < e - t else list(range(t, e))
            t, still = e, 0
            continue
        e = t
        while e < n and touch[e]:
            e += 1
        if PUSH > 1 and e - t > 8:                                               # one push
            x += list(np.linspace(t, e - 1, int(np.ceil((e - t) / PUSH))))
            t, still = e, 0
            continue
        q = t > 0 and dp[t - 1] < 5e-4 and dw[t - 1] < .003 and dh[t - 1] < .005 and db[t - 1] < 3e-4
        still = still + 1 if q else 0
        if still <= 2:
            x.append(t)
        t += 1
    return np.array(x, float)


def with_turn(ep, src, one=False):
    """new layout with the turn on the table of recording src, moved with the bottle (heading and place on the table), then the author's way of the bottle"""
    _j, z, a, o, th, touch = native(src)
    lift = LV.pull_start(th)
    while lift > 0 and o[lift, 2, 3] > o[0, 2, 3] + .010:
        lift -= 1
    free = np.flatnonzero(~touch)
    g0, t1 = int(free[free < lift].max()) + 1, int(np.flatnonzero(touch).min())
    if one:                                                                       # only the first push; the hand leaves as it did there and grasps
        e = np.flatnonzero(np.diff(np.r_[0, touch[:g0].astype(int), 0]))
        st = [x for x, y in zip(e[::2], e[1::2]) if y - x > 8]
        if len(st) < 2:
            raise ValueError('one push only already')
        g0 = int(st[1])
    n0 = T7(N.load_author('t50', ep)['obj'])[0]
    v0, v1 = o[0, :3, 2], n0[:3, 2]                                               # heading: z axis of the lying bottle
    D = np.eye(4)
    D[:3, :3] = R.from_euler('z', np.arctan2(v1[1], v1[0]) - np.arctan2(v0[1], v0[0])).as_matrix()
    D[:3, 3] = n0[:3, 3] - D[:3, :3] @ o[0, :3, 3]
    D[2, 3] = n0[2, 3] - o[0, 2, 3]
    tilt = np.degrees((R.from_matrix(D[:3, :3] @ o[0, :3, :3]).inv() * R.from_matrix(n0[:3, :3])).magnitude())
    if tilt > 8:                                                                  # lies on another side
        raise ValueError(f'bottle lies {tilt:.0f} deg otherwise')
    P = Tv(a)[:g0]
    u = np.r_[ease(max(t1, 1)), np.ones(g0)][:g0]
    P = np.array([blend(p, D @ p, u[t:t + 1])[0] for t, p in enumerate(P)])
    ot, h, tt = D[None] @ o[:g0], a[:g0, 6:26], touch[:g0]
    if FAST:
        x, k = shorten(P, h, ot, tt, t1), np.arange(g0)

        def res(M):
            m = np.repeat(np.eye(4)[None], len(x), 0)
            m[:, :3, :3] = Slerp(k, R.from_matrix(M[:, :3, :3]))(x).as_matrix()
            m[:, :3, 3] = np.array([np.interp(x, k, M[:, b, 3]) for b in range(3)]).T
            return m
        P, ot, h, tt = res(P), res(ot), np.array([np.interp(x, k, h[:, b]) for b in range(20)]).T, tt[np.floor(x).astype(int)]
    g1 = len(P)
    _r, z, a2, oc, tc = from_author(ep, D @ o[g0])
    a2[:, 6:26] = a[g0, 6:26]
    a1 = np.repeat(a2[:1], g1, 0)
    a1[:, :6], a1[:, 6:26] = vec(P), h
    t = np.r_[tt, np.ones(len(oc), bool)]
    return dict(reference_wuji1_episode=ep), z, np.concatenate([a1, a2]), np.concatenate([ot, oc]), np.r_[np.zeros(g1), tc], g1 + 1, t


def travel(P0, h0, P1, h1, up=.11):
    """free hand from pose to pose over the bottle: up first, across, down; the author's speed"""
    d = np.linalg.norm(P1[:3, 3] - P0[:3, 3])
    w = (R.from_matrix(P0[:3, :3]).inv() * R.from_matrix(P1[:3, :3])).magnitude()
    n = int(np.ceil(1.25 * max((d + 2 * up) / VF, w / WF, np.abs(h1 - h0).max() / HF))) + 2
    u = soft(n)
    f = lambda x: x * x * (3 - 2 * x)
    a = f(np.clip((u - .15) / .7, 0, 1))
    out = np.array([blend(P0, P1, a[t:t + 1])[0] for t in range(n)])
    out[:, 2, 3] += up * f(np.clip(np.minimum(u, 1 - u) / .3, 0, 1))
    return out, h0 + (h1 - h0) * a[:, None]


def with_pushes(ep, names, T):
    """new layout whose bottle is turned by one or more pushes of our own runs (w1base/push.json: name -> run, first and last frame of the touch), each moved to where
    the bottle lies by then; the hand goes over the bottle from one push to the next and to the grasp of the template"""
    lib = json.load(open(DATA / 'push.json'))
    _r, z, _a, _o, _t = from_author(ep)
    P0 = T7(z['physx_tcp_state'][0, 0, :7])[0]
    rest = T7(N.load_author('t50', ep)['obj'])[0]
    P, h, o, tt = [P0[None]], [z['physx_robot_joint_position'][0, 0][N._hand_ix(None, HAND, 'right')[1]][None]], [rest[None]], [np.zeros(1, bool)]
    for k, name in enumerate(names):
        e = lib[name]
        x = np.load(e['dir'] + '/rollout.npz')
        ox, ax = T7(x['spray']), x['action'].astype(float)
        a, b = e['a'], e['b']
        a0, b1 = max(a - 8, 0) if k else 0, min(b + e.get('after', 8), len(ox) - 1)
        v0, v1 = ox[max(a - 1, 0), :3, 2], rest[:3, 2]
        D = np.eye(4)
        D[:3, :3] = R.from_euler('z', np.arctan2(v1[1], v1[0]) - np.arctan2(v0[1], v0[0])).as_matrix()
        D[:3, 3] = rest[:3, 3] - D[:3, :3] @ ox[max(a - 1, 0), :3, 3]
        D[2, 3] = 0
        Q, hq = D[None] @ Tv(ax[a0:b1]), ax[a0:b1, 6:26]
        if e.get('margin'):                                                      # fingers further apart while they push (contact forces press them together)
            hq = np.array([clean(q, hand_collision(HAND), e['margin'], 150) for q in hq])
        L_ = (N._HM.get(('t50', HAND, 'right')) or N.HandModel('t50', HAND, 'right')).lim
        hq = np.clip(hq, L_[:, 0] + .01, L_[:, 1] - .01)
        if e.get('thumb'):                                                       # rad: largest flexion of the thumb's base around the first touch (more presses it into the palm)
            c = np.interp(np.arange(a0, b1), [a - 6, a - 1, a + 8, a + 14], [2, e['thumb'], e['thumb'], 2])
            hq[:, 0] = np.minimum(hq[:, 0], c)
        if e.get('deeper'):                                                      # m further along the way the palm goes while it pushes
            c = np.arange(a0, b1)
            v = Q[min(b - 1, b1 - 1) - a0, :3, 3] - Q[a - a0, :3, 3]
            v = np.array([v[0], v[1], 0]) / (np.linalg.norm(v[:2]) + 1e-9)
            Q[:, :3, 3] += v * (e['deeper'] * np.interp(c, [a - 4, (a + b) // 2, b, b + 6], [0, 1, 1, 0]))[:, None]
        if k == 0:                                                               # the run started from the same pose of the robot
            u = np.r_[ease(max(a, 1)), np.ones(len(Q))][:len(Q)]
            Q = np.array([blend(np.linalg.inv(D) @ q, q, u[t:t + 1])[0] for t, q in enumerate(Q)])
        else:
            w, hw = travel(P[-1][-1], h[-1][-1], Q[0], hq[0], .08)
            P.append(w); h.append(hw); o.append(np.repeat(rest[None], len(w), 0)); tt.append(np.zeros(len(w), bool))
        fr = np.arange(a0, b1)
        if PUSH > 1 and len(names) > 1 and e.get('fast'):                                          # several pushes: the pushing itself PUSH times faster, as with the other hands
            fr = np.r_[np.arange(a0, a), np.linspace(a, b - 1, int(np.ceil((b - a) / PUSH))).round().astype(int), np.arange(b, b1)]
        Q, hq = Q[fr - a0], hq[fr - a0]
        P.append(Q); h.append(hq); tt.append((fr >= a) & (fr < b))
        oo = D[None] @ ox[fr]
        end = D @ ox[min(max(b + 3, b1), len(ox) - 1)]
        m = rest.copy(); m[:3, :3] = R.from_euler('z', np.arctan2(end[1, 2], end[0, 2]) - np.arctan2(rest[1, 2], rest[0, 2])).as_matrix() @ rest[:3, :3]; m[:2, 3] = end[:2, 3]
        oo[tt[-1].cumsum() == 0] = rest
        oo[fr >= b] = m
        o.append(oo); rest = m
    A = rest @ T['rel'][T['t0'] - C0]
    w, hw = travel(P[-1][-1], h[-1][-1], A, T['hand'][T['t0'] - C0])
    n = len(w) + C0
    P.append(np.concatenate([w, np.repeat(A[None], C0, 0)])); h.append(np.concatenate([hw, np.repeat(hw[-1:], C0, 0)])); o.append(np.repeat(rest[None], n, 0)); tt.append(np.zeros(n, bool))
    P, h, ot, tt = map(np.concatenate, (P, h, o, tt))
    _r, z, a2, oc, tc = from_author(ep, rest)
    g1 = len(P)
    a1 = np.repeat(a2[:1], g1, 0)
    a1[:, :6], a1[:, 6:26] = vec(P), h
    a2[:, 6:26] = h[-1]
    return dict(reference_wuji1_episode=ep), z, np.concatenate([a1, a2]), np.concatenate([ot, oc]), np.r_[np.zeros(g1), tc], g1 + 1, np.r_[tt, np.ones(len(oc), bool)]


def compose(i, T, hc, dq):
    if i >= 1000:
        if TSRC is None:
            j, z, a, o, th = from_author(i)
            lift, touch = 1, np.arange(len(o)) > 0
        else:
            j, z, a, o, th, lift, touch = with_pushes(i, TSRC, T) if isinstance(TSRC, list) else with_turn(i, *TSRC)
        oo = np.concatenate([o[:, :3, 3], R.from_matrix(o[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]], 1)
    else:
        j = next(x for x in map(json.loads, open(DATA / 'source_manifest.jsonl')) if x['episode_index'] == i)
        z = np.load(DATA / f'physx_{HAND}_states/e{i:06d}.npz')
        a = np.array(pq.read_table(DATA / j['data_path'], columns=['action'])['action'].to_pylist(), float)
        f = Path(TURN) / f'e{i:06d}.npz'
        f = Path(TURN).with_name(f'{HAND}_t') / f.name if (Path(TURN).with_name(f'{HAND}_t') / f.name).exists() else f
        if f.exists():                                                          # natural finger commands of the turns on the table (natural_fix.py)
            a[:, 6:26] = np.load(f)['hand']
        oo = z['physx_task_articulation_root_state'][:, 0, :7]
        o, th = T7(oo), z['physx_task_articulation_dof_position'][:, 0, 0]
        m = N.measure('t50', N.load('t50', HAND, str(DATA / f'physx_{HAND}_states/e{i:06d}')))
        if GOAL:                        # carry ends in the author's pose of the bottle at the pull (same layout): drawn over from the lift on
            d = N.load_author('t50', j['reference_wuji1_episode'])
            k, pl = LV.pull_start(th), d['others']['plant'][0][:3]
            W_ = [t for t in range(len(d['part'])) if d['part'][t] > .3] or [len(d['part']) - 1]
            ka = max(W_, key=lambda t: (hit(d['obj'][t], pl) > .6, -t))             # first frame with the trigger in and the water on the plant
            l0 = int(np.flatnonzero(o[:k, 2, 3] <= o[0, 2, 3] + .010).max()) + 1
            w, _m = aim_margin(T7(d['obj'][ka])[0], pl, BEND[HAND])
            u = np.interp(np.arange(len(o)), [l0 + 2, max(l0 + 3, k - 12)], [0., 1.])
            u = u * u * (3 - 2 * u)
            for t in range(l0, len(o)):
                e = np.eye(4)
                e[:3, :3], e[:3, 3] = w[:3, :3] @ o[k, :3, :3].T, w[:3, 3] - o[k, :3, 3]
                x = o[t].copy()
                x[:3, 3] += u[t] * e[:3, 3]
                x[:3, :3] = R.from_rotvec(R.from_matrix(e[:3, :3]).as_rotvec() * u[t]).as_matrix() @ x[:3, :3]
                o[t] = x
            oo = np.concatenate([o[:, :3, 3], R.from_matrix(o[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]], 1)
        lift = LV.pull_start(th)
        while lift > 0 and o[lift, 2, 3] > o[0, 2, 3] + .010:
            lift -= 1
        touch = m['touch'].any(1)
    free = np.flatnonzero(~touch)
    g0 = int(free[free < lift].max()) + 1 if (free < lift).any() else 0     # first touch of the final grasp
    s = g0 - 1
    while s > 0 and not touch[s - 1]:                            # start of the last free way (the reset, or the hand off the bottle after a turn)
        s -= 1
    s = max(s, 0)
    rest, P = o[g0], Tv(a)
    A = rest @ T['rel'][T['t0'] - C0]
    # free way: the recorded one, drawn over to the template's start of the approach
    way = P[s:max(g0 - C0, s + 1)]
    n0 = len(way)
    d = np.linalg.norm(way[-1][:3, 3] - A[:3, 3]); w = (R.from_matrix(way[-1][:3, :3]).inv() * R.from_matrix(A[:3, :3])).magnitude()
    need = int(np.ceil(1.5 * max(d / VMAX, w / WMAX))) if TSRC is None or not FAST else int(np.ceil(1.25 * max(d / VF, w / WF)))
    way = np.concatenate([way, np.repeat(way[-1:], max(0, need - n0), 0)])
    u = ease(len(way))
    corr = blend(np.eye(4), A @ np.linalg.inv(way[-1]), u)
    way = np.array([c @ p for c, p in zip(corr, way)])
    h0 = a[s, 6:26]
    hw = h0 + (T['hand'][T['t0'] - C0] - h0) * u[:, None]
    seg = np.arange(T['t0'] - C0, T['lift'])
    if TSRC is not None and SEG > 1:                                              # closing on the bottle a little faster after a turn
        seg = np.linspace(seg[0], seg[-1], int(np.ceil(len(seg) / SEG))).round().astype(int)
    on = rest[None] @ T['rel'][seg]
    k = LV.pull_start(th)
    car = np.arange(lift, len(a))
    nx = np.minimum(car + 1, len(o) - 1)
    # carry: grasp pose of the template on the recorded way of the bottle; the last approach command runs into it
    cp = o[nx] @ T.get('ix', T['grasp'])[None]          # as it really lies in the hand, if known: the hand turns it back to its way during the first half of the carry
    nb = 14 if 'ix' in T else 6
    b = ease(nb)
    for x in range(min(nb, len(cp))):
        cp[x] = blend(on[-1], cp[x], b[x:x + 1])[0]
    b = ease(6)
    hc_ = np.repeat(T['hold'][None], len(car), 0)
    for x in range(min(6, len(cp))):
        hc_[x] = T['hand'][T['lift'] - 1] + (T['hold'] - T['hand'][T['lift'] - 1]) * b[x]
    pt, pq_ = T['press']
    for x, t in enumerate(car):
        if t >= k:
            hc_[x, 4:8] = pq_[int(np.argmin(np.abs(pt - min(th[min(t + 1, len(th) - 1)], .45))))]
    if 'wait' in T:
        hc_[:, 4:8] = [T['wait'] if t < k else [np.interp(min(th[min(t + 1, len(th) - 1)], .45), pt, pq_[:, c]) for c in range(4)] for t in car]
    p = np.concatenate([P[:s], way, on, cp])
    h = np.concatenate([a[:s, 6:26], hw, T['hand'][seg], hc_])
    for q, v in dq.items():
        h[len(p) - len(cp) - len(seg) // 2:, int(q)] += v
    if 'wait' in T:                                 # the index goes to its waiting place while the hand comes near
        a_ = s + len(way)
        v = np.r_[ease(12), np.ones(len(seg))][:len(seg), None]
        h[a_:a_ + len(seg), 4:8] = h[a_ - 1, 4:8] + v * (T['wait'] - h[a_ - 1, 4:8])
    h = np.array([clean(q, hc) if hc.distance(q).min() < .001 else q for q in h])
    act = np.repeat(a[:1], len(p), 0)
    act[:, :6], act[:, 6:26] = vec(p), h
    rec_o = np.concatenate([oo[:s + 1], np.repeat(oo[g0:g0 + 1], len(way) + len(seg) - 1, 0), oo[lift:len(o)]])[:len(p) + 1]
    rec_t = np.concatenate([th[:s + 1], np.zeros(len(way) + len(seg) - 1), np.where(np.arange(lift, len(o)) < k, np.minimum(th[lift:], .02), th[lift:])])[:len(p) + 1]
    return j, z, act, rec_o, rec_t


_W = {}


def turn_of(c):
    """'T20z~95/1' -> (95, False): turn of recording 95; '~95s' -> only its first push"""
    if not c or '~' not in c:
        return None
    x = c.split('~')[1].split('/')[0]
    return x.split('+') if not x[0].isdigit() else (int(x.rstrip('s')), x.endswith('s'))              # 'p1+p2': own pushes


def one(x):
    """one layout: writes its command file, returns its list row and a line of text"""
    global GOAL, TSRC
    i, tpl, out, dq, goal, cand = x
    GOAL, TSRC = goal, turn_of(cand)
    if _W.get('tpl') != tpl:
        _W['T'], _W['tpl'] = template(tpl), tpl
        _W['H'] = N._HM.setdefault(('t50', HAND, 'right'), None) or N._HM.__setitem__(('t50', HAND, 'right'), N.HandModel('t50', HAND, 'right')) or N._HM['t50', HAND, 'right']
        _W['C'], _W['hc'] = F.Chain(_W['H'], 200), hand_collision(HAND)
        if '--front' in sys.argv:
            front_index(_W['T'], _W['C'], _W['H'])
        _W['L'] = {r['episode']: r for r in json.load(open(LAY))}
    T, H, C, hc = _W['T'], _W['H'], _W['C'], _W['hc']
    j, z, act, o, th = compose(i, T, hc, dq)
    k = min(LV.pull_start(th) + 3, len(act) - 1)
    with torch.no_grad():
        X = C(torch.tensor(act[k:k + 1, 6:26], dtype=torch.float32))[0][0, 1, 3].numpy()        # fingertip of the index, palm frame
    g_ = T.get('ix', T['grasp'])
    b = X @ g_[:3, :3].T + g_[:3, 3]
    n = T.get('point', int(b[:, 2].argmin()))
    S = C.steps[1]
    f = Path(out) / f'act_{i:03d}.npz'
    np.savez_compressed(f, action=act, obj=o, trig=th, ix_finger=1, ix_wide=float(np.clip(.008 - b[:, 0].max(), -.002, .010)), ix_p=np.repeat(b[n:n + 1], len(act), 0), ix_local=C.pts[1, 3, n].numpy(),
                        ix_pos=np.array([s[0].numpy() for s in S]), ix_rot=np.array([s[1].numpy() for s in S]), ix_joint=np.array([s[2][0] if s[2] else -1 for s in S]),
                        ix_axis=np.array([s[2][1].numpy() if s[2] else np.zeros(3) for s in S]), ix_lo=H.lim[4:8, 0], ix_hi=H.lim[4:8, 1])
    row = dict(_W['L'][f"e{j['reference_wuji1_episode']:06d}"], actions=str(f), index=i, cand=cand, robot_q=z['physx_robot_joint_position'][0].tolist(), robot_qd=z['physx_robot_joint_velocity'][0].tolist())
    v = np.linalg.norm(np.diff(act[:, :3], axis=0), axis=1)
    return row, (f"{i} steps {len(act)} recorded {len(z['physx_tcp_state'])} fastest step cm {100 * v.max():.1f} overlap mm {1e3 * max(0, -hc.distance(act[::3, 6:26]).min()):.1f} | "
                 f"template palm in bottle mm {(1e3 * T['grasp'][:3, 3]).round()} index short/over/along mm {np.round(T.get('miss', 0), 1)} touch {T['t0']} lift {T['lift']} pull {T['pull']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', default='sharpa'); ap.add_argument('--template')
    ap.add_argument('--rank', help='rank.json of t50_rank.py: every layout takes its best candidate not listed in --tried'); ap.add_argument('--templates', default='', help='name=folder,..'); ap.add_argument('--tried')
    ap.add_argument('--out', required=True); ap.add_argument('--list', required=True)
    ap.add_argument('--front', action='store_true', help='solve the index anew: in front of the lever and over it, for the grasp of the template')
    ap.add_argument('--goal', action='store_true', help="carry to the author's bottle pose at the pull instead of the recorded one")
    ap.add_argument('--slow-turn', action='store_true', help='turns at their recorded time'); ap.add_argument('--push', type=float, default=1.5, help='pushes of a turn this much faster')
    ap.add_argument('--seg', type=float, default=1.4, help='approach and closing after a turn this much faster')
    ap.add_argument('--dq', default='{}', help='JSON {hand joint 0-19: rad} added to the commands from the closing on'); ap.add_argument('index', nargs='*', type=int); ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_intermixed_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    J = [(i, a.template, a.out, json.loads(a.dq), GOAL, None) for i in a.index or range(100)]
    if a.rank:
        RK, TP_, TR = json.load(open(a.rank)), dict(x.split('=') for x in a.templates.split(',')), json.load(open(a.tried)) if a.tried else {}
        J = []
        for i in a.index:
            c = [c for c in RK[str(i)] if f"{c['template']}/{int(c['goal'])}" not in TR.get(str(i), [])]
            if c:
                J.append((i, TP_[c[0]['template'].split('~')[0]], a.out, json.loads(a.dq), c[0]['goal'], f"{c[0]['template']}/{int(c[0]['goal'])}"))
        J.sort(key=lambda x: x[1])
    rows = []
    torch.set_num_threads(1)
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for r, t in pool.imap(one, J, chunksize=2):
            rows.append(r)
            print(t, flush=True)
    json.dump(rows, open(a.list, 'w'))


if __name__ == '__main__':
    main()
