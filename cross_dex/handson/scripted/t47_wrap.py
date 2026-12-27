"""Thumb of the drill grasp put beside the handle instead of over the curled fingers (user rule 12-25: no finger across another one).
For the measured drill-in-palm pose and the measured other fingers, the thumb postures (4 joints, grid + refinement) whose links are clear of all other
fingers, whose last link touches the drill, and whose bending pushes into the drill; nearest to the author's thumb direction.

  W = Wrap('sharpa'); W.thumb(T, q, others=[q_pulled]) -> list of dict(q=thumb joints on the surface, cmd=joints pressing `press` m deeper, ...)
  T: drill in the palm frame ((3,), Rotation), q: 20 measured joints; others: further finger postures the thumb must be clear of (index at the trigger)"""
import itertools
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
os.environ.setdefault('HANDSON_MJCF', '/workspace/datasets/handson/paired/t47/mjcf')      # read by collide.py when it is imported


class Wrap:
    def __init__(self, hand, side='right'):
        from cross_dex.handson.scripted import t47_paired as P
        from cross_dex.handson.skills.paired import collide
        from cross_dex.handson.skills.paired.hand import HAND, geom_points, joint_names, quat_mat
        self.hand = hand; self.im, self.H = P.sim_of(hand, 0); self.depth = P.drill_depth(self.im)
        self.C = C = collide.hand_collision(hand, side); M = C.M
        r = M.jnt_range[[M.joint(n).id for n in joint_names(hand, side)]]; self.lo, self.hi = r[:, 0], r[:, 1]
        self.palm = M.body(f'{side}_palm_link').id
        rng = np.random.default_rng(0); self.pts = {}
        for f in range(5):
            for k in range(4):
                b = M.body(f'{side}_finger{f + 1}_link{k + 1}').id; v = []
                for g in range(M.ngeom):
                    if M.geom_bodyid[g] == b and (M.geom_contype[g] or M.geom_conaffinity[g]):
                        x = geom_points(M, g)
                        if len(x) > 400:
                            from scipy.spatial import ConvexHull
                            x = x[ConvexHull(x).vertices]
                        x = x if len(x) <= 160 else x[rng.choice(len(x), 160, replace=False)]
                        v.append(x @ quat_mat(M.geom_quat[g]).T + M.geom_pos[g])
                self.pts[f, k] = (b, np.concatenate(v) if v else np.zeros((0, 3)))

    def links(self, q, f):
        """{link: surface points in the palm frame} of finger f"""
        C = self.C; C._pose(np.asarray(q, float)); D = C.D; Rp, p0 = D.xmat[self.palm].reshape(3, 3), D.xpos[self.palm]
        return [((v @ D.xmat[b].reshape(3, 3).T + D.xpos[b]) - p0) @ Rp for b, v in (self.pts[f, k] for k in range(4))]

    def drill(self, q, f, T):
        """signed distance of every link of finger f to the drill (m, < 0 inside)"""
        i = T[1].inv()
        return np.array([self.depth(i.apply(x - T[0])).min() if len(x) else .1 for x in self.links(q, f)])

    def _clear(self, q, others):
        """thumb against the other fingers (min over the finger postures)"""
        C, d = self.C, np.inf
        for o in others:
            x = np.array(o, float); x[:4] = q[:4]; C._pose(x)
            for i in range(4):
                for (g, h, _a, _b), off in zip(C.G[i], C.off[i]):
                    d = min(d, C.gap(g, h, .02) - off)
        return d

    def aside(self, x):
        """how far the thumb is from lying across a finger: distance of the centre lines seen along the palm normal (m; t47_check.py rejects < 8 mm)"""
        from cross_dex.handson.scripted.t47_check import ACROSS, _points, seg2
        X = _points(self.hand, [x])[0]; d = .05
        for f in (1, 2, 3, 4):
            for i in (2, 3):
                for j in (1, 2, 3):
                    v, h = seg2(X[0, i], X[0, i + 1], X[f, j], X[f, j + 1])
                    if h < ACROSS + .005:
                        d = min(d, v)
        return d

    def thumb(self, T, q, others=(), gap=.003, n=(6, 6, 5, 5), near=.8, limit=1e9):
        """thumb posture with its last link on the drill, clear of the other fingers and beside them; the cheapest (distance from the present thumb, then what is
        missing of 8 mm clearance, 13 mm beside, 4 mm push). Tested in the order of the distance, so few postures need the slow checks"""
        q = np.asarray(q, float); O = [q] + [np.asarray(o, float) for o in others]; B = np.array([.4, 0, 1, .6]); W4 = np.array([1, 1, .7, .5])
        lo, hi = np.maximum(self.lo[:4], [-9, -9, -.1, -.1]), self.hi[:4]
        a, b = np.maximum(lo, q[:4] - near), np.minimum(hi, q[:4] + near); b = np.maximum(b, a)
        G = [np.array(t) for t in itertools.product(*[np.linspace(x, y, m) for x, y, m in zip(a, b, n)])]; G.sort(key=lambda t: float(np.linalg.norm((t - q[:4]) * W4)))

        def dr(t):
            x = q.copy(); x[:4] = np.clip(t, lo, hi); return self.drill(x, 0, T)
        best = None
        for t in G:
            c0 = float(np.linalg.norm((t - q[:4]) * W4))
            if c0 - .25 >= (best['cost'] if best else limit):
                break
            d = dr(t)
            if d.min() < -.015 or d.min() > .015:
                continue
            u0, u1 = (-.35, 0.) if d.min() < 0 else (0., .35)            # bending presses in: bracket the surface
            if dr(t + u0 * B).min() < 0 or dr(t + u1 * B).min() > 0:
                continue
            for _ in range(5):
                u = .5 * (u0 + u1)
                if dr(t + u * B).min() > 0:
                    u0 = u
                else:
                    u1 = u
            y = np.clip(t + u0 * B, lo, hi); d = dr(y)
            if d.argmin() < 2 or d.min() > .002:
                continue
            c = float(np.linalg.norm((y - q[:4]) * W4))
            if best and c >= best['cost']:
                continue
            push = d.min() - dr(y + .15 * B).min(); c += 60 * max(0., .004 - push)
            x = q.copy(); x[:4] = y; s_ = min(self.aside(np.r_[y, o[4:]]) for o in O); c += 150 * max(0., .013 - s_) + 40 * max(0., .024 - s_)      # it slides a little over the fingers when the drill turns in the hand
            if best and c >= best['cost']:
                continue
            g = self._clear(x, O); c += 40 * max(0., .008 - g)
            if g < gap or (best and c >= best['cost']):
                continue
            best = dict(q=y, gap=g, push=push, aside=s_, cost=c)
        return best

    def _clear1(self, x, f):
        """finger f against every other finger in the posture x"""
        from cross_dex.handson.skills.paired.collide import PAIRS
        C = self.C; C._pose(np.asarray(x, float)); d = np.inf
        for i, (a, b) in enumerate(PAIRS):
            if f in (a, b) and b < 5:
                for (g, h, _a, _b), off in zip(C.G[i], C.off[i]):
                    d = min(d, C.gap(g, h, .02) - off)
        return d

    def little(self, T, q, f=4, gap=.002, room=0., n=(10, 6, 9, 4)):
        """posture of the little finger beside the ring finger and on the outside of the drill: the battery foot leaves no place for a little finger bent
        like the others and pushed it 6-9 mm into the ring finger (both hands). Nearest to the author's bend; every mm short of `gap` to the
        neighbour or inside the drill costs 0.25 rad -> joints, info"""
        q = np.asarray(q, float); k = slice(4 * f, 4 * f + 4); ref = np.array([.5, q[4 * f - 3], .7, 1.3]); best = None      # the author's: median 29 / 40 / 76 deg (ring finger 52 / 42 / 38), its tip against the battery foot
        lo, hi = np.maximum(self.lo[k], [0., -9, 0., 0.]), np.minimum(self.hi[k], [1.5, 9, 1.7, 1.2])
        P = [(float(np.linalg.norm((np.array(t) - ref) * [1, .3, 1, .6])), np.array(t)) for t in itertools.product(*[np.linspace(a, b, m) for a, b, m in zip(lo, hi, n)])]
        for off, t in sorted(P, key=lambda x: x[0]):
            if best is not None and off >= best[0]:
                break
            x = q.copy(); x[k] = t; c = self._clear1(x, f); v = off + 250 * max(0., gap - c)
            if best is None or v < best[0]:
                d = float(self.drill(x, f, T).min()); v += 250 * max(0., room - d)
                if best is None or v < best[0]:
                    best = (v, t, c, d)
        return best[1], dict(q=np.round(best[1], 2).tolist(), gap=round(1e3 * best[2], 1), drill=round(1e3 * best[3], 1), cost=round(best[0], 2))

    def place(self, T, q, f, ref, tp=None, press=.007, gap=.002, others=(), n=(8, 6, 6, 5), room=.024):
        """holding finger f on the handle: last links touch the drill, bending presses in, clear of the fingers already placed (x[f] is solved, the rest of q
        stays), at least `room` m from the trigger point tp (a middle finger on the trigger jams the start of the task); nearest to `ref`
        -> (joints on the surface, command `press` m inside, info) or None"""
        q = np.asarray(q, float); k = slice(4 * f, 4 * f + 4); B, Wt = np.array([1, 0, 1, .6]), np.array([1, .5, 1, .6]); ref = np.asarray(ref, float)
        lo, hi = np.maximum(self.lo[k], [0., -9, 0., 0.]), np.minimum(self.hi[k], [1.6, 9, 1.7, 1.4])
        G = [np.array(t) for t in itertools.product(*[np.linspace(a, b, m) for a, b, m in zip(lo, hi, n)])]; G.sort(key=lambda t: float(np.linalg.norm((t - ref) * Wt)))

        def dr(t):
            x = q.copy(); x[k] = np.clip(t, lo, hi); return self.drill(x, f, T)
        best = None; tq = None if tp is None else T[1].apply(tp) + T[0]
        for t in G:
            if best and float(np.linalg.norm((t - ref) * Wt)) - .3 >= best['cost']:
                break
            d = dr(t)
            if abs(d.min()) > .02:
                continue
            u0, u1 = (-.3, 0.) if d.min() < 0 else (0., .3)
            if dr(t + u0 * B).min() < 0 or dr(t + u1 * B).min() > 0:
                continue
            for _ in range(5):
                u = .5 * (u0 + u1)
                u0, u1 = (u, u1) if dr(t + u * B).min() > 0 else (u0, u)
            y = np.clip(t + u0 * B, lo, hi); d = dr(y); c = float(np.linalg.norm((y - ref) * Wt))
            if d.argmin() < 2 or d.min() > .002 or (best and c >= best['cost']):
                continue
            push = d.min() - dr(y + .15 * B).min(); c += 80 * max(0., .005 - push); x = q.copy(); x[k] = y
            if tq is not None:
                r = min(np.linalg.norm(v - tq, axis=1).min() for v in self.links(x, f)[1:]); c += 60 * max(0., room - r) + 1.5 * (r < .014)
            g = min(self._clear1(np.r_[x[:4], o[4:8], x[8:]], f) for o in [x] + [np.r_[x[:4], i_, x[8:]] for i_ in others]); c += 120 * max(0., .003 - g)
            if g < gap - .003 or (best and c >= best['cost']):
                continue
            best = dict(q=y, gap=g, push=push, cost=c, trig=None if tq is None else r, link=int(d.argmin()) + 1)
        if best is None:
            return None
        y = best['q']
        for u in np.linspace(0, .45, 19):
            y = np.clip(best['q'] + u * B, self.lo[k], self.hi[k])
            if dr(y).min() < -press:
                break
        return best['q'], y, {a: (np.round(b, 2).tolist() if a == 'q' else b if a == 'link' or b is None else round(b if a == 'cost' else 1e3 * b, 2)) for a, b in best.items()}

    REF = {2: (1.1, .25, .25, .75), 3: (.95, .3, .6, .65)}         # the author's middle and ring finger at the pull (64 / 13 / 43 and 52 / 42 / 38 deg)

    def hold(self, T, q, index, tp, press=.007, thumb_press=None, keep_held=False):
        """whole hand on the handle as it lies in the hand now: middle, ring, little finger, then the thumb -> (surface joints, commands, info)"""
        x = np.asarray(q, float).copy(); c = x.copy(); info = {}
        x[8:12], keep = x[8:12] * 0 + [0, x[9], 0, 0], x.copy()         # fingers not placed yet are held open, out of the way
        x[12:20] = np.tile([0., self.hi[13], 0., 0.], 2)
        for f in (2, 3):
            ref = np.array(self.REF[f]); ref[1] = keep[4 * f + 1] if f == 2 else x[9]
            if keep_held:       # a finger that lies on the handle already stays about where it is: replacing it let the drill turn 22-43 deg in the hand while closing
                d_ = self.drill(keep, f, T)
                if abs(d_.min()) < .003 and d_.argmin() >= 2:
                    ref = keep[4 * f:4 * f + 4].copy()
            r = self.place(T, x, f, ref, tp, press, others=[index])
            if r is None:
                x[4 * f:4 * f + 4] = c[4 * f:4 * f + 4] = keep[4 * f:4 * f + 4]; info[f] = None; continue
            x[4 * f:4 * f + 4], c[4 * f:4 * f + 4], info[f] = r
        info = {str(a): b for a, b in info.items()}
        d_ = self.drill(keep, 4, T); k_ = np.r_[x[:16], keep[16:20]]
        if keep_held and abs(d_.min()) < .003 and self._clear1(k_, 4) > -.001:
            x[16:20] = keep[16:20]; c[16:20] = np.clip(keep[16:20] + .08 * np.array([1, 0, 1, .6]), self.lo[16:20], self.hi[16:20]); info['4'] = 'kept'
        else:
            x[16:20], info['4'] = self.little(T, x); c[16:20] = x[16:20]
        o = x.copy(); o[4:8] = index; b = self.thumb(T, x, [o], near=1.2)
        info['0'] = None if b is None else {a: np.round(v, 3).tolist() for a, v in b.items()}
        if b is not None:
            x[:4] = b['q']; y = x.copy()
            for u in np.linspace(0, .45, 19):
                y[:4] = np.clip(b['q'] + u * np.array([.4, 0, 1, .6]), self.lo[:4], self.hi[:4])
                if self.drill(y, 0, T).min() < -(thumb_press or press):       # pressed as deep as the fingers (12 mm) it rolled over them when the drill turned
                    break
            c[:4] = y[:4]
        info['clear'] = round(1e3 * float(self.C.distance(x)[:10].min()), 1); info['clear_pulled'] = round(1e3 * float(self.C.distance(np.r_[x[:4], index, x[8:]])[:10].min()), 1)
        return x, c, info

    def beside(self, T, q, index, press=.006, gap=.004, push=.004):
        """(thumb command, info): None if the thumb is clear of the other fingers already (now and with the index at the trigger), else the nearest
        posture beside them, bent on until the command is `press` m inside the drill surface"""
        o = np.asarray(q, float).copy(); o[4:8] = index; c0 = self._clear(q, [q, o]); a0 = min(self.aside(q), self.aside(o))
        if c0 >= gap and a0 >= .012:
            return None, dict(clear=round(1e3 * c0, 1), aside0=round(1e3 * a0, 1))
        b = self.thumb(T, q, [o], gap)
        if b is None:
            return None, dict(clear=round(1e3 * c0, 1), aside0=round(1e3 * a0, 1), none=True)
        x = np.asarray(q, float).copy(); y = b['q'].copy()
        for u in np.linspace(0, .4, 17):
            y = np.clip(b['q'] + u * np.array([.4, 0, 1, .6]), self.lo[:4], self.hi[:4]); x[:4] = y
            if self.drill(x, 0, T).min() < -press:
                break
        return y, dict(clear=round(1e3 * c0, 1), aside0=round(1e3 * a0, 1), aside=round(1e3 * b['aside'], 1), gap=round(1e3 * b['gap'], 1), push=round(1e3 * b['push'], 1), surf=np.round(b['q'], 2).tolist(), cmd=np.round(y, 2).tolist(), cost=round(b['cost'], 2))


if __name__ == '__main__':
    import glob
    import json
    hand, runs = sys.argv[1], sys.argv[2:]; W = Wrap(hand); seen = 0
    for pat in runs:
        for d in sorted(glob.glob(pat)):
            z = np.load(d + '/rollout.npz'); s = json.load(open(d + '/summary.json')); tk = [e[0] for e in s['log'] if isinstance(e, list) and e[1] == 'takeover']
            if not tk or tk[0] + 12 >= len(z['palm']):
                continue
            k = tk[0] + 10; n = len(z['palm']); Q = z['q'].reshape(n, 2, -1)[:, 0, 7:27].reshape(n, 4, 5).transpose(0, 2, 1).reshape(n, 20).astype(float)
            f = lambda x: (np.asarray(x[:3], float), R.from_quat(np.asarray(x, float)[[4, 5, 6, 3]]))  # noqa: E731
            (pp, pr), (dp, dr) = f(z['palm'][k]), f(z['drill'][k]); T = (pr.inv().apply(dp - pp), pr.inv() * dr)
            pull = Q[int(np.nanargmax(z['trigger']))] if np.nanmax(z['trigger']) > .8 else None
            if os.environ.get('HOLD'):
                k = tk[0] - int(os.environ['HOLD']); (pp, pr), (dp, dr) = f(z['palm'][k]), f(z['drill'][k]); T = (pr.inv().apply(dp - pp), pr.inv() * dr); t_ = __import__('time').time()
                x, c, info = W.hold(T, Q[k], pull[4:8] if pull is not None else np.array([.3, .42, 1.35, .8]), np.array([0, .010, .022]))
                print(d.split('/')[-1], k, info, 'surface', np.round(x, 2).tolist(), '%.0f s' % (__import__('time').time() - t_), flush=True); continue
            if os.environ.get('BESIDE'):
                ix = pull[4:8] if pull is not None else np.array([.3, .42, 1.35, .8]); q_ = Q[k].copy(); t_ = __import__('time').time()
                q_[16:20], li = W.little(T, q_); y, info = W.beside(T, q_, ix); print(d.split('/')[-3], d.split('/')[-1], k, 'ok', s['success'], 'thumb', np.round(q_[:4], 2), info, 'little', li, '%.0f s' % (__import__('time').time() - t_), flush=True)
                continue
            if os.environ.get('LITTLE'):
                for k in (tk[0] + 5, n - 3):
                    (pp, pr), (dp, dr) = f(z['palm'][k]), f(z['drill'][k]); T = (pr.inv().apply(dp - pp), pr.inv() * dr)
                    print(d.split('/')[-3], d.split('/')[-1], k, 'ok', s['success'], 'M', np.round(Q[k][8:12], 2), 'R', np.round(Q[k][12:16], 2), 'P', np.round(Q[k][16:20], 2), 'little clear %.1f' % (1e3 * W._clear1(Q[k], 4)), 'little-drill', np.round(1e3 * W.drill(Q[k], 4, T), 1), 'ring-drill', np.round(1e3 * W.drill(Q[k], 3, T), 1))
                    print('     ', W.little(T, Q[k])[1])
                continue
