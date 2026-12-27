"""Natural finger commands for a recorded successful episode: same palm commands, same contacts, author-like fingers. The result is a new COMMAND
sequence that has to be run in PhysX and pass the official success test; recorded states are never edited.

All commands of an episode are solved together (torch, analytic distances of points on the links to the object's collision shapes):
  touching link   keeps the depth of its commanded pose in the object (squeeze) and the place it touches
  other links     stay clear of object and table (at least what they had, at most CLEAR)
  every joint     not bent further back than the author's range of that phase; middle and end joint bend together; drawn to the author's median pose of
                  the phase (strong without contact, weak with contact)
  neighbours      do not overlap; sideways tip gaps stay in the author's range (no crossing, no splay); no jerks
  python natural_fix.py --task t50 --hand sharpa --out <dir> [--jobs 8] <episode> ...      -> <dir>/<name>.npz: hand (T,20) + numbers
--w '{"shift": 1}': an episode in which the middle finger works the moving part (trigger) gets the author's way: the hand goes one finger down the tool
in the last approach (off: (T,4,4), to be multiplied to the palm command from the right), the index takes over the contacts of the middle finger, the
middle finger those of the ring finger, the ring finger those of the pinky, which stays on the tool too."""
import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from cross_dex.handson.skills.paired import natural as N  # noqa: E402
from cross_dex.handson.skills.paired.collide import hand_collision  # noqa: E402
from cross_dex.handson.skills.paired.hand import geom_points, joint_names, quat_mat  # noqa: E402

CLEAR = .005            # m, idle fingers keep this much from the object
W = dict(depth=.0007, place=.006, clear=.001, back=2., couple=15., free=12., held=30., abd_free=6., abd_held=15., thumb=25., squeeze=0., shift=0, grip=.0015, less=0., tip=.0015, over=.012, duo=0, margin=.001, index=0, key=.015, near=0., up=0., roll=0., tilt=0., yaw=0., off_m=.006, off_r=.08, gap=.0015, side=.004, acc=4., vel=1.5, keep=30.)
#        squeeze: m, touching links press this much deeper than in the recording;  1-sigma sizes of the costs: m, m, m, deg, ... (vel, acc: deg per step)
VMAX = 14.              # deg per step without cost
P = dict(points=32, iters=450, lr=.02)


def fps(v, n):
    """n points spread over v"""
    k = [int(np.argmax(np.linalg.norm(v - v.mean(0), axis=1)))]
    d = np.linalg.norm(v - v[k[0]], axis=1)
    while len(k) < min(n, len(v)):
        k.append(int(d.argmax()))
        d = np.minimum(d, np.linalg.norm(v - v[k[-1]], axis=1))
    return v[k]


class Chain:
    """torch forward kinematics of the 20 hand joints: points on links 1-4 of every finger in the palm frame"""

    def __init__(self, H, n):
        import torch
        self.t = torch
        M, im = H.im.M, H.im
        T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
        J = [M.joint(x).id for x in joint_names(H.hand, H.side)]
        self.steps, self.pts, self.lo, self.hi = [], [], T(H.lim[:, 0]), T(H.lim[:, 1])
        for f in range(5):
            chain, b = [], H.L[f, 3]
            while b != im.PALM:
                chain.append(b)
                b = M.body_parentid[b]
            S = []
            for b in chain[::-1]:
                j = [i for i in range(20) if M.jnt_bodyid[J[i]] == b]
                S.append((T(M.body_pos[b]), T(quat_mat(M.body_quat[b])), (j[0], T(M.jnt_axis[J[j[0]]]), T(M.jnt_pos[J[j[0]]])) if j else None,
                          int(np.flatnonzero(H.L[f] == b)[0]) if b in H.L[f] else -1))
            self.steps.append(S)
            pp = []
            for b in H.L[f]:
                v = [geom_points(M, g) @ quat_mat(M.geom_quat[g]).T + M.geom_pos[g] for g in range(M.ngeom) if M.geom_bodyid[g] == b and (M.geom_contype[g] or M.geom_conaffinity[g])]
                v = np.concatenate(v) if v else np.zeros((1, 3))                 # Wuji1: link 1 has no collision shape, its origin stands for it
                if len(v) > 4000:
                    v = v[np.random.default_rng(0).choice(len(v), 4000, replace=False)]
                v = fps(v, n)
                pp.append(np.concatenate([v, np.repeat(v[-1:], n - len(v), 0)]))
            self.pts.append(T(np.array(pp)))
        self.pts = torch.stack(self.pts)                                # (5, 4, n, 3)
        v = np.concatenate([np.zeros((1, 3))] + [(geom_points(M, g) @ quat_mat(M.geom_quat[g]).T + M.geom_pos[g]) for g in range(M.ngeom) if M.geom_bodyid[g] == im.PALM and (M.geom_contype[g] or M.geom_conaffinity[g])])
        self.palm = T(fps(v[np.random.default_rng(0).choice(len(v), min(len(v), 4000), replace=False)], 80))

    def __call__(self, q):
        """q (T,20) -> surface points (T,5,4,n,3), link origins (T,5,4,3) + tips (T,5,3)"""
        t = self.t
        B, X, O = len(q), [], []
        for f in range(5):
            R, p = t.eye(3).expand(B, 3, 3), t.zeros(B, 3)
            for pos, Rb, jo, li in self.steps[f]:
                p = p + (R @ pos); R = R @ Rb
                if jo:
                    i, a, c = jo
                    K = t.zeros(3, 3); K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -a[2], a[1], a[2], -a[0], -a[1], a[0]
                    s, co = t.sin(q[:, i])[:, None, None], t.cos(q[:, i])[:, None, None]
                    p = p + R @ c; R = R @ (t.eye(3) + s * K + (1 - co) * (K @ K)); p = p - R @ c
                if li >= 0:
                    X.append(p[:, None] + self.pts[f, li] @ R.transpose(1, 2)); O.append(p)
        n = self.pts.shape[2]
        return t.stack(X, 1).reshape(B, 5, 4, n, 3), t.stack(O, 1).reshape(B, 5, 4, 3)


class Shapes:
    """collision shapes of the object (and the table top) as signed distance functions, posed per frame in the palm frame"""

    def __init__(self, H, F):
        import torch
        self.t, M = torch, H.im.M
        from scipy.spatial import ConvexHull
        T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
        self.S, self.geom = [], []
        others = {b for b in range(M.nbody) if b not in H.rob and M.body(b).name not in ('world', 'table')} - {0}
        self.held = T(np.array([M.geom_bodyid[g] not in H.skip for g in range(M.ngeom) if M.geom_bodyid[g] in others and (M.geom_contype[g] or M.geom_conaffinity[g])])) > 0
        for g in range(M.ngeom):
            b = M.geom_bodyid[g]
            if b not in others or not (M.geom_contype[g] or M.geom_conaffinity[g]):
                continue
            p, R = T(np.array([f[0][g] for f in F])), T(np.array([f[1][g] for f in F]))
            ty, s = M.geom_type[g], M.geom_size[g]
            if ty == mujoco.mjtGeom.mjGEOM_MESH:
                e = np.unique(ConvexHull(geom_points(M, g)).equations.round(6), axis=0)
                v = geom_points(M, g)
                self.S.append(('hull', p, R, (T(e[:, :3]), T(e[:, 3]), T(v.min(0)), T(v.max(0)))))
            else:
                self.S.append(({6: 'box', 5: 'cyl', 3: 'cap', 2: 'cap'}[int(ty)], p, R, T(s)))
            self.geom.append(g)
        self.up, self.h = T(np.array([f[2] for f in F])), T(np.array([f[3] for f in F]))     # table plane: up . x - h

    def __call__(self, X):
        """X (T,5,4,n,3) palm frame -> distance to the nearest object shape (T,5,4,n), height over the table"""
        t, out = self.t, []
        for k, p, R, s in self.S:
            y = (X - p[:, None, None, None]) @ R[:, None, None]
            if k == 'box':
                q = y.abs() - s
                d = q.clamp(min=0).norm(dim=-1) + q.max(-1).values.clamp(max=0)
            elif k == 'hull':
                q = t.maximum(s[2] - y, y - s[3])                       # bounding box: enough far away, the faces only near by
                d = q.clamp(min=0).norm(dim=-1) + q.max(-1).values.clamp(max=0)
                near = (d < .012).nonzero(as_tuple=True)
                if len(near[0]):
                    d = d.index_put(near, (y[near] @ s[0].T + s[1]).max(-1).values)
            elif k == 'cyl':
                q = t.stack([(y[..., :2] ** 2).sum(-1).add(1e-10).sqrt() - s[0], y[..., 2].abs() - s[1]], -1)
                d = q.clamp(min=0).norm(dim=-1) + q.max(-1).values.clamp(max=0)
            else:
                z = y[..., 2] - y[..., 2].clamp(-s[1], s[1])
                d = (y[..., 0] ** 2 + y[..., 1] ** 2 + z ** 2 + 1e-10).sqrt() - s[0]
            out.append(d)
        return t.stack(out, -1), (X * self.up[:, None, None, None]).sum(-1) - self.h[:, None, None, None]


_C = {}


def solve(task, e, A, w=None, it=None, to=None):
    """-> new hand commands (T,20) rad, info"""
    import torch
    torch.set_num_threads(1)
    w = dict(W, **(w or {}))
    m = N.measure(task, e)
    H = N._HM[task, e['hand'], e['side']]
    k = (e['hand'], e['side'])
    if k not in _C:
        _C[k] = Chain(H, P['points'])
    C, M, D, T_ = _C[k], H.im.M, H.im.D, len(e['q'])
    F = []
    for i in range(T_):
        H.pose(e, i)
        Rp, p0 = D.xmat[H.im.PALM].reshape(3, 3), D.xpos[H.im.PALM]
        top = max([D.geom_xpos[g][2] + M.geom_size[g][2] for g in range(M.ngeom) if M.geom_bodyid[g] == H.im.TB and M.geom_type[g] == 6], default=-9.)
        F.append(((D.geom_xpos - p0) @ Rp, np.array([Rp.T @ x.reshape(3, 3) for x in D.geom_xmat]), Rp.T @ [0, 0, 1.], top - p0[2],
                  (D.xpos[H.im.SP] - p0) @ Rp, Rp.T @ D.xmat[H.im.SP].reshape(3, 3)))              # .., tool pose
    S = Shapes(H, F)
    f32 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
    nx = np.minimum(np.arange(T_) + 1, T_ - 1)                          # the command of step i shows in state i + 1
    S.S = [(k_, p[nx], R[nx], s) for k_, p, R, s in S.S]; S.up, S.h = S.up[nx], S.h[nx]
    q1, c0 = f32(e['q'][nx]), f32(e['cmd'])
    soft = lambda d: -.0015 * torch.logsumexp(-d / .0015, -1)  # noqa: E731
    with torch.no_grad():
        X, _ = C(q1); d, z = S(X)
        dm, zm = d.amin(-2), z.amin(-1)                                 # measured: (T,5,4,shapes), (T,5,4)
        on = (dm < N.TOUCH) & S.held                                    # link touches shape
        on = torch.nn.functional.max_pool1d(on.float().permute(1, 2, 3, 0).reshape(-1, 1, T_), 5, 1, 2).reshape(5, 4, -1, T_).permute(3, 0, 1, 2) > 0
        X, O = C(c0); d, z = S(X)
        d0 = soft(d.transpose(-1, -2))
        a = torch.softmax(-d.transpose(-1, -2) / .002, -1)
        y0 = torch.einsum('tflsn,tflnc->tflsc', a, X)                   # place each link touches (palm frame)
        room = torch.minimum(dm, torch.tensor(CLEAR)); zr = torch.minimum(zm, torch.tensor(.003))
        part = [i for i, g in enumerate(S.geom) if M.geom_bodyid[g] == H.im.TR]
        rel = [i for i, g in enumerate(S.geom) if S.held[i] and i not in part]
        place = torch.full((T_, 5), float(w['place']))
        ramp, t0, press = None, 0, None
        if w['shift'] and part:
            pull = f32(m['phase'][nx] == 3) > 0
            pull = pull & (torch.arange(T_) >= T_ - 25)
            use = [int((on[pull][:, f][:, :, part]).any(-1).any(-1).sum()) for f in (1, 2)]
            if use[1] > use[0]:
                t1 = max([t + 1 for t in range(T_) if not on[t].any()], default=0)           # last frame without any contact
                t0 = t1 - 1
                while t0 > 0 and not on[t0 - 1].any():
                    t0 -= 1
                t0 = max(t0, t1 - 30)
                ramp = ((torch.arange(T_).float() - t0) / max(t1 - 3 - t0, 1)).clamp(0, 1)
                ramp = ramp * ramp * (3 - 2 * ramp)
                k_ = torch.arange(T_) >= t1 - 6
                for x in (on, d0, y0, room):
                    x[k_, 1:4] = x[k_, 2:5].clone()
                place[k_, 0], place[k_, 2:] = .03, .025
                b = rel[0]                                              # the three holding fingers stay on the body once they have it
                up = torch.tensor([0., float((O[0, 1, 0] - O[0, 2, 0])[1]), 0])
                for f in (0, 4, 3, 2):
                    h = on[:, f, :, b].any(-1) & k_
                    if f in (2, 3) and on[k_][:, f + 1, :, b].any():     # later than the next finger (or never) in the recording: beside it, at the same time
                        c = k_ & (torch.cumsum(h.float(), 0) == 0)
                        on[c, f, :, b], d0[c, f, :, b], y0[c, f, :, b] = on[c, f + 1, :, b], d0[c, f + 1, :, b], y0[c, f + 1, :, b] + up
                        h = on[:, f, :, b].any(-1) & k_
                    if not h.any():
                        continue
                    a0, last = int(h.float().argmax()), None
                    for t in range(a0, T_):
                        if h[t]:
                            last = y0[t, f, :, b].clone()
                        else:
                            on[t, f, 3, b], d0[t, f, 3, b], y0[t, f, :, b], place[t, f] = True, -float(w['grip']), last, .03
                    d0[a0 + 4:, f, :, b] = torch.where(on[a0 + 4:, f, :, b], d0[a0 + 4:, f, :, b].clamp(max=-float(w['grip'])), d0[a0 + 4:, f, :, b])
                if task == 't50':                                       # the index waits in front of the trigger and presses its front face
                    from cross_dex.handson.scripted import t50_lever
                    P_, d_ = t50_lever.path(e['part'][nx])
                    a0 = int((on[:, 2:, :, rel].reshape(T_, -1).any(-1) & k_).float().argmax())
                    k2 = torch.arange(T_) >= max(a0, t50_lever.pull_start(e['part'][nx]) - 22)      # off the lever until then
                    on[k_ & ~k2, 1] = False
                    room[k_ & ~k2, 1, 2:, part[0]] = .010
                    on[k2, 1] = False
                    room[k2, 1, 2:, part[0]] = -.02                     # the front cost below places the last two links
                    press = dict(k=k2.float(), p=f32(P_), z=f32(P_[:, 2]) + torch.where(f32(d_) < 0, -.0015, 0.),
                                 R=f32(np.array([F[i][5] for i in nx])), o=f32(np.array([F[i][4] for i in nx])))
                zr = zr.clone(); zr[k_] = zr[k_].clamp(max=.0015)
        if w['duo'] and task == 't50' and not to and ramp is None and part and on[-25:, 2, :, part].any() and not on[-25:, 1, :, part].any():
            # the middle finger works the trigger: the index lies on the lever beside it, over its upper end, and goes in with it
            from cross_dex.handson.scripted import t50_lever
            P_, d_ = t50_lever.path(e['part'][nx], t50_lever.Y_DUO)
            k2 = torch.arange(T_) >= max([t + 1 for t in range(T_) if not on[t].any()], default=0)      # the last grasp only (turns on the table before)
            on[k2, 1] = False
            room[k2, 1, 2:, part[0]] = -.02
            press = dict(k=k2.float() / 4, p=f32(P_), z=f32(P_[:, 2]) - t50_lever.UPPER_DZ, R=f32(np.array([F[i][5] for i in nx])), o=f32(np.array([F[i][4] for i in nx])))
        if w['index'] and task == 't50' and not to and ramp is None and part and on[-25:, 1, :, part].any():
            # the index already presses: from some frames before the pull its tip comes from the front, well over the lever, instead of along its edge
            from cross_dex.handson.scripted import t50_lever
            P_, d_ = t50_lever.path(e['part'][nx], .015)
            k2 = torch.arange(T_) >= t50_lever.pull_start(e['part'][nx]) - 22
            on[k2, 1] = False
            room[k2, 1, 2:, part[0]] = -.02
            press = dict(k=k2.float(), p=f32(P_), z=f32(P_[:, 2]) + torch.where(f32(d_) < 0, -.0015, 0.), R=f32(np.array([F[i][5] for i in nx])), o=f32(np.array([F[i][4] for i in nx])))
        if to:                                                          # another hand takes over the contacts of this recording
            t1 = int(on.reshape(T_, -1).any(-1).float().argmax())
            ramp = (torch.arange(T_).float() / max(t1 - 3, 1)).clamp(0, 1)
            ramp = ramp * ramp * (3 - 2 * ramp)
            if task == 't50':
                from cross_dex.handson.scripted import t50_lever
                P_, d_ = t50_lever.path(e['part'][nx], .015)
                k2 = torch.arange(T_) >= max(t1, t50_lever.pull_start(e['part'][nx]) - 22)      # until then it stays where the other hand's index was, off the lever
                on[~k2, 1] = False
                room[~k2, 1, 2:, part[0]] = .010
                on[k2, 1] = False
                room[k2, 1, 2:, part[0]] = -.02
                press = dict(k=k2.float(), p=f32(P_), z=f32(P_[:, 2]) + torch.where(f32(d_) < 0, -.0015, 0.),
                             R=f32(np.array([F[i][5] for i in nx])), o=f32(np.array([F[i][4] for i in nx])))
            for x in (d0,):
                x[on] = x[on].clamp(max=-float(w['grip']))
            src = torch.cat([O[:, 0], X[:, 0, 3].mean(1)[:, None]], 1)   # thumb: joint places and tip
            key = torch.cat([O[:, :, 2:], X[:, :, 3].mean(2)[:, :, None]], 2)       # joints 3, 4 and fingertip of every finger: the shape of the grasp
            k = (to, e['side'])
            if k not in _C:
                _C[k] = Chain(N._HM.setdefault((task, *k), None) or N.HandModel(task, *k), P['points'])
            C = _C[k]
            c0 = c0.clone(); c0[:, 5::4] *= N.abd_sign(e['hand'], e['side']) * N.abd_sign(to, e['side'])
            c0[:, :4] = (C.lo[:4] + C.hi[:4]) / 2
        pm = S(C.palm[None, None, None].expand(T_, 1, 1, -1, 3))[0][:, 0, 0].amin(1)       # palm to every shape (T, shapes)
        pm = torch.minimum(pm, torch.tensor(.003)) if not to else torch.full_like(pm, .003)
    held = on.any(-1).any(-1)                                           # finger has a contact
    ph = m['phase'][nx]
    r = {p: A.r[p] for p in range(5)}
    lo = f32(np.array([-(r[p]['hyper']) for p in ph])).clamp(min=-9.)   # deg: allowed backward bend (mcp, pip, dip)
    med = np.array([r[p]['med'] for p in ph])
    ab = N.abd_sign(to or e['hand'], e['side'])
    if to:
        v_ = c0.clone().requires_grad_(True)
        op = torch.optim.Adam([v_], .03)
        for _ in range(150):
            X_, O_ = C(torch.minimum(torch.maximum(v_, C.lo), C.hi))
            l_ = ((torch.cat([O_[:, 0], X_[:, 0, 3].mean(1)[:, None]], 1)[:, 1:] - src[:, 1:]) ** 2).sum() * 1e4 + ((v_[1:, :4] - v_[:-1, :4]) ** 2).sum()
            op.zero_grad(); l_.backward(); op.step()
        c0[:, :4] = torch.minimum(torch.maximum(v_.detach()[:, :4], C.lo[:4]), C.hi[:4])
    med = f32(med)
    flex0 = c0.reshape(T_, 5, 4) * N.DEG
    free = (~held).float()
    # ease between idle and holding over some frames
    free = torch.nn.functional.avg_pool1d(torch.nn.functional.pad(free.T[:, None], (4, 4), mode='replicate'), 9, 1)[:, 0].T
    u = torch.minimum(torch.maximum(c0, C.lo + .02), C.hi - .02).requires_grad_(True)
    dy = float((O[0, 1, 0] - O[0, 2, 0])[1])                             # finger spacing, palm y
    o0 = torch.tensor([w['near'], -dy * (1 - w['less']), w['up'], w['roll'], w['tilt'], w['yaw']]) if ramp is not None else None
    if to:
        o0[1] = w['less']
    o = torch.zeros(6, requires_grad=True)

    def off(o):
        x = (o0 + o * torch.tensor([w['off_m']] * 3 + [w['off_r']] * 3))[None] * ramp[:, None]
        a = x[:, 3:]; K = torch.zeros(T_, 3, 3)
        K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -a[:, 2], a[:, 1], a[:, 2], -a[:, 0], -a[:, 1], a[:, 0]
        return torch.linalg.matrix_exp(K), x[:, :3]
    opt = torch.optim.Adam([dict(params=[u]), dict(params=[o])], P['lr'])
    n_it = it or P['iters']
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, P['lr'], n_it, pct_start=.15)
    first = f32(e['q'][0])[None] if not to else torch.zeros(1, 20)
    ro = dict(wuji1=.0075, wuji2=.0085, sharpa=.0085)[to or e['hand']]
    a5 = torch.linspace(0, 1, 5)[:, None]
    with torch.no_grad():
        def seg(O, X):
            tip = X[:, :, 3].mean(-2) * 2 - O[:, :, 3]                  # link 4 origin -> about the tip
            E = torch.cat([O[:, :, 1:], tip[:, :, None]], 2)            # (T,5,4,3)
            return (E[:, :, :-1, None] * (1 - a5) + E[:, :, 1:, None] * a5).reshape(len(E), 5, -1, 3)
        G0 = torch.stack([torch.cdist(g[:, i], g[:, j]).amin((1, 2)) for g in [seg(O, X)] for i, j in ((1, 2), (2, 3), (3, 4), (0, 1), (0, 2))], 1)
    glo, ghi = (f32(np.array([r[p]['gap'][j] for p in ph])) / 1e3 for j in (0, 1))     # sideways tip gaps of the author
    sg_ = 1. if e['side'] == 'right' else -1.
    parts = {}
    HC, near_, lin = hand_collision(to or e['hand'], e['side']), 0., None
    for i in range(n_it):
        q = torch.minimum(torch.maximum(u, C.lo + .01), C.hi - .01)
        X, O = C(q)
        Xo, L = X, {}
        if ramp is not None:                                            # points in the palm frame of the recording
            Ro, tr = off(o)
            Xo = X @ Ro[:, None, None].transpose(-1, -2) + tr[:, None, None, None]
            pp = (C.palm[None] @ Ro.transpose(1, 2) + tr[:, None])[:, None, None]
            L['palm'] = (((pm - S(pp)[0][:, 0, 0].amin(1)).clamp(min=0) / w['clear']) ** 2).sum() + T_ * (o ** 2).sum() / 4
        d, z = S(Xo)
        dt = d.transpose(-1, -2); ds = soft(dt)
        y = torch.einsum('tflsn,tflnc->tflsc', torch.softmax(-dt / .002, -1), Xo)
        c = q.reshape(T_, 5, 4) * N.DEG
        L['depth'] = (100 * ((1 + ((ds - d0 + w['squeeze']) / w['depth']) ** 2 / 50).sqrt() - 1) * on).sum()        # square near 0, linear beyond 7 sigma
        L['place'] = (((y - y0) ** 2).sum(-1) / place[:, :, None, None] ** 2 * on).sum()
        L['clear'] = (((room - d.amin(-2)).clamp(min=0) / w['clear']) ** 2 * ~on).sum() + (((zr - z.amin(-1)).clamp(min=0) / w['clear']) ** 2).sum()
        b = torch.stack([c[..., 0] + 1e3 * torch.tensor([1., 0, 0, 0, 0]), c[..., 2], c[..., 3]], -1)
        L['back'] = (((lo - b).clamp(min=0) / w['back']) ** 2).sum()
        pip, dip = c[:, 1:, 2], c[:, 1:, 3]
        over = (dip - .9 * pip - 20).clamp(min=0) + (.35 * pip - 5 - dip).clamp(min=0)
        L['couple'] = ((over / w['couple']) ** 2).sum()
        sg = 1 / (free / w['free'] + (1 - free) / w['held']); sa = 1 / (free / w['abd_free'] + (1 - free) / w['abd_held'])
        L['pose'] = (((c[:, 1:][..., [0, 2, 3]] - med[:, 1:][..., [0, 2, 3]]) / sg[:, 1:, None]) ** 2).sum() + (((ab * c[:, 1:, 1] - med[:, 1:, 1]) / sa[:, 1:]) ** 2).sum() \
            + (((c[:, 0, 2:] - med[:, 0, 2:]) / w['thumb']) ** 2).sum() + (((c[:, 0, :2] - flex0[:, 0, :2]) / w['keep']) ** 2).sum()
        if press:                                                       # fingertip as a whole in front of the lever, over it, moving with it
            B_ = ((Xo[:, 1, 3] - press['o'][:, None]) @ press['R'])     # link 4 points in the frame of the tool
            sw = torch.softmax(-B_[..., 2] / .002, -1)
            low = (sw * B_[..., 2]).sum(-1); yl = (sw * B_[..., 1]).sum(-1); far = .002 * torch.logsumexp(B_[..., 0] / .002, -1)
            ef = torch.stack([(low - press['z']) / w['tip'], (yl - press['p'][:, 1]) / .006, (w['over'] - far).clamp(min=0) / .002])
            L['press'] = ((ef ** 2).sum(0) * press['k']).sum()
        if to:
            Ok = O[:, :, 2:] @ Ro[:, None].transpose(-1, -2) + tr[:, None, None]
            k_ = torch.cat([Ok, Xo[:, :, 3].mean(2)[:, :, None]], 2)
            L['key'] = ((((k_ - key) ** 2).sum((-1, -2)) / w['key'] ** 2) * torch.tensor([1., .1, 1., 1., 1.])).sum()
        g = seg(O, X)
        G = torch.stack([torch.cdist(g[:, i], g[:, j]).amin((1, 2)) for i, j in ((1, 2), (2, 3), (3, 4), (0, 1), (0, 2))], 1)
        L['gap'] = (((2 * ro - G).clamp(min=0) / w['gap']) ** 2).sum()
        if i >= n_it // 3 and i % 4 == 0:                               # exact shapes, all finger pairs and the palm; between two checks its gradient stays
            qn, lin = q.detach().numpy(), np.zeros((T_, 20))
            near_ = 0.
            for t in np.flatnonzero((G.min(1).values < 2 * ro + .012).numpy() | (np.arange(T_) % 8 == 0)):
                c_, lin[t] = HC.cost(qn[t].astype(float), w['margin'])
                near_ += c_
            lin = f32(lin)
        if lin is not None:
            L['touch'] = (lin * q).sum() - (lin * q).sum().detach() + near_
        lat = sg_ * X[:, 1:, 3].mean(2)[..., 1]
        gp = lat[:, :-1] - lat[:, 1:]
        L['side'] = (((glo - gp).clamp(min=0) + (gp - ghi).clamp(min=0)) ** 2).sum() / w['side'] ** 2
        qa = torch.cat([first, q]) * N.DEG
        v = qa[1:] - qa[:-1]
        L['smooth'] = (((v.abs() - VMAX).clamp(min=0) / w['vel']) ** 2).sum() + (((v[1:] - v[:-1]) / w['acc']) ** 2).sum()
        loss = sum(L.values()) / T_
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        with torch.no_grad():
            u.copy_(torch.minimum(torch.maximum(u, C.lo + .02), C.hi - .02))   # inside the limits (a clamped joint has no gradient)
        if i in (0, n_it - 1):
            parts[i] = {k_: round(float(v_) / T_, 1) for k_, v_ in L.items()}
    q = q.detach()
    on_ = on.numpy()
    info = dict(first=parts[0], last=parts[n_it - 1], depth_mm=float(np.abs((ds - d0).detach().numpy())[on_].mean() * 1e3) if on_.any() else 0.,
                place_mm=float((y - y0).norm(dim=-1).detach().numpy()[on_].mean() * 1e3) if on_.any() else 0., change_deg=float((q - c0).abs().mean() * N.DEG))
    if ramp is not None:
        Ro, tr = off(o.detach())
        info['off'] = np.tile(np.eye(4), (T_, 1, 1)); info['off'][:, :3, :3], info['off'][:, :3, 3] = Ro.numpy(), tr.numpy()
        info['shift'] = [round(float(x), 3) for x in torch.cat([tr[-1] * 1e3, o.detach()[3:] * w['off_r'] * N.DEG])]
        if press:
            E_ = torch.stack([far - w['over'], yl - press['p'][:, 1], low - press['z']], 1).detach().numpy() * 1e3
            h_, c_ = np.flatnonzero((d_ > .004) & (press['k'].numpy() > 0)), np.flatnonzero(d_ < 0)
            info['index_mm'] = dict(wait=np.median(E_[h_], 0).round(0).tolist(), pull=E_[c_[0]].round(0).tolist(), end=E_[c_[-1]].round(0).tolist())
    return q.numpy().astype(np.float64), info


def _job(a):
    task, hand, side, path, out, w, to, name = a
    e = N.load(task, hand, path, side)
    e['name'] = name or e['name']
    A = N.author(task, side)
    q, info = solve(task, e, A, w, to=to)
    if to:
        np.savez_compressed(Path(out) / f'{name}.npz', hand=q, off=info.pop('off'), src=str(path))
        return name, info, {}, {}
    x = dict(e, q=np.r_[e['q'][:1], q[:-1]], cmd=None)                  # judged as if every command were reached
    s = A.score(N.measure(task, x))
    np.savez_compressed(Path(out) / f"{Path(e['name']).name}.npz", hand=q, **(dict(src=str(path)) if name else {}), **({'off': info.pop('off')} if 'off' in info else {}), **{f'score_{k}': v['v'] for k, v in s.items()})
    return e['name'], info, {k: round(v['v'], 1) for k, v in s.items()}, {k: round(v['v'], 1) for k, v in A.score(N.measure(task, e)).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True); ap.add_argument('--hand', required=True); ap.add_argument('--side', default='right')
    ap.add_argument('--out', required=True); ap.add_argument('--jobs', type=int, default=8); ap.add_argument('--w', default='{}', help='JSON over W')
    ap.add_argument('--to', help='solve for this hand: it takes over the contacts of the recordings of --hand; ')
    ap.add_argument('episodes', nargs='+', help='files or folders as in natural.py, or <name>=<path>')
    a = ap.parse_intermixed_args()
    import json
    Path(a.out).mkdir(parents=True, exist_ok=True)
    L = [p for p in (a.episodes if '=' in a.episodes[0] else N.expand(a.episodes)) if not (Path(a.out) / f"{str(p).partition('=')[0] if '=' in str(p) else Path(p).name}.npz").exists()]     # started again: goes on
    with mp.get_context('spawn').Pool(max(1, min(a.jobs, len(L)))) as pool:
        for n, i, s, s0 in pool.imap(_job, [(a.task, a.hand, a.side, str(p).rpartition('=')[2], a.out, json.loads(a.w), a.to, str(p).partition('=')[0] if '=' in str(p) else None) for p in L]):
            print(n, i, '\n   before', s0, '\n   after ', s, flush=True)
    print('NATFIX DONE', len(L), flush=True)


if __name__ == '__main__':
    main()
