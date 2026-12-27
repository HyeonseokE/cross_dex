"""Per-episode kinematic retargeting reference of the Wuji1 author demos (CPU, MuJoCo FK only).

For each author episode (physx_wuji1_states) and target hand (wuji2 | sharpa):
  - object poses per frame (tool / goal / anchor of tasks.TASKS), palm (tcp = {side}_palm_link) poses per side,
    Wuji1 hand20 joints per side (measured),
  - per-frame fingertip IK: target-hand joints q2(t) such that X * FK2(q2) matches FK1(q1) at the link2/3/4 origins,
    the distal tip point and the thumb-to-finger tip distances (warm-started frame to frame); X = one palm-frame offset
    per hand/side (solved once, `xpalm` mode, alternating X / q over closed-hand frames of all tasks),
  - check arrays: tip position error, thumb-to-each-fingertip distance error, fingertip direction error (per frame),
  - phases per active side from the states (approach / grasp / manip / release).

Usage:
  python reference.py xpalm --states <dir> --hand wuji2 --out xpalm.json
  python reference.py build --states <dir> --hand wuji2 --xpalm xpalm.json --task t47 --n 50 --out <dir> [--jobs 12]
"""
import argparse
import json
import sys
import zipfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[4] / 'handson' / 'scripts' / 'physx_wuji1'))
from handfk import HandFK, POINTS, tips, tip_dirs, thumb_dists  # noqa: E402
from tasks import TASKS, resolve  # noqa: E402
from states import read_episode, read_render_inputs  # noqa: E402

PW = np.array([{'link2': 0.5, 'link3': 1.0, 'link4': 2.0, 'tip': 3.0}[k] for _, k in POINTS])
W_PINCH = 3.0
W_SMOOTH = 0.004   # m per rad, frame-to-frame joint change
FLEX = [0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19]   # hand20 flex joints (j1, j3, j4 of each finger)


def hand20(q27):
    """Recorded robot joints (7 arm + finger{1..5}_joint{1..4} interleaved by joint) -> EEF52 hand20 order."""
    return np.asarray(q27)[..., 7:].reshape(q27.shape[:-1] + (4, 5)).swapaxes(-1, -2).reshape(q27.shape[:-1] + (20,))


def T7(p):
    m = np.zeros(p.shape[:-1] + (4, 4))
    m[..., :3, :3] = R.from_quat(p[..., [4, 5, 6, 3]].reshape(-1, 4)).as_matrix().reshape(p.shape[:-1] + (3, 3))
    m[..., :3, 3] = p[..., :3]
    m[..., 3, 3] = 1
    return m


def X_from6(x):
    X = np.eye(4)
    X[:3, :3] = R.from_rotvec(x[3:6]).as_matrix()
    X[:3, 3] = x[:3]
    return X


class Retargeter:
    def __init__(self, hand, side, X=None):
        self.src, self.dst = HandFK('wuji1', side), HandFK(hand, side)
        self.X = np.eye(4) if X is None else np.asarray(X)

    def target(self, q1):
        P1 = self.src.points(self.src.clip(q1))
        return P1, thumb_dists(P1)

    def mapped(self, q2):
        P2 = self.dst.points(q2)
        return P2 @ self.X[:3, :3].T + self.X[:3, 3]

    def resid(self, q2, P1, d1, qprev):
        P = self.mapped(q2)
        r = [(np.sqrt(PW)[:, None] * (P - P1)).ravel(), np.sqrt(W_PINCH) * (thumb_dists(P) - d1)]
        if qprev is not None:
            r.append(W_SMOOTH * (q2 - qprev))
        return np.concatenate(r)

    def solve(self, q1, q0, qprev=None, nfev=40):
        P1, d1 = self.target(q1)
        q0 = np.clip(q0, self.dst.lo + 1e-6, self.dst.hi - 1e-6)
        s = least_squares(self.resid, q0, args=(P1, d1, qprev), bounds=(self.dst.lo, self.dst.hi),
                          max_nfev=nfev, x_scale=0.3, diff_step=1e-4)
        return s.x

    def check(self, q1, q2):
        P1 = self.src.points(self.src.clip(q1))
        P2 = self.mapped(q2)
        tip_err = np.linalg.norm(tips(P2) - tips(P1), axis=1)
        dist_err = thumb_dists(P2) - thumb_dists(P1)
        cosang = np.clip(np.sum(tip_dirs(P2) * tip_dirs(P1), axis=1), -1, 1)
        return tip_err, dist_err, np.degrees(np.arccos(cosang))


# ---------------------------------------------------------------- episode selection
def task_episodes(states, tid):
    spec = TASKS[tid]
    have = {int(p.stem.split('-')[1]) for p in Path(states).glob('states-*.zip')}
    eps = [i for i in range(spec['first'], spec['first'] + spec['count']) if i // 200 in have]
    z = zipfile.ZipFile(Path(states) / 'render-inputs.zip')
    rows = []
    for i in eps:
        d = json.loads(z.read(f'e{i:06d}.json'))
        rows.append(dict(episode=f'e{i:06d}', construction_seed=d['construction_seed'], reset_seed=d['episode_reset_seed']))
    return rows


def select(states, tid, n):
    """n episodes, grouped by construction seed (largest groups first, episode order inside a group)."""
    rows = task_episodes(states, tid)
    cnt = Counter(r['construction_seed'] for r in rows)
    order = {s: k for k, (s, _) in enumerate(cnt.most_common())}
    rows.sort(key=lambda r: (order[r['construction_seed']], r['episode']))
    return rows[:n]


# ---------------------------------------------------------------- phases
def phases(q1, palm, tool, release_open=0.5, min_close=8):
    """Phase boundaries from the measured states of one active side.
    closure = mean flex of the hand; grasp = first frame closure >= 60% of its max while the palm is within 0.15 m
    of the tool; move = first frame after grasp + min_close at which the tool moved > 1 cm from its pose at the grasp
    frame (tool pushes/turns before the grasp do not count); release = last frame closure >= 50% of max."""
    c = q1[:, FLEX].mean(1)
    cmax = c.max()
    n = len(c)
    near = np.linalg.norm(palm[:, :3] - tool[:, :3], axis=1) < 0.15
    idx = np.where((c >= 0.6 * cmax) & near)[0]
    tg = int(idx[0]) if len(idx) else n // 3
    disp = np.linalg.norm(tool[:, :3] - tool[min(tg, n - 1), :3], axis=1)
    mv = np.where((disp > 0.01) & (np.arange(n) >= tg + min_close))[0]
    tm = int(mv[0]) if len(mv) else min(tg + 15, n - 1)
    held = np.where(c >= release_open * cmax)[0]
    tr = int(held[-1]) if len(held) else n - 1
    return dict(grasp=tg, move=tm, release=tr, closure=c.tolist())


# ---------------------------------------------------------------- build
def build_one(args):
    states, hand, X, tid, row, out = args
    try:
        return _build_one(states, hand, X, tid, row, out)
    except Exception as exc:  # report, keep the others
        import traceback
        return dict(episode=row['episode'], error=repr(exc), tb=traceback.format_exc())


def _build_one(states, hand, X, tid, row, out):
    meta, st = read_episode(states, row['episode'])
    spec = TASKS[tid]
    bodies, arts = meta['rigid_body_names'], meta['articulation_names']
    tcp = st['physx_tcp_state'][:, :, :7]
    q = st['physx_robot_joint_position']
    sides = meta['robot_sides']
    T = len(tcp)
    rec = dict(episode=row['episode'], construction_seed=row['construction_seed'], reset_seed=row['reset_seed'],
               frames=T, task=spec['task'], tid=tid, hand=hand, sides=list(spec['sides']))
    arrays = {}
    objects = {}
    for side, roles in spec['sides'].items():
        for role, ref in roles.items():
            if ref is None:
                continue
            kind, i, name = resolve(ref, bodies, arts)
            arr = st['physx_task_rigid_body_state'] if kind == 'body' else st['physx_task_articulation_root_state']
            objects[name] = (kind, i)
            arrays[f'{side}_{role}'] = arr[:, i, :7]
            rec[f'{side}_{role}_name'] = name
            rec[f'{side}_{role}_kind'] = kind
    for k in ('physx_task_rigid_body_state', 'physx_task_articulation_root_state'):
        if k in st and st[k].size:
            arrays[k] = st[k][:, :, :7]
    if 'physx_task_articulation_dof_position' in st and st['physx_task_articulation_dof_position'].size:
        arrays['art_dof'] = st['physx_task_articulation_dof_position'][:, :, :]
    rec['rigid_body_names'], rec['articulation_names'] = bodies, arts
    summary = {}
    for side in spec['sides']:
        si = sides.index(side)
        q1 = hand20(q[:, si])
        palm = tcp[:, si]
        arrays[f'{side}_palm'] = palm
        arrays[f'{side}_q1'] = q1
        rt = Retargeter(hand, side, X[side])
        q2 = np.zeros_like(q1)
        qp = np.clip(q1[0], rt.dst.lo, rt.dst.hi)
        for t in range(T):
            qp = rt.solve(q1[t], qp, qprev=qp if t else None, nfev=60 if t == 0 else 25)
            q2[t] = qp
        arrays[f'{side}_q2'] = q2
        te, de, ae = np.zeros((T, 5)), np.zeros((T, 4)), np.zeros((T, 5))
        for t in range(T):
            te[t], de[t], ae[t] = rt.check(q1[t], q2[t])
        arrays[f'{side}_tip_err'], arrays[f'{side}_pinch_err'], arrays[f'{side}_dir_err'] = te, de, ae
        if 'tool' in spec['sides'][side]:
            ph = phases(q1, palm, arrays[f'{side}_tool'])
        else:
            ph = phases(q1, palm, arrays[f'{side}_anchor'])
        rec[f'{side}_phases'] = {k: v for k, v in ph.items() if k != 'closure'}
        arrays[f'{side}_closure'] = np.asarray(ph['closure'])
        g = slice(ph['grasp'], max(ph['release'], ph['grasp'] + 1))
        summary[side] = dict(
            tip_err_mm_mean=(te.mean(0) * 1e3).round(1).tolist(), tip_err_mm_p95=(np.percentile(te, 95, 0) * 1e3).round(1).tolist(),
            pinch_err_mm_mean=(np.abs(de).mean(0) * 1e3).round(1).tolist(),
            pinch_err_mm_max=(np.abs(de).max(0) * 1e3).round(1).tolist(),
            dir_err_deg_mean=ae.mean(0).round(1).tolist(), dir_err_deg_p95=np.percentile(ae, 95, 0).round(1).tolist(),
            held_tip_err_mm_mean=(te[g].mean(0) * 1e3).round(1).tolist(),
            held_pinch_err_mm_mean=(np.abs(de[g]).mean(0) * 1e3).round(1).tolist(),
            held_dir_err_deg_mean=ae[g].mean(0).round(1).tolist())
    rec['retarget_check'] = summary
    rec['X'] = {s: np.asarray(X[s]).tolist() for s in spec['sides']}
    out = Path(out)
    np.savez_compressed(out / f"{row['episode']}.npz", **arrays)
    (out / f"{row['episode']}.json").write_text(json.dumps(rec))
    return dict(episode=row['episode'], check=summary)


# ---------------------------------------------------------------- X (palm offset)
def solve_xpalm(states, hand, side, per_task=8, frames_per_ep=12, rounds=3):
    """One palm offset X for (hand, side): alternate per-frame q2 IK and a 6-dof X fit over closed-hand frames
    (and some open frames) of all tasks that use this side."""
    rt = Retargeter(hand, side)
    samples = []
    for tid, spec in TASKS.items():
        if side not in spec['sides']:
            continue
        for row in select(states, tid, per_task):
            meta, st = read_episode(states, row['episode'])
            q1 = hand20(st['physx_robot_joint_position'][:, meta['robot_sides'].index(side)])
            c = q1[:, FLEX].mean(1)
            closed = np.argsort(-c)[:frames_per_ep * 3][::3]
            opened = np.argsort(c)[:frames_per_ep // 3]
            samples += [q1[t] for t in np.r_[closed, opened]]
    tg = [rt.target(q) for q in samples]
    qs = [np.clip(q, rt.dst.lo, rt.dst.hi) for q in samples]
    x = np.zeros(6)
    for _ in range(rounds):
        rt.X = X_from6(x)
        qs = [rt.solve(q1, q0, nfev=80) for q1, q0 in zip(samples, qs)]
        P2s = [rt.dst.points(q) for q in qs]

        def resid(xx):
            Xx = X_from6(xx)
            r = [(np.sqrt(PW)[:, None] * ((P2 @ Xx[:3, :3].T + Xx[:3, 3]) - P1)).ravel() for P2, (P1, _) in zip(P2s, tg)]
            r.append(0.02 * xx[3:])
            return np.concatenate(r)
        x = least_squares(resid, x, bounds=([-0.05] * 3 + [-0.6] * 3, [0.05] * 3 + [0.6] * 3)).x
    rt.X = X_from6(x)
    errs = np.array([rt.check(q1, q2)[0] for q1, q2 in zip(samples, qs)]) * 1e3
    return dict(hand=hand, side=side, X=rt.X.tolist(), x6=x.tolist(), n_frames=len(samples),
                sample_tip_err_mm_mean=errs.mean(0).round(1).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['xpalm', 'build'])
    ap.add_argument('--states', required=True)
    ap.add_argument('--hand', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--xpalm')
    ap.add_argument('--task')
    ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    if a.mode == 'xpalm':
        res = {side: solve_xpalm(a.states, a.hand, side) for side in ('right', 'left')}
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps({s: (r['x6'], r['sample_tip_err_mm_mean']) for s, r in res.items()}))
        return
    xp = json.loads(Path(a.xpalm).read_text())
    X = {s: np.asarray(xp[s]['X']) for s in xp}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = select(a.states, a.task, a.n)
    (out / 'episodes.json').write_text(json.dumps(rows, indent=1))
    todo = [r for r in rows if not (out / f"{r['episode']}.json").exists()]
    with Pool(a.jobs) as pool:
        pool.map(build_one, [(a.states, a.hand, X, a.task, r, str(out)) for r in todo])
    res = []
    for r in rows:   # aggregate over everything built (this and earlier calls)
        f = out / f"{r['episode']}.json"
        res.append(dict(episode=r['episode'], check=json.loads(f.read_text())['retarget_check']) if f.exists()
                   else dict(episode=r['episode'], error='missing', tb=''))
    bad = [r for r in res if 'error' in r]
    for b in bad:
        print('ERROR', b['episode'], b['error'], b['tb'][-600:])
    ok = [r for r in res if 'error' not in r]
    agg = {}
    for side in TASKS[a.task]['sides']:
        agg[side] = {k: np.round(np.mean([r['check'][side][k] for r in ok], 0), 1).tolist() for k in ok[0]['check'][side]}
    (out / 'retarget_check.json').write_text(json.dumps(dict(hand=a.hand, task=a.task, n=len(ok), mean_over_episodes=agg,
                                                             per_episode={r['episode']: r['check'] for r in ok}), indent=1))
    print(json.dumps(dict(task=a.task, hand=a.hand, n=len(ok), errors=len(bad), check=agg)))


if __name__ == '__main__':
    main()
