"""Replay the author's EEF52 COMMANDS (LeRobot 'action', not measured states) on a hand, open loop from the seeded reset,
frames 0..lift+30: hand wuji1 = control (does the author recording lift the spoon here?), wuji2/sharpa = same commands
(hand20 copied 1:1). Modes: world (as recorded) / spoon (right palm command re-anchored to our measured spoon).
Usage: run.sh t45_author_cmd.py --hand wuji2 --out <dir> --states <dir> --eef52 <dir> --episode e005600 --seed <reset seed>"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE.parents[3] / 'handson' / 'scripts' / 'physx_wuji1'))
from common import reset_episode  # noqa: E402
from t45_common import build_env  # noqa: E402
from states import read_episode  # noqa: E402


def T6(a):
    m = np.eye(4); m[:3, :3] = R.from_rotvec(a[3:6]).as_matrix(); m[:3, 3] = a[:3]; return m


def T7(p):
    m = np.eye(4); m[:3, :3] = R.from_quat(np.asarray(p)[[4, 5, 6, 3]]).as_matrix(); m[:3, 3] = p[:3]; return m


RANGE = dict(dx=(-0.03, 0.03), dy=(-0.03, 0.03), dz=(-0.03, 0.03), rx=(-15, 15), ry=(-15, 15), rz=(-15, 15),
             f1=(-0.3, 0.5), f2=(-0.2, 0.2), f3=(-0.2, 0.7), f4=(-0.2, 0.7), t1=(-0.4, 0.4), t2=(-0.4, 0.4),
             t3=(-0.3, 0.6), t4=(-0.3, 0.6), scale=(0.8, 1.4))
WIDE = dict(RANGE, dz=(-0.05, 0.03), f1=(-0.3, 0.8), f3=(-0.2, 0.9), t1=(-0.8, 0.8), t2=(-0.8, 0.8), scale=(0.8, 1.6))


def sample_around(rng, centers, frac=0.2):
    c = centers[rng.integers(len(centers))]
    return {k: float(np.clip(c[k] + rng.normal(0, frac * (hi - lo)), lo - 0.5 * (hi - lo), hi + 0.5 * (hi - lo))) for k, (lo, hi) in RANGE.items()}


def sample_wide(rng):
    return {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in WIDE.items()}


def sample(rng):
    return dict(dx=rng.uniform(-0.03, 0.03), dy=rng.uniform(-0.03, 0.03), dz=rng.uniform(-0.03, 0.03),
                rx=rng.uniform(-15, 15), ry=rng.uniform(-15, 15), rz=rng.uniform(-15, 15),
                f1=rng.uniform(-0.3, 0.5), f2=rng.uniform(-0.2, 0.2), f3=rng.uniform(-0.2, 0.7), f4=rng.uniform(-0.2, 0.7),
                t1=rng.uniform(-0.4, 0.4), t2=rng.uniform(-0.4, 0.4), t3=rng.uniform(-0.3, 0.6), t4=rng.uniform(-0.3, 0.6),
                scale=rng.uniform(0.8, 1.4))


def apply(u, v, ramp):
    """palm offset in the palm's own frame; hand20 = scale*cmd + bias (fingers 2-5 share f1..f4, thumb t1..t4)."""
    Tp = T6(u[0:6]); D = np.eye(4); D[:3, :3] = R.from_euler('xyz', [v['rx'], v['ry'], v['rz']], degrees=True).as_matrix()
    D[:3, 3] = [v['dx'], v['dy'], v['dz']]
    Tp = Tp @ D
    u = u.copy(); u[0:3] = Tp[:3, 3]; u[3:6] = R.from_matrix(Tp[:3, :3]).as_rotvec()
    b = np.array([v['t1'], v['t2'], v['t3'], v['t4']] + [v['f1'], v['f2'], v['f3'], v['f4']] * 4)
    h = u[6:26]
    u[6:26] = h + ramp * ((v['scale'] - 1.0) * h + b)
    return u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--states', required=True); ap.add_argument('--eef52', required=True)
    ap.add_argument('--episode', default='e005600'); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--rtref', default='', help='dir with <episode>.npz kinematic retarget (right_palm wxyz, right_q1/q2): grid q x squeeze')
    ap.add_argument('--centers', default='', help='json list of variant dicts to sample around (CEM step)')
    ap.add_argument('--wide', action='store_true')
    ap.add_argument('--png-frames', default='')
    ap.add_argument('--n', type=int, default=0); ap.add_argument('--rng', type=int, default=0)
    ap.add_argument('--modes', default='world,spoon'); ap.add_argument('--extra', type=int, default=30)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    _, st = read_episode(a.states, a.episode)
    rb = st['physx_task_rigid_body_state']
    act = np.load(Path(a.eef52) / f'{a.episode}.npz')['actions']
    lift = int(np.argmax(rb[:, 2, 2] > rb[0, 2, 2] + 0.01)); end = min(lift + a.extra, len(act) - 1)
    pf = [int(x) for x in a.png_frames.split(',') if x]
    env, wrapped, contract = build_env(a.hand, a.out, cameras=bool(pf))
    if pf:
        from handson.evaluation.cameras import render_probe
        from handson.evaluation.native import capture
    from handson.eef52 import EEF52Control
    res = []
    try:
        rng = np.random.default_rng(a.rng)
        centers = json.loads(Path(a.centers).read_text()) if a.centers else None
        smp = (lambda: sample_around(rng, centers)) if centers else (lambda: sample_wide(rng)) if a.wide else (lambda: sample(rng))
        runs = [(m, None) for m in a.modes.split(',')] if not a.n else [('spoon', smp()) for _ in range(a.n)]
        rt = None
        if a.rtref:
            rt = np.load(Path(a.rtref) / f'{a.episode}.npz')
            runs = [('spoon', dict(rt=k, sq=sq)) for k in ('right_q2', 'right_q1') for sq in (0.0, 0.15, 0.3, 0.45)] if not a.n else \
                [('spoon', dict(smp(), rt='right_q1', sq=0.0)) for _ in range(a.n)]
        SQ = np.array([1.0, 0.0, 1.0, 1.0] * 5)
        for mode, v in runs:
            reset_episode(env, wrapped, contract, a.seed, a.out / 'ep')
            ctl = EEF52Control(env)
            z0 = float(env._pose('spoon')[2]); ps0 = np.asarray(env._pose('spoon'), float)
            zmax = 0.0; fmax = 0.0; roll = 0.0
            for i in range(end + 1):
                u = act[i].copy()
                if mode == 'spoon':   # author spoon at the pre-action state of frame i -> our measured spoon
                    Tr = T7(env._pose('spoon')) @ np.linalg.inv(T7(rb[i, 2, :7])) @ T6(u[0:6])
                    u[0:3] = Tr[:3, 3]; u[3:6] = R.from_matrix(Tr[:3, :3]).as_rotvec()
                if v is not None and 'rt' in v:
                    Tp = T7(rt['right_palm'][i])
                    Tp = T7(env._pose('spoon')) @ np.linalg.inv(T7(rb[i, 2, :7])) @ Tp
                    u[0:3] = Tp[:3, 3]; u[3:6] = R.from_matrix(Tp[:3, :3]).as_rotvec()
                    u[6:26] = rt[v['rt']][i] + v['sq'] * SQ * min(1.0, max(0.0, (i - (lift - 15)) / 8))
                    if 'dx' in v:
                        u = apply(u, v, min(1.0, max(0.0, (i - (lift - 35)) / 15)))
                elif v is not None:
                    u = apply(u, v, min(1.0, max(0.0, (i - (lift - 35)) / 15)))
                ctl.step(u)
                if pf and i in pf:
                    render_probe(env, dict(task='t45_stir_pot', paper_variant=None), a.out, i, a.seed, f'{mode}_f{i:03d}', capture)
                p = np.asarray(env._pose('spoon'), float)
                zmax = max(zmax, p[2] - z0); fmax = max(fmax, float(env._b320_contact_force['right']))
                roll = max(roll, float(np.degrees((R.from_quat(ps0[[4, 5, 6, 3]]).inv() * R.from_quat(p[[4, 5, 6, 3]])).magnitude())))
            r = dict(hand=a.hand, episode=a.episode, mode=mode, v=v, lift_frame=lift, end=end, spoon_rise_max=round(zmax, 3),
                     spoon_rise_end=round(float(env._pose('spoon')[2]) - z0, 3), author_rise_end=round(float(rb[end, 2, 2] - rb[0, 2, 2]), 3),
                     roll_max_deg=round(roll), force_max=round(fmax, 1))
            res.append(r); print('ACMD', json.dumps(r), flush=True)
        (a.out / 'author_cmd.json').write_text(json.dumps(res))
        print('T45A PROC DONE', flush=True)
    finally:
        import os
        os._exit(0)


if __name__ == '__main__':
    main()
