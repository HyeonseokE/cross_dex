"""t37 reset-residue probe: does state survive env.reset between episodes of one process?

Runs one episode N times in one process (same seed, same params), snapshots every numeric state it can read right after
reset (scene articulations / rigid objects / sensors data, PhysX views, env instance attributes), and diffs repeat k
against repeat 0. Also records the per-step trajectory (t37_aspire run_episode output) so the first divergence step can
be compared with a fresh-process run of the same episode. Read only: nothing in the env is changed.
Usage: t37_resetprobe.py --hand H --out DIR --seed S --episode E --rtref .. --stats .. [--params P] [--repeats 3]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t37_aspire as A  # noqa: E402

SNAPS = []


def _np(v):
    try:
        import torch
        if isinstance(v, torch.Tensor):
            return v.detach().float().cpu().numpy() if v.numel() < 2_000_000 else None
    except Exception:
        pass
    if isinstance(v, np.ndarray):
        return v.astype(np.float64) if v.dtype.kind in 'fiub' and v.size < 2_000_000 else None
    if isinstance(v, (bool, int, float, np.number)):
        return np.asarray(float(v))
    if isinstance(v, (list, tuple)) and 0 < len(v) < 10000 and all(isinstance(x, (bool, int, float, np.number)) for x in v):
        return np.asarray(v, dtype=np.float64)
    return None


def snap(env):
    out = {}
    u = getattr(env, 'unwrapped', env)
    sc = getattr(u, 'scene', None)
    if sc is not None:
        for kind in ('articulations', 'rigid_objects', 'sensors'):
            for name, obj in dict(getattr(sc, kind, {}) or {}).items():
                data = getattr(obj, 'data', None)
                for at in dir(data) if data is not None else ():
                    if at.startswith('_'):
                        continue
                    try:
                        a = _np(getattr(data, at))
                    except Exception:
                        continue
                    if a is not None:
                        out[f'{kind}.{name}.data.{at}'] = a
                view = getattr(obj, 'root_physx_view', None)
                for g in ('get_dof_positions', 'get_dof_velocities', 'get_dof_position_targets', 'get_dof_velocity_targets',
                          'get_dof_actuation_forces', 'get_link_velocities', 'get_velocities', 'get_transforms', 'get_root_velocities'):
                    try:
                        a = _np(getattr(view, g)())
                    except Exception:
                        continue
                    if a is not None:
                        out[f'{kind}.{name}.view.{g}'] = a
    for at, v in vars(u).items():
        a = _np(v)
        if a is not None:
            out[f'env.{at}'] = a
        elif isinstance(v, dict) and len(v) < 500:
            for k2, v2 in v.items():
                a = _np(v2)
                if a is not None:
                    out[f'env.{at}[{k2}]'] = a
    return out


def diff(a, b):
    rows = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            rows.append((k, 'missing'))
            continue
        x, y = a[k], b[k]
        if x.shape != y.shape:
            rows.append((k, f'shape {x.shape} vs {y.shape}'))
            continue
        d = float(np.nanmax(np.abs(x - y))) if x.size else 0.0
        if d > 1e-6 or (np.isnan(x) != np.isnan(y)).any():
            rows.append((k, f'maxdiff {d:.3g} (|a|max {float(np.nanmax(np.abs(x))) if x.size else 0:.3g})'))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--episode', required=True)
    ap.add_argument('--rtref', required=True); ap.add_argument('--stats', required=True)
    ap.add_argument('--params', default=None); ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--construction-seed', type=int, default=673163827)
    ap.add_argument('--max-steps', type=int, default=777)
    a = ap.parse_args()
    orig_reset = A.reset_episode

    def reset_hook(task, env, wrapped, contract, seed, ep_out):
        r = orig_reset(task, env, wrapped, contract, seed, ep_out)
        SNAPS.append(snap(env))
        return r
    A.reset_episode = reset_hook
    p = json.loads(json.dumps(A.DEFAULT))
    if a.params:
        over = json.loads(Path(a.params).read_text()); p.update(over.get('common', {})); p.update(over.get(a.hand, {}))
    p['_grip'] = json.loads(Path(p['grip_file'].format(hand=a.hand)).read_text()) if p.get('grip_file') else None
    rtref = Path(a.rtref.format(hand=a.hand))
    good = {e for e, r in json.loads(Path(a.stats).read_text()).items() if r['attempts'] == 1}
    keys = {}
    for f in sorted(rtref.glob('e*.npz')):
        z = np.load(f)
        keys[f.stem] = A.start_key(A.T(z['right_tool'][0]), A.T(z['right_goal'][0]))
    m0 = json.loads((rtref / f'{a.episode}.json').read_text())
    names = {'bottle': m0['right_goal_name'], 'brush': m0['right_tool_name']}
    a.out.mkdir(parents=True, exist_ok=True)
    import os
    import shutil
    ws = Path(os.environ.get('WORKSPACE', '/workspace'))
    bdir = ws / '.cache' / 'crosshand_t37a_build' / f'probe_{a.out.name}'
    bdir.mkdir(parents=True, exist_ok=True)
    A.watchdog(600)
    env, wrapped, contract = A.build_env(A.TASK, a.hand, bdir, a.construction_seed, cameras=False)
    try:
        res = []
        for i in range(a.repeats):
            src = A.pick_ref(p, rtref, a.episode, keys, good)
            r = A.run_episode(env, wrapped, contract, a.seed, p, A.Ref(rtref, src), a.hand, names, a.out / f'rep{i}', a.max_steps, 278)
            res.append({k: r.get(k) for k in ('success', 'failure', 'stage_right', 'progress_max', 'path_max', 'disp_max')})
            print('T37R EP', i, json.dumps(res[-1], default=str), flush=True)
        report = {'results': res, 'n_keys': len(SNAPS[0]) if SNAPS else 0, 'diffs': {}}
        for i in range(1, len(SNAPS)):
            report['diffs'][f'rep{i}_vs_rep0'] = diff(SNAPS[0], SNAPS[i])
        np.savez_compressed(a.out / 'snaps.npz', **{f'{i}|{k}': v for i, s in enumerate(SNAPS) for k, v in s.items()})
        (a.out / 'reset_diff.json').write_text(json.dumps(report, indent=1, default=str))
        for k, rows in report['diffs'].items():
            print('T37R DIFF', k, len(rows), flush=True)
            for row in rows[:80]:
                print('T37R   ', row, flush=True)
        print('T37R DONE', flush=True)
    finally:
        shutil.rmtree(bdir, ignore_errors=True)
        os._exit(0)


if __name__ == '__main__':
    main()
