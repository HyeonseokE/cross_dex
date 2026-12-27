"""t45 probe: contact-sensor binding per hand, t0 layout vs author episodes, object geometry, palm frames.
Usage: run.sh t45_probe.py --hand wuji2 --out <dir> --author author_t45.json --n 50
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import reset_episode, jdump, prim_bbox_in, pose_T  # noqa: E402
from t45_common import build_env  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--author', required=True)
    ap.add_argument('--n', type=int, default=50)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    eps = json.loads(Path(a.author).read_text())['episodes'][:a.n]
    env, wrapped, contract = build_env(a.hand, a.out, cameras=False)
    rep = dict(hand=a.hand)
    try:
        rep['contact'] = {}
        for side in ('left', 'right'):
            v = env._b320_contact_views.get(side)
            rep['contact'][side] = dict(bound=v is not None, sensor_count=int(v.sensor_count) if v is not None else 0,
                                        filter_count=int(v.filter_count) if v is not None else 0,
                                        filters=env._hand_body_paths(side))
        rep['warnings'] = list(getattr(env, '_task_state_warnings', []) or [])[:20]
        rows = []
        for i, e in enumerate(eps):
            reset_episode(env, wrapped, contract, e['reset_seed'], a.out / 'eps' / f'ep{i:03d}')
            pot, spoon, lid = (np.asarray(env._pose(n), float) for n in ('dutch_oven', 'spoon', 'dutch_oven_lid'))
            ap0, as0 = np.asarray(e['pot0']), np.asarray(e['spoon0'])
            row = dict(i=i, episode=e['episode'], seed=e['reset_seed'], pot=pot.tolist(), spoon=spoon.tolist(), lid=lid.tolist(),
                       pot_err_m=float(np.linalg.norm(pot[:3] - ap0[:3])), spoon_err_m=float(np.linalg.norm(spoon[:3] - as0[:3])),
                       pot_rot_err_deg=float(np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(pot[3:], ap0[3:]))))))),
                       spoon_rot_err_deg=float(np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(spoon[3:], as0[3:]))))))))
            if i == 0:
                from handson.eef52 import live_state
                s, ev = live_state(env)
                rep['palm_t0'] = {k: ev[k]['palm_wxyz'] for k in ev}
                rep['eef52_t0'] = np.asarray(s[0]).tolist()
                for n in ('spoon', 'dutch_oven', 'dutch_oven_lid'):
                    bb = prim_bbox_in(env, n, pose_T(np.asarray(env._pose(n), float)))
                    rep[f'bbox_{n}'] = None if bb is None else bb.tolist()
                rep['metrics_t0'] = {k: (v if isinstance(v, (int, float, bool, str)) else str(v)) for k, v in env._metrics(update=False).items()}
                rep['success_labels'] = list(env._b320_contract.success_labels)
                rep['stable_frames'] = int(env._b320_contract.stable_frames)
                rep['time_limit'] = float(env._time_limit)
            rows.append(row)
            print('T45 PROBE', json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k.endswith('err_m') or k.endswith('deg') or k == 'i'}), flush=True)
        rep['layouts'] = rows
        for k in ('pot_err_m', 'spoon_err_m', 'pot_rot_err_deg', 'spoon_rot_err_deg'):
            v = np.array([r[k] for r in rows])
            rep[k + '_summary'] = dict(max=float(v.max()), median=float(np.median(v)))
        jdump(a.out / 'probe.json', rep)
        print('T45 PROBE DONE', json.dumps({k: v for k, v in rep.items() if k.endswith('summary') or k in ('contact', 'palm_t0', 'stable_frames', 'time_limit')}, default=str)[:3000], flush=True)
        for n in ('spoon', 'dutch_oven'):
            print('BBOX', n, rep.get(f'bbox_{n}'))
    finally:
        wrapped.close()


if __name__ == '__main__':
    main()
