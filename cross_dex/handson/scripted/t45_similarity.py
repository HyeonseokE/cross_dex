"""t45: how close a rollout is to the author demo of the same layout. Usage: t45_similarity.py <states dir> <batch dir> [<batch dir> ...]
Per episode: length; at the lift: palm in the spoon frame (cm, deg); while stirring: spoon tilt, head radius and height (rollout / author),
turning speed; right-palm path (both resampled to 100 points from the start to the end of stirring): mean distance (cm)."""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'handson' / 'scripts' / 'physx_wuji1'))
from states import read_episode  # noqa: E402

W = lambda q: R.from_quat(np.asarray(q)[..., [4, 5, 6, 3]])  # noqa: E731


def features(spoon, pot, palm):
    n = len(spoon)
    L = int(np.argmax(spoon[:, 2] > spoon[0, 2] + .01))
    h = spoon[:, :3] + W(spoon).apply([0, 0, -.1]) - pot[:, :3]
    rad, a = np.linalg.norm(h[:, :2], axis=1), np.unwrap(np.arctan2(h[:, 1], h[:, 0]))
    ring = (rad < .07) & (h[:, 2] < .13)
    w = np.degrees(np.abs(a[45:] - a[:-45]))
    st = next((i for i in range(L + 10, n - 45) if w[i] > 150 and ring[i:i + 45].mean() > .9), None)
    f = dict(n=n, L=L, st=st, palm=palm[:, :3], rel=(W(spoon[L]).inv().apply(palm[L, :3] - spoon[L, :3]), W(spoon[L]).inv() * W(palm[L])))
    if st is not None:
        z = W(spoon[st:]).apply([0, 0, 1.])[:, 2]
        f.update(tilt=np.degrees(np.arccos(np.median(z))), rho=1e3 * np.median(rad[st:]), dz=1e3 * np.median(h[st:, 2]), deg=np.median(np.abs(np.degrees(np.diff(a[st:])))))
    return f


def main():
    root = sys.argv[1]
    for b in sys.argv[2:]:
        rows = []
        for d in sorted(glob.glob(b + '/p*/e0*')):
            ep = Path(d).name.split('_')[0]
            if not (Path(d) / 'summary.json').exists() or not json.loads((Path(d) / 'summary.json').read_text())['success']:
                continue
            z = np.load(d + '/rollout.npz')
            m, s = read_episode(root, ep)
            rb, i = m['rigid_body_names'], m['robot_sides'].index('right')
            g = lambda k: s['physx_task_rigid_body_state'][:, [j for j, x in enumerate(rb) if x.endswith('/' + k)][0], :7]  # noqa: E731
            A, B = features(g('spoon'), g('dutch_oven'), s['physx_tcp_state'][:, i, :7]), features(z['spoon'], z['pot'], z['palm_r'])
            res = lambda f: np.array([np.interp(np.linspace(0, f['n'] - 1, 100), np.arange(f['n']), f['palm'][:, k]) for k in range(3)]).T  # noqa: E731
            rows.append(dict(ep=ep, n=B['n'], n_a=A['n'], lift=B['L'], lift_a=A['L'], stir=B['st'], stir_a=A['st'], grip_cm=100 * np.linalg.norm(A['rel'][0] - B['rel'][0]),
                             grip_deg=np.degrees((A['rel'][1].inv() * B['rel'][1]).magnitude()), path_cm=100 * np.linalg.norm(res(A) - res(B), axis=1).mean(),
                             **{k + x: f.get(k, np.nan) for k in ('tilt', 'rho', 'dz', 'deg') for x, f in (('', B), ('_a', A))}))
        print('==', b, len(rows), 'successes')
        for r in rows:
            print('  ', ' '.join(f'{k}={v:.0f}' if isinstance(v, (int, float, np.floating, np.integer)) else f'{k}={v}' for k, v in r.items()))
        if rows:
            print('  median', ' '.join(f'{k}={np.nanmedian([np.nan if r[k] is None else r[k] for r in rows]):.1f}' for k in rows[0] if k != 'ep'))


if __name__ == '__main__':
    main()
