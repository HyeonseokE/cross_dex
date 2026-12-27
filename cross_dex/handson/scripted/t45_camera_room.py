"""t45: where the two wrist cameras are in the recorded states: lens height over the table top, lens against the pot (distance to its wall; below the rim within
it). The cameras have no collision shape in the simulator. Needs only stored states; same mount and jitter as render_dataset.py (from t47_camera_room.py).
Usage: t45_camera_room.py author | t45_camera_room.py <set dir> [...]"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

H = Path(__file__).resolve().parents[4] / 'handson'; C = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(C), str(H / 'handson'), str(H / 'scripts' / 'physx_wuji1')]
from cross_dex.handson.scripted.t45_paired import TOP, hull_depth, load  # noqa: E402

A = Path('/workspace/datasets/handson/physx_wuji1/physx_wuji1_states')
RIM = .0726         # rim of the pot over its origin (m)
W = lambda q: R.from_quat(np.asarray(q, float)[..., [1, 2, 3, 0]])  # noqa: E731


def lens(N, w, p):
    J = np.eye(4)
    J[:3, :3], J[:3, 3] = W(w['quaternion_wxyz']).as_matrix(), w['translation_m']
    return p[:, :3] + W(p[:, 3:7]).apply((N @ J)[:3, 3])


def main():
    from handson.evaluation import camera_contracts
    from states import read_episode
    rz = zipfile.ZipFile(A / 'render-inputs.zip')
    camera_contracts.use(json.loads(rz.read('e005600.json'))['public_task'], None).__enter__()
    C = camera_contracts.current()['cameras']
    N = {s: np.asarray(C[f'wrist_{s}']['nominal_camera_to_palm_opengl'], float) for s in ('right', 'left')}
    for a in sys.argv[1:]:
        if a == 'author':
            L = [(e, e, None) for e in range(5600, 5900)]
        else:
            d = next(Path(a).glob('physx_*_states'))
            L = [(m['episode_index'], m['reference_wuji1_episode'], d / f"e{m['episode_index']:06d}.npz") for m in map(json.loads, open(Path(a) / 'source_manifest.jsonl'))]
        X = {}
        for i, e, f in L:
            z, w = read_episode(str(A), f'e{e:06d}')[1] if f is None else np.load(f), json.loads(rz.read(f'e{e:06d}.json'))['cameras']
            pot = z['physx_task_rigid_body_state'][:, 0, :7].astype(float)
            for k, s in enumerate(('right', 'left')):
                c = lens(N[s], w[f'wrist_{s}'], z['physx_tcp_state'][:, k, :7].astype(float))
                q = W(pot[:, 3:7]).inv().apply(c - pot[:, :3])
                h, r = 1e3 * (c[:, 2] - TOP), np.linalg.norm(q[:, :2], axis=1)
                near = np.where((r < .2) & (q[:, 2] < .2))[0]
                g = 1e3 * hull_depth('dutch_oven', q[near]) if len(near) else np.array([200.])
                inside = int(((r < .1) & (q[:, 2] < RIM)).sum())
                X.setdefault(s, []).append((i, e, float(h.min()), int(h.argmin()), int((h < 0).sum()), float(np.min(g)), int((np.asarray(g) < 0).sum()), inside, len(c)))
        for s, v in X.items():
            h, g = np.array([x[2] for x in v]), np.array([x[5] for x in v])
            print(Path(a).name, s, len(v), 'lens over the table mm: least %.0f, 1 %% %.0f, median %.0f' % (h.min(), np.quantile(h, .01), np.median(h)), '| to the pot wall mm: least %.0f, 1 %% %.0f' % (g.min(), np.quantile(g, .01)),
                  '| under the table', int((h < 0).sum()), 'in the pot wall', int((g < 0).sum()), 'below the rim inside', sum(x[7] > 0 for x in v))
            print('   lowest (episode, layout, mm, step):', [(x[0], x[1], round(x[2]), x[3]) for x in sorted(v, key=lambda x: x[2])[:4]], 'nearest to the pot (episode, layout, mm, steps in it, inside):', [(x[0], x[1], round(x[5]), x[6], x[7]) for x in sorted(v, key=lambda x: x[5])[:6]])


if __name__ == '__main__':
    main()
