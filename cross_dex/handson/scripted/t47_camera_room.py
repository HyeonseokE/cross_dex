"""Right wrist camera against the table in t47 recordings: height of the lens over the table top per step (the camera has no collision shape in the simulator; the author's
recordings use the same mount). t47_camera_room.py author <first> <last> | t47_camera_room.py <set dir>"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path[:0] = [str(Path(__file__).resolve().parents[4] / 'handson' / 'handson'), str(Path(__file__).resolve().parents[4] / 'handson' / 'scripts' / 'physx_wuji1')]
A = Path('/workspace/datasets/handson/physx_wuji1/physx_wuji1_states')


def mat(p, q):
    T = np.eye(4); T[:3, :3] = R.from_quat(np.asarray(q, float)[[1, 2, 3, 0]]).as_matrix(); T[:3, 3] = p
    return T


def main():
    from handson.evaluation import camera_contracts
    from states import read_episode
    rz = zipfile.ZipFile(A / 'render-inputs.zip'); one = json.loads(rz.read('e016800.json')); c = camera_contracts.use(one['public_task'], None); c.__enter__()
    N = np.asarray(camera_contracts.current()['cameras']['wrist_right']['nominal_camera_to_palm_opengl'], float); print('lens from the palm mm', (1e3 * N[:3, 3]).round().tolist())
    if sys.argv[1] == 'author':
        L = [(i, i, None) for i in range(int(sys.argv[2]), int(sys.argv[3]) + 1)]
    else:
        root = Path(sys.argv[1]); d = next(root.glob('physx_*_states')); L = [(m['episode_index'], m['reference_wuji1_episode'], d / f"e{m['episode_index']:06d}.npz") for m in map(json.loads, open(root / 'source_manifest.jsonl'))]
    out = []
    for i, a, f in L:
        z = read_episode(str(A), f'e{a:06d}')[1] if f is None else np.load(f); w = json.loads(rz.read(f'e{a:06d}.json'))['cameras']['wrist_right']
        M = N @ mat(w['translation_m'], w['quaternion_wxyz']); top = float(z['physx_task_rigid_body_state'][0, 1, 2]) - .0427; p = z['physx_tcp_state'][:, 0, :7].astype(float)
        h = 1e3 * (p[:, 2] + R.from_quat(p[:, [4, 5, 6, 3]]).apply(M[:3, 3])[:, 2] - top); out.append((i, a, float(h.min()), int(h.argmin()), int((h < 0).sum()), len(h)))
    lo = np.array([x[2] for x in out]); print(sys.argv[1].split('/')[-1], len(out), 'lowest lens height mm: median %.0f, 10 %% %.0f, least %.0f' % (np.median(lo), np.quantile(lo, .1), lo.min()), '| demos with the lens under the table top', int((lo < 0).sum()), '| under 10 mm', int((lo < 10).sum()))
    print('  under: (episode, layout, mm, at step, steps under, of)', [(x[0], x[1], round(x[2]), *x[3:]) for x in out if x[2] < 0])


if __name__ == '__main__':
    main()
