"""Is a wrist camera inside the table or an object? (the cameras have no collision shape: a demo can succeed and still give black pictures, t47 Sharpa e016838)
Reads recorded states only, no rendering. Same camera mounts as the renderer (camera contract of the task, with the small offset of the author episode the demo is drawn like).

  camera_room.py --task t47 --hand sharpa <dataset dir | states file | raw dir | rollout dir> [...]        both wrists; prints the demos to look at
  camera_room.py --task t47 --author 100                                                                    the same for the author's first 100 demos (reference)
  options: --sides right  --min_mm 1 (flag below this)  --json out.json (all episodes)

value = clearance of the lens in mm, negative = inside; worst step, and number of steps below --min_mm. Objects: convex collision parts of the task's model, so the open inside of a
pot is not "inside". The table is the one of the task model (t37: its top is the sink floor; the sink walls and the higher counter are not in the model and not seen). NOT seen: parts without collision (leaves of the t50 plant, t50 table props), the other hand, the arms and the robot's own torso (t47 Sharpa e016844: lens drawn back to world x < -0.62 at z > 1.0, black; so the videos still have to be measured), a view merely blocked by something in front of the lens.
A flag says 'look at this demo'; only the picture says whether it is black."""
import argparse
import json
import multiprocessing as mp
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parents[5] / 'handson' / 'handson')]
from cross_dex.handson.skills.paired import natural as N  # noqa: E402

_C = {}


def mat(p, q):
    from scipy.spatial.transform import Rotation as R
    T = np.eye(4); T[:3, :3] = R.from_quat(np.asarray(q, float)[[1, 2, 3, 0]]).as_matrix(); T[:3, 3] = p
    return T


def reference(path):
    """author episode whose camera offset the demo is drawn with: source_manifest.jsonl of a dataset, else e0xxxxx in the folder name, else none"""
    p = Path(path)
    f = p.parent.parent / 'source_manifest.jsonl'
    if re.fullmatch(r'e\d{6}(\.npz)?', p.name) and f.exists():
        for m in map(json.loads, open(f)):
            if m['episode_index'] == int(p.name[1:7]):
                return next((int(m[k]) for k in ('reference_wuji1_episode', 'wuji1_episode', 'source_episode') if m.get(k) is not None), None)
        return None
    m = re.search(r'e(0\d{5})', p.name)
    return int(m.group(1)) if m and not f.exists() else None


def mount(task, side, ref):
    from handson.evaluation import camera_contracts as C
    rz = zipfile.ZipFile(N.STATES / 'render-inputs.zip')
    w = json.loads(rz.read(f"e{ref if ref is not None else N.TASKS[task]['ids'][0]:06d}.json"))
    with C.use(w['public_task'], None):
        M = np.asarray(C.current()['cameras'][f'wrist_{side}']['nominal_camera_to_palm_opengl'], float)
    c = w['cameras'][f'wrist_{side}']
    return M @ mat(c['translation_m'], c['quaternion_wxyz']) if ref is not None else M


class Parts:
    """signed distance of a point to the collision parts of the scene (exact inside; outside it is never more than the true distance)"""
    def __init__(self, task, hand, side):
        from scipy.spatial import ConvexHull
        self.H = N.HandModel(task, hand, side); M = self.M = self.H.im.M
        self.g = []
        for g in range(M.ngeom):
            b = int(M.geom_bodyid[g]); n = M.body(b).name
            if not (M.geom_contype[g] or M.geom_conaffinity[g]) or n.startswith(('left_', 'right_', 'rokae_')) or n.endswith(('_left', '_right')) or M.geom_type[g] == 0:
                continue
            t, s = int(M.geom_type[g]), M.geom_size[g]
            if t == 7:
                m = M.geom_dataid[g]; v = M.mesh_vert[M.mesh_vertadr[m]:M.mesh_vertadr[m] + M.mesh_vertnum[m]]; s = ConvexHull(v).equations
            elif t not in (2, 3, 5, 6):
                raise ValueError(f'geom type {t} of {n}')
            self.g.append((g, 'table' if 'table' in (n, M.geom(g).name.split('_')[0]) else n or 'world', t, s))

    def __call__(self, x):
        D, o = self.H.im.D, {}
        for g, n, t, s in self.g:
            p = D.geom_xmat[g].reshape(3, 3).T @ (x - D.geom_xpos[g])
            if t == 7: d = (s[:, :3] @ p + s[:, 3]).max()
            elif t == 6: d = (np.abs(p) - s).max()
            elif t == 5: d = max(np.hypot(p[0], p[1]) - s[0], abs(p[2]) - s[1])
            elif t == 3: d = np.linalg.norm(p - [0, 0, np.clip(p[2], -s[1], s[1])]) - s[0]
            else: d = np.linalg.norm(p) - s[0]
            if n == 'table' and t == 6:                 # under the table top counts as inside, however deep
                d = max(p[2] - s[2], *(np.abs(p[:2]) - s[:2]))
            o[n] = min(o.get(n, 9.), float(d))
        return o


def one(a):
    task, hand, side, path, min_mm = a
    author = isinstance(path, int)
    e = N.load_author(task, path, side) if author else N.load(task, hand, path, side)
    k = (task, e['hand'], side)
    if k not in _C:
        _C[k] = Parts(*k)
    P = _C[k]; ref = path if author else reference(path); M = mount(task, side, ref); D, b = P.H.im.D, P.H.im.PALM
    d = []
    for i in range(len(e['q'])):
        P.H.pose(e, i); T = np.eye(4); T[:3, :3] = D.xmat[b].reshape(3, 3); T[:3, 3] = D.xpos[b]
        d.append(P((T @ M)[:3, 3]))
    r = {}
    for n in d[0]:
        v = 1e3 * np.array([x[n] for x in d]); r[n] = dict(mm=round(float(v.min()), 1), step=int(v.argmin()), steps_below=int((v < min_mm).sum()))
    return dict(episode=str(path), side=side, ref=ref, frames=len(d), parts=r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=N.TASKS); ap.add_argument('--hand', default='wuji1'); ap.add_argument('--sides', default='right,left'); ap.add_argument('--author', type=int)
    ap.add_argument('--min_mm', type=float, default=1.); ap.add_argument('--jobs', type=int, default=6); ap.add_argument('--json'); ap.add_argument('episodes', nargs='*')
    a = ap.parse_args()
    L = list(range(N.TASKS[a.task]['ids'][0], N.TASKS[a.task]['ids'][0] + a.author)) if a.author else list(N.expand(a.episodes))
    J = [(a.task, a.hand, s, p if a.author else str(p), a.min_mm) for s in a.sides.split(',') for p in L]
    with mp.get_context('spawn').Pool(min(a.jobs, len(J))) as pool:
        R = pool.map(one, J, chunksize=max(1, len(J) // (4 * a.jobs)))
    if a.json:
        Path(a.json).write_text(json.dumps(R))
    for s in a.sides.split(','):
        S = [r for r in R if r['side'] == s]; print(f"{a.task} {'author' if a.author else a.hand} wrist_{s}: {len(S)} demos, without a known camera offset {sum(r['ref'] is None for r in S)}")
        for n in S[0]['parts']:
            v = np.array([r['parts'][n]['mm'] for r in S]); bad = [(Path(r['episode']).name, r['parts'][n]['mm'], f"step {r['parts'][n]['step']}/{r['frames']}", f"{r['parts'][n]['steps_below']} steps") for r in S if r['parts'][n]['mm'] < a.min_mm]
            print(f'   {n:28s} least clearance mm: median {np.median(v):.0f}, lowest {v.min():.1f} | below {a.min_mm:g} mm: {len(bad)}', *bad[:40], sep='\n      ' if bad else ' ')


if __name__ == '__main__':
    main()
