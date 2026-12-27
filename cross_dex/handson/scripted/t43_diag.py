"""Per-phase grasp diagnosis of t43 rollouts against the Wuji1 author grasp (CPU, mujoco FK; no simulator).

For each episode folder (rollout.npz from t43_skill.py): measured palm + measured hand joints (EEF52 state) -> hand
collision vertices (t43_author.HandMesh of the rollout hand) -> per-finger surface distance to the fixed / moving
handle rings, ring insertion, fingertip positions in the scissors frame; compared with the author's median thumb /
index fingertip positions (Wuji1 FK of the author grasp joints at the author palm-in-F grasp pose).
Usage: python t43_diag.py --hand wuji2 --author author_t43_right_only_agg.json <run dir or ep dirs...>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t43_author import HandMesh, T, seg_dist, FIXED_HANDLE, MOVING_HANDLE, HANDLE_R, FIXED_RING_C, MOVING_RING_C  # noqa


def tips(mesh, q):
    """Fingertip = vertex of each finger farthest from the palm origin (palm frame)."""
    pts = mesh.points(q)
    return {p: v[np.argmax(np.linalg.norm(v, axis=1))] for p, v in pts.items() if p != 'palm'}


def analyse(ep, mesh, author_tips):
    z = np.load(ep / 'rollout.npz', allow_pickle=False)
    phase_names = list(z['phase_names'])
    ph = z['phase']
    out = {}
    for name in ('close', 'lift', 'cut'):
        idx = np.where(ph == phase_names.index(name))[0]
        if not len(idx):
            continue
        i = int(idx[-1]) if name != 'cut' else int(idx[min(10, len(idx) - 1)])
        S, Mv, P = T(z['root'][i]), T(z['moving'][i]), T(z['palm'][i])
        q = z['state52'][i, 6:26]
        pts = mesh.points(q)
        iS, iM = np.linalg.inv(S), np.linalg.inv(Mv)
        row = {}
        for part, v in pts.items():
            w = (P[:3, :3] @ v.T).T + P[:3, 3]
            lf = (iS[:3, :3] @ w.T).T + iS[:3, 3]
            lm = (iM[:3, :3] @ w.T).T + iM[:3, 3]
            row[part] = dict(fixed=round(float(seg_dist(lf, FIXED_HANDLE).min() - HANDLE_R) * 1000, 1),
                             moving=round(float(seg_dist(lm, MOVING_HANDLE).min() - HANDLE_R) * 1000, 1))
        tp = tips(mesh, q)
        tip_F = {p: ((iS @ P) @ np.r_[t, 1])[:3] for p, t in tp.items()}
        row['tip_err_mm'] = {p: round(float(np.linalg.norm(tip_F[p] - author_tips[p])) * 1000, 1) for p in ('f1', 'f2', 'f3')}
        row['tip_F_mm'] = {p: (tip_F[p] * 1000).round(0).tolist() for p in ('f1', 'f2')}
        row['hinge'] = round(float(z['hinge'][i]), 3)
        row['palm_cmd_err_mm'] = round(float(np.linalg.norm(z['palm_cmd'][i, :3] - z['palm'][i, :3])) * 1000, 1)
        row['dz_mm'] = round(float(z['root'][i, 2] - z['root'][0, 2]) * 1000, 1)
        out[f'{name}@{i}'] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True)
    ap.add_argument('--author', required=True)
    ap.add_argument('paths', nargs='+', type=Path)
    a = ap.parse_args()
    agg = json.loads(Path(a.author).read_text())
    src = HandMesh('wuji1', 'right')
    G = np.asarray(agg['right_palm_in_fixed_grasp']['T'])
    at = tips(src, np.asarray(agg['right_q_grasp']['median']))
    author_tips = {p: (G @ np.r_[t, 1])[:3] for p, t in at.items()}
    print('author tips in F (mm):', {p: (v * 1000).round(0).tolist() for p, v in author_tips.items()})
    mesh = HandMesh(a.hand, 'right')
    eps = []
    for p in a.paths:
        eps += sorted(p.glob('ep*')) if not (p / 'rollout.npz').exists() else [p]
    for ep in eps:
        if not (ep / 'rollout.npz').exists():
            continue
        r = analyse(ep, mesh, author_tips)
        print(ep.name)
        for k, row in r.items():
            print('  ', k, json.dumps(row))


if __name__ == '__main__':
    main()
