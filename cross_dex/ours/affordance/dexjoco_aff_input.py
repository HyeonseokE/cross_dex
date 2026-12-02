"""DexJoCo-X: per-frame oracle affordance input for the policy, from the affordance maps (RSS2027 affordance-guided, 2026-11-27).

For every training frame, the current stage's maps (dexjoco_maps.py) are reduced to a few representative surface points and moved
to the world frame with the recorded body poses:
  [ phase (-1 grasp, +1 function) | contact 4 x xyz | tool 2 x xyz | target 2 x xyz ]  = 25 numbers (metres, world frame)
Representative points of a map = k-means (fixed seed, score-weighted) over the surface points scoring above half the maximum,
snapped to surface points and ordered by score; they are fixed in the object's frame, so every frame of every hand sees the same
points on the object. A stage without a functional map (lifting the basket) gets the object's contact points repeated for
tool and its own position for target is left at the contact centroid (flag column 25 = 0 there, 1 otherwise) -> 26 numbers.
--holdout task:hand,... : for those tasks the maps WITHOUT that hand are used for all hands (composition generalization:
the held-out cell's demos must not shape the label).

  python dexjoco_aff_input.py --raw <affordance_raw> --labels <affordance_labels> --out <dir> [--holdout hammer_nail:xhand,...]
"""
import argparse
import glob
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.transform import Rotation

import dexjoco_maps as DM

K = {'contact': 4, 'tool': 2, 'target': 2}


def reps(P, score, body, k):
    """k representative points: (points [k, 3] in their body frame, body index per point)."""
    m = score >= 0.5 * score.max(); X, w, b = P[m], score[m], body[m]
    if len(X) < k:
        i = np.argsort(-score)[:k]; return P[i], body[i]
    idx = np.random.default_rng(0).choice(len(X), size=min(len(X), 4000), replace=len(X) < 4000, p=w / w.sum())      # score-weighted sample
    c, _ = kmeans2(X[idx], k, minit='++', seed=0)
    snap = np.array([np.argmin(((X - ci) ** 2).sum(1)) for ci in c]); snap = snap[np.argsort(-w[snap], kind='stable')]
    return X[snap], b[snap]


def main():
    ap = argparse.ArgumentParser()
    for k in ('raw', 'labels', 'out'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--holdout', default='')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); hold = dict(x.split(':') for x in a.holdout.split(',') if x); spec = {'holdout': hold, 'layout': 'phase 1 | contact 4x3 | tool 2x3 | target 2x3 | has_function 1', 'tasks': {}}
    allv = []
    for task, stages in DM.STAGES.items():
        M = np.load(Path(a.labels) / f'map_{task}.npz'); MM = json.load(open(Path(a.labels) / 'maps_meta.json'))['tasks'][task]['stages']; G = pickle.load(open(Path(a.raw) / f'geometry_{task}__allegro.pkl', 'rb')); R = []
        for k, (objs, mover, tg, _, _) in enumerate(stages):
            st = {}
            for kind, bodies in (('contact', objs), ('tool', objs if tg else []), ('target', tg)):
                if not bodies:
                    st[kind] = None; continue
                def score(b):
                    key = f'{kind}|{k}|{b}'
                    return M[key + '|loo'][DM.HANDS.index(hold[task])] * (M[key].max() > 0) if task in hold else M[key]
                n = np.array([sum(MM[k]['maps'][f'{kind}|{k}|{b}']['contacts_per_hand'].values()) for b in bodies], float); n = n / max(n.sum(), 1)   # a body with a handful of contacts must not win a point
                P = np.concatenate([M[f'{b}|points'] for b in bodies]); S = np.concatenate([score(b) * w for b, w in zip(bodies, n)]); B = np.concatenate([np.full(len(M[f'{b}|points']), i) for i, b in enumerate(bodies)])
                p, bi = reps(P, S, B, K[kind]); st[kind] = (p, [bodies[i] for i in bi])
            R.append(st)
        spec['tasks'][task] = [{kind: None if v is None else {'points_body_m': np.round(v[0], 4).tolist(), 'bodies': v[1]} for kind, v in st.items()} for st in R]
        for hand in DM.HANDS:
            Gh = pickle.load(open(Path(a.raw) / f'geometry_{task}__{hand}.pkl', 'rb')); nid = {n: i for i, n in enumerate(Gh['body_names'])}; lab = np.load(Path(a.labels) / f'frames_{task}__{hand}.npz'); res = {}
            for f in sorted(glob.glob(f'{a.raw}/{task}/{hand}/scene_*.npz')):
                z = np.load(f); ids = list(z['body_ids']); sp = lab[Path(f).stem]; T = len(sp); v = np.zeros((T, 26), np.float32); v[:, 0] = sp[:, 1] * 2.0 - 1.0
                def world(pts, bodies):
                    o = np.zeros((T, len(pts), 3))
                    for j, (p, b) in enumerate(zip(pts, bodies)):
                        q = z['pose'][:, ids.index(nid[b])].astype(np.float64); o[:, j] = Rotation.from_quat(q[:, [4, 5, 6, 3]]).apply(p) + q[:, :3]
                    return o
                for k, st in enumerate(R):
                    m = sp[:, 0] == k
                    if not m.any():
                        continue
                    c = world(*st['contact']); has = st['tool'] is not None and st['target'] is not None
                    t = world(*st['tool']) if has else c[:, :2]; g = world(*st['target']) if has else np.repeat(c.mean(1, keepdims=True), 2, 1)
                    v[m, 1:13] = c[m].reshape(-1, 12); v[m, 13:19] = t[m].reshape(-1, 6); v[m, 19:25] = g[m].reshape(-1, 6); v[m, 25] = float(has)
                res[Path(f).stem] = v; allv.append(v)
            np.savez_compressed(out / f'aff_input_{task}__{hand}.npz', **res)
        print(task, 'stages', len(R), {kind: (None if v is None else v[1]) for kind, v in R[0].items()}, flush=True)
    A = np.concatenate(allv); q = np.quantile(A[:, 1:25], [0.01, 0.5, 0.99], axis=0)
    spec['frames'] = int(len(A)); spec['q01'] = q[0].round(4).tolist(); spec['q50'] = q[1].round(4).tolist(); spec['q99'] = q[2].round(4).tolist()
    json.dump(spec, open(out / 'aff_input_spec.json', 'w'), indent=1)
    print('frames', len(A), 'phase function share', float((A[:, 0] > 0).mean()), 'has_function share', float(A[:, 25].mean()))
    print('xyz q01', np.round(q[0].reshape(8, 3).min(0), 3), 'q99', np.round(q[2].reshape(8, 3).max(0), 3), 'finite', bool(np.isfinite(A).all()))


if __name__ == '__main__':
    main()
