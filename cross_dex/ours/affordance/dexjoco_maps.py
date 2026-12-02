"""DexJoCo-X: hand-agnostic affordance maps and per-frame subtasks from the replayed demos (RSS2027 affordance-guided, 2026-11-27).

Input = dexjoco_extract.py's output (object poses, hand <-> object contacts and object <-> object contacts of every training
frame; real MuJoCo contacts). Same label format as the DexVerse maps (make_maps.py): a point cloud on each object's collision
surface and scores in [0, 1] per point.

Stages (STAGES below): a task is a list of (object the hand takes, bodies it is then brought to). Per episode and stage
  grasp subtask     frames until the object has moved 1 cm from where it was at the hand's first contact with it
  function subtask  from there until the hand lets go of it for good (or the episode ends)
Maps per stage, pooled over the seven hands (each hand's map scaled to max 1, then the mean; *_loo[h] = without hand h):
  contact       hand contacts on the object (all frames of the stage)
  tool          contacts object <-> target bodies from the lift until the hand first touches the next stage's object (the object may
                reach its target after the hand let go), on the object                               (functional affordance, tool side)
  target        the same contacts on the target bodies                                           (functional affordance, target side)
The lift-only stage (basket) has no functional contact: its tool / target maps are absent.

  python dexjoco_maps.py --raw <affordance_raw> --out <dir> [--points 4000] [--sigma 0.006]
"""
import argparse
import glob
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

HANDS = ['allegro', 'inspire', 'leap', 'linkerhand_l20', 'sharpa_wave', 'wuji', 'xhand']
# task -> stages: (object bodies the hand contacts, body whose motion marks the lift, target bodies, grasp text, function text)
STAGES = {
    'hammer_nail': [(['hammer_body'], 'hammer_body', ['nail'], 'grasp the hammer', 'hammer the nail into the wooden block')],
    'pick_bucket': [(['boxed_food_0'], 'boxed_food_0', ['bucket', 'bucket_link_0'], 'grasp the boxed object', 'put the boxed object into the basket'),
                    (['bucket_link_0', 'bucket'], 'bucket', [], 'grasp the basket handle', 'lift the basket by its handle')],
    'single_hand_hanoi': [(['hanoi_disk_medium'], 'hanoi_disk_medium', ['hanoi_base', 'hanoi_disk_large'], 'grasp the medium disk', 'stack the medium disk on post C'),
                          (['hanoi_disk_small'], 'hanoi_disk_small', ['hanoi_base', 'hanoi_disk_medium'], 'grasp the small disk', 'stack the small disk on post C')],
}


def sample_geom(g, n, rng):
    """n points (and outward normals) on one collision geom, in the body frame."""
    t, s = g['type'], g['size']
    if t == 6:                                                             # box, half sizes
        area = np.array([s[1] * s[2], s[0] * s[2], s[0] * s[1]]); ax = rng.choice(3, n, p=area / area.sum()); sign = rng.choice([-1.0, 1.0], n)
        p = rng.uniform(-1, 1, (n, 3)) * s; p[np.arange(n), ax] = sign * s[ax]; nr = np.zeros((n, 3)); nr[np.arange(n), ax] = sign
    elif t == 5:                                                           # cylinder, radius and half height along z
        r, h = s[0], s[1]; side = rng.random(n) < (2 * h) / (2 * h + r); th = rng.uniform(0, 2 * np.pi, n); rr = np.where(side, r, r * np.sqrt(rng.random(n)))
        z = np.where(side, rng.uniform(-h, h, n), rng.choice([-h, h], n)); p = np.c_[rr * np.cos(th), rr * np.sin(th), z]
        nr = np.where(side[:, None], np.c_[np.cos(th), np.sin(th), np.zeros(n)], np.c_[np.zeros(n), np.zeros(n), np.sign(z)])
    elif t == 2:                                                           # sphere
        nr = rng.normal(size=(n, 3)); nr /= np.linalg.norm(nr, axis=1, keepdims=True); p = nr * s[0]
    elif t == 3:                                                           # capsule, radius and half length along z
        nr = rng.normal(size=(n, 3)); nr /= np.linalg.norm(nr, axis=1, keepdims=True); p = nr * s[0] + np.c_[np.zeros(n), np.zeros(n), np.sign(nr[:, 2]) * rng.uniform(0, s[1], n)]
    elif t == 7:                                                           # mesh
        v, f = g['vert'], g['face']; a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]; cr = np.cross(b - a, c - a); ar = np.linalg.norm(cr, axis=1)
        k = rng.choice(len(f), n, p=ar / ar.sum()); u, w = rng.random(n), rng.random(n); fl = u + w > 1; u[fl], w[fl] = 1 - u[fl], 1 - w[fl]
        p = a[k] + u[:, None] * (b[k] - a[k]) + w[:, None] * (c[k] - a[k]); nr = cr[k] / np.maximum(ar[k, None], 1e-12)
    else:
        raise ValueError(f"geom type {t} of {g['name']}")
    R = Rotation.from_quat(np.asarray(g['quat'])[[1, 2, 3, 0]]).as_matrix()
    return p @ R.T + g['pos'], nr @ R.T


def area(g):
    t, s = g['type'], g['size']
    if t == 6: return 8 * (s[0] * s[1] + s[1] * s[2] + s[0] * s[2])
    if t == 5: return 2 * np.pi * s[0] * (2 * s[1]) + 2 * np.pi * s[0] ** 2
    if t == 2: return 4 * np.pi * s[0] ** 2
    if t == 3: return 4 * np.pi * s[0] ** 2 + 2 * np.pi * s[0] * 2 * s[1]
    v, f = g['vert'], g['face']; return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum()


def splat(P, tree, pts, sigma, tau=0.010):
    """Gaussians around the surface points nearest to the contact points -> a score per surface point. Contacts farther than tau
    from every sampled point are dropped (returned as the second value: share kept)."""
    acc = np.zeros(len(P))
    if len(pts) == 0:
        return acc, 0.0
    d, foot = tree.query(pts); ok = d < tau
    for f, c in zip(*np.unique(foot[ok], return_counts=True)):
        nb = tree.query_ball_point(P[f], 3 * sigma); acc[nb] += c * np.exp(-((P[nb] - P[f]) ** 2).sum(1) / (2 * sigma ** 2))
    return acc, float(ok.mean())


def stages_of(z, names, task):
    """Per frame: stage index and phase (0 grasp, 1 function), from the hand's contacts and the object's motion."""
    T = int(z['replayed']); ids = list(z['body_ids']); hand = z['hand']; step = hand[:, 0].astype(int); obj = hand[:, 2].astype(int); nid = {n: i for i, n in enumerate(names)}
    bounds = []                                                             # per stage: first contact, lift, last contact
    for objs, mover, _, _, _ in STAGES[task]:
        m = np.isin(obj, [nid[o] for o in objs]); st = np.unique(step[m])
        if len(st) == 0:
            bounds.append(None); continue
        p = z['pose'][:, ids.index(nid[mover]), :3]; far = np.nonzero(np.linalg.norm(p - p[st[0]], axis=1) > 0.01)[0]; far = far[far >= st[0]]
        bounds.append((int(st[0]), int(far[0]) if len(far) else T, int(st[-1])))
    stage = np.zeros(T, np.int8); phase = np.zeros(T, np.int8); t0 = 0
    for k, b in enumerate(bounds):
        if b is None:
            continue
        end = T if k == len(bounds) - 1 else min(b[2] + 1, T)
        stage[t0:end] = k; phase[t0:end] = (np.arange(t0, end) >= b[1]).astype(np.int8); t0 = end
    if t0 < T:
        stage[t0:] = len(bounds) - 1; phase[t0:] = 1
    return stage, phase, bounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True); ap.add_argument('--out', required=True); ap.add_argument('--points', type=int, default=4000); ap.add_argument('--sigma', type=float, default=0.006)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); meta = {'hands': HANDS, 'sigma_m': a.sigma, 'tasks': {}}
    for task, stages in STAGES.items():
        G = pickle.load(open(f'{a.raw}/geometry_{task}__allegro.pkl', 'rb')); names = G['body_names']; nid = {n: i for i, n in enumerate(names)}; rng = np.random.default_rng(0)
        used = sorted({b for objs, mover, tg, _, _ in stages for b in objs + [mover] + tg}); S = {}
        for b in used:                                                      # surface points per body, split over its geoms by area
            gs = [g for g in G['geoms'] if g['body'] == nid[b]]; ar = np.array([area(g) for g in gs]); cnt = np.maximum((a.points * ar / ar.sum()).astype(int), 50)
            pn = [sample_geom(g, int(c), rng) for g, c in zip(gs, cnt)]; P = np.concatenate([x[0] for x in pn]); N = np.concatenate([x[1] for x in pn])
            S[b] = dict(P=P, N=N, tree=cKDTree(P), geoms=len(gs), area_m2=float(ar.sum()))
        acc = {}                                                            # (kind, stage, body, hand) -> score per point
        st_stats = {h: [] for h in HANDS}; kept = {}; frames = 0
        for h in HANDS:
            Gh = pickle.load(open(f'{a.raw}/geometry_{task}__{h}.pkl', 'rb'))
            hn = Gh['body_names']; hid = {n: i for i, n in enumerate(hn)}; lab = {}
            for f in sorted(glob.glob(f'{a.raw}/{task}/{h}/scene_*.npz')):
                z = np.load(f); stage, phase, bounds = stages_of(z, hn, task); lab[Path(f).stem] = np.stack([stage, phase], 1); frames += len(stage)
                st_stats[h].append([np.nan if b is None else x for b in bounds for x in ((b or (0, 0, 0))[0], (b or (0, 0, 0))[1], (b or (0, 0, 0))[2])] + [len(stage)])
                hs, ho = z['hand'][:, 0].astype(int), z['hand'][:, 2].astype(int); ss = z['scene'][:, 0].astype(int); sa, sb = z['scene'][:, 1].astype(int), z['scene'][:, 2].astype(int)
                for k, (objs, mover, tg, _, _) in enumerate(stages):
                    for o in objs:
                        m = (ho == hid[o]) & (stage[np.minimum(hs, len(stage) - 1)] == k); acc.setdefault(('contact', k, o, h), []).append(z['hand'][m, 3:6])
                    nxt = next((b[0] for b in bounds[k + 1:] if b is not None), len(stage))            # the object may reach its target after the hand let go: up to the next object's first contact
                    fn = (ss >= bounds[k][1]) & (ss < nxt) if bounds[k] is not None else np.zeros(len(ss), bool)
                    for o in objs:
                        for t in tg:
                            m1 = fn & (sa == hid[o]) & (sb == hid[t]); m2 = fn & (sa == hid[t]) & (sb == hid[o])
                            acc.setdefault(('tool', k, o, h), []).append(np.r_[z['scene'][m1, 3:6], z['scene'][m2, 6:9]])
                            acc.setdefault(('target', k, t, h), []).append(np.r_[z['scene'][m1, 6:9], z['scene'][m2, 3:6]])
            np.savez_compressed(out / f'frames_{task}__{h}.npz', **lab)
        res = {}; info = {'bodies': {b: dict(points=len(S[b]['P']), geoms=S[b]['geoms'], area_m2=S[b]['area_m2']) for b in used}, 'frames': frames, 'stages': []}
        for b in used:
            res[f'{b}|points'] = S[b]['P'].astype(np.float32); res[f'{b}|normals'] = S[b]['N'].astype(np.float32)
        for k, (objs, mover, tg, gtxt, ftxt) in enumerate(stages):
            si = {'grasp': gtxt, 'function': ftxt, 'objects': objs, 'targets': tg, 'maps': {}}
            for kind, bodies in (('contact', objs), ('tool', objs if tg else []), ('target', tg)):
                for b in bodies:
                    M = []; n = []; kp = []
                    for h in HANDS:
                        pts = np.concatenate(acc.get((kind, k, b, h), [np.zeros((0, 3))])); x, kr = splat(S[b]['P'], S[b]['tree'], pts, a.sigma); M.append(x / max(x.max(), 1e-12)); n.append(len(pts)); kp.append(kr)
                    M = np.array(M); has = M.max(1) > 0; pooled = M[has].mean(0) if has.any() else M.mean(0); pooled = pooled / max(pooled.max(), 1e-12)
                    loo = np.array([M[has & (np.arange(len(HANDS)) != i)].mean(0) if (has & (np.arange(len(HANDS)) != i)).any() else pooled * 0 for i in range(len(HANDS))]); loo = loo / np.maximum(loo.max(1, keepdims=True), 1e-12)
                    key = f'{kind}|{k}|{b}'; res[key] = pooled.astype(np.float32); res[key + '|loo'] = loo.astype(np.float32); res[key + '|hand'] = M.astype(np.float32)
                    iou = lambda u, v: float(((u > 0.3) & (v > 0.3)).sum() / max(((u > 0.3) | (v > 0.3)).sum(), 1))
                    si['maps'][key] = dict(contacts_per_hand=dict(zip(HANDS, n)), kept_share=float(np.mean([x for x, c in zip(kp, n) if c])) if sum(n) else None,
                                           area_share_above_0_3=float((pooled > 0.3).mean()), without_one_hand_iou=[round(iou(loo[i], pooled), 2) for i in range(len(HANDS))],
                                           hand_vs_rest_iou=[round(iou(M[i], loo[i]), 2) for i in range(len(HANDS))])
            info['stages'].append(si)
        A = {h: np.nanmean(np.array(v, float), 0) for h, v in st_stats.items()}; info['stage_bounds_mean'] = {h: np.round(v, 1).tolist() for h, v in A.items()}
        info['stage_missing'] = {h: int(np.isnan(np.array(v, float)).any(1).sum()) for h, v in st_stats.items()}
        np.savez_compressed(out / f'map_{task}.npz', **res); meta['tasks'][task] = info
        print(f"== {task}: frames {frames} bodies {[(b, info['bodies'][b]['points']) for b in used]} | episodes with a stage missing {sum(info['stage_missing'].values())}")
        print('   mean [first contact, lift, last contact] per stage + length:', {h: v for h, v in list(info['stage_bounds_mean'].items())[:2]})
        for si in info['stages']:
            for key, v in si['maps'].items():
                print(f"   {key:44s} contacts {sum(v['contacts_per_hand'].values()):7d} (min hand {min(v['contacts_per_hand'].values())}) kept {v['kept_share'] if v['kept_share'] is None else round(v['kept_share'], 2)}"
                      f" area>0.3 {v['area_share_above_0_3']:.3f} | without one hand IoU {min(v['without_one_hand_iou']):.2f}..{max(v['without_one_hand_iou']):.2f} | one hand vs rest IoU {min(v['hand_vs_rest_iou']):.2f}..{max(v['hand_vs_rest_iou']):.2f}")
    json.dump(meta, open(out / 'maps_meta.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
