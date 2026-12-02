"""Linear probes of hand / task information in a latent ACTION space (E-h vs XL-VLA), DexVerse 6 hands x 4 tasks (2026-12-02).
User: put the same linear probe used for the codec's z into the two latent spaces under comparison.
Input = the pi0.5 training sets (LeRobot v3, 60 Hz, action = wrist 9 + latent z 32, cells in meta/xlvla_cells.json, 50 episodes each):
  E-h    ours_latent/pi05-6hand-mt-goal-eh/all        XL-VLA  xlvla_latent/pi05-6hand-mt-goal/all
Samples: z of the action (32 dims), one frame every --stride frames, either over the whole episode or only the second before the lift
onset (affordance_labels aligned subtask switch, --labels). Also z averaged over a 16-frame chunk (pre-chunk smoothing).
Probes (5-fold linear, standardized, as hxt_codec/train_codec.probe):
  hand            hand ID from z (chance = majority share)            -> how much hand identity the space keeps
  task            task ID from z
  hand_in_task    hand ID inside each task, averaged                 -> hand information that is not task information
  task_in_hand    task ID inside each hand, averaged
For a hand-shared space, lower hand / hand_in_task is the intended direction (the hand is supposed to be decoded away).

  python probe_latent_space.py --space eh=<dir> --space xl=<dir> --labels <aligned_6hand-mt.npz> --out <json>
"""
import argparse
import glob
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


def probe(X, y, seed=0):
    X = (X - X.mean(0)) / (X.std(0) + 1e-6); y = np.unique(y, return_inverse=True)[1]
    perm = np.random.default_rng(seed).permutation(len(y)); acc = []
    for f in np.array_split(perm, 5):
        tr = np.setdiff1d(perm, f); Xt, yt = torch.as_tensor(X[tr], dtype=torch.float32), torch.as_tensor(y[tr])
        W = nn.Linear(X.shape[1], int(y.max()) + 1); opt = torch.optim.Adam(W.parameters(), 1e-2, weight_decay=1e-3)
        for _ in range(300):
            opt.zero_grad(); F.cross_entropy(W(Xt), yt).backward(); opt.step()
        acc.append(float((W(torch.as_tensor(X[f], dtype=torch.float32)).argmax(1).numpy() == y[f]).mean()))
    return dict(acc=float(np.mean(acc)), chance=float(np.bincount(y).max() / len(y)), n=int(len(y)))


def cond(X, y, c):
    r = [probe(X[c == v], y[c == v]) for v in np.unique(c) if len(np.unique(y[c == v])) > 1]
    return dict(acc=float(np.mean([x['acc'] for x in r])), chance=float(np.mean([x['chance'] for x in r])), groups=len(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--space', action='append', required=True); ap.add_argument('--labels', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--stride', type=int, default=15); ap.add_argument('--chunk', type=int, default=16)
    a = ap.parse_args(); L = np.load(a.labels); res = {}
    for spec in a.space:
        name, d = spec.split('=', 1)
        cells = json.load(open(f'{d}/meta/xlvla_cells.json'))['cells']
        df = pd.concat([pd.read_parquet(f, columns=['episode_index', 'frame_index', 'action']) for f in sorted(glob.glob(f'{d}/data/**/*.parquet', recursive=True))])
        df = df.sort_values(['episode_index', 'frame_index']); A = np.stack(df['action'].to_numpy())[:, 9:]; ep = df['episode_index'].to_numpy()
        assert len(A) == len(L['index']), (name, len(A), len(L['index']))          # labels were aligned to this frame order
        sub = L['subtask']; cell = ep // 50
        hand = np.array([cells[c][1] for c in cell]); task = np.array([cells[c][0].replace('Dexverse-', '').replace('-v0', '') for c in cell])
        Zc = np.zeros_like(A); out = {}
        sel_all, sel_pre = [], []
        for e in np.unique(ep):
            idx = np.nonzero(ep == e)[0]
            cs = np.cumsum(np.r_[np.zeros((1, A.shape[1])), A[idx]], 0)
            k = np.arange(len(idx)); hi = np.minimum(k + a.chunk, len(idx)); Zc[idx] = (cs[hi] - cs[k]) / (hi - k)[:, None]
            sel_all.append(idx[::a.stride])
            sw = np.nonzero(sub[idx] == 1)[0]
            if len(sw) and sw[0] >= 60:
                sel_pre.append(idx[sw[0] - 60:sw[0]:max(a.stride // 3, 1)])                # the second before lift onset
        for wname, sel in (('all', np.concatenate(sel_all)), ('pre_lift_1s', np.concatenate(sel_pre))):
            for zname, Z in (('z', A), ('z_chunk16', Zc)):
                X = Z[sel]; h, t = hand[sel], task[sel]
                out[f'{wname}/{zname}'] = dict(hand=probe(X, h), task=probe(X, t), hand_in_task=cond(X, h, t), task_in_hand=cond(X, t, h))
                print(name, wname, zname, json.dumps({k: (round(v['acc'], 3), round(v['chance'], 3)) for k, v in out[f'{wname}/{zname}'].items()}), flush=True)
        res[name] = dict(dir=d, **out)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
