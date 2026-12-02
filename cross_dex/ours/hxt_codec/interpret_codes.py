"""What did the LEARNED hand / task codes pick up? (2026-12-02, user: hand usage extracted by contrastive learning, not by our hand-picked
features). Reads a trained checkpoint (train_codec.py: z_T, z_H; train_common_delta.py: z_T, z_D) and the per-episode hand-picked
features of data_audit/pregrasp_affordance.py (records), and asks how well each code predicts each feature.
  code of an episode = the encoder output at the chunk that ends at the event e (grasp -> function switch): z_T = E_T(object chunk),
  z_H = E_H(hand chunk), z_D = E_D(2 s hand window, residual input for zt_e_hr) - all from that episode's own data
  score = 5-fold ridge R^2 (features and codes standardized), reported
     plain       feature ~ code
     within_task feature and code both minus their task mean -> the part that is not task identity
  references with the same protocol: hand one-hot, task one-hot (what hand identity alone explains)
Read: a code whose within-task R^2 is high for a feature carries that hand-usage feature beyond the task; if hand one-hot explains as
much, the code holds no more than hand identity.

  python interpret_codes.py --ckpt <run>/artifacts/last.pt --data <hxt_codec_v1> --feats <pregrasp_aff_*.json> --out <json>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import train_codec as tc
import train_common_delta as cd
from train_codec import H


def ridge_cv(X, y, lam=1.0, k=5, seed=0):
    ok = np.isfinite(y); X, y = X[ok], y[ok]
    if len(y) < 30 or y.std() < 1e-9:
        return None
    X = (X - X.mean(0)) / (X.std(0) + 1e-6); y = (y - y.mean()) / y.std()
    perm = np.random.default_rng(seed).permutation(len(y)); pred = np.zeros_like(y)
    for f in np.array_split(perm, k):
        tr = np.setdiff1d(perm, f); A = X[tr]
        w = np.linalg.solve(A.T @ A + lam * len(tr) * np.eye(A.shape[1]) / 100, A.T @ y[tr]); pred[f] = X[f] @ w
    return float(1 - ((pred - y) ** 2).mean() / y.var())


def demean(v, g):
    v = v.astype(np.float64).copy()
    for x in np.unique(g):
        m = g == x; v[m] = v[m] - np.nanmean(v[m], axis=0)
    return v


def transfer(keep, Zh, hand, task, R):
    """Does the hand code carry hand usage that TRANSFERS across tasks? Per cell (h, t): y = the cell's mean feature minus the task
    mean over hands (the hand's deviation on this task). Predict y from what the hand did on its OTHER tasks only, leave one cell out:
      code       mean hand code of h on tasks != t -> ridge on the other cells (code reduced to 8 PCs fitted on them)
      feats      mean of ALL hand-picked features of h on tasks != t -> ridge, same protocol
      hand_avg   y averaged over h's other tasks (the hand's consistent deviation = hand main effect; no learning)
      zero       0 (task mean only)
    R^2 over the cells, per feature, averaged per group."""
    H_, T_ = sorted(set(hand)), sorted(set(task)); feats = sorted(R)
    F = np.array([[r['feat'].get(f, np.nan) for f in feats] for r in keep], float)
    cm = {(h, t): np.nanmean(F[(hand == h) & (task == t)], 0) for h in H_ for t in T_ if ((hand == h) & (task == t)).any()}
    tm = {t: np.nanmean([cm[(h, t)] for h in H_ if (h, t) in cm], 0) for t in T_}
    Y = {c: cm[c] - tm[c[1]] for c in cm}
    def other(h, t, vals):
        v = [vals[(h, y)] for y in T_ if y != t and (h, y) in vals]
        return np.mean(v, 0) if v else None
    zc = {(h, t): Zh[(hand == h) & (task == t)].mean(0) for (h, t) in cm}
    cells = [c for c in cm if other(*c, zc) is not None]
    X = {'code': {c: other(*c, zc) for c in cells}, 'feats': {c: np.nan_to_num(other(*c, cm)) for c in cells}}
    pred = {k: {} for k in ('code', 'feats', 'hand_avg', 'zero')}
    for c in cells:
        tr = [d for d in cells if d != c]
        for k, Xk in X.items():
            A = np.stack([Xk[d] for d in tr]); mu, sd = A.mean(0), A.std(0) + 1e-6; A = (A - mu) / sd
            U, S, Vt = np.linalg.svd(A, full_matrices=False); P = Vt[:8].T; A8 = A @ P; x8 = ((Xk[c] - mu) / sd) @ P
            Yt = np.stack([Y[d] for d in tr]); ok = np.isfinite(Yt)
            w = np.linalg.solve(A8.T @ A8 + 1.0 * np.eye(A8.shape[1]), A8.T @ np.where(ok, Yt, 0))
            pred[k][c] = x8 @ w
        pred['hand_avg'][c] = other(*c, Y); pred['zero'][c] = np.zeros(len(feats))
    out = {}
    for k, pk in pred.items():
        r2 = []
        for j in range(len(feats)):
            y = np.array([Y[c][j] for c in cells]); p_ = np.array([pk[c][j] for c in cells]); m = np.isfinite(y) & np.isfinite(p_)
            r2.append(1 - ((y[m] - p_[m]) ** 2).sum() / max(((y[m] - y[m].mean()) ** 2).sum(), 1e-12) if m.sum() > 5 else np.nan)
        out[k] = {g: float(np.nanmean([r for f, r in zip(feats, r2) if f.startswith(g + '/')])) for g in ('pos', 'ori', 'grip', 'coord')}
    return dict(cells=len(cells), r2=out)


def main():
    ap = argparse.ArgumentParser()
    for k in ('--ckpt', '--data', '--feats', '--out'):
        ap.add_argument(k, required=True)
    ap.add_argument('--random', action='store_true')
    a = ap.parse_args()
    torch.manual_seed(0)
    meta = json.load(open(Path(a.data) / 'meta.json'))
    if 'hold' in meta:
        tc.TASKS, tc.HANDS, tc.HOLD = list(meta['tasks']), list(meta['hands']), {tuple(c) for c in meta['hold']}
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False); cfg = ck['cfg']
    if cfg.get('hold'):                                   # the checkpoint's own held-out cells and decoder state input (--s0)
        tc.HOLD = {tuple(c) for c in cfg['hold']}
    tc.S0 = cfg.get('s0', 'hand')
    D = tc.Data(a.data, cfg.get('arm_norm', 'global'))
    if 'delta' in cfg:
        cd.RESID = cfg['delta'] == 'zt_e_hr'; M = cd.CommonDelta(D.dims, cfg['delta'])
    else:
        M = tc.Codec(D.dims, variant=cfg['variant'])
    if not a.random:                                     # --random: same architecture, untrained (reference: what the input alone gives)
        M.load_state_dict(ck['model'])
    M.eval()
    recs = json.load(open(a.feats))['records']
    Z = {'T': [], 'H': []}; keep = []
    with torch.no_grad():
        for r in recs:
            ep = D.cells[(r['hand'], r['task'])]['eps'][r['ep']]; k = max(min(r['e'] - H, len(ep['act']) - H), 0)
            Z['T'].append(M.ET(torch.as_tensor(ep['objn'][None, k:k + H])).flatten().numpy())
            if hasattr(M, 'ED'):
                w = cd.rwin(D, ep, k, r['hand'], r['task'], ['train', 'val'])
                if w is None:
                    Z['T'].pop(); continue
                Z['H'].append(M.ED(torch.as_tensor(w[None])).flatten().numpy())
            else:
                Z['H'].append(M.EH(torch.as_tensor(ep['handn'][None, k:k + H])).flatten().numpy())
            keep.append(r)
    Z = {k: np.stack(v) for k, v in Z.items()}
    hand = np.array([r['hand'] for r in keep]); task = np.array([r['task'] for r in keep])
    oh = lambda v: (v[:, None] == np.unique(v)[None]).astype(float)                       # noqa: E731
    preds = {'z_T': Z['T'], 'z_hand_code': Z['H'], 'hand_onehot': oh(hand), 'task_onehot': oh(task)}
    feats = sorted({f for r in keep for f in r['feat'] if f.endswith(('@-1.0s', '@+0.0s')) or f.startswith('coord/')})
    res = {}
    for f in feats:
        y = np.array([r['feat'].get(f, np.nan) for r in keep], float)
        res[f] = {f'{p}/plain': ridge_cv(X, y) for p, X in preds.items()}
        yw = demean(y, task)
        res[f].update({f'{p}/within_task': ridge_cv(demean(X, task), yw) for p, X in preds.items() if p != 'task_onehot'})
    tr = transfer(keep, Z['H'], hand, task, res)
    grp = {}
    for g in ('pos', 'ori', 'grip', 'coord'):
        fs = [f for f in res if f.startswith(g + '/')]
        grp[g] = {k: float(np.mean([res[f][k] for f in fs if res[f][k] is not None])) for k in res[fs[0]]} if fs else None
    out = dict(ckpt=a.ckpt, random=a.random, cfg={k: cfg.get(k) for k in ('variant', 'delta', 'arm_delta')}, episodes=len(keep), by_group=grp, transfer=tr, per_feature=res)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(cfg=out['cfg'], random=a.random, transfer=tr, episodes=len(keep), by_group={g: {k: round(v, 3) for k, v in d.items()} for g, d in grp.items() if d}), indent=1))


if __name__ == '__main__':
    main()
