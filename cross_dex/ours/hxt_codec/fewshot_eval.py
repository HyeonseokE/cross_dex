"""Few-shot evaluation of the hand x task codecs on the held-out (hand, task) cells (user 2026-12-02: one-shot (prompt) / five-shot
(finetune) on top of the zero-shot tables). Works for train_codec.py (full / noH) and train_common_delta.py checkpoints.
Every setting is scored on the SAME episodes of each held-out cell: file indices 5..49 (indices 0..4 = the shots).
  0shot        as the training scripts' test eval: z_T = mean over the other train hands' matched chunks, hand code (z_H / z_D) = mean
               over K matched chunks of the hand's OTHER train tasks
  1shot_hand   the hand code from the cell's shot demo 0 only (matched chunk), z_T as 0shot          [models without a hand code: = 0shot]
  1shot_both   1shot_hand + the shot demo's matched object chunk added to the z_T partners
  5shot_ft     a copy of the model finetuned on shots 0..4 (self reconstruction: own object chunk -> z_T, own hand chunk -> hand code,
               masked MSE, Adam 1e-4, --ft_steps steps, batch 64, all parameters), then scored with the 0shot protocol
  ref_hand_mean  the hand's train-mean action (0 in normalized units)   ref_cell_mean5  the mean action of the 5 shot demos
Metrics as the training scripts: nMSE (masked, normalized), arm / finger nMSE, wrist translation RMSE (mm), each over three windows
(user: the hand-usage effect sits around the grasp): all chunks, chunks starting within +-3 s of the grasp event, within +-1 s.
Grasp event = first frame of stage 0's grasp -> function phase (DexJoCo frames labels; DexVerse lift onset).

  python fewshot_eval.py --ckpt <run>/artifacts/last.pt --data <hxt_codec_v1> --out <json> [--ft_steps 300]
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

import train_codec as tc
import train_common_delta as cd
from train_codec import H, mse

NS = 5
WINDOWS = {'all': None, 'grasp_pm3s': 3.0, 'grasp_pm1s': 1.0}
HZ = 20


def grasp_event(ep):
    sw = np.nonzero((ep['seg'][1:] == 1) & (ep['seg'][:-1] == 0))[0]     # seg = stage * 2 + phase: stage 0, phase 0 -> 1
    return int(sw[0]) + 1 if len(sw) else None


def load(ckpt, data, dev):
    ck = torch.load(ckpt, map_location='cpu', weights_only=False); cfg = ck['cfg']
    meta = json.load(open(Path(data) / 'meta.json'))
    if 'hold' in meta:
        tc.TASKS, tc.HANDS = list(meta['tasks']), list(meta['hands'])
    tc.HOLD = {tuple(c) for c in cfg['hold']}; tc.S0 = cfg.get('s0', 'hand')
    D = tc.Data(data, cfg.get('arm_norm', 'global'))
    if 'delta' in cfg:
        cd.RESID = cfg['delta'] == 'zt_e_hr'; M = cd.CommonDelta(D.dims, cfg['delta']); M.arm_delta = bool(cfg.get('arm_delta', 1))
    else:
        M = tc.Codec(D.dims, variant=cfg['variant'])
    M.load_state_dict(ck['model']); return D, M.to(dev).eval(), cfg


def has_code(M):
    return hasattr(M, 'ED') or getattr(M, 'variant', '') == 'full'


def code_input(M, D, ep, k, h, t):
    if hasattr(M, 'ED'):
        return cd.rwin(D, ep, k, h, t, ['train', 'val'])
    return tc.hand_input(ep, k)                              # [t0, t0+H) or past [t0-H+1, t0] (proprio_hist)


def encode_code(M, X, dev):
    X = torch.as_tensor(np.stack(X), device=dev)
    return (M.ED(X) if hasattr(M, 'ED') else M.EH(X)).mean(0, keepdim=True)


def decode(M, zT, zc, s0, e, dev):
    s0 = torch.as_tensor(s0, device=dev); e = torch.as_tensor(e[None], device=dev)
    if isinstance(M, tc.Codec):
        zH = zc if zc is not None else torch.zeros_like(zT)
        return M.decode(zT, zH, torch.zeros(1, 1, M.rp.in_features, device=dev), s0, e)[0]
    return M.decode(zT, s0, e, zc if hasattr(M, 'ED') else None)[0][0]


@torch.no_grad()
def predict(M, D, ep, t0, h, t, mode, shots, rng, dev, K=4):
    tp = []
    for x in [x for x in tc.HANDS if x != h and (x, t) in D.train_cells]:
        pe = D.partner(ep, x, t, ['train', 'val']); k = D.match(ep, t0, pe) if pe is not None else None
        if k is not None and k >= 0:
            tp.append(pe['objn'][k:k + H])
    zc = None; sk = D.match(ep, t0, shots[0])
    if mode == '1shot_both' and sk is not None and sk >= 0:
        tp.append(shots[0]['objn'][sk:sk + H])
    if not tp:
        return None
    zT = M.ET(torch.as_tensor(np.stack(tp), device=dev)).mean(0, keepdim=True)
    if has_code(M):
        X = []
        if mode in ('1shot_hand', '1shot_both') and sk is not None and sk >= 0:
            w = code_input(M, D, shots[0], sk, h, t)
            X = [w] if w is not None else []
        if not X:                                           # 0shot (and fallback): the hand's other train tasks
            ot = [y for y in tc.TASKS if y != t and (h, y) in D.train_cells]
            for _ in range(4 * K):
                y = ot[rng.integers(len(ot))]; pes = D.eps_of(h, y, 'train'); pe = pes[rng.integers(len(pes))]
                k = D.match(ep, t0, pe, use_stage=False, rng=rng)
                if k is not None and k >= 0:
                    w = code_input(M, D, pe, k, h, y)
                    if w is not None:
                        X.append(w)
                if len(X) == K:
                    break
        if not X:
            return None
        zc = encode_code(M, X, dev)
    return decode(M, zT, zc, tc.s0_input(ep, t0)[None], D.cells[(h, t)]['e'], dev)


def finetune(M, D, h, t, shots, steps, dev, seed=0):
    M = copy.deepcopy(M).train(); opt = torch.optim.Adam(M.parameters(), 1e-4); rng = np.random.default_rng(seed)
    m = torch.as_tensor(D.cells[(h, t)]['actm'], device=dev); e = torch.as_tensor(D.cells[(h, t)]['e'], device=dev)
    for _ in range(steps):
        O, C, S, A = [], [], [], []
        while len(O) < 64:
            ep = shots[rng.integers(len(shots))]
            if len(ep['act']) < H + 1:
                continue
            k = int(rng.integers(len(ep['act']) - H))
            c = code_input(M, D, ep, k, h, t) if has_code(M) else tc.hand_input(ep, k)
            if c is None:
                continue
            O.append(ep['objn'][k:k + H]); C.append(c); S.append(tc.s0_input(ep, k)); A.append(ep['actn'][k:k + H])
        O, C, S, A = (torch.as_tensor(np.stack(v), device=dev) for v in (O, C, S, A))
        zT = M.ET(O); B = len(O); eb = e[None].expand(B, -1)
        if isinstance(M, tc.Codec):
            zH = M.EH(C) if M.variant == 'full' else torch.zeros_like(zT)
            pred = M.decode(zT, zH, torch.zeros(B, 1, M.rp.in_features, device=dev), S, eb)
        else:
            pred = M.decode(zT, S, eb, M.ED(C) if hasattr(M, 'ED') else None)[0]
        loss = mse(pred, A, m[None].expand(B, -1)); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0); opt.step()
    return M.eval()


def score(acc, pred, a, m, asd):
    err = (pred - a) ** 2 * m; dr = (pred[:, :6] - a[:, :6]).cpu().numpy() * asd
    for k, v in (('nmse', float(err.sum()) / float(m.sum()) / H), ('nmse_arm', float(err[:, :6].mean())),
                 ('nmse_finger', float(err[:, 6:].sum()) / float(m[6:].sum()) / H), ('arm_trans_rmse_mm', float(np.sqrt((dr[:, :3] ** 2).sum(1).mean())) * 1000)):
        acc[k] = acc.get(k, 0.0) + v


def main():
    ap = argparse.ArgumentParser()
    for k in ('--ckpt', '--data', '--out'):
        ap.add_argument(k, required=True)
    ap.add_argument('--ft_steps', type=int, default=300); ap.add_argument('--stride', type=int, default=8)
    a = ap.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    D, M, cfg = load(a.ckpt, a.data, dev); res = {}
    modes = ['0shot', '1shot_hand', '1shot_both', '5shot_ft', 'ref_hand_mean', 'ref_cell_mean5']
    for (h, t) in sorted(tc.HOLD):
        eps = D.cells[(h, t)]['eps']; shots, evals = eps[:NS], eps[NS:]
        m = torch.as_tensor(D.cells[(h, t)]['actm'], device=dev); asd = D.asd[h][:6]
        Mf = finetune(M, D, h, t, shots, a.ft_steps, dev)
        cm5 = torch.as_tensor(np.concatenate([ep['actn'] for ep in shots]).mean(0), device=dev)
        acc = {(w, md): {} for w in WINDOWS for md in modes}; n = {(w, md): 0 for w in WINDOWS for md in modes}; rng = np.random.default_rng(0)
        for ep in evals:
            ev = grasp_event(ep)
            for t0 in range(0, len(ep['act']) - H, a.stride):
                y = torch.as_tensor(ep['actn'][t0:t0 + H], device=dev)
                preds = {md: predict(M, D, ep, t0, h, t, md, shots, rng, dev) for md in ('0shot', '1shot_hand', '1shot_both')}
                preds['5shot_ft'] = predict(Mf, D, ep, t0, h, t, '0shot', shots, rng, dev)
                preds['ref_hand_mean'] = torch.zeros_like(y); preds['ref_cell_mean5'] = cm5.expand(H, -1)
                if any(v is None for v in preds.values()):
                    continue
                for w, sec in WINDOWS.items():
                    if sec is not None and (ev is None or abs(t0 - ev) > sec * HZ):
                        continue
                    for md, p in preds.items():
                        score(acc[(w, md)], p, y, m, asd); n[(w, md)] += 1
        res[f'{h}/{t}'] = {w: {md: {k: v / max(n[(w, md)], 1) for k, v in acc[(w, md)].items()} | dict(chunks=n[(w, md)]) for md in modes} for w in WINDOWS}
        print(h, t, json.dumps({w: {md: round(res[f'{h}/{t}'][w][md].get('nmse', float('nan')), 3) for md in modes} for w in WINDOWS}), flush=True)
    mean = {w: {md: {k: float(np.mean([c[w][md][k] for c in res.values() if k in c[w][md]])) for k in ('nmse', 'nmse_arm', 'nmse_finger', 'arm_trans_rmse_mm')}
                for md in modes} for w in WINDOWS}
    Path(a.out).write_text(json.dumps(dict(ckpt=a.ckpt, cfg={k: cfg.get(k) for k in ('variant', 'delta', 'arm_delta', 's0', 'hold')}, eval_eps='5..49',
                                           ft_steps=a.ft_steps, mean=mean, cells=res), indent=1))
    for w in WINDOWS:
        print('MEAN', w, json.dumps({md: {k: round(v, 3) for k, v in d.items()} for md, d in mean[w].items()}), flush=True)


if __name__ == '__main__':
    main()
