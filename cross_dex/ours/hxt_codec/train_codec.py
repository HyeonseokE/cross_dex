"""Hand x task codec, stage 1 (state-based), DexJoCo-X single-arm tasks (2026-12-01).
Design = artifact "손 × 태스크 분해 구조" (E_T, E_H, E_R, e, shared decoder), with state inputs instead of images:
  E_T  <- object chunk (task bodies' poses, affordance point, stage/phase)            [no hand state, no wrist trajectory]
  E_H  <- hand chunk (joint positions, TCP pose/velocity in the affordance frame, fingertips, tip-affordance distances)
  E_R  <- both, 1 token of dim 4, dropped (zeroed) with p=0.5, 0 at test
  e    <- fixed hand descriptor from the model (build_data.py), injected by AdaLN into the decoder
  D    <- (z_T, z_H, z_R, current hand state | e) -> native action chunk (6 arm deltas + actuator targets), per-hand normalized
Losses: self recon (0.5) + cross recon x(h,t) ~ D(E_T(x(h',t)), E_H(x(h,t')), z_R | e_h) (1.0)
        + InfoNCE z_T (same task, other hand, same scene, same stage/phase/progress) + InfoNCE z_H (same hand, other task, same
        phase/progress; negatives = same-hand chunks only) (0.1 each) + gradient-reversal classifiers: z_T->hand, z_H->task, z_R->both (0.1).
Held-out (hand, task) cells are never used (not as targets, not as partners). Train cells: scenes 0-39 train, 40-49 val.
Eval (test = held-out cells, all scenes): z_T = mean over the other train hands' same-scene matched chunks, z_H = mean over K
matched chunks of the same hand's other train tasks, z_R = 0. Metric: masked MSE of normalized actions (1 = per-hand mean),
split arm (6) / fingers, and the error of predicting the hand's train-mean action (nmse_predict_hand_mean: the reference
for held-out cells, whose task mean differs); plus linear-probe leakage (hand ID from z_T, task ID from z_H).
  --variant full | noH  (noH: z_H removed -> decoder has only z_T, z_R, state, e)
  --arm_norm global (default, v2) | hand (v1): normalization of the 6 wrist-delta dims

python train_codec.py --data <hxt_codec_v1> --out <run_dir> --variant full [--steps 30000]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WS = os.environ.get('WORKSPACE', '/workspace')
sys.path.insert(0, f'{WS}/experiments')
from seed_control import seed_everything  # noqa: E402

TASKS = ['hammer_nail', 'pick_bucket', 'single_hand_hanoi']
HANDS = ['allegro', 'inspire', 'leap', 'linkerhand_l20', 'sharpa_wave', 'wuji', 'xhand']
HOLD = {('allegro', 'hammer_nail'), ('inspire', 'pick_bucket'), ('leap', 'single_hand_hanoi'), ('linkerhand_l20', 'single_hand_hanoi'),
        ('sharpa_wave', 'hammer_nail'), ('wuji', 'pick_bucket'), ('xhand', 'single_hand_hanoi')}
H = 16
S0 = 'hand'          # decoder current-state input: 'hand' = first frame of the hand chunk (affordance frame, needs object state);
                     # 'proprio' = <task>__<hand>.prop.npz (TCP position + 6D rotation + joint positions + mask: the evaluator's
                     # native state, available at inference; add_proprio.py)
                     # 'proprio_hist' = the last L_HIST proprio frames ending at the chunk start (1 s), encoded into 2 memory tokens;
                     # with it the hand-code inputs are PAST-ONLY (E_H chunk / z_D window end at t0), no overlap with the predicted chunk
L_HIST = 20


def past():
    return S0 == 'proprio_hist'


def s0_input(ep, t0):
    """decoder state input of an episode at chunk start t0: [d] (hand / proprio) or [L_HIST, d] (proprio_hist)"""
    if S0 == 'proprio_hist':
        return ep['s0n'][np.clip(np.arange(t0 - L_HIST + 1, t0 + 1), 0, len(ep['s0n']) - 1)]
    return ep['s0n'][t0]


def hand_input(ep, t0):
    """E_H input at chunk start t0: [t0, t0 + H) (default) or the past [t0 - H + 1, t0] (proprio_hist)"""
    if past():
        return ep['handn'][np.clip(np.arange(t0 - H + 1, t0 + 1), 0, len(ep['handn']) - 1)]
    return ep['handn'][t0:t0 + H]


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, root, arm_norm='global'):
        self.cells = {}
        for t in TASKS:
            for h in HANDS:
                z = np.load(Path(root) / f'{t}__{h}.npz')
                off = np.r_[0, np.cumsum(z['lengths'])]
                eps = []
                for i, sc in enumerate(z['scenes']):
                    a, b = off[i], off[i + 1]
                    st, ph, pr = z['stage'][a:b].astype(int), z['phase'][a:b].astype(int), z['prog'][a:b]
                    eps.append(dict(scene=str(sc), obj=z['obj'][a:b], hand=z['hand'][a:b], act=z['act'][a:b], seg=st * 2 + ph, phase=ph, prog=pr,
                                    sidx=i, p0=z['obj'][a, :3].copy()))          # sidx = order in the file (DexJoCo: = scene number)
                if S0 in ('proprio', 'proprio_hist'):
                    pz = np.load(Path(root) / f'{t}__{h}.prop.npz')['prop']; assert len(pz) == len(z['act']), (t, h, len(pz), len(z['act']))
                    for i, ep in enumerate(eps):
                        ep['prop'] = pz[off[i]:off[i + 1]]
                self.cells[(h, t)] = dict(eps=eps, e=z['e'], actm=z['actm'])
        self.train_cells = [c for c in self.cells if c not in HOLD]
        tr = lambda ep: ep['sidx'] < 40
        # normalization: obj / hand global, action per hand (train cells, train scenes)
        O = np.concatenate([ep['obj'] for c in self.train_cells for ep in self.cells[c]['eps'] if tr(ep)])
        Hd = np.concatenate([ep['hand'] for c in self.train_cells for ep in self.cells[c]['eps'] if tr(ep)])
        self.om, self.os = O.mean(0), np.where(O.std(0) > 1e-6, O.std(0), 1.0)
        self.hm, self.hs = Hd.mean(0), np.where(Hd.std(0) > 1e-6, Hd.std(0), 1.0)
        self.am, self.asd = {}, {}
        for h in HANDS:
            A = np.concatenate([ep['act'] for c in self.train_cells if c[0] == h for ep in self.cells[c]['eps'] if tr(ep)])
            self.am[h], self.asd[h] = A.mean(0), np.where(A.std(0) > 1e-6, A.std(0), 1.0)
        if arm_norm == 'global':   # wrist deltas (6) are hand-agnostic: one mean/std over all hands (v1 used per-hand -> held-out
            # tasks with larger wrist motion, e.g. hanoi std ~5x hammer/pick, fell outside the hand's normalized range)
            A6 = np.concatenate([ep['act'][:, :6] for c in self.train_cells for ep in self.cells[c]['eps'] if tr(ep)])
            for h in HANDS:
                self.am[h][:6], self.asd[h][:6] = A6.mean(0), A6.std(0)
        for (h, t), c in self.cells.items():
            for ep in c['eps']:
                ep['objn'] = ((ep['obj'] - self.om) / self.os).astype(np.float32)
                ep['handn'] = ((ep['hand'] - self.hm) / self.hs).astype(np.float32)
                ep['actn'] = ((ep['act'] - self.am[h]) / self.asd[h]).astype(np.float32)
        if S0 in ('proprio', 'proprio_hist'):
            P = np.concatenate([ep['prop'] for c in self.train_cells for ep in self.cells[c]['eps'] if tr(ep)])
            self.pm, self.ps = P.mean(0), np.where(P.std(0) > 1e-6, P.std(0), 1.0)
            for c in self.cells.values():
                for ep in c['eps']:
                    ep['s0n'] = ((ep['prop'] - self.pm) / self.ps).astype(np.float32)
        else:
            for c in self.cells.values():
                for ep in c['eps']:
                    ep['s0n'] = ep['handn']
        self.dims = dict(obj=O.shape[1], hand=Hd.shape[1], act=self.cells[self.train_cells[0]]['actm'].shape[0], e=len(self.cells[self.train_cells[0]]['e']),
                         s0=self.cells[self.train_cells[0]]['eps'][0]['s0n'].shape[1], s0_len=L_HIST if S0 == 'proprio_hist' else 0)

    def norm(self):
        """normalization statistics needed to serve a checkpoint (actions per hand, decoder state, hand / object features)"""
        out = dict(am={h: v.tolist() for h, v in self.am.items()}, asd={h: v.tolist() for h, v in self.asd.items()},
                   hm=self.hm.tolist(), hs=self.hs.tolist(), om=self.om.tolist(), os=self.os.tolist(), s0=S0)
        if S0 in ('proprio', 'proprio_hist'):
            out.update(pm=self.pm.tolist(), ps=self.ps.tolist())
        return out

    def eps_of(self, h, t, split):
        if (h, t) in HOLD:
            return self.cells[(h, t)]['eps'] if split == 'test' else []
        return [ep for ep in self.cells[(h, t)]['eps'] if (ep['sidx'] < 40) == (split == 'train')]

    def partner(self, ep, x, t, splits):
        """episode of hand x, task t with the same scene (DexJoCo scene / DexVerse reset_id); if none, the one whose object starts
        nearest (DexVerse demos of different hands cover different reset_ids)"""
        pool = [p for sp in splits for p in self.eps_of(x, t, sp)]
        if not pool:
            return None
        same = next((p for p in pool if p['scene'] == ep['scene']), None)
        return same if same is not None else min(pool, key=lambda p: float(np.linalg.norm(p['p0'] - ep['p0'])))

    @staticmethod
    def match(src, t, dst, use_stage=True, rng=None):
        """start frame in dst with the same (stage, phase) [or phase only] and nearest progress; None if absent"""
        if use_stage:
            idx = np.nonzero(dst['seg'] == src['seg'][t])[0]
        else:
            idx = np.nonzero(dst['phase'] == src['phase'][t])[0]
            if len(idx) and rng is not None:                       # pick one stage of dst at random
                segs = np.unique(dst['seg'][idx]); idx = idx[dst['seg'][idx] == rng.choice(segs)]
        if not len(idx):
            return None
        k = idx[np.argmin(np.abs(dst['prog'][idx] - src['prog'][t]))]
        return int(min(k, len(dst['act']) - H))

    def chunk(self, ep, t):
        return ep['objn'][t:t + H], hand_input(ep, t), ep['actn'][t:t + H]


def sample_batch(D, B, rng, K=2, split='train'):
    """target chunks + K task partners (other hands, same task & scene) + K hand partners (same hand, other tasks)"""
    out = {k: [] for k in ('obj', 'hand', 'act', 'actm', 'e', 's0', 'hid', 'tid', 'tobj', 'hhand')}
    cells = [c for c in D.train_cells]
    while len(out['obj']) < B:
        h, t = cells[rng.integers(len(cells))]
        eps = D.eps_of(h, t, split); ep = eps[rng.integers(len(eps))]
        if len(ep['act']) < H + 1:
            continue
        t0 = int(rng.integers(len(ep['act']) - H))
        oh = [x for x in HANDS if x != h and (x, t) in D.train_cells]
        tparts = []
        for x in rng.permutation(oh):
            pe = D.partner(ep, x, t, [split])
            if pe is None:
                continue
            k = D.match(ep, t0, pe)
            if k is not None and k >= 0:
                tparts.append(pe['objn'][k:k + H])
            if len(tparts) == K:
                break
        ot = [y for y in TASKS if y != t and (h, y) in D.train_cells]
        hparts = []
        for _ in range(4 * K):
            y = ot[rng.integers(len(ot))]; pes = D.eps_of(h, y, split); pe = pes[rng.integers(len(pes))]
            k = D.match(ep, t0, pe, use_stage=False, rng=rng)
            if k is not None and k >= 0:
                hparts.append(hand_input(pe, k))
            if len(hparts) == K:
                break
        if len(tparts) < K or len(hparts) < K:
            continue
        o, hd, a = D.chunk(ep, t0)
        out['obj'].append(o); out['hand'].append(hd); out['act'].append(a); out['actm'].append(D.cells[(h, t)]['actm'])
        out['e'].append(D.cells[(h, t)]['e']); out['s0'].append(s0_input(ep, t0)); out['hid'].append(HANDS.index(h)); out['tid'].append(TASKS.index(t))
        out['tobj'].append(np.stack(tparts)); out['hhand'].append(np.stack(hparts))
    return {k: torch.as_tensor(np.array(v)) for k, v in out.items()}


# ---------------------------------------------------------------- model
class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -g


class Enc(nn.Module):
    """chunk (B, H, din) -> n_tok latent tokens (B, n_tok, dz)"""
    def __init__(self, din, d, n_tok, dz, layers=2):
        super().__init__()
        self.inp = nn.Linear(din, d); self.pos = nn.Parameter(torch.randn(1, H + n_tok, d) * 0.02); self.q = nn.Parameter(torch.randn(1, n_tok, d) * 0.02)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, batch_first=True, norm_first=True), layers)
        self.out = nn.Linear(d, dz); self.n = n_tok

    def forward(self, x):
        y = torch.cat([self.q.expand(len(x), -1, -1), self.inp(x)], 1) + self.pos
        return F.layer_norm(self.out(self.tf(y)[:, :self.n]), (self.out.out_features,))


class EncL(Enc):
    """Enc over a sequence of length L (instead of H)"""
    def __init__(self, din, d, n_tok, dz, L):
        super().__init__(din, d, n_tok, dz); self.pos = nn.Parameter(torch.randn(1, L + n_tok, d) * 0.02)


def s0_tokens(M, s0):
    """decoder state -> memory tokens [B, 1, d] (one frame) or [B, 2, d] (history)"""
    return M.sh(s0) if s0.dim() == 3 else M.sp(s0).unsqueeze(1)


class AdaBlock(nn.Module):
    def __init__(self, d, de):
        super().__init__()
        self.mod = nn.Linear(de, 6 * d); nn.init.zeros_(self.mod.weight); nn.init.zeros_(self.mod.bias)
        self.sa = nn.MultiheadAttention(d, 4, batch_first=True); self.ca = nn.MultiheadAttention(d, 4, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)); self.d = d

    def forward(self, x, mem, ce):
        g1, b1, g2, b2, g3, b3 = self.mod(ce).unsqueeze(1).chunk(6, -1)
        n = lambda v, g, b: F.layer_norm(v, (self.d,)) * (1 + g) + b
        y = n(x, g1, b1); x = x + self.sa(y, y, y)[0]
        y = n(x, g2, b2); x = x + self.ca(y, mem, mem)[0]
        return x + self.ff(n(x, g3, b3))


class Codec(nn.Module):
    def __init__(self, dims, d=192, dz=32, ntok=2, dr=4, variant='full'):
        super().__init__()
        self.variant = variant
        self.ET = Enc(dims['obj'], d, ntok, dz); self.EH = Enc(dims['hand'], d, ntok, dz); self.ER = Enc(dims['obj'] + dims['hand'], d // 2, 1, dr)
        self.ee = nn.Sequential(nn.Linear(dims['e'], 128), nn.GELU(), nn.Linear(128, 128))
        self.zp = nn.Linear(dz, d); self.rp = nn.Linear(dr, d); self.sp = nn.Linear(dims.get('s0', dims['hand']), d)
        if dims.get('s0_len'):                                   # proprio_hist: history -> 2 memory tokens
            self.sh = EncL(dims['s0'], d, 2, d, dims['s0_len'])
        self.typ = nn.Parameter(torch.randn(1, 4, d) * 0.02)          # type embeddings: z_T, z_H, z_R, state
        self.qt = nn.Parameter(torch.randn(1, H, d) * 0.02)
        self.blocks = nn.ModuleList([AdaBlock(d, 128) for _ in range(3)]); self.head = nn.Linear(d, dims['act'])
        self.c_hand_T = nn.Linear(ntok * dz, len(HANDS)); self.c_task_H = nn.Linear(ntok * dz, len(TASKS))
        self.c_hand_R = nn.Linear(dr, len(HANDS)); self.c_task_R = nn.Linear(dr, len(TASKS))

    def decode(self, zT, zH, zR, s0, e):
        mem = [self.zp(zT) + self.typ[:, 0]]
        if self.variant == 'full':
            mem.append(self.zp(zH) + self.typ[:, 1])
        mem += [self.rp(zR) + self.typ[:, 2], s0_tokens(self, s0) + self.typ[:, 3:4]]
        mem = torch.cat(mem, 1); ce = self.ee(e); x = self.qt.expand(len(e), -1, -1)
        for b in self.blocks:
            x = b(x, mem, ce)
        return self.head(x)


def mse(pred, a, m):
    return (((pred - a) ** 2) * m[:, None]).sum() / (m.sum() * pred.shape[1])


def info_nce(a, p, mask=None, tau=0.1):
    a = F.normalize(a.flatten(1), dim=-1); p = F.normalize(p.flatten(1), dim=-1); L = a @ p.T / tau
    if mask is not None:
        L = L.masked_fill(~mask, -1e4)
    return F.cross_entropy(L, torch.arange(len(a), device=a.device))


def step_loss(M, b, dev):
    b = {k: v.to(dev) for k, v in b.items()}
    B, K = b['tobj'].shape[:2]
    zT_self, zH_self = M.ET(b['obj']), M.EH(b['hand'])
    zT_x = M.ET(b['tobj'].flatten(0, 1)).view(B, K, *zT_self.shape[1:])
    zH_x = M.EH(b['hhand'].flatten(0, 1)).view(B, K, *zH_self.shape[1:])
    zR = M.ER(torch.cat([b['obj'], b['hand']], -1)) * (torch.rand(B, 1, 1, device=dev) > 0.5)
    rec_self = mse(M.decode(zT_self, zH_self, zR, b['s0'], b['e']), b['act'], b['actm'])
    rec_x = mse(M.decode(zT_x.mean(1), zH_x.mean(1), zR, b['s0'], b['e']), b['act'], b['actm'])
    L = dict(rec_self=rec_self, rec_cross=rec_x, nce_T=info_nce(zT_self, zT_x[:, 0]))
    if M.variant == 'full':
        L['nce_H'] = info_nce(zH_self, zH_x[:, 0], mask=b['hid'][:, None] == b['hid'][None])
        L['grl_H'] = F.cross_entropy(M.c_task_H(GradRev.apply(zH_self.flatten(1))), b['tid'])
    zr = M.ER(torch.cat([b['obj'], b['hand']], -1)).flatten(1)
    L['grl_T'] = F.cross_entropy(M.c_hand_T(GradRev.apply(zT_self.flatten(1))), b['hid'])
    L['grl_R'] = F.cross_entropy(M.c_hand_R(GradRev.apply(zr)), b['hid']) + F.cross_entropy(M.c_task_R(GradRev.apply(zr)), b['tid'])
    w = dict(rec_self=0.5, rec_cross=1.0, nce_T=0.1, nce_H=0.1, grl_H=0.1, grl_T=0.1, grl_R=0.1)
    return sum(w[k] * v for k, v in L.items()), {k: float(v) for k, v in L.items()}


# ---------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(M, D, dev, split, stride=8, K=4, seed=0):
    """cross decoding on every chunk (stride) of the split's target cells; z_R = 0"""
    M.eval(); rng = np.random.default_rng(seed)
    cells = sorted(HOLD) if split == 'test' else D.train_cells
    res, ZT, ZH = {}, [], []
    for (h, t) in cells:
        se, sa, sf, s0e, sf0, tr_mm, rot_deg, tr0, n = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
        m = torch.as_tensor(D.cells[(h, t)]['actm'], device=dev)
        oh = [x for x in HANDS if x != h and (x, t) in D.train_cells]
        ot = [y for y in TASKS if y != t and (h, y) in D.train_cells]
        src = 'train' if split == 'test' else split
        for ep in D.eps_of(h, t, split):
            for t0 in range(0, len(ep['act']) - H, stride):
                tp = []
                for x in oh:
                    pe = D.partner(ep, x, t, ['train', 'val'] if split == 'test' else [split])   # held-out scenes may sit in the partner's val split
                    if pe is not None:
                        k = D.match(ep, t0, pe)
                        if k is not None and k >= 0:
                            tp.append(pe['objn'][k:k + H])
                hp = []
                for _ in range(4 * K):
                    y = ot[rng.integers(len(ot))]; pes = D.eps_of(h, y, 'train'); pe = pes[rng.integers(len(pes))]
                    k = D.match(ep, t0, pe, use_stage=False, rng=rng)
                    if k is not None and k >= 0:
                        hp.append(hand_input(pe, k))
                    if len(hp) == K:
                        break
                if not tp or not hp:
                    continue
                zT = M.ET(torch.as_tensor(np.stack(tp), device=dev)).mean(0, keepdim=True)
                zH = M.EH(torch.as_tensor(np.stack(hp), device=dev)).mean(0, keepdim=True)
                o, hd, a = D.chunk(ep, t0)
                zR = torch.zeros(1, 1, M.rp.in_features, device=dev)
                pred = M.decode(zT, zH, zR, torch.as_tensor(s0_input(ep, t0)[None], device=dev), torch.as_tensor(D.cells[(h, t)]['e'][None], device=dev))[0]
                err = (pred - torch.as_tensor(a, device=dev)) ** 2 * m
                s0e += float((torch.as_tensor(a, device=dev) ** 2 * m).sum()) / float(m.sum()) / H
                sf0 += float((torch.as_tensor(a[:, 6:], device=dev) ** 2 * m[6:]).sum()) / float(m[6:].sum()) / H
                dr = (pred[:, :6] - torch.as_tensor(a[:, :6], device=dev)).cpu().numpy() * D.asd[h][:6]   # raw units
                tr_mm += float(np.sqrt((dr[:, :3] ** 2).sum(1).mean())) * 1000; rot_deg += float(np.degrees(np.sqrt((dr[:, 3:] ** 2).sum(1).mean())))
                tr0 += float(np.sqrt((((a[:, :3] * D.asd[h][:3] + D.am[h][:3]) ** 2).sum(1)).mean())) * 1000
                se += float(err.sum()) / float(m.sum()) / H; sa += float(err[:, :6].mean()); sf += float(err[:, 6:].sum()) / float(m[6:].sum()) / H; n += 1
                if t0 % (stride * 4) == 0:
                    ZT.append((M.ET(torch.as_tensor(o[None], device=dev)).flatten().cpu().numpy(), HANDS.index(h), TASKS.index(t)))
                    ZH.append((M.EH(torch.as_tensor(hd[None], device=dev)).flatten().cpu().numpy(), HANDS.index(h), TASKS.index(t)))
        res[f'{h}/{t}'] = dict(nmse=se / max(n, 1), nmse_predict_hand_mean=s0e / max(n, 1), nmse_arm=sa / max(n, 1), nmse_finger=sf / max(n, 1),
                               nmse_finger_predict_hand_mean=sf0 / max(n, 1), arm_trans_rmse_mm=tr_mm / max(n, 1), arm_rot_rmse_deg=rot_deg / max(n, 1),
                               arm_trans_true_rms_mm=tr0 / max(n, 1), chunks=n)
    allm = {k: float(np.mean([v[k] for v in res.values()])) for k in ('nmse', 'nmse_predict_hand_mean', 'nmse_arm', 'nmse_finger', 'nmse_finger_predict_hand_mean',
                                                                    'arm_trans_rmse_mm', 'arm_rot_rmse_deg', 'arm_trans_true_rms_mm')}
    M.train()
    return dict(mean=allm, cells=res), ZT, ZH


def probe(Z, label_idx):
    """linear-probe accuracy (5-fold) of a label from latents; chance printed alongside"""
    X = np.array([z[0] for z in Z], np.float32); y = np.array([z[label_idx] for z in Z])
    if len(set(y)) < 2:
        return None
    X = (X - X.mean(0)) / (X.std(0) + 1e-6); perm = np.random.default_rng(0).permutation(len(y)); folds = np.array_split(perm, 5); acc = []
    for f in folds:
        tr = np.setdiff1d(perm, f); Xt, yt = torch.as_tensor(X[tr]), torch.as_tensor(y[tr])
        W = nn.Linear(X.shape[1], int(y.max()) + 1); opt = torch.optim.Adam(W.parameters(), 1e-2, weight_decay=1e-3)
        for _ in range(300):
            opt.zero_grad(); F.cross_entropy(W(Xt), yt).backward(); opt.step()
        acc.append(float((W(torch.as_tensor(X[f])).argmax(1).numpy() == y[f]).mean()))
    return dict(acc=float(np.mean(acc)), chance=float(np.bincount(y).max() / len(y)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True); p.add_argument('--out', required=True); p.add_argument('--variant', default='full', choices=['full', 'noH'])
    p.add_argument('--steps', type=int, default=30000); p.add_argument('--bs', type=int, default=256); p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--arm_norm', default='global', choices=['global', 'hand'])
    p.add_argument('--hold', default='', help='task:hand,... held-out cells (overrides the default / meta.json list)')
    p.add_argument('--s0', default='hand', choices=['hand', 'proprio', 'proprio_hist'])
    p.add_argument('--eval_every', type=int, default=5000); p.add_argument('--seed', type=int, default=None)
    a = p.parse_args()
    meta = json.load(open(Path(a.data) / 'meta.json'))
    if 'hold' in meta:                                   # DexVerse build (build_data_dexverse.py) carries its own cell lists
        global TASKS, HANDS, HOLD
        TASKS, HANDS, HOLD = list(meta['tasks']), list(meta['hands']), {tuple(c) for c in meta['hold']}
    global S0
    S0 = a.s0
    if a.hold:
        HOLD = {(x.split(':')[1], x.split(':')[0]) for x in a.hold.split(',')}
    seed = seed_everything(a.seed) if a.seed is not None else seed_everything()
    out = Path(a.out); (out / 'artifacts').mkdir(parents=True, exist_ok=True); (out / 'logs').mkdir(exist_ok=True)
    dev = 'cuda'
    D = Data(a.data, a.arm_norm); M = Codec(D.dims, variant=a.variant).to(dev)
    opt = torch.optim.AdamW(M.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 1000) * 0.5 * (1 + math.cos(math.pi * min(s / a.steps, 1))))
    rng = np.random.default_rng(seed)
    cfg = dict(vars(a), seed=seed, dims=D.dims, hold=sorted(HOLD), H=H, params=sum(x.numel() for x in M.parameters()))
    (out / 'config.json').write_text(json.dumps(cfg, indent=1)); print(json.dumps(cfg), flush=True)
    mf = open(out / 'metrics.csv', 'a'); mf.write('step,split,metric,value\n') if mf.tell() == 0 else None
    t0 = time.time()
    for s in range(1, a.steps + 1):
        b = sample_batch(D, a.bs, rng)
        loss, parts = step_loss(M, b, dev)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(M.parameters(), 1.0); opt.step(); sched.step()
        if s % 100 == 0:
            print(f'step {s} loss {float(loss):.4f} ' + ' '.join(f'{k} {v:.4f}' for k, v in parts.items()) + f' {(time.time() - t0) / s:.3f}s/it', flush=True)
            for k, v in parts.items():
                mf.write(f'{s},train,{k},{v}\n')
            mf.flush()
        if s % a.eval_every == 0 or s == a.steps:
            for split in ('val', 'test'):
                r, ZT, ZH = evaluate(M, D, dev, split)
                for k, v in r['mean'].items():
                    mf.write(f'{s},{split},{k},{v}\n')
                print(f'EVAL step {s} {split} ' + json.dumps(r['mean']), flush=True)
                if s == a.steps:
                    r['probe'] = dict(hand_from_zT=probe(ZT, 1), task_from_zT=probe(ZT, 2), hand_from_zH=probe(ZH, 1), task_from_zH=probe(ZH, 2))
                    (out / 'artifacts' / f'eval_{split}.json').write_text(json.dumps(r, indent=1))
                    print('PROBE', split, json.dumps(r['probe']), flush=True)
            mf.flush()
            torch.save(dict(model=M.state_dict(), cfg=cfg, step=s, norm=D.norm()), out / 'artifacts' / 'last.pt')
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
