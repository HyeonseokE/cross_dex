"""Task-common representation from many hands on one task + per-hand difference (user 2026-12-02, [2]).
Instead of a hand code from the same hand's OTHER tasks (train_codec.py z_H), model each (hand, task) as
    action(h, t) = common(t) + delta(h | t)
  E_T     object chunk -> z_T (as train_codec.py: InfoNCE over other hands' same-scene, same-progress chunks; gradient reversal
          against hand ID)
  common  C(z_T) -> wrist action chunk (6 dims: wrist pose change, hand-independent units) trained on the MEAN over hands of the
          matched chunks (the target hand and its K partners) = the task-common wrist motion
  delta   D(memory | e) -> full action chunk; its wrist output is added to common (detached); fingers come from delta alone.
          --delta zt_e : memory = [z_T, common wrist chunk, current hand state]  (difference depends on the task)
          --delta e    : memory = [common wrist chunk, current hand state]       (difference from hand + state only, no z_T)
          --delta zt_e_h : zt_e + a hand-usage code z_D = E_D(2 s hand window ending at the chunk end, affordance frame) trained
                         with CONDITIONAL InfoNCE (user 2026-12-02): positive = the same hand on another task (phase/progress
                         matched), negatives = the OTHER hands on the SAME task, scene and progress -> task information cannot
                         separate them, only hand usage can; at eval z_D = mean over the same hand's other train tasks
          --delta zt_e_hr : zt_e_h, but E_D sees the hand window MINUS the mean of the other train hands' matched windows on the
                         same task (wrist pose/velocity in the affordance frame, fingertips, tip-contact distances; joint angles
                         dropped) -> the task-common part is removed from the input before the hand-usage code is formed
  --arm_delta 0 : no per-hand wrist difference, the wrist output is the task-common wrist (common beat common+delta on the wrist)
Conditional probes (val = train cells): hand from z within each task, task from z within each hand (5-fold linear, averaged);
the plain probes of train_codec.py mix the two when hand and task are confounded.
Training: self (z_T of the target chunk) and cross (mean z_T of the partners) reconstruction, common loss, InfoNCE, GRL.
Eval on held-out (hand, task) cells (never trained on, not as partners): z_T = mean over the train hands' matched chunks.
  full      common + delta
  common    wrist = common only, fingers = the hand's train-mean action (no per-hand difference)
  plus the hand-mean reference of train_codec.py (nmse_predict_hand_mean) and raw wrist units (mm / deg).
Data, splits, normalization and held-out cells: train_codec.Data (the data's meta.json lists them for DexVerse).

python train_common_delta.py --data <hxt_codec_v1> --out <run_dir> --delta zt_e [--steps 30000]
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_codec as tc
from train_codec import H, AdaBlock, Enc, GradRev, info_nce, mse, probe, seed_everything

NNEG = 4
WD = 40                                                   # hand-usage window (2 s at 20 Hz): reach + grasp coupling


HD = ('zt_e_h', 'zt_e_hr'); RESID = False
RD = slice(48, 84)                                       # dims replaced by the residual; joint dims 0:48 are zeroed


def task_mean_resid(raws):
    """raws: windows of different hands on one task at matched progress -> each minus the mean of the others (RD dims)"""
    R = np.stack(raws).copy(); n = len(R)
    if n < 2:
        return None
    s = R[:, :, RD].sum(0)
    R[:, :, RD] = R[:, :, RD] - (s[None] - R[:, :, RD]) / (n - 1); R[:, :, :48] = 0
    return R


def rwin(D, ep, k, h, t, splits):
    """hand-usage input of hand h on task t at (ep, k): residual vs the other train hands (RESID) or the raw window"""
    if not RESID:
        return win(ep, k)
    raws = [win(ep, k)]
    for x in tc.HANDS:
        if x == h or (x, t) not in D.train_cells:
            continue
        pe = D.partner(ep, x, t, splits); kk = D.match(ep, k, pe) if pe is not None else None
        if kk is not None and kk >= 0:
            raws.append(win(pe, kk))
    R = task_mean_resid(raws)
    return None if R is None else R[0]


def win(ep, k):
    """hand features over [k + H - WD, k + H), first frame repeated before the episode start"""
    end = k + 1 if tc.past() else k + H                     # proprio_hist: past-only window ending at the chunk start
    i = np.clip(np.arange(end - WD, end), 0, len(ep['handn']) - 1)
    return ep['handn'][i]


class EncW(Enc):
    def __init__(self, din, d, n_tok, dz, L):
        super().__init__(din, d, n_tok, dz); self.pos = nn.Parameter(torch.randn(1, L + n_tok, d) * 0.02)


def sample(D, B, rng, K=2, split='train'):
    out = {k: [] for k in ('obj', 'hand', 'act', 'actm', 'e', 's0', 'hid', 'tid', 'tobj', 'tarm', 'hw', 'hpos', 'hneg')}
    while len(out['obj']) < B:
        h, t = D.train_cells[rng.integers(len(D.train_cells))]
        eps = D.eps_of(h, t, split); ep = eps[rng.integers(len(eps))]
        if len(ep['act']) < H + 1:
            continue
        t0 = int(rng.integers(len(ep['act']) - H)); to, ta, hn = [], [], []
        for x in rng.permutation([x for x in tc.HANDS if x != h and (x, t) in D.train_cells]):
            pe = D.partner(ep, x, t, [split])
            k = D.match(ep, t0, pe) if pe is not None else None
            if k is not None and k >= 0:
                if len(to) < K:
                    to.append(pe['objn'][k:k + H]); ta.append(pe['actn'][k:k + H, :6])
                hn.append(win(pe, k))                      # negatives: every other train hand on this task (padded to NNEG)
        if len(to) < K:
            continue
        if RESID:                                          # residuals of the target and of each negative against the rest of the task
            R = task_mean_resid([win(ep, t0)] + hn); hw0, hn = R[0], list(R[1:])
        else:
            hw0 = win(ep, t0)
        hn = [hn[i % len(hn)] for i in range(NNEG)]
        hp = None
        for _ in range(8):                                 # positive: same hand, another train task, phase/progress matched
            ot = [y for y in tc.TASKS if y != t and (h, y) in D.train_cells]
            y = ot[rng.integers(len(ot))]; pes = D.eps_of(h, y, split); pe = pes[rng.integers(len(pes))]
            k = D.match(ep, t0, pe, use_stage=False, rng=rng)
            if k is not None and k >= 0:
                hp = rwin(D, pe, k, h, y, [split])
                if hp is not None:
                    break
        if hp is None:
            continue
        o, hd, a = D.chunk(ep, t0)
        out['obj'].append(o); out['hand'].append(hd); out['act'].append(a); out['actm'].append(D.cells[(h, t)]['actm']); out['e'].append(D.cells[(h, t)]['e'])
        out['s0'].append(tc.s0_input(ep, t0)); out['hid'].append(tc.HANDS.index(h)); out['tid'].append(tc.TASKS.index(t)); out['tobj'].append(np.stack(to)); out['tarm'].append(np.stack(ta))
        out['hw'].append(hw0); out['hpos'].append(hp); out['hneg'].append(np.stack(hn))
    return {k: torch.as_tensor(np.array(v)) for k, v in out.items()}


class CommonDelta(nn.Module):
    def __init__(self, dims, delta='zt_e', d=192, dz=32, ntok=2):
        super().__init__()
        self.delta = delta
        self.ET = Enc(dims['obj'], d, ntok, dz)
        self.common = nn.Sequential(nn.Linear(ntok * dz, 4 * d), nn.GELU(), nn.Linear(4 * d, H * 6))
        self.ee = nn.Sequential(nn.Linear(dims['e'], 128), nn.GELU(), nn.Linear(128, 128))
        self.zp = nn.Linear(dz, d); self.cp = nn.Linear(6, d); self.sp = nn.Linear(dims.get('s0', dims['hand']), d)
        if dims.get('s0_len'):
            self.sh = tc.EncL(dims['s0'], d, 2, d, dims['s0_len'])
        self.typ = nn.Parameter(torch.randn(1, 3, d) * 0.02); self.dtyp = nn.Parameter(torch.randn(1, 1, d) * 0.02); self.cpos = nn.Parameter(torch.randn(1, H, d) * 0.02)
        self.qt = nn.Parameter(torch.randn(1, H, d) * 0.02)
        self.blocks = nn.ModuleList([AdaBlock(d, 128) for _ in range(3)]); self.head = nn.Linear(d, dims['act'])
        self.c_hand_T = nn.Linear(ntok * dz, len(tc.HANDS))
        self.arm_delta = True
        if delta in HD:
            self.ED = EncW(dims['hand'], d, ntok, dz, WD); self.c_task_D = nn.Linear(ntok * dz, len(tc.TASKS))

    def common_arm(self, zT):
        return self.common(zT.flatten(1)).view(len(zT), H, 6)

    def decode(self, zT, s0, e, zD=None):
        c = self.common_arm(zT)
        mem = [self.cp(c.detach()) + self.cpos + self.typ[:, 1], tc.s0_tokens(self, s0) + self.typ[:, 2:3]]
        if self.delta in ('zt_e',) + HD:
            mem.insert(0, self.zp(zT) + self.typ[:, 0])
        if zD is not None:
            mem.insert(1, self.zp(zD) + self.typ[:, 0] * 0 + self.dtyp)
        x = self.qt.expand(len(e), -1, -1); ce = self.ee(e); mem = torch.cat(mem, 1)
        for b in self.blocks:
            x = b(x, mem, ce)
        y = self.head(x)
        arm = y[..., :6] + c.detach() if self.arm_delta else c.detach()
        return torch.cat([arm, y[..., 6:]], -1), c


def step_loss(M, b, dev):
    b = {k: v.to(dev) for k, v in b.items()}
    B, K = b['tobj'].shape[:2]
    zT = M.ET(b['obj']); zx = M.ET(b['tobj'].flatten(0, 1)).view(B, K, *zT.shape[1:])
    arm_common = torch.cat([b['act'][:, None, :, :6], b['tarm']], 1).mean(1)          # mean over the target hand and K other hands
    zD = zDp = None
    if M.delta in HD:
        zD, zDp = M.ED(b['hw']), M.ED(b['hpos']); zDn = M.ED(b['hneg'].flatten(0, 1)).view(B, b['hneg'].shape[1], -1)
        a_ = F.normalize(zD.flatten(1), dim=-1); lp = (a_ * F.normalize(zDp.flatten(1), dim=-1)).sum(-1, keepdim=True)
        ln = torch.einsum('bd,bkd->bk', a_, F.normalize(zDn, dim=-1))
        cnce = F.cross_entropy(torch.cat([lp, ln], 1) / 0.1, torch.zeros(B, dtype=torch.long, device=dev))
    p_self, c_self = M.decode(zT, b['s0'], b['e'], zD); p_x, c_x = M.decode(zx.mean(1), b['s0'], b['e'], zDp)
    L = dict(rec_self=mse(p_self, b['act'], b['actm']), rec_cross=mse(p_x, b['act'], b['actm']),
             common=F.mse_loss(c_self, arm_common) + F.mse_loss(c_x, arm_common), nce_T=info_nce(zT, zx[:, 0]),
             grl_T=F.cross_entropy(M.c_hand_T(GradRev.apply(zT.flatten(1))), b['hid']))
    if M.delta in HD:
        L['cnce_D'] = cnce; L['grl_D'] = F.cross_entropy(M.c_task_D(GradRev.apply(zD.flatten(1))), b['tid'])
    w = dict(rec_self=0.5, rec_cross=1.0, common=1.0, nce_T=0.1, grl_T=0.1, cnce_D=0.1, grl_D=0.1)
    return sum(w[k] * v for k, v in L.items()), {k: float(v) for k, v in L.items()}


@torch.no_grad()
def evaluate(M, D, dev, split, stride=8, K=4):
    M.eval(); res, ZT, ZD = {}, [], []; rng = np.random.default_rng(0)
    for (h, t) in (sorted(tc.HOLD) if split == 'test' else D.train_cells):
        m = torch.as_tensor(D.cells[(h, t)]['actm'], device=dev); asd = D.asd[h][:6]; acc = {}; n = 0
        oh = [x for x in tc.HANDS if x != h and (x, t) in D.train_cells]
        ot = [y for y in tc.TASKS if y != t and (h, y) in D.train_cells]
        hm = torch.as_tensor(((D.am[h] - D.am[h]) / D.asd[h]), device=dev)               # hand train mean in normalized units = 0
        for ep in D.eps_of(h, t, split):
            for t0 in range(0, len(ep['act']) - H, stride):
                tp = []
                for x in oh:
                    pe = D.partner(ep, x, t, ['train', 'val'] if split == 'test' else [split])
                    k = D.match(ep, t0, pe) if pe is not None else None
                    if k is not None and k >= 0:
                        tp.append(pe['objn'][k:k + H])
                if not tp:
                    continue
                o, hd, a = D.chunk(ep, t0); a = torch.as_tensor(a, device=dev)
                zT = M.ET(torch.as_tensor(np.stack(tp), device=dev)).mean(0, keepdim=True)
                zD = None
                if M.delta in HD:
                    hp = []
                    for _ in range(4 * K):
                        y = ot[rng.integers(len(ot))]; pes = D.eps_of(h, y, 'train'); pe = pes[rng.integers(len(pes))]
                        k = D.match(ep, t0, pe, use_stage=False, rng=rng)
                        if k is not None and k >= 0:
                            w_ = rwin(D, pe, k, h, y, ['train'])
                            if w_ is not None:
                                hp.append(w_)
                        if len(hp) == K:
                            break
                    if not hp:
                        continue
                    zD = M.ED(torch.as_tensor(np.stack(hp), device=dev)).mean(0, keepdim=True)
                pred, c = M.decode(zT, torch.as_tensor(tc.s0_input(ep, t0)[None], device=dev), torch.as_tensor(D.cells[(h, t)]['e'][None], device=dev), zD)
                pred = pred[0]; common = torch.cat([c[0], hm[6:].float().expand(H, -1)], -1)
                for name, p in (('full', pred), ('common', common), ('hand_mean', hm.float().expand(H, -1))):
                    err = (p - a) ** 2 * m
                    dr = (p[:, :6] - a[:, :6]).cpu().numpy() * asd
                    for k2, v in ((f'{name}/nmse', float(err.sum()) / float(m.sum()) / H), (f'{name}/nmse_arm', float(err[:, :6].mean())),
                                  (f'{name}/nmse_finger', float(err[:, 6:].sum()) / float(m[6:].sum()) / H),
                                  (f'{name}/arm_trans_rmse_mm', float(np.sqrt((dr[:, :3] ** 2).sum(1).mean())) * 1000),
                                  (f'{name}/arm_rot_rmse_deg', float(np.degrees(np.sqrt((dr[:, 3:] ** 2).sum(1).mean()))))):
                        acc[k2] = acc.get(k2, 0.0) + v
                tr = a[:, :3].cpu().numpy() * asd[:3] + D.am[h][:3]
                acc['arm_trans_true_rms_mm'] = acc.get('arm_trans_true_rms_mm', 0.0) + float(np.sqrt((tr ** 2).sum(1).mean())) * 1000
                n += 1
                if t0 % (stride * 4) == 0:
                    ZT.append((M.ET(torch.as_tensor(o[None], device=dev)).flatten().cpu().numpy(), tc.HANDS.index(h), tc.TASKS.index(t)))
                    if M.delta in HD:
                        w_ = rwin(D, ep, t0, h, t, ['train', 'val'] if split == 'test' else [split])
                        if w_ is not None:
                            ZD.append((M.ED(torch.as_tensor(w_[None], device=dev)).flatten().cpu().numpy(), tc.HANDS.index(h), tc.TASKS.index(t)))
        res[f'{h}/{t}'] = {k: v / max(n, 1) for k, v in acc.items()} | dict(chunks=n)
    keys = sorted({k for v in res.values() for k in v if k != 'chunks'})
    M.train()
    return dict(Z=dict(T=ZT, D=ZD), mean={k: float(np.mean([v[k] for v in res.values() if k in v])) for k in keys}, cells=res)


def cprobe(Z, li, ci):
    """probe of label li inside each value of the conditioning label ci (groups with >= 2 classes and >= 20 samples), averaged"""
    acc, ch, n = [], [], 0
    for c in sorted({z[ci] for z in Z}):
        sub = [z for z in Z if z[ci] == c]
        if len(sub) < 20 or len({z[li] for z in sub}) < 2:
            continue
        r = probe(sub, li); acc.append(r['acc']); ch.append(r['chance']); n += 1
    return dict(acc=float(np.mean(acc)), chance=float(np.mean(ch)), groups=n) if n else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True); p.add_argument('--out', required=True); p.add_argument('--delta', default='zt_e', choices=['zt_e', 'e', 'zt_e_h', 'zt_e_hr'])
    p.add_argument('--steps', type=int, default=30000); p.add_argument('--bs', type=int, default=256); p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--arm_delta', type=int, default=1)
    p.add_argument('--hold', default='', help='task:hand,... held-out cells (overrides the default / meta.json list)')
    p.add_argument('--s0', default='hand', choices=['hand', 'proprio', 'proprio_hist'])
    p.add_argument('--eval_every', type=int, default=5000); p.add_argument('--seed', type=int, default=None)
    a = p.parse_args()
    meta = json.load(open(Path(a.data) / 'meta.json'))
    if 'hold' in meta:
        tc.TASKS, tc.HANDS, tc.HOLD = list(meta['tasks']), list(meta['hands']), {tuple(c) for c in meta['hold']}
    tc.S0 = a.s0
    if a.hold:
        tc.HOLD = {(x.split(':')[1], x.split(':')[0]) for x in a.hold.split(',')}
    seed = seed_everything(a.seed) if a.seed is not None else seed_everything()
    out = Path(a.out); (out / 'artifacts').mkdir(parents=True, exist_ok=True); (out / 'logs').mkdir(exist_ok=True)
    global RESID
    RESID = a.delta == 'zt_e_hr'
    dev = 'cuda'; D = tc.Data(a.data, 'global'); M = CommonDelta(D.dims, a.delta).to(dev); M.arm_delta = bool(a.arm_delta)
    opt = torch.optim.AdamW(M.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 1000) * 0.5 * (1 + math.cos(math.pi * min(s / a.steps, 1))))
    rng = np.random.default_rng(seed)
    cfg = dict(vars(a), seed=seed, dims=D.dims, hold=sorted(tc.HOLD), tasks=tc.TASKS, hands=tc.HANDS, H=H, params=sum(x.numel() for x in M.parameters()))
    (out / 'config.json').write_text(json.dumps(cfg, indent=1)); print(json.dumps(cfg), flush=True)
    mf = open(out / 'metrics.csv', 'a'); mf.write('step,split,metric,value\n') if mf.tell() == 0 else None
    t0 = time.time()
    for s in range(1, a.steps + 1):
        loss, parts = step_loss(M, sample(D, a.bs, rng), dev)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(M.parameters(), 1.0); opt.step(); sched.step()
        if s % 100 == 0:
            print(f'step {s} loss {float(loss):.4f} ' + ' '.join(f'{k} {v:.4f}' for k, v in parts.items()) + f' {(time.time() - t0) / s:.3f}s/it', flush=True)
            for k, v in parts.items():
                mf.write(f'{s},train,{k},{v}\n')
            mf.flush()
        if s % a.eval_every == 0 or s == a.steps:
            for split in ('val', 'test'):
                r = evaluate(M, D, dev, split); Z = r.pop('Z')
                for k, v in r['mean'].items():
                    mf.write(f'{s},{split},{k},{v}\n')
                print(f'EVAL step {s} {split} ' + json.dumps({k: round(v, 4) for k, v in r['mean'].items()}), flush=True)
                if s == a.steps:
                    r['probe'] = {f'{lab}_from_z{n}': probe(Zs, i) for n, Zs in Z.items() if Zs for lab, i in (('hand', 1), ('task', 2))}
                    r['cond_probe'] = {f'{lab}_from_z{n}_within_{c}': cprobe(Zs, i, 3 - i) for n, Zs in Z.items() if Zs
                                       for lab, i, c in (('hand', 1, 'task'), ('task', 2, 'hand'))}
                    (out / 'artifacts' / f'eval_{split}.json').write_text(json.dumps(r, indent=1))
                    print('PROBE', split, json.dumps(r['probe']), flush=True)
                    print('CPROBE', split, json.dumps(r['cond_probe']), flush=True)
            mf.flush()
            torch.save(dict(model=M.state_dict(), cfg=cfg, step=s, norm=D.norm()), out / 'artifacts' / 'last.pt')
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
