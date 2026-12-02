"""Active latent dims of a DexJoCo hand space (2026-11-30, user: latent 32 > finger DoF 6-22, does the VAE use them?).
Per hand: joint vectors uniform in the URDF limits -> posterior mean/logvar -> per-dim KL (nats), mean-variance across
samples, PCA dims for 99% of the mean variance. Active dim = KL > 0.01 (Burda et al. activity: Var_x[mu] > 0.01 also shown).
  python active_dims.py <space_dir> [<space_dir> ...]   (each = .../<space>/right-7hand)"""
import sys, json, numpy as np, torch
sys.path.insert(0, __file__.rsplit('/ours/', 1)[0] + '/baselines/lerobot_pi05')
from dexjoco_xlvla import Space
N = 20000
for d in sys.argv[1:]:
    sp = Space(d, 'right'); sd = torch.load(f'{d}/model.pt', map_location='cpu', weights_only=False)['autoencoders']
    print(f'== {d}')
    for hand, h in sp.hands.items():
        name = [k for k in sd if k.endswith('hand_mean_head.weight') and f'_{hand}' in k.split('.')[0] or k.startswith(f'dj_{hand}')]
        pre = sorted({k.split('.')[0] for k in sd if k.endswith('hand_mean_head.weight')})
        pre = [p for p in pre if p.startswith('dj_') and hand.split('_')[0] in p][0]
        lv_k = [k for k in sd if k.startswith(pre + '.') and 'logvar' in k and k.endswith('weight')]
        x = torch.rand(N, len(h['joints'])) * 2 - 1
        with torch.no_grad():
            f = h['enc'](x); mu = h['mean'](f).numpy()
            if lv_k:
                W, b = sd[lv_k[0]].float(), sd[lv_k[0].replace('weight', 'bias')].float(); lv = (f @ W.T + b).numpy()
            else: lv = np.zeros_like(mu)
        kl = 0.5 * (mu ** 2 + np.exp(lv) - 1 - lv).mean(0)
        var = mu.var(0); ev = np.sort(np.linalg.eigvalsh(np.cov(mu.T)))[::-1]; c = np.cumsum(ev) / ev.sum()
        print(f'{hand:16s} dof {len(h["joints"]):2d} | KL>0.01: {(kl > 0.01).sum():2d}/32 | Var[mu]>0.01: {(var > 0.01).sum():2d} | '
              f'PCA 95%: {np.searchsorted(c, .95) + 1:2d}, 99%: {np.searchsorted(c, .99) + 1:2d} | KL total {kl.sum():.2f} | logvar {"yes" if lv_k else "none"}')
