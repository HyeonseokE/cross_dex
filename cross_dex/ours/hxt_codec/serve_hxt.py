#!/usr/bin/env python
"""Serve a SmolVLA checkpoint that predicts the task code z_T (build_smolvla_set.py) to the official DexJoCo-X evaluator (2026-12-02).

Reuses ours/affordance/dexjoco_serve_smolvla.py -> baselines/lerobot_pi05/dexjoco_serve.py unchanged (prompt, images, noise,
batching, WebSocket) through their XL-VLA hook: dexjoco_serve builds `dexjoco_xlvla.TokenLayout(layout, horizon, fingers, native)`
when --fingers xlvla; this file replaces dexjoco_xlvla.load / TokenLayout (in memory, before the server imports them) with HxtLayout:
  state    the normalized native state [0:32] (what the joint-space set stores) padded to 64
  noise    the evaluator's flow noise (25 x 80) -> its first 64 columns
  actions  token k (64, quantile-normalized z_T) -> z_T -> frozen decoder(z_T, proprio state, e[, z_D]) -> 16 native actions
           (denormalized per hand). Rows 0..15 come from token 0, rows 16..24 from token 16 (the evaluator executes the first 8).
           The physical command = the frozen DexJoCo-X decoder of zero labels (left arm / unused dims) with the right arm's
           [0 : 6 + actuators] replaced by the decoded actions (same units as the bundle actions).
  python serve_hxt.py --decoder <hxt_pi05/<variant>/single/decoder.pt> [dexjoco_serve.py arguments: --dexjoco --data-root --ckpt --port ...]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '../affordance')))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '../../baselines/lerobot_pi05')))
W, HOR = 64, 16


class HxtDecoder:
    def __init__(self, path, device='cpu'):
        import torch
        import train_codec as tc
        import train_common_delta as cd
        from add_proprio import prop_from_native
        self.torch, self.prop_from_native = torch, prop_from_native
        b = torch.load(path, map_location='cpu', weights_only=False); cfg = b['cfg']
        tc.TASKS, tc.HANDS = b['tasks'], b['hands']
        if 'delta' in cfg:
            cd.RESID = cfg['delta'] == 'zt_e_hr'; self.M = cd.CommonDelta(b['dims'], cfg['delta']); self.M.arm_delta = bool(cfg.get('arm_delta', 1))
        else:
            self.M = tc.Codec(b['dims'], variant=cfg['variant'])
        self.M.load_state_dict(b['model']); self.M.eval()
        n = b['norm']; self.am = {h: np.asarray(v) for h, v in n['am'].items()}; self.asd = {h: np.asarray(v) for h, v in n['asd'].items()}
        self.pm, self.ps = np.asarray(n['pm']), np.asarray(n['ps'])
        self.e = {h: np.asarray(v, np.float32) for h, v in b['e'].items()}; self.zD = b['zD']
        self.q01, self.q99 = np.asarray(b['latent']['q01']), np.asarray(b['latent']['q99'])
        self.cfg, self.actm = cfg, b['actm']
        print(f'[hxt-serve] decoder {path}: {cfg.get("delta", cfg.get("variant"))}, arm_delta {cfg.get("arm_delta", 1)}, s0 {n["s0"]}, '
              f'hold {cfg["hold"]}', flush=True)

    def decode(self, zn, hand, state80, mask80):
        """normalized z_T [64] -> native actions [16, 6 + 22] (physical, padded)"""
        torch = self.torch
        z = (np.asarray(zn, np.float64) + 1) * 0.5 * (self.q99 - self.q01) + self.q01
        s0 = (self.prop_from_native(state80, mask80) - self.pm) / self.ps
        zT = torch.as_tensor(z.reshape(1, 2, -1), dtype=torch.float32); s0 = torch.as_tensor(s0, dtype=torch.float32)
        e = torch.as_tensor(self.e[hand][None])
        with torch.no_grad():
            if 'delta' in self.cfg:
                zD = torch.as_tensor(self.zD[hand][None]) if self.zD is not None else None
                p, _ = self.M.decode(zT, s0, e, zD)
            else:
                p = self.M.decode(zT, None, torch.zeros(1, 1, self.M.rp.in_features), s0, e)
        return p[0].numpy().astype(np.float64) * self.asd[hand] + self.am[hand]


class HxtLayout:
    def __init__(self, mode, horizon, fingers, native):
        self.mode, self.horizon, self.width, self.token_horizon, self.state_dim = mode, horizon, W, horizon, W
        self.fingers, self.native, self.dec = fingers, native, fingers   # `fingers` = the HxtDecoder (hasattr check in dexjoco_serve)
        self.first = set()

    def state(self, observation):
        full, _ = self.native.state(observation)
        v = np.zeros(W, np.float32); v[:32] = np.asarray(full[:32], np.float32)
        return v

    def noise(self, value):
        value = np.asarray(value, np.float32)
        if value.shape != (self.horizon, 80):
            raise ValueError('Wrong physical flow noise shape')
        return value[:, :W].copy()

    def actions(self, tokens, observation):
        tokens = np.asarray(tokens, np.float32)
        if tokens.shape != (self.token_horizon, W) or not np.isfinite(tokens).all():
            raise ValueError('Wrong model action token shape')
        hand = observation['hand']
        st, sm, amask = observation['state'], observation['state_mask'], np.asarray(observation['action_mask'], bool)
        n = int(amask[:40].sum())                                   # right arm: 6 + actuators
        a0 = self.dec.decode(tokens[0], hand, st, sm)
        a1 = self.dec.decode(tokens[HOR], hand, st, sm)
        act = np.concatenate([a0, a1])[:self.horizon]
        phys = np.array(self.native.actions(np.zeros((self.horizon, 200), np.float32), observation), np.float64)
        phys[:, :n] = act[:, :n]
        key = (observation['task'], hand)
        if key not in self.first:
            self.first.add(key)
            print(f'[hxt-serve] first actions {key}: dims {n}, arm[0] {np.round(phys[0, :6], 4).tolist()}, '
                  f'fingers[0] {np.round(phys[0, 6:n], 3).tolist()}, step-to-step change {np.abs(np.diff(phys[:16, :n], axis=0)).mean():.4f}', flush=True)
        return phys


def main():
    i = sys.argv.index('--decoder'); path = sys.argv[i + 1]; del sys.argv[i:i + 2]
    import dexjoco_xlvla
    dec = HxtDecoder(path)
    dexjoco_xlvla.load = lambda *a, **k: dec
    dexjoco_xlvla.TokenLayout = HxtLayout
    if '--fingers' not in sys.argv:
        sys.argv += ['--fingers', 'xlvla']
    if '--layout' not in sys.argv:
        sys.argv += ['--layout', 'single_right64']
    import dexjoco_serve_smolvla
    dexjoco_serve_smolvla.main()


if __name__ == '__main__':
    main()
