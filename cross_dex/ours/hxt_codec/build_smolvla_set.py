"""SmolVLA training set whose action is the hand-agnostic task code z_T (DexJoCo-X single-arm, 2026-12-02).
The policy predicts only z_T; the frozen decoder of the representation (train_codec.py / train_common_delta.py checkpoint) turns it
into the native actions of each hand with the hand descriptor e (+ the precomputed hand code z_D) and the proprio state (serve_hxt.py).

Source = the joint-space SmolVLA set used by the baselines (ours/affordance/train_smolvla_aff.sh SPACE=joint: joint_pi05/single/merged,
1050 episodes, same videos / prompts / frames). Per frame t of an episode (task, hand, scene):
  action             z_T(t) = E_T(object chunk [t, t+16)) of the frozen encoder (2 tokens x 32 = 64), the chunk past the end of the hxt
                     episode repeats its last frame; quantile-normalized per dim (q01 -> -1, q99 -> 1) over the training episodes
                     (held-out cells excluded) -> latent_stats.json
  observation.state  the source state (normalized native 32) padded with zeros to 64 (SmolVLA state width = action width);
                     --state-bundle <training_v1> --dexjoco <repo>: recomputed from the bundle exactly as the evaluator's adapter does
                     (adapters.encode + normalize with the frozen beingh_final_v3 statistics, [0:32]) -> any of the 1050-episode sets
                     (joint_pi05 / eh_pi05 / xlvla_pi05, same episodes, frames, videos) can be the source
Videos are linked, not copied. Also writes decoder.pt for the server: model weights, config, normalization, e per hand, z_D per hand
(mean over the hand's training windows, zt_e_h / zt_e_hr only), latent statistics.

  python build_smolvla_set.py --src <joint_pi05/single> --hxt <hxt_codec_v1> --ckpt <run>/artifacts/last.pt
         --masks <affordance_labels/masks_front_diag.npz> --out <hxt_pi05/<variant>/single>
"""
import argparse
import glob
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

import train_codec as tc
import train_common_delta as cd
from train_codec import H

W = 64


def list_col(arr2d, dtype=pa.float32()):
    n, d = arr2d.shape
    return pa.ListArray.from_arrays(pa.array(np.arange(0, (n + 1) * d, d, dtype=np.int32)), pa.array(arr2d.reshape(-1).astype(np.float32), type=dtype))


def load_model(ckpt_path, hxt):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False); cfg = ck['cfg']
    tc.HOLD = {tuple(c) for c in cfg['hold']}; tc.S0 = cfg.get('s0', 'hand')
    D = tc.Data(hxt, cfg.get('arm_norm', 'global'))
    for k in ('am', 'asd'):                                    # the rebuilt normalization must be the checkpoint's
        assert all(np.allclose(np.asarray(ck['norm'][k][h]), getattr(D, k)[h]) for h in tc.HANDS), k
    if 'delta' in cfg:
        cd.RESID = cfg['delta'] == 'zt_e_hr'; M = cd.CommonDelta(D.dims, cfg['delta']); M.arm_delta = bool(cfg.get('arm_delta', 1))
    else:
        M = tc.Codec(D.dims, variant=cfg['variant'])
    M.load_state_dict(ck['model']); M.eval()
    return ck, cfg, D, M


@torch.no_grad()
def z_episode(M, ep, L):
    """z_T for every frame of a dataset episode of length L (hxt episode may be a few frames shorter)"""
    T = len(ep['objn']); idx = np.clip(np.arange(L)[:, None] + np.arange(H)[None], 0, T - 1)
    out = []
    for s in range(0, L, 512):
        out.append(M.ET(torch.as_tensor(ep['objn'][idx[s:s + 512]])).flatten(1).numpy())
    return np.concatenate(out)


@torch.no_grad()
def hand_codes(M, D):
    """z_D per hand = mean over its training windows (stride 8) on its training tasks"""
    out = {}
    for h in tc.HANDS:
        Z = []
        for t in tc.TASKS:
            if (h, t) not in D.train_cells:
                continue
            for ep in D.eps_of(h, t, 'train'):
                for k in range(0, len(ep['act']) - H, 8):
                    w = cd.rwin(D, ep, k, h, t, ['train'])
                    if w is not None:
                        Z.append(w)
        out[h] = M.ED(torch.as_tensor(np.stack(Z))).mean(0).numpy()
        print('z_D', h, len(Z), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ('--src', '--hxt', '--ckpt', '--masks', '--out'):
        ap.add_argument(k, required=True)
    ap.add_argument('--state-bundle', default=''); ap.add_argument('--dexjoco', default='/workspace/codes/dexjoco/DexJoCo-X')
    a = ap.parse_args(); src, out = Path(a.src), Path(a.out)
    ck, cfg, D, M = load_model(a.ckpt, a.hxt)
    E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(src / 'merged/meta/episodes/*/*.parquet')))]).sort_values('episode_index')
    keys = np.load(a.masks)['episode_key']; assert len(keys) == len(E) == 1050
    Z, gap = {}, []
    for i, (key, L, scene) in enumerate(zip(keys, E['length'].to_numpy(), E['source_scene'].to_numpy())):
        t, h, sc = key.split('|'); assert sc == str(scene), (i, key, scene)
        ep = next(e for e in D.cells[(h, t)]['eps'] if e['scene'] == sc)
        gap.append(int(L) - len(ep['objn'])); assert 0 <= gap[-1] <= 20, (key, L, len(ep['objn']))
        Z[i] = (t, h, z_episode(M, ep, int(L)))
    NS = {}
    if a.state_bundle:                                      # native32 state from the bundle (the evaluator's normalization)
        import sys
        sys.path.insert(0, a.dexjoco)
        from dataset.tools.adapters import encode, load_training_stats
        from dataset.tools.normalization import normalize
        groups = load_training_stats(Path(a.state_bundle), 'beingh_final_v3'); man = {}
        for i, (key, L) in enumerate(zip(keys, E['length'].to_numpy())):
            t, h, sc = key.split('|')
            if t not in man:
                man[t] = {(r['hand'], r['scene_id']): r for r in json.load(open(Path(a.state_bundle) / 'bundle/manifests' / f'{t}.json')) if r['split'] == 'train'}
            b = np.load(Path(a.state_bundle) / 'bundle' / man[t][(h, sc)]['tensor'])
            st, sm = encode(b['state'], b['state_mask'], 'state', 'beingh05')
            NS[i] = np.asarray(normalize(st, sm, groups[f'{t}/{h}']['state']), np.float32)[:, :32]
            assert len(NS[i]) == int(L), (key, len(NS[i]), L)
    tr = [z for (t, h, z) in Z.values() if (h, t) in D.train_cells]
    allz = np.concatenate(tr); q01, q99 = np.quantile(allz, 0.01, 0), np.quantile(allz, 0.99, 0)
    norm = lambda z: (2 * (z - q01) / (q99 - q01) - 1).astype(np.float32)   # noqa: E731
    print(f'episodes {len(Z)}, frames past the hxt end: max {max(gap)}, mean {np.mean(gap):.2f}; z range q01 {q01.min():.2f} q99 {q99.max():.2f}', flush=True)
    if out.exists():
        shutil.rmtree(out)
    (out / 'merged/meta').mkdir(parents=True)
    for f in glob.glob(str(src / 'merged/videos/**/*.mp4'), recursive=True):     # per-file links (glob '**' may not follow dir links)
        d = out / 'merged' / Path(f).relative_to(src / 'merged'); d.parent.mkdir(parents=True, exist_ok=True); os.symlink(os.path.realpath(f), d)
    for f in glob.glob(str(src / 'merged/meta/*')):
        (shutil.copytree if os.path.isdir(f) else shutil.copy)(f, out / 'merged/meta' / os.path.basename(f))
    acts, states = [], []
    for f in sorted(glob.glob(str(src / 'merged/data/*/*.parquet'))):
        t = pq.read_table(f); epi = t.column('episode_index').to_numpy(); fi = t.column('frame_index').to_numpy()
        A = np.stack([norm(Z[int(e)][2][int(k)]) for e, k in zip(epi, fi)])
        S0 = (np.stack([NS[int(e)][int(k)] for e, k in zip(epi, fi)]) if NS else
              np.stack(t.column('observation.state').to_numpy(zero_copy_only=False)).astype(np.float32)[:, :32])
        S = np.zeros((len(S0), W), np.float32); S[:, :S0.shape[1]] = S0
        t = t.set_column(t.schema.get_field_index('action'), 'action', list_col(A))
        t = t.set_column(t.schema.get_field_index('observation.state'), 'observation.state', list_col(S))
        dst = out / 'merged/data' / Path(f).parent.name; dst.mkdir(parents=True, exist_ok=True); pq.write_table(t, dst / Path(f).name)
        acts.append(A); states.append(S)
    info = json.loads((out / 'merged/meta/info.json').read_text())
    for k in ('action', 'observation.state'):
        info['features'][k]['shape'] = [W]; info['features'][k]['names'] = None
    (out / 'merged/meta/info.json').write_text(json.dumps(info, indent=4))
    st = json.loads((out / 'merged/meta/stats.json').read_text())
    for k, X in (('action', np.concatenate(acts)), ('observation.state', np.concatenate(states))):
        st[k] = dict(min=X.min(0).tolist(), max=X.max(0).tolist(), mean=X.mean(0).tolist(), std=X.std(0).tolist(),
                     q01=np.quantile(X, 0.01, 0).tolist(), q99=np.quantile(X, 0.99, 0).tolist(), count=[len(X)])
    (out / 'merged/meta/stats.json').write_text(json.dumps(st, indent=1))
    vm = json.loads((src / 'valid_mask_by_task_index.json').read_text())
    (out / 'valid_mask_by_task_index.json').write_text(json.dumps({k: [1] * W for k in vm}))
    lat = dict(latent=dict(q01=q01.tolist(), q99=q99.tolist()), ckpt=a.ckpt, hold=cfg['hold'])
    (out / 'latent_stats.json').write_text(json.dumps(lat, indent=1))
    e = {h: D.cells[(h, tc.TASKS[0])]['e'].tolist() for h in tc.HANDS}
    zd = hand_codes(M, D) if cfg.get('delta') in cd.HD else None
    torch.save(dict(model=ck['model'], cfg=cfg, norm=ck['norm'], e=e, zD=zd, latent=lat['latent'], tasks=tc.TASKS, hands=tc.HANDS,
                    dims=D.dims, actm={f'{t}/{h}': D.cells[(h, t)]['actm'].tolist() for (h, t) in D.cells}), out / 'decoder.pt')
    # self-check: decode the dataset's own z_T back to actions and compare with the recorded native actions (normalized MSE)
    err = {}
    with torch.no_grad():
        for (h, t) in sorted(D.cells):
            eps = D.cells[(h, t)]['eps'][:5]; se = []
            for ep in eps:
                z = z_episode(M, ep, len(ep['objn']))
                for k in range(0, len(ep['act']) - H, 8):
                    zT = torch.as_tensor(z[k].reshape(1, 2, -1)); s0 = torch.as_tensor(ep['s0n'][k:k + 1]); ev = torch.as_tensor(D.cells[(h, t)]['e'][None])
                    if 'delta' in cfg:
                        zD = torch.as_tensor(zd[h][None]) if zd is not None else None
                        p, _ = M.decode(zT, s0, ev, zD)
                    else:
                        p = M.decode(zT, None, torch.zeros(1, 1, M.rp.in_features), s0, ev)
                    m = torch.as_tensor(D.cells[(h, t)]['actm']); se.append(float((((p[0] - torch.as_tensor(ep['actn'][k:k + H])) ** 2) * m).sum() / m.sum() / H))
            err[f'{h}/{t}'] = float(np.mean(se))
    json.dump(dict(self_decode_nmse=err, held=[f'{h}/{t}' for (h, t) in sorted(tc.HOLD)]), open(out / 'checks.json', 'w'), indent=1)
    print('self-decode nMSE (own z_T, first 5 demos): train cells mean',
          round(float(np.mean([v for k, v in err.items() if tuple(k.split('/')) not in tc.HOLD])), 4),
          'held-out', {k: round(v, 4) for k, v in err.items() if tuple(k.split('/')) in tc.HOLD}, flush=True)
    print('BUILD_DONE', out, flush=True)


if __name__ == '__main__':
    main()
