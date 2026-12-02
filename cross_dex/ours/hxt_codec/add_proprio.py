"""Decoder state available at inference for the DexJoCo-X hxt codec files (2026-12-02, SmolVLA stage).
The evaluator gives the policy the native arm40 state (raw, observation['state'] + state_mask): per arm TCP position (3), rotation
vector (3), hand joint positions (contract joint order). The same values in the bundle are TCP position, quaternion (w, x, y, z),
joint positions (dataset/tools/adapters.encode turns the quaternion into the rotation vector). Per frame of every hxt episode (the
first T frames of the bundle episode, T = the hxt length):
    prop = [TCP position 3 | TCP rotation 6D (first two columns) | joint positions padded to 24 | joint mask 24]
written as <task>__<hand>.prop.npz (key prop) next to the hxt files. serve-time: prop_from_native(observation state, mask).

  python add_proprio.py --data-root <training_v1> --hxt <hxt_codec_v1>
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

NQ = 24


def prop(pos, R, q):
    """pos [T,3], R [T,3,3], q [T,n] -> [T, 3 + 6 + 2 NQ]"""
    T, n = q.shape
    qp = np.zeros((T, NQ)); qp[:, :n] = q; qm = np.zeros((T, NQ)); qm[:, :n] = 1
    return np.concatenate([pos, R[:, :, 0], R[:, :, 1], qp, qm], 1).astype(np.float32)


def prop_from_native(state80, mask80):
    """evaluator state (raw native arm40, right arm = [0:40]) -> prop [1, 57]"""
    s, m = np.asarray(state80, np.float64), np.asarray(mask80, bool)
    n = int(m[6:40].sum())
    return prop(s[None, :3], Rot.from_rotvec(s[None, 3:6]).as_matrix(), s[None, 6:6 + n])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data-root', required=True); ap.add_argument('--hxt', required=True)
    a = ap.parse_args(); D, X = Path(a.data_root), Path(a.hxt); meta = json.loads((X / 'meta.json').read_text())
    for t in meta['tasks']:
        man_all = json.load(open(D / 'bundle/manifests' / f'{t}.json'))
        for h in meta['hands']:
            z = np.load(X / f'{t}__{h}.npz'); man = sorted([r for r in man_all if r['hand'] == h and r['split'] == 'train'], key=lambda r: r['scene_id'])
            assert [r['scene_id'] for r in man] == [str(s) for s in z['scenes']], (t, h)
            out = []
            for r, T in zip(man, z['lengths']):
                b = np.load(D / 'bundle' / r['tensor']); S, sm = b['state'][:, 0], b['state_mask'][0, 0].astype(bool)
                n = int(sm[7:].sum()); assert sm[:7].all() and T <= len(S), (t, h, r['scene_id'])
                R = Rot.from_quat(S[:T, 3:7], scalar_first=True).as_matrix()
                # check against the native encoding the evaluator uses (rotation vector of the same quaternion)
                rv = Rot.from_quat(S[:T, [4, 5, 6, 3]]).as_rotvec(); assert np.allclose(Rot.from_rotvec(rv).as_matrix(), R, atol=1e-5)
                out.append(prop(S[:T, :3], R, S[:T, 7:7 + n]))
            P = np.concatenate(out); assert len(P) == int(z['lengths'].sum())
            np.savez_compressed(X / f'{t}__{h}.prop.npz', prop=P)
            print(t, h, P.shape, 'joints', int(P[0, 9 + NQ:].sum()), flush=True)


if __name__ == '__main__':
    main()
