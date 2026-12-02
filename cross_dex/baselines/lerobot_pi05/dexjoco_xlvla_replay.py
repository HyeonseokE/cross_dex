"""Pre-training check of the XL-VLA finger path (2026-11-27): replay demos in DexJoCo-X through the SERVING decoder.

decode (LeRobot env, needs torch):  for K train episodes per task x hand, oracle tokens = what a perfect policy would output
    (arm = the saved training labels, fingers = normalized XL-VLA latent of the saved actuator targets) ->
    dexjoco_xlvla.TokenLayout.actions (the server's decoder) -> [T, 80] commands.  Also the baseline's decoder on the
    saved labels (Native200PolicyAdapter.actions).  Writes <out>/<task>__<hand>__<scene>.npz and errors.
replay (DexJoCo-X env, no torch):   open-loop replay of both command sequences from the episode's scene seed
    (Runtime.step = the evaluator's clip + step), success = info['succeed'] within the sequence. --video: front camera mp4.

  python dexjoco_xlvla_replay.py decode --data-root <training_v1> --space-root <xlvla_space> --stats <latent_stats.json>
         --tasks a,b --hands x,y --per 2 --out <dir>
  python dexjoco_xlvla_replay.py replay --data-root <training_v1> --out <dir> [--video <n episodes>]
(run from the DexJoCo-X root)
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rows(data_root, task, hand, per):
    m = json.loads((Path(data_root) / 'bundle/manifests' / f'{task}.json').read_text())
    r = [x for x in m if x['hand'] == hand and x['split'] == 'train']
    return r[:per]


def obs_masks(action_mask):
    """native.npz action_mask [2, 28] (per arm: 6 arm + fingers) -> arm40_v1 mask [80]"""
    out = np.zeros(80, bool)
    for arm in range(2):
        out[arm * 40: arm * 40 + 28] = action_mask[arm]
    return out


def decode(a):
    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, str(HERE))
    import dexjoco_xlvla as X
    from dataset.tools.adapters import load_training_stats
    from dataset.tools.policy_adapter import Native200PolicyAdapter
    groups = load_training_stats(a.data_root, 'beingh_final_v3')
    fing = X.load(a.space_root, 'evaluation/contracts.json', a.stats)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task in a.tasks.split(','):
        mode = 'ego_interleave38' if task.startswith('bimanual_') else 'single_right38'
        for hand in a.hands.split(','):
            native = Native200PolicyAdapter({f'{task}/{hand}': groups[f'{task}/{hand}']})
            for r in rows(a.data_root, task, hand, a.per):
                z = np.load(Path(a.data_root) / 'bundle' / r['tensor'])
                lab, raw, am = z['training_labels'].astype(np.float32), z['action'], z['action_mask']
                T = len(lab)
                obs = dict(task=task, hand=hand, action_mask=obs_masks(am[0]))
                lay = X.TokenLayout(mode, T, fing, native)
                vec = {}
                for side in lay.sides:
                    v = np.zeros((T, X.PER_ARM), np.float32)
                    if side in fing.sides(task, hand):
                        b, arm = X.BASE[side], 0 if side == 'right' else 1
                        raw80 = np.zeros((T, 80))
                        raw80[:, b: b + 28] = raw[:, arm]
                        v[:, :6] = lab[:, b:b + 6]
                        v[:, 6:] = fing.stats.norm(side, fing.latent_from_raw(task, hand, side, raw80, 'action'))
                    vec[side] = v
                if lay.bimanual:
                    tok = np.empty((2 * T, X.PER_ARM), np.float32)
                    tok[0::2], tok[1::2] = vec['left'], vec['right']
                else:
                    tok = vec['right']
                phys_x = lay.actions(tok, obs)
                phys_n = np.asarray(native.actions(lab, obs), np.float64)
                err = {}
                for side in fing.sides(task, hand):
                    b, arm = X.BASE[side], 0 if side == 'right' else 1
                    n = int(am[0, arm].sum()) - 6
                    err[side] = dict(arm_max_abs=float(np.abs(phys_x[:, b:b + 6] - phys_n[:, b:b + 6]).max()),
                                     finger_deg_mean=float(np.degrees(np.abs(phys_x[:, b + 6:b + 6 + n] - raw[:, arm, 6:6 + n])).mean()),
                                     finger_deg_max=float(np.degrees(np.abs(phys_x[:, b + 6:b + 6 + n] - raw[:, arm, 6:6 + n])).max()),
                                     native_vs_raw_max=float(np.abs(phys_n[:, b:b + 6 + n] - raw[:, arm, :6 + n]).max()))
                name = f"{task}__{hand}__{r['scene_id']}"
                np.savez(out / f'{name}.npz', xlvla=phys_x, native=phys_n, seed=r['seed'], steps=T)
                summary[name] = err
                print(name, json.dumps(err), flush=True)
    (out / 'decode.json').write_text(json.dumps(summary, indent=1))


def replay(a):
    sys.path.insert(0, 'evaluation')
    from runtime import Runtime
    out = Path(a.out)
    res, nvid = {}, 0
    for f in sorted(glob.glob(str(out / '*__*__scene_*.npz'))):
        name = Path(f).stem
        task, hand, scene = name.split('__')
        z = np.load(f)
        res[name] = {}
        for kind in ('native', 'xlvla'):
            video = kind == 'xlvla' and nvid < a.video
            rt = Runtime(task, hand, int(z['seed']), 'arm40_v1', 'native', render=video)
            first, frames, clipped = None, [], 0
            for t, act in enumerate(z[kind]):
                ok, term, trunc, c, _ = rt.step(act)
                clipped += c
                if video and t % 2 == 0:
                    o = rt.observation()
                    frames.append(np.concatenate([o['base'], o['wrist_right']], 1))
                if ok and first is None:
                    first = t
                if term or trunc:
                    break
            rt.close()
            res[name][kind] = dict(success=first is not None, first_success_step=first, steps=int(z['steps']), clipped=clipped)
            if video:
                import imageio.v2 as imageio
                imageio.mimwrite(out / f'{name}__xlvla.mp4', frames, fps=10)
                nvid += 1
        print(name, json.dumps(res[name]), flush=True)
    (out / 'replay.json').write_text(json.dumps(res, indent=1))
    for kind in ('native', 'xlvla'):
        print(kind, 'success', sum(v[kind]['success'] for v in res.values()), '/', len(res), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['decode', 'replay'])
    p.add_argument('--data-root', required=True)
    p.add_argument('--space-root')
    p.add_argument('--stats')
    p.add_argument('--tasks', default='hammer_nail,pick_bucket,single_hand_hanoi,bimanual_microwave_cook,bimanual_photograph,bimanual_unlock_ipad')
    p.add_argument('--hands', default='allegro,inspire,leap,linkerhand_l20,sharpa_wave,wuji,xhand')
    p.add_argument('--per', type=int, default=1)
    p.add_argument('--video', type=int, default=0)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    decode(a) if a.mode == 'decode' else replay(a)


if __name__ == '__main__':
    main()
