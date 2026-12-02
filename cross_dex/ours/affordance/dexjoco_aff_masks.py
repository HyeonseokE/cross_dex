"""DexJoCo-X: per-frame 16 x 16 affordance masks of the front camera, the training target of the affordance head (2026-11-27).

Afford-VLA style label: one task-conditioned region per frame on the patch grid of the front image (256 px -> pi0.5 resizes to
224 = 16 x 16 SigLIP patches of 14 px, i.e. 16 px cells of the 256 px image). Region = the current stage's map (dexjoco_maps.py):
  grasp subtask     contact map of the stage's object(s)                          (where the hand should touch)
  function subtask  tool map on the object + target map on the target bodies      (what touches what)
                    a stage without a functional contact (lifting the basket) keeps its contact map
Surface points facing the camera are projected with the recorded body poses; cell value = max score of its points (0..255).
--holdout task:hand,... : for those tasks every hand gets the maps built WITHOUT that hand (the held-out cell's demos must not
shape any label). Output follows the merged training set (dexjoco_xlvla_data.py: single tasks x HANDS x the prepared episodes);
episodes are matched to scenes by their lengths (checked to be one-to-one).

  python dexjoco_aff_masks.py --data-root <training_v1> --raw <affordance_raw> --labels <affordance_labels> --out <masks.npz> \
         [--holdout hammer_nail:xhand,...]
"""
import argparse
import glob
import json
import pickle
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

import dexjoco_maps as DM

TASKS = ['hammer_nail', 'pick_bucket', 'single_hand_hanoi']           # order of dexjoco_xlvla_data.SINGLE
IMG, CELL = 256, 16


def main():
    ap = argparse.ArgumentParser()
    for k in ('data-root', 'raw', 'labels', 'out'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--holdout', default=''); ap.add_argument('--min', type=float, default=0.05)
    a = ap.parse_args(); hold = dict(x.split(':') for x in a.holdout.split(',') if x); root = Path(a.data_root)
    masks, eps, info = [], [], {'holdout': hold, 'cells': {}}
    for task in TASKS:
        M = np.load(Path(a.labels) / f'map_{task}.npz'); stages = DM.STAGES[task]
        rows = json.loads((root / 'bundle/manifests' / f'{task}.json').read_text())
        def score(key):
            return M[key + '|loo'][DM.HANDS.index(hold[task])] if task in hold else M[key]
        for hand in DM.HANDS:
            train = [r for r in rows if r['hand'] == hand and r['split'] == 'train']; by_len = {}
            for r in train:
                by_len.setdefault(r['steps'], []).append(r['scene_id'])
            ep_meta = sorted(glob.glob(str(root / 'prepared/lerobot_final_v3/train' / task / hand / 'meta/episodes/*/*.parquet')))
            E = pq.read_table(ep_meta).to_pandas().sort_values('episode_index') if len(ep_meta) == 1 else __import__('pandas').concat([pq.read_table(f).to_pandas() for f in ep_meta]).sort_values('episode_index')
            lens = E['length'].tolist(); assert len(lens) == len(train) == 50, (task, hand, len(lens))
            if 'source_scene' in E:                                         # the prepared set records its scenes (2026-11-27 check: same order as the manifest)
                scenes = E['source_scene'].tolist()
            else:
                used = {}; scenes = []
                for n in lens:                                              # same length -> take the scenes in manifest order
                    k = used.get(n, 0); scenes.append(by_len[n][k]); used[n] = k + 1
            ambiguous = sum(len(v) > 1 for v in by_len.values())
            G = pickle.load(open(Path(a.raw) / f'geometry_{task}__{hand}.pkl', 'rb')); nid = {n: i for i, n in enumerate(G['body_names'])}
            lab = np.load(Path(a.labels) / f'frames_{task}__{hand}.npz'); area = []
            for e, sc in enumerate(scenes):
                row = next(r for r in train if r['scene_id'] == sc); cam = json.loads((root / 'bundle' / row['contract']).read_text())['cameras']['front']
                Rc = Rotation.from_quat(np.asarray(cam['quaternion_body_wxyz'])[[1, 2, 3, 0]]).as_matrix(); pc0 = np.asarray(cam['position_body_m'])
                f = (IMG / 2) / np.tan(np.radians(cam['vertical_fov_deg']) / 2)
                z = np.load(Path(a.raw) / task / hand / f'{sc}.npz'); ids = list(z['body_ids']); sp = lab[sc]; T = len(sp); assert T == lens[e], (task, hand, sc, T, lens[e])
                out = np.zeros((T, CELL * CELL), np.uint8)
                for k, (objs, mover, tg, _, _) in enumerate(stages):
                    for ph in (0, 1):
                        fr = np.nonzero((sp[:, 0] == k) & (sp[:, 1] == ph))[0]
                        if len(fr) == 0:
                            continue
                        keys = [(f'contact|{k}|{b}', b) for b in objs] if ph == 0 or not tg else [(f'tool|{k}|{b}', b) for b in objs] + [(f'target|{k}|{b}', b) for b in tg]
                        for key, b in keys:
                            s = score(key); keep = s > a.min
                            if not keep.any():
                                continue
                            P, N, s = M[f'{b}|points'][keep], M[f'{b}|normals'][keep], s[keep]
                            q = z['pose'][fr, ids.index(nid[b])].astype(np.float64); R = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_matrix()
                            pw = np.einsum('tij,pj->tpi', R, P) + q[:, None, :3]; nw = np.einsum('tij,pj->tpi', R, N)
                            c = (pw - pc0) @ Rc; front = ((pw - pc0) * nw).sum(-1) < 0
                            u = IMG / 2 + f * c[..., 0] / -c[..., 2]; v = IMG / 2 - f * c[..., 1] / -c[..., 2]
                            ok = front & (c[..., 2] < 0) & (u >= 0) & (u < IMG) & (v >= 0) & (v < IMG)
                            ti, pi = np.nonzero(ok); cell = (v[ti, pi] // (IMG // CELL)).astype(int) * CELL + (u[ti, pi] // (IMG // CELL)).astype(int)
                            val = np.round(s[pi] * 255).astype(np.uint8)
                            np.maximum.at(out, (fr[ti], cell), val)
                masks.append(out); eps.append((task, hand, sc, T)); area.append((out > 76).sum(1).mean())
            info['cells'][f'{task}|{hand}'] = dict(scenes_ambiguous_lengths=ambiguous, cells_above_0_3_mean=float(np.mean(area)))
            print(task, hand, 'episodes', len(scenes), 'ambiguous lengths', ambiguous, 'cells >0.3 per frame', round(float(np.mean(area)), 1), flush=True)
    A = np.concatenate(masks); lens = np.array([e[3] for e in eps])
    np.savez_compressed(a.out, masks=A, episode_length=lens, episode_key=np.array(['|'.join(e[:3]) for e in eps]))
    json.dump(info, open(str(a.out).replace('.npz', '.json'), 'w'), indent=1)
    print('frames', len(A), 'episodes', len(eps), 'empty frames', int((A.max(1) == 0).sum()), 'mean cells >0.3', float((A > 76).sum(1).mean()))


if __name__ == '__main__':
    main()
