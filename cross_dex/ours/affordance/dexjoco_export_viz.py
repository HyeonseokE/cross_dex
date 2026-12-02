"""DexJoCo-X: frames + projected affordance maps of one episode per (task, hand), as one JSON for the web viewer (2026-11-27).

Per cell --frames frames spread over the episode; each = a JPEG of the released front video (bundle/episodes/.../front.mp4,
frame i = control step i) and the image coordinates of the surface points of the current stage's maps (dexjoco_maps.py):
contact (hand <-> object), tool and target (object <-> target). Camera = the contract's front camera (world frame, MuJoCo
convention: looks along -z, +y up). Points facing away from the camera are dropped (--two_sided keeps them).

  python dexjoco_export_viz.py --data-root <training_v1> --raw <affordance_raw> --labels <affordance_labels> --out viz_dj.json
"""
import argparse
import base64
import io
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

import dexjoco_maps as DM


def main():
    ap = argparse.ArgumentParser()
    for k in ('data-root', 'raw', 'labels', 'out'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--frames', type=int, default=12); ap.add_argument('--scene', type=int, default=0); ap.add_argument('--width', type=int, default=384)
    ap.add_argument('--quality', type=int, default=72); ap.add_argument('--min', type=float, default=0.08); ap.add_argument('--two_sided', action='store_true')
    a = ap.parse_args(); root = Path(a.data_root) / 'bundle'; meta = json.load(open(Path(a.labels) / 'maps_meta.json'))['tasks']; R = {'cells': []}
    import pickle
    for task, stages in DM.STAGES.items():
        rows = json.loads((root / 'manifests' / f'{task}.json').read_text()); M = np.load(Path(a.labels) / f'map_{task}.npz')
        texts = [t for st in stages for t in (st[3], st[4])]
        for hi, hand in enumerate(DM.HANDS):
            row = [r for r in rows if r['hand'] == hand and r['split'] == 'train'][a.scene]; ep = root / Path(row['tensor']).parent
            cam = json.loads((ep / 'contract.json').read_text())['cameras']['front']; assert cam['body'] == 'world'
            Rc = Rotation.from_quat(np.asarray(cam['quaternion_body_wxyz'])[[1, 2, 3, 0]]).as_matrix(); pc0 = np.asarray(cam['position_body_m'])
            z = np.load(Path(a.raw) / task / hand / f"{row['scene_id']}.npz"); G = pickle.load(open(Path(a.raw) / f'geometry_{task}__{hand}.pkl', 'rb'))
            ids = list(z['body_ids']); nid = {n: i for i, n in enumerate(G['body_names'])}; lab = np.load(Path(a.labels) / f'frames_{task}__{hand}.npz')[row['scene_id']]
            vid = imageio.get_reader(ep / 'front.mp4'); T = len(lab); pick = np.unique(np.linspace(0, T - 1, a.frames).astype(int)); fr = []
            for i in pick:
                im = Image.fromarray(vid.get_data(int(i))).convert('RGB'); w, h = im.size; s = a.width / w; f = (h / 2) / np.tan(np.radians(cam['vertical_fov_deg']) / 2)
                im = im.resize((a.width, int(round(h * s)))); b = io.BytesIO(); im.save(b, 'JPEG', quality=a.quality); k, ph = int(lab[i, 0]), int(lab[i, 1]); maps = {'contact': [], 'tool': [], 'target': []}; ppm = 0.0
                for key in M.files:
                    part = key.split('|')
                    if len(part) != 3 or int(part[1]) != k:
                        continue
                    kind, _, body = part; q = z['pose'][i, ids.index(nid[body])]; Ro = Rotation.from_quat(q[[4, 5, 6, 3]]).as_matrix(); pw = M[f'{body}|points'] @ Ro.T + q[:3]; nw = M[f'{body}|normals'] @ Ro.T
                    c = (pw - pc0) @ Rc; uv = np.stack([w / 2 + f * c[:, 0] / -c[:, 2], h / 2 - f * c[:, 1] / -c[:, 2]], 1) * s; sc = M[key]
                    m = (sc > a.min) & (a.two_sided or ((pw - pc0) * nw).sum(1) < 0); maps[kind] += np.c_[np.round(uv[m]).astype(int), np.round(sc[m] * 100).astype(int)].reshape(-1).tolist()
                    ppm = max(ppm, float(np.median(f / -c[:, 2]) * s))
                fr.append({'i': int(i), 'sub': k * 2 + ph, 'img': base64.b64encode(b.getvalue()).decode(), 'maps': maps, 'px_per_m': ppm})
            vid.close(); st = meta[task]['stages']
            iou = {f'{k}': v for s_ in st for k, v in s_['maps'].items()}
            R['cells'].append({'task': task, 'hand': hand, 'n': T, 'w': a.width, 'h': int(round(h * s)), 'subtasks': texts, 'frames': fr, 'scene': row['scene_id'],
                               'hand_iou': {k: v['hand_vs_rest_iou'][hi] for k, v in iou.items() if k.startswith('contact')},
                               'loo_iou': {k: v['without_one_hand_iou'][hi] for k, v in iou.items() if k.startswith('contact')}})
            print(task, hand, row['scene_id'], 'frames', len(fr), 'of', T, 'points', [len(v) // 3 for v in fr[len(fr) // 2]['maps'].values()], flush=True)
    json.dump(R, open(a.out, 'w')); print('size MB', Path(a.out).stat().st_size / 1e6)


if __name__ == '__main__':
    main()
