"""ours: offline accuracy of the affordance head on DexJoCo-X demo frames, per (task, hand) cell (2026-11-28 diagnosis).

Runs the trained head (smolvla_aff.aff_pass) on every --every-th frame of every episode of the merged set (held-out cells included:
their masks exist, built without the held-out hand, but the cells were left out of training) and compares with the 8 x 8 label.
  top_in_region  fraction of the TOPK predicted cells whose label > 0.3   (what the region token pools)
  chance         fraction of all cells with label > 0.3                    (a random TOPK pick)
  bce            BCE against the label
  python aff_offline_acc.py --ckpt <pretrained_model> --data <set>/merged --masks <masks.npz> --out <json> [--cache /dev/shm/...]
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--data', required=True); ap.add_argument('--masks', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--cache', default='')
    ap.add_argument('--every', type=int, default=10); ap.add_argument('--batch', type=int, default=64); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--holdout', default='hammer_nail:xhand,pick_bucket:allegro,single_hand_hanoi:wuji')
    a = ap.parse_args()
    os.environ['DXJX_AFF_MASKS'] = a.masks
    import smolvla_aff as A
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    A.install_inference()
    A.check_alignment(a.data, a.masks)
    if a.cache:
        import fastload
        fastload.install(a.data, a.cache)
    pol = SmolVLAPolicy.from_pretrained(a.ckpt).cuda().eval()
    pre, _ = make_pre_post_processors(pol.config, pretrained_path=a.ckpt, preprocessor_overrides={'device_processor': {'device': 'cuda'}})
    z = np.load(a.masks)
    lens, keys = z['episode_length'], [str(k) for k in z['episode_key']]
    start = np.concatenate([[0], np.cumsum(lens)[:-1]])
    idx = np.concatenate([s + np.arange(0, n, a.every) for s, n in zip(start, lens)])
    cell_of_ep = ['|'.join(k.split('|')[:2]) for k in keys]
    ds = LeRobotDataset('dxjx/single', root=a.data)
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx.tolist()), batch_size=a.batch, num_workers=a.workers)
    acc = defaultdict(lambda: np.zeros(4))
    with torch.no_grad():
        for b, batch in enumerate(dl):
            ep = batch['episode_index'].long().numpy()
            batch = pre(batch)
            images, img_masks = pol.prepare_images(batch)
            state = pol.prepare_state(batch)
            logits, _ = A.aff_pass(pol.model, images, img_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK],
                                   state, A.view_index(pol, batch))
            gt = A.masks_for(batch['index'], logits.device, batch['episode_index'])
            top = (gt.gather(1, logits.float().topk(A.TOPK, dim=1).indices) > 0.3).float().mean(1)
            chance = (gt > 0.3).float().mean(1)
            bce = F.binary_cross_entropy_with_logits(logits.float(), gt, reduction='none').mean(1)
            for e, t, c, l in zip(ep, top.cpu().numpy(), chance.cpu().numpy(), bce.cpu().numpy()):
                acc[cell_of_ep[e]] += (t, c, l, 1)
            if b % 50 == 0:
                print(f'[aff-acc] batch {b}/{len(dl)}', flush=True)
    hold = {f'{t}|{h}' for t, h in (x.split(':') for x in a.holdout.split(',') if x)}
    rows = {k: dict(top_in_region=v[0] / v[3], chance=v[1] / v[3], bce=v[2] / v[3], frames=int(v[3]), held_out=k in hold)
            for k, v in sorted(acc.items())}
    summ = {g: {m: float(np.mean([r[m] for r in rows.values() if r['held_out'] == (g == 'held_out')])) for m in ('top_in_region', 'chance', 'bce')}
            for g in ('held_out', 'seen')}
    json.dump(dict(ckpt=a.ckpt, every=a.every, summary=summ, cells=rows), open(a.out, 'w'), indent=1)
    for k, r in rows.items():
        print(f"{k:32s} {'HELD-OUT' if r['held_out'] else 'seen    '} top_in_region {r['top_in_region']:.3f} chance {r['chance']:.3f} bce {r['bce']:.3f}")
    print('AFF_ACC_DONE', json.dumps(summ), flush=True)


if __name__ == '__main__':
    main()
