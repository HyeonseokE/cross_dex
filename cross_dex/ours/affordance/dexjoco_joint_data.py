"""DexJoCo-X single-arm joint-space dataset for the SmolVLA composition-generalization baselines (RSS2027, 2026-11-27).

Same construction as baselines/lerobot_pi05/dexjoco_xlvla_data.py (imported, unchanged: same episodes, frames, videos, prompts,
per-task loss mask, merge, stats), only the per-arm vector differs: the joint-space baseline's layout single_right32
(HF CSI-Dex/pi05-dexjoco-x-single3task-7hand) = native labels [b : b+32] of the arm (arm 6 + finger slots 26, DexJoCo-X
pre-normalized labels, bit copies; slots not valid for the hand are zero and masked).

  python dexjoco_joint_data.py --data-root <training_v1> --out <dir>      -> <dir>/merged, valid_mask_by_task_index.json
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'baselines' / 'lerobot_pi05'))
import dexjoco_xlvla_data as D  # noqa: E402

W = 32


class Fing:
    sides_of = staticmethod(lambda task, hand: ['right'])
    def sides(self, task, hand):
        return ['right']


class NativeConverter:
    """the interface dexjoco_xlvla_data.derive uses, without a latent space"""
    def __init__(self):
        self.sides, self.fing = ['right'], Fing()

    def latents(self, task, hand, t):
        s, a = D.col(t, 'observation.state').astype(np.float32), D.col(t, 'action').astype(np.float32)
        sm, am = D.col(t, 'observation.state_mask').astype(bool), D.col(t, 'action.valid_mask').astype(bool)
        return {'right': (None, None)}, s, a, sm, am, None


class NoStats:
    def norm(self, side, z):
        return None


def arm_vec(lab, mask, zn, side, active):
    b = D.X.BASE[side]
    v = np.where(mask[:, b:b + W], lab[:, b:b + W], 0).astype(np.float32)
    return v, mask[0, b:b + W].copy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True); p.add_argument('--out', required=True)
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    D.X.PER_ARM = W; D.arm_vec = arm_vec                                  # derive() builds W-wide arm vectors through these
    prep = Path(a.data_root) / 'prepared/lerobot_final_v3/train'; cv = NativeConverter(); valid_by_task, roots, names = {}, [], []
    for t in D.SINGLE:
        for h in D.HANDS:
            name = f'{t}__{h}'
            task_str, valid = D.derive(cv, NoStats(), prep, t, h, out / 'parts' / name)
            valid_by_task[task_str] = valid.astype(int).tolist(); roots.append(out / 'parts' / name); names.append(f'dxjx_joint/{name}')
            print(name, 'valid', int(valid.sum()), '|', task_str, flush=True)
    from lerobot.datasets.aggregate import aggregate_datasets
    import pyarrow.parquet as pq
    merged = out / 'merged'
    if merged.exists():
        shutil.rmtree(merged)
    aggregate_datasets(repo_ids=names, aggr_repo_id='dxjx_joint/single', roots=roots, aggr_root=merged, video_files_size_in_mb=20)
    tasks_df = pq.read_table(merged / 'meta/tasks.parquet').to_pandas()
    table = {int(row.task_index): valid_by_task[task] for task, row in tasks_df.iterrows()}
    (out / 'valid_mask_by_task_index.json').write_text(json.dumps(table))
    D.finish_stats(merged)
    info = json.loads((merged / 'meta/info.json').read_text())
    print('MERGE_DONE', info['total_episodes'], info['total_frames'], len(table), flush=True)


if __name__ == '__main__':
    main()
