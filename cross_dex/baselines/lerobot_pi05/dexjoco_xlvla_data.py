"""DexJoCo-X Training v1 (prepared/lerobot_final_v3, 21 task x hand datasets, native200 labels) -> one merged LeRobot v3
dataset for pi0.5 with XL-VLA finger latents (dexjoco_xlvla.py), 2026-11-27.

Same construction as the joint-space baseline (HF CSI-Dex/pi05-dexjoco-x-*3task-7hand training/derive_merge.py: same
episodes, frames, videos, prompts, per-task loss mask, LeRobot aggregate_datasets), only the state / action columns differ:

  single   : state / action = right arm 38  = [native[0:6] labels | latent 32]                    (single_right38)
  bimanual : state / action = right 38 ++ left 38 (76)                                            (ego_interleave38)

latent = XL-VLA encoder (posterior mean) of the finger joints, decoded from the native labels with the frozen DexJoCo-X
statistics (state: qpos of the actuated joints, action: actuator targets), then a per-side quantile affine (q01 -> -1,
q99 -> 1, no clip) computed over the ACTION latents of all training frames of the group (both state and action use it).
The arm labels are copied bit for bit. The left 38 of a single-arm task are zero and masked.

Pass 1 (stats + checks) and pass 2 (write) read the same parquet files.
  python dexjoco_xlvla_data.py --data-root <training_v1> --group single|bimanual --space-root <dir with right-7hand,left-7hand>
         --out <dir> [--check-only]
Writes <out>/merged (LeRobot v3), <out>/valid_mask_by_task_index.json, <out>/latent_stats.json, <out>/checks.json.
"""
import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dexjoco_xlvla as X  # noqa: E402

SINGLE = ['hammer_nail', 'pick_bucket', 'single_hand_hanoi']
BIMANUAL = ['bimanual_microwave_cook', 'bimanual_photograph', 'bimanual_unlock_ipad']
HANDS = ['allegro', 'inspire', 'leap', 'linkerhand_l20', 'sharpa_wave', 'wuji', 'xhand']
MASKS = ('observation.state_mask', 'action.valid_mask')


def list_col(arr2d, dtype):
    n, d = arr2d.shape
    offsets = pa.array(np.arange(0, (n + 1) * d, d, dtype=np.int32))
    return pa.ListArray.from_arrays(offsets, pa.array(arr2d.reshape(-1), type=dtype))


def default_name(rel):
    head, base = os.path.split(rel)
    stem, ext = os.path.splitext(base)
    if not stem.startswith('episode_'):
        raise ValueError(f'unexpected file name {rel}')
    return os.path.join(head, f'file-{int(stem[len("episode_"):]):03d}{ext}')


def col(t, k):
    return np.stack(t.column(k).to_numpy(zero_copy_only=False))


class Converter:
    def __init__(self, data_root, space_root, group):
        dj = Path(os.environ.get('DEXJOCO_ROOT', '/workspace/codes/dexjoco/DexJoCo-X'))
        sys.path.insert(0, str(dj))
        from dataset.tools.adapters import load_training_stats
        from dataset.tools.normalization import denormalize
        self.denorm = denormalize
        self.groups = load_training_stats(data_root, 'beingh_final_v3')
        self.fing = X.load(space_root, str(dj / 'evaluation/contracts.json'), None)
        self.sides = ['right'] if group == 'single' else ['right', 'left']

    def latents(self, task, hand, t):
        """parquet table -> {side: (z_state [N,32], z_action [N,32])}, raw finger targets, arm labels, masks"""
        g = self.groups[f'{task}/{hand}']
        s, a = col(t, 'observation.state').astype(np.float32), col(t, 'action').astype(np.float32)
        sm, am = col(t, 'observation.state_mask').astype(bool), col(t, 'action.valid_mask').astype(bool)
        s_raw, a_raw = self.denorm(s, sm, g['state']), self.denorm(a, am, g['action'])
        out = {}
        for side in self.fing.sides(task, hand):
            out[side] = (self.fing.latent_from_raw(task, hand, side, s_raw, 'state'),
                         self.fing.latent_from_raw(task, hand, side, a_raw, 'action'))
        return out, s, a, sm, am, a_raw


def files(prep, task, hand):
    return sorted(glob.glob(str(Path(prep) / task / hand / 'data/*/*.parquet')))


def pass1(cv, prep, tasks, out):
    """latent statistics per side (action latents of every frame) + checks"""
    zs = {s: [] for s in cv.sides}
    checks = {}
    for task in tasks:
        for hand in HANDS:
            err, n = {}, 0
            for f in files(prep, task, hand):
                t = pq.read_table(f)
                lat, s, a, sm, am, a_raw = cv.latents(task, hand, t)
                for side, (z_s, z_a) in lat.items():
                    zs[side].append(z_a)
                    # decode the action latent (no normalization: it is an exact affine) and compare with the targets
                    q = cv.fing.targets_from_latent(task, hand, side, z_a)
                    b, k = X.BASE[side], q.shape[1]
                    e = np.degrees(np.abs(q - a_raw[:, b + 6: b + 6 + k]))
                    err.setdefault(side, []).append(e)
                n += len(a)
            checks[f'{task}/{hand}'] = {side: dict(frames=n, action_roundtrip_deg_mean=float(np.concatenate(v).mean()),
                                                   action_roundtrip_deg_p99=float(np.percentile(np.concatenate(v), 99)),
                                                   action_roundtrip_deg_max=float(np.concatenate(v).max()))
                                        for side, v in err.items()}
            print(task, hand, json.dumps(checks[f'{task}/{hand}']), flush=True)
    stats = {}
    for side, v in zs.items():
        z = np.concatenate(v).astype(np.float64)
        q01, q99 = np.quantile(z, 0.01, axis=0), np.quantile(z, 0.99, axis=0)
        stats[side] = dict(q01=q01.tolist(), q99=q99.tolist(), frames=len(z), std=z.std(0).tolist(),
                           min=z.min(0).tolist(), max=z.max(0).tolist())
        print(side, 'latent std min', float(z.std(0).min()), 'range', float((q99 - q01).min()), float((q99 - q01).max()), flush=True)
    rec = dict(latent=stats, space_root=str(cv.fing.spaces['right'].source).rsplit('/', 1)[0],
               rule='per side quantile affine of the action latents of all training frames of the group: q01 -> -1, q99 -> 1, no clip')
    (out / 'latent_stats.json').write_text(json.dumps(rec, indent=1))
    (out / 'checks.json').write_text(json.dumps(checks, indent=1))
    return X.LatentStats(stats)


def arm_vec(lab, mask, zn, side, active):
    """per-arm 38: arm labels (bit copy) + normalized latent; zeros when the arm is absent"""
    b = X.BASE[side]
    v = np.zeros((len(lab), X.PER_ARM), np.float32)
    m = np.zeros(X.PER_ARM, bool)
    if active:
        v[:, :6] = np.where(mask[:, b:b + 6], lab[:, b:b + 6], 0)
        v[:, 6:] = zn
        m[:6] = mask[0, b:b + 6]
        m[6:] = True
    return v, m


def derive(cv, stats, prep, task, hand, dst):
    src = Path(prep) / task / hand
    (dst / 'meta').mkdir(parents=True, exist_ok=True)
    D = X.PER_ARM * len(cv.sides)
    info = json.loads((src / 'meta/info.json').read_text())
    for k in MASKS:
        info['features'].pop(k)
    for k in ('observation.state', 'action'):
        info['features'][k]['shape'] = [D]
    info['source_robot_type'] = info['robot_type']
    info['robot_type'] = 'dexjocox_multihand'
    info['data_path'] = 'data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet'
    info['video_path'] = 'videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4'
    info['derived_from'] = dict(source='DexJoCo-X training_v1 prepared/lerobot_final_v3',
                                fingers='XL-VLA latent (cross_dex baselines/lerobot_pi05/dexjoco_xlvla.py)', per_arm=X.PER_ARM,
                                sides=cv.sides)
    (dst / 'meta/info.json').write_text(json.dumps(info, indent=2))
    for name in ('tasks.parquet', 'tasks.jsonl', 'episodes.jsonl'):
        if (src / 'meta' / name).exists():
            shutil.copy2(src / 'meta' / name, dst / 'meta' / name)
    shutil.copytree(src / 'meta/episodes', dst / 'meta/episodes', dirs_exist_ok=True)
    ep_files = sorted(glob.glob(str(dst / 'meta/episodes/*/*.parquet')))
    ep = pq.read_table(ep_files[0])
    for c in ('meta/episodes/chunk_index', 'meta/episodes/file_index'):
        if c not in ep.column_names:
            ep = ep.append_column(c, pa.array(np.zeros(ep.num_rows, np.int64)))
    pq.write_table(ep, ep_files[0])
    valid, allv = None, {k: [] for k in ('observation.state', 'action')}
    present = cv.fing.sides(task, hand)
    for f in files(prep, task, hand):
        t = pq.read_table(f)
        lat, s, a, sm, am, _ = cv.latents(task, hand, t)
        cols, vm = {}, []
        for k, lab, mask, j in (('observation.state', s, sm, 0), ('action', a, am, 1)):
            parts = []
            for side in cv.sides:
                act = side in present
                zn = stats.norm(side, lat[side][j]) if act else None
                v, m = arm_vec(lab, mask, zn, side, act)
                parts.append(v)
                if k == 'action':
                    vm.append(m)
            arr = np.concatenate(parts, 1)
            allv[k].append(arr)
            cols[k] = list_col(np.ascontiguousarray(arr), pa.float32())
        if not (am == am[0]).all():
            raise ValueError(f'valid mask not constant in {f}')
        vm = np.concatenate(vm)
        valid = vm if valid is None else valid
        if not np.array_equal(valid, vm):
            raise ValueError('valid mask differs between episodes')
        t = t.drop_columns(list(MASKS))
        for k, v in cols.items():
            t = t.set_column(t.schema.get_field_index(k), k, v)
        o = dst / default_name(os.path.relpath(f, src))
        o.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, o)
    stats_file = json.loads((src / 'meta/stats.json').read_text())
    for k in MASKS:
        stats_file.pop(k, None)
    for k in ('observation.state', 'action'):
        v = np.concatenate(allv[k]).astype(np.float64)
        stats_file[k] = dict(min=v.min(0).tolist(), max=v.max(0).tolist(), mean=v.mean(0).tolist(), std=v.std(0).tolist(),
                             count=[len(v)], q01=np.quantile(v, .01, 0).tolist(), q99=np.quantile(v, .99, 0).tolist())
    (dst / 'meta/stats.json').write_text(json.dumps(stats_file))
    for f in glob.glob(str(src / 'videos/**/*.mp4'), recursive=True):
        o = dst / default_name(os.path.relpath(f, src))
        o.parent.mkdir(parents=True, exist_ok=True)
        if not o.exists():
            try:
                os.link(f, o)
            except OSError:
                shutil.copy2(f, o)
    task_str = pq.read_table(src / 'meta/tasks.parquet').to_pandas().index.tolist()[0]
    return task_str, valid


def finish_stats(merged):
    """merged meta/stats.json as the baseline's training/finish_merge.py: state / action stats from the merged parquet (with
    count; normalization is IDENTITY so they are not used) and placeholder stats for every video key, because LeRobot's
    make_dataset writes the ImageNet stats into stats[<camera>] and needs the key (VISUAL is IDENTITY)."""
    cols = {'observation.state': [], 'action': []}
    for f in sorted(glob.glob(str(merged / 'data/*/*.parquet'))):
        t = pq.read_table(f, columns=list(cols))
        for k in cols:
            cols[k].append(col(t, k))
    stats = {}
    for k, v in cols.items():
        x = np.concatenate(v).astype(np.float64)
        stats[k] = dict(min=x.min(0).tolist(), max=x.max(0).tolist(), mean=x.mean(0).tolist(), std=x.std(0).tolist(),
                        q01=np.quantile(x, 0.01, axis=0).tolist(), q99=np.quantile(x, 0.99, axis=0).tolist(), count=[int(len(x))])
    info = json.loads((merged / 'meta/info.json').read_text())
    if stats['action']['count'][0] != info['total_frames']:
        raise ValueError(f"stats count {stats['action']['count']} != total_frames {info['total_frames']}")
    for k, ft in info['features'].items():
        if ft['dtype'] == 'video':
            c = [[[x]] for x in (0.5, 0.5, 0.5)]
            stats[k] = dict(min=[[[0.0]]] * 3, max=[[[1.0]]] * 3, mean=c, std=c, count=[int(info['total_frames'])])
    (merged / 'meta/stats.json').write_text(json.dumps(stats))
    print('STATS_DONE', sorted(stats), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True, help='training_v1 (bundle/, prepared/)')
    p.add_argument('--group', choices=['single', 'bimanual'], required=True)
    p.add_argument('--space-root', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--finish-only', action='store_true', help='only rewrite merged/meta/stats.json of an existing merge')
    a = p.parse_args()
    if a.finish_only:
        finish_stats(Path(a.out) / 'merged')
        return
    prep = Path(a.data_root) / 'prepared/lerobot_final_v3/train'
    tasks = SINGLE if a.group == 'single' else BIMANUAL
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cv = Converter(a.data_root, a.space_root, a.group)
    stats = pass1(cv, prep, tasks, out)
    if a.check_only:
        print('CHECK_DONE', flush=True)
        return
    valid_by_task, roots, names = {}, [], []
    for t in tasks:
        for h in HANDS:
            name = f'{t}__{h}'
            task_str, valid = derive(cv, stats, prep, t, h, out / 'parts' / name)
            valid_by_task[task_str] = valid.astype(int).tolist()
            roots.append(out / 'parts' / name)
            names.append(f'dxjx_xlvla/{name}')
            print(name, 'valid', int(valid.sum()), '|', task_str, flush=True)
    from lerobot.datasets.aggregate import aggregate_datasets
    merged = out / 'merged'
    if merged.exists():
        shutil.rmtree(merged)
    aggregate_datasets(repo_ids=names, aggr_repo_id=f'dxjx_xlvla/{a.group}', roots=roots, aggr_root=merged,
                       video_files_size_in_mb=20)
    tasks_df = pq.read_table(merged / 'meta/tasks.parquet').to_pandas()
    table = {int(row.task_index): valid_by_task[task] for task, row in tasks_df.iterrows()}
    if len(table) != len(valid_by_task):
        raise ValueError('task count changed during merge')
    (out / 'valid_mask_by_task_index.json').write_text(json.dumps(table))
    finish_stats(merged)
    info = json.loads((merged / 'meta/info.json').read_text())
    print('MERGE_DONE', info['total_episodes'], info['total_frames'], len(table), flush=True)


if __name__ == '__main__':
    main()
