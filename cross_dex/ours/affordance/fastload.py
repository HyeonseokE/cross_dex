"""ours: decode a LeRobot v3 dataset's videos once into RAM (/dev/shm) and train from it (2026-11-28, user: "fastload로 미리 ram에
디코딩해서 올려놓고 학습에 사용").

Why: SmolVLA DexJoCo-X training was bound by video decoding (98 ms per sample, two cameras; 8 loader workers = 1.7 batches/s of 64).
  build   python fastload.py build --root <dataset>/merged --out /dev/shm/<name> [--workers 38]
          -> <out>/<camera key>.u8 (uint8 [total_frames, 3, H, W], global frame order = dataset index) + meta.json
          (decoded with torchcodec, the training's own backend, frames chosen exactly as LeRobot chooses them: file frame
          round((from_timestamp + timestamp) * fps))
  train   DXJX_FASTLOAD=<out> -> install(root): LeRobotDataset._query_videos reads the frames from the cache (float [0, 1], C x H x W,
          what decode_video_frames returns). On start-up it checks the cache against this dataset (frame count, video file sizes)
          and compares a few frames with LeRobot's own decoder; any difference stops the run.
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

_MM = {}


def episodes(root):
    import pandas as pd
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{root}/meta/episodes/*/*.parquet'))]).sort_values('episode_index').reset_index(drop=True)


def video_files(root):
    return {str(p.relative_to(root)): p.stat().st_size for p in sorted(Path(root).glob('videos/**/*.mp4'))}


def _decode_file(job):
    path, out, key, total, rows, fps = job
    from torchcodec.decoders import VideoDecoder
    dec = VideoDecoder(path, seek_mode='exact')
    mm = np.memmap(os.path.join(out, key + '.u8'), np.uint8, 'r+', shape=(total, 3, 256, 256))
    n = 0
    for start, frm, length in rows:
        a = int(round(frm * fps))
        for s in range(0, length, 512):
            b = min(length, s + 512)
            mm[start + s:start + b] = dec.get_frames_in_range(a + s, a + b).data.numpy()
        n += length
    mm.flush()
    return path, n


def build(root, out, workers):
    from multiprocessing import Pool
    info = json.load(open(f'{root}/meta/info.json'))
    total, fps = info['total_frames'], info['fps']
    keys = [k for k, v in info['features'].items() if v.get('dtype') == 'video']
    for k in keys:
        assert info['features'][k]['shape'][-1] == 3 and info['features'][k]['info']['video.height'] == 256, k
    E = episodes(root)
    os.makedirs(out, exist_ok=True)
    jobs = []
    for k in keys:
        np.memmap(os.path.join(out, k + '.u8'), np.uint8, 'w+', shape=(total, 3, 256, 256)).flush()
        fmt = info['video_path']
        for (c, f), g in E.groupby([f'videos/{k}/chunk_index', f'videos/{k}/file_index']):
            path = os.path.join(root, fmt.format(video_key=k, chunk_index=int(c), file_index=int(f)))
            rows = [(int(r['dataset_from_index']), float(r[f'videos/{k}/from_timestamp']), int(r['length'])) for _, r in g.iterrows()]
            jobs.append((path, out, k, total, rows, fps))
    done = 0
    with Pool(workers) as p:
        for path, n in p.imap_unordered(_decode_file, jobs):
            done += n
            print(f'[fastload] {os.path.relpath(path, root)} {n} frames ({done}/{total * len(keys)})', flush=True)
    assert done == total * len(keys), (done, total, len(keys))
    json.dump(dict(root=str(root), total_frames=total, fps=fps, keys=keys, shape=[3, 256, 256], videos=video_files(root)),
              open(os.path.join(out, 'meta.json'), 'w'), indent=1)
    print('FASTLOAD_DONE', out, total, keys, flush=True)


def install(root, cache):
    import torch
    from lerobot.datasets import lerobot_dataset as ld
    meta = json.load(open(os.path.join(cache, 'meta.json')))
    info = json.load(open(f'{root}/meta/info.json'))
    if meta['total_frames'] != info['total_frames'] or meta['videos'] != video_files(root):
        raise SystemExit(f'[fastload] FATAL: cache {cache} was built from other videos than {root}')
    total, fps = meta['total_frames'], meta['fps']
    orig = ld.LeRobotDataset._query_videos

    def query(self, query_timestamps, ep_idx):
        ep = self.meta.episodes[ep_idx]
        out = {}
        for k, ts in query_timestamps.items():
            if k not in _MM:
                _MM[k] = np.memmap(os.path.join(cache, k + '.u8'), np.uint8, 'r', shape=(total, 3, 256, 256))
            lo, n = int(ep['dataset_from_index']), int(ep['length'])
            idx = [lo + min(max(int(round(t * fps)), 0), n - 1) for t in ts]
            out[k] = torch.from_numpy(np.ascontiguousarray(_MM[k][idx])).float().div_(255.0).squeeze(0)
        return out

    def check(ds, n=6):
        """compare cached frames with LeRobot's own decoding (rank 0, at the first item)"""
        rng = np.random.default_rng(0)
        worst = 0.0
        for i in rng.integers(0, len(ds.hf_dataset), n):
            it = ds.hf_dataset[int(i)]
            ep, ts = int(it['episode_index']), float(it['timestamp'])
            q = {k: [ts] for k in ds.meta.video_keys}
            a, b = orig(ds, q, ep), query(ds, q, ep)
            worst = max(worst, max(float((a[k] - b[k]).abs().max()) for k in q))
        print(f'[fastload] cache check: {n} frames vs LeRobot decoding, max abs diff {worst:.4f}', flush=True)
        if worst > 2 / 255:
            raise SystemExit('[fastload] FATAL: cached frames differ from the decoded ones')

    state = {'checked': int(os.environ.get('LOCAL_RANK', 0)) != 0}

    def query_checked(self, query_timestamps, ep_idx):
        if not state['checked']:
            state['checked'] = True
            self._ensure_hf_dataset_loaded()
            check(self)
        return query(self, query_timestamps, ep_idx)

    ld.LeRobotDataset._query_videos = query_checked
    print(f'[fastload] {root}: video frames from {cache} ({total} frames, {len(meta["keys"])} cameras)', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build'])
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=38)
    a = ap.parse_args()
    build(a.root, a.out, a.workers)
