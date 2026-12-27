"""Put the videos of render_dataset.py into a LeRobot v2.1 set (new folder; the source set is never written) and check it with the
author's own reader. Metadata as in the public wuji1 set (meta/info.json image features).
Usage: python add_videos.py --set <set without videos> --videos <render out dir> --out <new set>      (pyarrow; `av` for --read)"""
import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

SIZE = dict(front=(854, 480), wrist_left=(848, 480), wrist_right=(848, 480))


def probe(f):
    o = subprocess.run(['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v:0', '-show_entries',
                        'stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_read_packets', '-of', 'json', str(f)], capture_output=True, text=True, check=True).stdout
    s = json.loads(o)['streams'][0]
    return s['codec_name'], s['width'], s['height'], s['pix_fmt'], s['r_frame_rate'], int(s['nb_read_packets'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', type=Path, required=True); ap.add_argument('--videos', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--first', type=int, default=0, help='only the first n episodes (paired subset while the rest is still rendering)')
    ap.add_argument('--read', type=int, default=0, help='decode n samples with code/training_reader.py')
    a = ap.parse_args()
    assert not a.out.exists(), a.out
    rows = [json.loads(x) for x in open(a.set / 'source_manifest.jsonl')]
    full = len(rows)
    rows = rows[:a.first or full]
    ren = {r['episode']: r for r in map(json.loads, open(a.videos / 'render.jsonl'))}
    bad = []
    for r in rows:
        for v, (w, h) in SIZE.items():
            f = a.videos / v / f"episode_{r['episode_index']:06d}.mp4"
            got = probe(f) if f.exists() else None
            if got != ('h264', w, h, 'yuv420p', '30/1', r['frames']):
                bad.append((r['episode_index'], v, got, r['frames']))
    assert not bad, bad[:10]
    n = len(rows)
    keep = lambda d, names: [x for x in names if (m := re.search(r'(\d{6})\.(parquet|npz|json)$', x)) and int(m.group(1)) >= n]  # noqa: E731
    shutil.copytree(a.set, a.out, ignore=keep)
    for g in ('meta/episodes.jsonl', 'meta/episodes_stats.jsonl'):
        L = (a.set / g).read_text().splitlines()
        assert len(L) == full
        (a.out / g).write_text('\n'.join(L[:n]) + '\n')
    for r in rows:
        e = r['episode_index']; r['video_paths'] = {}
        for v in SIZE:
            p = f'videos/chunk-{e // 1000:03d}/observation.images.{v}/episode_{e:06d}.mp4'
            (a.out / p).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(a.videos / v / f'episode_{e:06d}.mp4', a.out / p)
            r['video_paths'][v] = p
        q = ren[e]
        r['render_passes_per_view'] = q['passes']
        r['render'] = dict(method='state playback, no physics', spp=q['spp'], max_pose_error=q['max_pose_error'], room_and_camera_jitter_from_wuji1_episode=q['appearance_from'],
                           held_views=q.get('hold', ''))
    (a.out / 'source_manifest.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    f = a.out / 'meta/info.json'
    info = json.loads(f.read_text())
    img = {f'observation.images.{v}': dict(dtype='video', shape=[h, w, 3], names=['height', 'width', 'channels'],
                                           info={'video.fps': 30, 'video.height': h, 'video.width': w, 'video.channels': 3, 'video.codec': 'h264',
                                                 'video.pix_fmt': 'yuv420p', 'video.is_depth_map': False, 'has_audio': False}) for v, (w, h) in SIZE.items()}
    info['features'] = {**img, **info['features']}
    info.update(video_path='videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4', total_videos=3 * len(rows))
    info.pop('videos_pending', None)
    info.update(total_episodes=n, total_frames=sum(r['frames'] for r in rows), splits={'train': f'0:{n}'})
    (a.out / 'meta/splits.json').write_text(json.dumps(dict(train=list(range(n)), validation=[]), indent=2) + '\n')
    f.write_text(json.dumps(info, indent=2, ensure_ascii=False) + '\n')
    print('WROTE', a.out, len(rows), 'episodes,', 3 * len(rows), 'videos')
    if a.read:
        import sys
        sys.path.insert(0, str(a.out / 'code')); sys.dont_write_bytecode = True
        from training_reader import HandsOnDataset
        d = HandsOnDataset(str(a.out), decode_images=True)
        for k in range(0, len(d), max(len(d) // a.read, 1)):
            x = d[k]
            assert all(tuple(x[f'observation.images.{v}'].shape) in ((h, w, 3), (3, h, w)) for v, (w, h) in SIZE.items()), k
        print('READER OK', len(d), 'samples')


if __name__ == '__main__':
    main()
