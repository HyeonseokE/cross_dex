"""Extract Wuji1 reference frames (front | wrist_left | wrist_right) of t45 author episodes at key events.

Events come from t45_author.json (per episode): start (0), r_pregrasp (grasp-15), r_grasp (lift-1), lift (lift+10),
transport (first_stir-10), stir_start (first_stir), stir_mid, l_hold, end. Writes <out>/ref_<event>_<episode>.png
and, for the first episode, <out>/ref_<event>_main.png.
Usage: python t45_ref_frames.py <author_t45.json> <video dir> <out dir> e005600 e005650 ...
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def frame(video, idx):
    out = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-vf', f'select=eq(n\\,{idx})', '-vframes', '1',
                          '-f', 'image2pipe', '-vcodec', 'png', '-'], capture_output=True, check=True).stdout
    import io
    return Image.open(io.BytesIO(out)).convert('RGB')


def events(e):
    n, lift, fs = e['frames'], e['lift_frame'], e['first_stir_frame']
    ev = dict(start=0, r_pregrasp=max(e['grasp_r_frame'] - 15, 0), r_grasp=max(lift - 1, 0), lift=min(lift + 10, n - 1),
              transport=max(fs - 10, 0), stir_start=fs, stir_mid=min((fs + n) // 2, n - 1),
              l_hold=min(e['hold_l_frame'] + 3, n - 1), end=n - 1)
    return ev


def main():
    author, vdir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    eps = {e['episode']: e for e in json.loads(author.read_text())['episodes']}
    index = {}
    for k, name in enumerate(sys.argv[4:]):
        e = eps[name]
        idx = int(name[1:])
        ev = events(e)
        index[name] = ev
        for event, f in ev.items():
            tiles = []
            for cam in ('front', 'wrist_left', 'wrist_right'):
                v = vdir / f'{cam}_{idx:06d}.mp4'
                im = frame(v, f).resize((424, 240))
                ImageDraw.Draw(im).text((4, 4), f'{name} {cam} f{f} {event}', fill=(255, 255, 0))
                tiles.append(im)
            canvas = Image.new('RGB', (424 * 3, 240))
            for i, t in enumerate(tiles):
                canvas.paste(t, (424 * i, 0))
            canvas.save(out / f'ref_{event}_{name}.png')
            if k == 0:
                canvas.save(out / f'ref_{event}_main.png')
        print(name, ev, flush=True)
    (out / 'ref_events.json').write_text(json.dumps(index, indent=1))


if __name__ == '__main__':
    main()
