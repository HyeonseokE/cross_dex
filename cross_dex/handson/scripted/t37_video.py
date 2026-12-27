"""Side-by-side comparison video: [author Wuji1 front video | our skill panels (rendered main view)].

usage: t37_video.py --author-mp4 front_005900.mp4 --author-label "..." --panel "<label>|<episode dir>" ... --out x.mp4
Each episode dir holds video/vid_<k>_main.png + video/frames.json (stride, [k, phase]) and its parent results.jsonl.
Control rate 30 Hz, output 15 fps (output frame j = step 2j); shorter panels freeze on their last frame.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, CTRL_HZ, HOLD_S = 640, 360, 15, 30, 2.0


def font(size):
    for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', '/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf'):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


F_BIG, F_SMALL = font(20), font(16)


def fit(img):
    img = img.convert('RGB')
    s = min(W / img.width, H / img.height)
    img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BILINEAR)
    out = Image.new('RGB', (W, H))
    out.paste(img, ((W - img.width) // 2, (H - img.height) // 2))
    return out


def text(d, xy, s, f, fill=(255, 255, 255)):
    x, y = xy
    bb = d.textbbox((x, y), s, font=f)
    d.rectangle((bb[0] - 3, bb[1] - 2, bb[2] + 3, bb[3] + 2), fill=(0, 0, 0))
    d.text((x, y), s, font=f, fill=fill)


def author_frames(mp4):
    cmd = ['ffmpeg', '-v', 'error', '-i', str(mp4), '-vf', f'fps={FPS},scale={W}:{H}', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return [Image.fromarray(a) for a in np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)]


class Panel:
    def __init__(self, label, ep_dir):
        self.label, ep_dir = label, Path(ep_dir)
        meta = json.loads((ep_dir / 'video' / 'frames.json').read_text())
        self.frames = meta['frames']  # [k, phase]
        self.dir = ep_dir / 'video'
        res = [json.loads(l) for l in (ep_dir.parent / 'results.jsonl').read_text().splitlines() if l.strip()]
        r = res[-1]
        self.result = 'SUCCESS' if r.get('success') else f"FAIL: {r.get('diagnosis') or r.get('failure')}"
        self.ok = bool(r.get('success'))
        self.last_k = self.frames[-1][0]
        self._cache = {}

    def n_out(self):
        return self.last_k // (CTRL_HZ // FPS) + 1

    def frame(self, j):
        step = j * (CTRL_HZ // FPS)
        idx = max(i for i, (k, _) in enumerate(self.frames) if k <= step) if step >= self.frames[0][0] else 0
        k, phase = self.frames[idx]
        if k not in self._cache:
            self._cache.clear()
            self._cache[k] = fit(Image.open(self.dir / f'vid_{k:03d}_main.png'))
        img = self._cache[k].copy()
        d = ImageDraw.Draw(img)
        text(d, (8, 6), self.label, F_BIG)
        text(d, (8, 34), f'phase: {phase}   t={min(step, self.last_k) / CTRL_HZ:4.1f}s', F_SMALL, (255, 230, 120))
        if step >= self.last_k:
            text(d, (8, H - 32), self.result, F_BIG, (120, 255, 120) if self.ok else (255, 110, 110))
        return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--author-mp4', required=True)
    ap.add_argument('--author-label', required=True)
    ap.add_argument('--panel', action='append', required=True, help='"<label>|<episode dir>"')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    auth = author_frames(a.author_mp4)
    panels = [Panel(*p.split('|', 1)) for p in a.panel]
    n = max([len(auth)] + [p.n_out() for p in panels]) + int(HOLD_S * FPS)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W * (1 + len(panels))}x{H}', '-r', str(FPS),
           '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', '-movflags', '+faststart', a.out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for j in range(n):
        a_img = auth[min(j, len(auth) - 1)].copy()
        d = ImageDraw.Draw(a_img)
        text(d, (8, 6), a.author_label, F_BIG)
        text(d, (8, 34), f't={min(j, len(auth) - 1) / FPS:4.1f}s', F_SMALL, (255, 230, 120))
        if j >= len(auth) - 1:
            text(d, (8, H - 32), 'author demo (SUCCESS)', F_BIG, (120, 255, 120))
        row = np.concatenate([np.asarray(a_img)] + [np.asarray(p.frame(j)) for p in panels], axis=1)
        ff.stdin.write(row.tobytes())
    ff.stdin.close()
    ff.wait()
    print('T37 VIDEO', a.out, n, 'frames', flush=True)


if __name__ == '__main__':
    main()
