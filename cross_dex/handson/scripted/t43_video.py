"""Side-by-side comparison video: [author demo (front camera mp4) | our hand A | our hand B], 15 fps, H.264.

Our panels come from t43_skill.py --video-stride 2 (30 Hz control -> 15 fps): <ep_dir>/vframes/NNNN.jpg + frames.jsonl
(phase / hinge / cuts per frame, overlaid). All panels start at t=0; shorter ones freeze on their last frame. The final
second shows each panel's result line.
Usage: python t43_video.py --author <front.mp4> --author-label "Wuji1 author e012201" \
         --panel <ep_dir> "Wuji2 skill s06" "SUCCESS 3 cuts" --panel <ep_dir> "Sharpa skill s09" "FAIL: ..." --out x.mp4
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 640, 360, 15


def font(size):
    for f in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', '/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf'):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def read_video(path, ffmpeg):
    cmd = [ffmpeg, '-loglevel', 'error', '-i', str(path), '-vf', f'fps={FPS},scale={W}:{H}', '-f', 'rawvideo',
           '-pix_fmt', 'rgb24', '-']
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return list(np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3))


def label(img, lines, color=(255, 255, 255)):
    im = Image.fromarray(img).copy()
    d = ImageDraw.Draw(im)
    f = font(18)
    y = 6
    for ln in lines:
        d.rectangle([4, y - 2, 12 + d.textlength(ln, font=f), y + 21], fill=(0, 0, 0))
        d.text((8, y), ln, font=f, fill=color)
        y += 25
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--author', required=True)
    ap.add_argument('--author-label', required=True)
    ap.add_argument('--author-result', default='author demo (success)')
    ap.add_argument('--panel', nargs=3, action='append', metavar=('EP_DIR', 'LABEL', 'RESULT'), required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ffmpeg', default='ffmpeg')
    a = ap.parse_args()
    panels = []
    frames = read_video(a.author, a.ffmpeg)
    panels.append(dict(frames=frames, meta=[{}] * len(frames), label=a.author_label, result=a.author_result))
    for ep, lab, res in a.panel:
        vd = Path(ep) / 'vframes'
        meta = [json.loads(x) for x in (vd / 'frames.jsonl').read_text().splitlines() if x.strip()]
        fr = [np.asarray(Image.open(vd / f"{m['k']:04d}.jpg").convert('RGB').resize((W, H))) for m in meta]
        panels.append(dict(frames=fr, meta=meta, label=lab, result=res))
    n = max(len(p['frames']) for p in panels) + FPS * 2   # 2 s hold at the end with the result lines
    proc = subprocess.Popen([a.ffmpeg, '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                             '-s', f'{W * len(panels)}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264',
                             '-pix_fmt', 'yuv420p', '-crf', '26', '-preset', 'veryfast', str(a.out)],
                            stdin=subprocess.PIPE)
    for t in range(n):
        row = []
        for p in panels:
            i = min(t, len(p['frames']) - 1)
            m = p['meta'][i] if p['meta'] else {}
            lines = [p['label'], f"t={t / FPS:4.1f}s"]
            if m:
                lines.append(f"phase={m['phase']}  hinge={m['hinge']:.2f}  cuts={m['cuts']}")
            if t >= len(p['frames']) - 1:
                lines.append(p['result'])
            ok = 'SUCCESS' in p['result'] or 'author' in p['result']
            col = (255, 255, 255) if t < len(p['frames']) - 1 else ((120, 255, 120) if ok else (255, 120, 120))
            row.append(label(p['frames'][i], lines, col))
        proc.stdin.write(np.concatenate(row, axis=1).tobytes())
    proc.stdin.close()
    proc.wait()
    print('VIDEO', a.out, n, 'frames')


if __name__ == '__main__':
    main()
