"""3-panel comparison video [Wuji1 author | Wuji2 ours | Sharpa ours] (front/main camera, 640x360 per panel, 15 fps, H.264).

Usage: t45_compare_video.py <author_front.mp4> <out.mp4> <label>=<ep_dir> ...  (ep_dir holds video_frames/ and summary.json)
Our panels are rendered every N control steps (30 Hz) and each frame is repeated N/2 times (15 fps real time); the author video (30 fps) is sampled every 2nd frame.
All panels start at t=0; shorter ones freeze on their last frame; the final status is shown from each panel's last frame on.
"""
import json, subprocess, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

W, H, FPS, HOLD = 640, 360, 15, 30


def author_frames(path):
    cap, out, i = cv2.VideoCapture(str(path)), [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % 2 == 0:
            out.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (W, H)))
        i += 1
    return out


def label(img, top, bottom=None, color=(255, 255, 255)):
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, 22), fill=(0, 0, 0)); d.text((6, 5), top, fill=(255, 255, 255))
    if bottom:
        d.rectangle((0, 300, W, 328), fill=(0, 0, 0)); d.text((6, 308), bottom, fill=color)
    return np.asarray(im)


def main():
    author, out, specs = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    panels = [('Wuji1 author demo (e005600)', author_frames(author), 'author: success', (0, 255, 0))]
    for s in specs:
        name, ep = s.split('=', 1); ep = Path(ep)
        files = sorted((ep / 'video_frames').glob('f*.jpg'))
        steps = [int(p.stem[1:]) for p in files]
        rep = max(1, (steps[1] - steps[0]) // 2) if len(steps) > 1 else 1  # stride N steps at 30 Hz -> repeat N/2 for 15 fps real time
        fr = [np.asarray(Image.open(p).convert('RGB')) for p in files for _ in range(rep)]
        sm = json.loads((ep / 'summary.json').read_text())
        ok = bool(sm.get('success'))
        st = 'SUCCESS' if ok else f"FAIL: {sm.get('failure')} (R phase {sm.get('last_phase')}, stir {(sm.get('stir_deg_max') or 0):.0f} deg, spoon lift {(sm.get('spoon_lift_max_m') or 0):.3f} m)"
        panels.append((name, fr, st, (0, 255, 0) if ok else (255, 80, 80)))
    n = max(len(p[1]) for p in panels) + HOLD
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W * len(panels)}x{H}',
                           '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '26', '-preset', 'medium', str(out)],
                          stdin=subprocess.PIPE)
    for i in range(n):
        row = []
        for name, fr, st, col in panels:
            j = min(i, len(fr) - 1)
            row.append(label(fr[j], name, st if i >= len(fr) - 1 else None, col))
        ff.stdin.write(np.concatenate(row, 1).tobytes())
    ff.stdin.close(); ff.wait()
    print('wrote', out, n, 'frames', flush=True)


if __name__ == '__main__':
    main()
