"""Side-by-side comparison video: [author demo | our hand A | our hand B], 640x360 panels, 15 fps, H.264.

panels: --author <front mp4> <label>   --ours <video_frames dir> <label> <result text> (repeatable)
Shorter panels freeze on their last frame; each panel ends with its result text overlaid (2 s hold at the end)."""
import argparse
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

W, H, FPS = 640, 360, 15


def label(im, top, bottom=None):
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, 22), fill=(0, 0, 0))
    d.text((8, 5), top, fill=(255, 255, 255))
    if bottom:
        d.rectangle((0, 300, W, 328), fill=(120, 0, 0) if bottom.startswith('FAIL') else (0, 100, 0))
        d.text((8, 308), bottom, fill=(255, 255, 255))
    return im


def author_frames(mp4, tmp):
    out = Path(tmp) / 'author'
    out.mkdir()
    subprocess.run(['ffmpeg', '-v', 'error', '-i', mp4, '-vf', f'fps={FPS},scale={W}:{H}', str(out / 'a%05d.jpg')], check=True)
    return sorted(out.glob('a*.jpg'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--author', nargs=3, metavar=('MP4', 'LABEL', 'RESULT'), required=True)
    ap.add_argument('--ours', nargs=3, action='append', metavar=('DIR', 'LABEL', 'RESULT'), required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(dir='/workspace/.tmp') as tmp:
        panels = [(author_frames(a.author[0], tmp), a.author[1], a.author[2])]
        for d, lab, res in a.ours:
            panels.append((sorted(Path(d).glob('f*.jpg')), lab, res))
        n = max(len(p[0]) for p in panels) + 2 * FPS
        frames = Path(tmp) / 'out'
        frames.mkdir()
        for i in range(n):
            canvas = Image.new('RGB', (W * len(panels), H))
            for j, (fs, lab, res) in enumerate(panels):
                done = i >= len(fs) - 1
                im = Image.open(fs[min(i, len(fs) - 1)]).convert('RGB').resize((W, H))
                canvas.paste(label(im, lab, res if done else None), (j * W, 0))
            canvas.save(frames / f'c{i:05d}.jpg', quality=88)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(FPS), '-i', str(frames / 'c%05d.jpg'),
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '26', '-preset', 'medium', a.out], check=True)


if __name__ == '__main__':
    main()
