"""dark or blank frames of rendered videos: t45_dark.py <render root with <hand>/<view>/episode_*.mp4> <out.json> [procs]. Every frame, small grey copy: mean, share of
near-black pixels, standard deviation (a lens inside an object shows one flat colour)."""
import json
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import numpy as np


def one(f):
    b = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-i', str(f), '-vf', 'scale=106:60', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True).stdout
    x = np.frombuffer(b, np.uint8).reshape(-1, 60, 106).astype(float)
    m, k, s = x.mean((1, 2)), (x < 16).mean((1, 2)), x.std((1, 2))
    return f'{f.parent.parent.name}/{f.parent.name}/{f.stem[-6:]}', dict(frames=len(x), darkest=round(float(m.min()), 1), at=int(m.argmin()), black=round(float(k.max()), 3), flattest=round(float(s.min()), 1), flat_at=int(s.argmin()))


def main():
    F = [f for f in sorted(Path(sys.argv[1]).glob('*/*/episode_*.mp4')) if '.part' not in f.name]
    with mp.Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as po:
        R = dict(po.imap_unordered(one, F))
    Path(sys.argv[2]).write_text(json.dumps(R))
    print('videos', len(R), 'darkest frame mean', min(v['darkest'] for v in R.values()), 'largest share of near-black pixels', max(v['black'] for v in R.values()), 'flattest', min(v['flattest'] for v in R.values()))
    for k, n in (('darkest', 1), ('flattest', 1), ('black', -1)):
        print('  ', k, [(a, v[k], v['at'] if k != 'flattest' else v['flat_at']) for a, v in sorted(R.items(), key=lambda x: n * x[1][k])[:6]])


if __name__ == '__main__':
    main()
