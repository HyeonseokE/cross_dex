"""Confirmation check of official t47 successes (12-25 rules): natural.py limits (backward joints, idle finger, spread, jumps, overlap <= 5 mm), raw recording
present, thumb not lying across another finger. Written next to the try as check.json (read by t47_ledger.py).
  t47_check.py <hand> <episode dir> [...]

thumb across: during hold / act the thumb's last two links and a finger's last three come within 8 mm (centre lines) in the view along the palm normal while the two are less than ACROSS m apart
there, for more than 5 % of the steps (author: 0 % in all of 10 demos)"""
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
os.environ.setdefault('HANDSON_MJCF', '/workspace/datasets/handson/paired/t47/mjcf')
ACROSS, SHARE, NEAR = .030, .05, float(os.environ.get('NEAR', .008))
VERSION = 6; LENS_MM = 1.      # least clearance of the right wrist lens (author's 100 demos: 0.8 mm at least)


def seg2(a, b, c, d, n=9):
    """closest points of two segments seen along the palm normal (yz), sampled -> (distance m, gap along the normal m)"""
    u = np.linspace(0, 1, n)[:, None]; P, Q = a + u * (b - a), c + u * (d - c)
    D = np.linalg.norm(P[:, None, 1:] - Q[None, :, 1:], axis=2); i, j = np.unravel_index(D.argmin(), D.shape)
    return float(D[i, j]), float(abs(P[i, 0] - Q[j, 0]))


def across(X):
    """(5,5,3) finger points in the palm frame -> finger the thumb lies across (1..4) or 0: their centre lines come within NEAR m in the view along the palm normal"""
    b = (NEAR, 0)
    for f in (1, 2, 3, 4):
        for i in (2, 3):
            for j in (1, 2, 3):
                d, h = seg2(X[0, i], X[0, i + 1], X[f, j], X[f, j + 1])
                if h < ACROSS and d < b[0]:
                    b = (d, f)
    return b[1]


def _points(hand, q):
    from cross_dex.handson.skills.paired import collide as C
    from cross_dex.handson.skills.paired.hand import HAND
    c = C.hand_collision(hand); M, D = c.M, c.D; P = M.body('right_palm_link').id
    L = [[M.body(f'right_finger{f}_link{k}').id for k in (1, 2, 3, 4)] for f in range(1, 6)]; pad = np.array(HAND[hand]['pad'], float); out = []
    for x in q:
        c._pose(np.asarray(x, float)); X = np.array([[*(D.xpos[b] for b in l), D.xpos[l[3]] + D.xmat[l[3]].reshape(3, 3) @ p] for l, p in zip(L, pad)])
        out.append((X - D.xpos[P]) @ D.xmat[P].reshape(3, 3))
    return np.array(out)


def lens(hand, d):
    """least clearance (mm) of the right wrist camera from the table and the objects (skills/paired/camera_room.py); beyond the table edge is not 'in the table'"""
    from cross_dex.handson.skills.paired import camera_room as CR
    p = CR.one(('t47', hand, 'right', str(d), LENS_MM))['parts']
    return min(v['mm'] for v in p.values())


def check(a):
    hand, d = a; from_natural = __import__('cross_dex.handson.skills.paired.natural', fromlist=['x']); N = from_natural; d = Path(d); f = d / 'check.json'
    if f.exists() and json.loads(f.read_text()).get('version') == VERSION:
        return str(d), json.loads(f.read_text())
    if not ((d / 'raw.npz').exists() or (d / 'raw.json').exists()):
        return str(d), dict(version=VERSION, fix=[], values={}, thumb_across=0., raw=False, ok=False)
    e = N.load('t47', hand, _RollOnly(d)); m = N.measure('t47', e); s = N.author('t47').score(m); hold = np.isin(m['phase'], (2, 3))
    c = np.array([across(x) for x in _points(hand, e['q'])]); share = [float((c[hold] == k).mean()) for k in (1, 2, 3, 4)]; w = int(np.argmax(share))
    # measured palm depth is reported, the rule is about fingers in each other
    fix = [k for k in s if s[k].get('fix')]; raw = (d / 'raw.npz').exists() or (d / 'raw.json').exists()
    o = dict(version=VERSION, fix=fix, values={k: round(float(s[k]['v']), 2) for k in ('hyper', 'idle', 'spread', 'pierce', 'jump', 'overlap', 'palm')}, overlap_pair=s['overlap']['finger'], tags={k: f"{s[k]['finger']} {s[k]['tag']} f{s[k]['frame']}" for k in fix},
             thumb_across=round(share[w], 2), across=N.FING[w + 1], raw=raw)
    o['lens_mm'] = lens(hand, d); o['ok'] = bool(not fix and raw and share[w] <= SHARE and o['lens_mm'] >= LENS_MM); f.write_text(json.dumps(o))
    return str(d), o


class _RollOnly(type(Path())):
    """natural.load prefers raw.npz, whose format it knows as well; the rollout is the smaller file of the same try"""
    def __truediv__(self, k):
        return Path(self) / ('no' if k == 'raw.npz' else k)


def _author(i):
    from cross_dex.handson.skills.paired import natural as N
    e = N.load_author('t47', i); m = N.measure('t47', e); hold = np.isin(m['phase'], (2, 3)); c = np.array([across(x) for x in _points('wuji1', e['q'])])
    return i, [round(float((c[hold] == k).mean()), 2) for k in (1, 2, 3, 4)]


if __name__ == '__main__':
    with mp.get_context('spawn').Pool(int(os.environ.get('JOBS', 6))) as pool:
        if sys.argv[1] == '--author':
            r = pool.map(_author, range(16800, 16900, int(sys.argv[2]) if len(sys.argv) > 2 else 5)); v = np.array([max(x[1]) for x in r]); print('author max share per episode: quantiles', np.quantile(v, [.5, .75, .9, 1]), 'over limit', int((v > SHARE).sum()), 'of', len(v), r)
        else:
            for d, o in pool.imap(check, [(sys.argv[1], x) for x in sys.argv[2:]]):
                print('/'.join(d.split('/')[-3::2]), 'CONFIRMED' if o['ok'] else 'no', o['fix'], o['tags'], o['values'], 'thumb across', o['thumb_across'], o['across'], 'raw', o['raw'], flush=True)
