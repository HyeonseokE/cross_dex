"""t37 (scrub bottle): census of the author's Wuji1 grasps over all layouts (e005900-e005999).

Per episode, from the PhysX states only (MuJoCo model of the author's hand for the closest points):
which fingers / links / palm touch the brush while scrubbing, where on the brush (axis coordinate), the thumb-to-opposing
contact spacing along the brush axis, brush-in-palm rotation (close->lift regrip, during scrub, at the band climb),
left-hand placement on the bottle. Run: t37_census.py --out <dir> [--jobs 8]"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t37_paired as TP  # noqa: E402
from cross_dex.handson.skills.paired import demo as DM  # noqa: E402
from cross_dex.handson.skills.paired.se3 import T7, inv, mul  # noqa: E402

GAP = .002


def ang(a, b):
    return float(np.degrees((a[1].inv() * b[1]).magnitude()))


def one(did):
    try:
        h = TP.load(did)
        t = TP.stages(h)
        im = TP._SIM.setdefault('author', TP.make_sim('wuji1'))
        n = len(h['obj'])
        s0, s1 = t['s0'], max(t['s1'], t['s0'] + 3)
        fr = list(range(s0, min(s1 + 1, n)))
        per = []
        for i in fr:
            c = {k: v for k, v in DM.touch(im, h, i).items() if v[0] < GAP}
            per.append(c)
        cnt = {}
        for c in per:
            for k in c:
                cnt[k] = cnt.get(k, 0) + 1
        half = max(1, len(per) // 2)
        keys = [k for k, v in cnt.items() if v >= half]
        fingers = sorted({k[0] for k in keys})
        pts = {k: np.median([c[k][1] for c in per if k in c], 0) for k in keys}
        nrm = {k: np.mean([c[k][2] for c in per if k in c], 0) for k in keys}
        xs = [float(p[0]) for p in pts.values()]
        th = [pts[k] for k in keys if k[0] == 1]
        op = [pts[k] for k in keys if k[0] in (2, 3, 4, 5)]
        thn = [nrm[k] for k in keys if k[0] == 1]
        opn = [nrm[k] for k in keys if k[0] in (2, 3, 4, 5)]
        rel = DM.rel_palm(h)                         # palm in the brush frame
        rot_scrub = max(ang(rel[s0], rel[i]) for i in fr)
        climb = int(np.argmax(h['obj'][s0:s1 + 1, 2])) + s0 if s1 > s0 else s0
        out = dict(ep=did, n=n, t=t, fingers=fingers, links=len(keys), palm=0 in fingers,
                   keys=[list(map(str, k)) for k in keys],
                   x_min=min(xs) if xs else None, x_max=max(xs) if xs else None,
                   thumb_x=float(np.mean([p[0] for p in th])) if th else None,
                   opp_x=[float(min(p[0] for p in op)), float(max(p[0] for p in op))] if op else None,
                   spacing=float(max(abs(a[0] - b[0]) for a in th for b in op)) if th and op else None,
                   antipodal=float(min(float(a @ b) for a in thn for b in opn)) if thn and opn else None,
                   regrip_close_lift=ang(rel[t['close']], rel[t['lift']]),
                   regrip_lift_s0=ang(rel[t['lift']], rel[s0]),
                   rot_scrub=rot_scrub, rot_climb=ang(rel[s0], rel[climb]))
        # left hand: palm in the bottle frame at mid scrub
        try:
            hl = DM.load_demo(TP.STATES, f'e{did:06d}', obj=('body', 'Brush'), others=dict(bottle=('body', 'Bottle')),
                              table='table/table', side='left')
            m = (s0 + s1) // 2
            Bo = T7(h['others']['bottle'][m]); Lp = T7(hl['palm'][m])
            lp = Bo[1].inv().apply(Lp[0] - Bo[0])
            out['left_palm_in_bottle'] = [round(float(v), 3) for v in lp]
            out['left_moves_cm'] = float(100 * np.linalg.norm(hl['palm'][s0][:3] - hl['palm'][s1][:3]))
        except Exception as e:  # noqa: BLE001
            out['left_err'] = str(e)[:200]
        return out
    except Exception as e:  # noqa: BLE001
        import traceback
        return dict(ep=did, error=traceback.format_exc()[-600:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--eps', default='5900-5999')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lo, hi = map(int, a.eps.split('-'))
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    with Pool(a.jobs) as p:
        R_ = p.map(one, range(lo, hi + 1))
    (a.out / 'census.json').write_text(json.dumps(R_, indent=1, default=lambda x: np.asarray(x).tolist()))
    for r in R_:
        if 'error' in r:
            print('ERR', r['ep'], r['error'][-300:])
            continue
        print(r['ep'], 'f', r['fingers'], 'links', r['links'], 'x', r['x_min'] and round(r['x_min'], 3), r['x_max'] and round(r['x_max'], 3),
              'sp', r['spacing'] and round(r['spacing'], 3), 'anti', r['antipodal'] and round(r['antipodal'], 2),
              'rg %.0f/%.0f' % (r['regrip_close_lift'], r['regrip_lift_s0']), 'rs %.0f rc %.0f' % (r['rot_scrub'], r['rot_climb']),
              'L', r.get('left_palm_in_bottle'), 'n', r['n'])


if __name__ == '__main__':
    main()
