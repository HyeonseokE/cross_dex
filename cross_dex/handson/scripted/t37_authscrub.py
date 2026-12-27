"""t37: how the author (Wuji1) keeps the brush on the bottle while climbing the bands. States only.

Per episode at s0 / first frame in each band / s1: bristle point (r, z) in the bottle frame, brush axis (radial, tangential,
vertical) there, palm and brush rotation since s0 (world), brush-in-palm rotation split into twist about the brush axis and
swing, per-finger smallest gap to the brush (MuJoCo closest points), finger flexion change. Run: t37_authscrub.py --eps 5900-5999 --out <dir>"""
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


def twist_swing(r, ax=np.array([1., 0, 0])):
    """rotation r -> (twist about ax in deg, swing in deg)"""
    q = r.as_quat()  # xyzw
    p = ax * (q[:3] @ ax)
    t = np.r_[p, q[3]]
    n = np.linalg.norm(t)
    if n < 1e-9:
        return 0., float(np.degrees(r.magnitude()))
    tw = R.from_quat(t / n)
    sw = r * tw.inv()
    return float(np.degrees(tw.magnitude()) * np.sign((tw.as_rotvec() @ ax) or 1)), float(np.degrees(sw.magnitude()))


def one(did):
    try:
        h = TP.load(did); t = TP.stages(h); im = TP._SIM.setdefault('author', TP.make_sim('wuji1'))
        n = len(h['obj']); s0, s1 = t['s0'], max(t['s1'], t['s0'] + 3)
        Bo = [T7(x) for x in h['others']['bottle']]; Br = [T7(x) for x in h['obj']]; Pa = [T7(x) for x in h['palm']]
        bp = np.array([TP.bristle_in_bottle(Bo[i], Br[i]) for i in range(n)])
        r = np.hypot(bp[:, 0], bp[:, 1]); z = bp[:, 2]
        band = np.array([int(np.argmin(np.abs(z[i] - np.array(TP.BANDS)))) if (abs(r[i] - TP.BOTTLE_R) <= .035 and np.min(np.abs(z[i] - np.array(TP.BANDS))) <= .035) else -1 for i in range(n)])
        first = {b: next((i for i in range(s0, s1 + 1) if band[i] == b), None) for b in (0, 1, 2)}
        # frame where brush first comes within reach of bottle: nearest approach geometry (bristle collider vs bottle surface)
        rel = DM.rel_palm(h)   # palm in brush
        keys = [('s0', s0)] + [(f'b{b}', first[b]) for b in (0, 1, 2)] + [('s1', s1)]
        rows = {}
        for nm, i in keys:
            if i is None:
                continue
            az = np.arctan2(bp[i, 1], bp[i, 0]); er = np.array([np.cos(az), np.sin(az), 0]); et = np.array([-np.sin(az), np.cos(az), 0])
            ax = Bo[i][1].inv().apply(Br[i][1].apply([1., 0, 0]))     # brush axis (to the handle) in the bottle frame
            c = DM.touch(im, h, i, dmax=.02)
            gap = {f: round(1e3 * min([v[0] for k, v in c.items() if k[0] == f] or [.02]), 1) for f in range(6)}
            d = rel[s0][1].inv() * rel[i][1]          # palm-in-brush change, expressed in the brush frame at s0
            tw, sw = twist_swing(d)
            rows[nm] = dict(i=i, r=round(float(r[i]), 3), z=round(float(z[i]), 3), ax=[round(float(ax @ er), 2), round(float(ax @ et), 2), round(float(ax[2]), 2)],
                            palm_rot=round(float(np.degrees((Pa[s0][1].inv() * Pa[i][1]).magnitude()))), brush_rot=round(float(np.degrees((Br[s0][1].inv() * Br[i][1]).magnitude()))),
                            twist=round(tw), swing=round(sw), slip_mm=round(1e3 * float(np.linalg.norm(rel[i][0] - rel[s0][0])), 1),
                            palm_dz=round(float(Pa[i][0][2] - Pa[s0][0][2]), 3), gap=gap,
                            dq=[round(float(x), 2) for x in (h['hand'][i] - h['hand'][s0]).reshape(5, 4)[:, [0, 2]].sum(1)])
        # contact entry: first frame the bristle collider is within 3 mm of the bottle side; its z and band
        touchf = next((i for i in range(t['lift'], n) if r[i] - TP.BOTTLE_R < .0135 + .02 and z[i] < .21), None)
        # in-hand rotation series over scrub, closing response: correlation swing vs thumb flex
        return dict(ep=did, t=t, first=first, rows=rows, order_ok=bool(first[0] is not None and first[1] is not None and first[2] is not None and first[0] <= first[1] <= first[2]),
                    z_at_s0=round(float(z[s0]), 3), r_min=round(float(r[s0:s1 + 1].min()), 3), r_med=round(float(np.median(r[s0:s1 + 1])), 3),
                    z_first_near=None if touchf is None else round(float(z[touchf]), 3), near_f=touchf,
                    dz_per_step=round(float((z[s1] - z[s0]) / max(1, s1 - s0)), 4))
    except Exception:  # noqa: BLE001
        import traceback
        return dict(ep=did, error=traceback.format_exc()[-500:])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, required=True); ap.add_argument('--eps', default='5900-5999'); ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); os.nice(10)
    lo, hi = map(int, a.eps.split('-'))
    with Pool(a.jobs) as p:
        Rr = p.map(one, range(lo, hi + 1))
    (a.out / 'authscrub.json').write_text(json.dumps(Rr, default=lambda x: np.asarray(x).tolist()))
    G = [x for x in Rr if 'rows' in x]
    print('n', len(G), 'err', len(Rr) - len(G), 'order_ok', sum(x['order_ok'] for x in G))
    q = lambda v: [round(float(a), 3) for a in np.percentile(v, [10, 50, 90])]  # noqa: E731
    for nm in ('s0', 'b0', 'b1', 'b2', 's1'):
        X = [x['rows'][nm] for x in G if nm in x['rows']]
        print(nm, 'n', len(X), 'r', q([a['r'] for a in X]), 'z', q([a['z'] for a in X]), 'ax_rad', q([a['ax'][0] for a in X]), 'ax_tan', q([a['ax'][1] for a in X]), 'ax_up', q([a['ax'][2] for a in X]),
              'palm_rot', q([a['palm_rot'] for a in X]), 'brush_rot', q([a['brush_rot'] for a in X]), 'twist', q([abs(a['twist']) for a in X]), 'swing', q([a['swing'] for a in X]),
              'slip_mm', q([a['slip_mm'] for a in X]), 'palm_dz', q([a['palm_dz'] for a in X]))
        print('   gap mm by finger (palm,1..5) median', [float(np.median([a['gap'][f] for a in X])) for f in range(6)], 'p90', [float(np.percentile([a['gap'][f] for a in X], 90)) for f in range(6)],
              'dq(thumb..pinky) median', np.round(np.median([a['dq'] for a in X], 0), 2).tolist())
    print('z_at_s0', q([x['z_at_s0'] for x in G]), 'r_med', q([x['r_med'] for x in G]), 'r_min', q([x['r_min'] for x in G]), 'dz/step', q([x['dz_per_step'] for x in G]))


if __name__ == '__main__':
    main()
