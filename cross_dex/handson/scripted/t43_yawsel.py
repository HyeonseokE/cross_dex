"""Per-layout grasp yaw for t43: the aggregate ring-insertion grasp is out of the arm's reach on some layouts (elbow
straight). t43_insert.py --yaw_deg gives the same grasp with the palm yawed about the thumb ring; this picks, per layout,
the smallest |yaw| whose insertion pose AND pre-insert pose (raised clear_m) have an arm IK solution (error < 0.3 cm /
2 deg) with joint margin >= min_margin, and writes the joint-space approach of that choice (as t43_reach.py --paths).
Usage: python t43_yawsel.py --hand wuji2 --rollout <any rollout.npz of the hand> --refs author_t43_refs.json
       --insert 'ins/{hand}_y{yaw}_d0.004.json' --yaws 0,-10,-20,-30,-40 --episodes a,b --out yaw_{hand}.json"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from t45_ik_check import Arm  # noqa: E402
from t43_reach import T7  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--rollout', required=True); ap.add_argument('--refs', required=True)
    ap.add_argument('--insert', required=True); ap.add_argument('--yaws', default='0,-10,-20,-30,-40')
    ap.add_argument('--episodes', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--clear_m', type=float, default=0.06); ap.add_argument('--min_margin', type=float, default=0.15)
    ap.add_argument('--n_way', type=int, default=40)
    a = ap.parse_args()
    arm = Arm(a.hand)
    z = np.load(a.rollout)
    q = (z['q'][:, 0, :7] if z['q'].ndim == 3 else z['q'][:, :7]).astype(float); palm = z['palm'].astype(float)
    Twb = T7(palm[5]) @ np.linalg.inv(arm.fk(q[5])); Twb_inv = np.linalg.inv(Twb)
    home = q[0]
    refs = json.loads(Path(a.refs).read_text())
    yaws = [int(y) for y in a.yaws.split(',')]
    G = {y: np.asarray(json.loads(Path(a.insert.format(hand=a.hand, yaw=y)).read_text())['G_insert'], float) for y in yaws}
    up = np.eye(4); up[2, 3] = a.clear_m
    out = {}
    eps = sorted(refs) if a.episodes == 'all' else a.episodes.split(',')
    for ep in eps:
        F0 = T7(refs[ep]['scissors0'])
        rows = []
        for y in yaws:
            qs, e = arm.ik(Twb_inv @ (F0 @ up @ G[y]), home)
            qi, ei = arm.ik(Twb_inv @ (F0 @ G[y]), qs)
            m = float(min(np.min(np.minimum(q_ - arm.lo, arm.hi - q_)) for q_ in (qs, qi)))
            ok = e[0] < 0.3 and e[1] < 2 and ei[0] < 0.3 and ei[1] < 2 and m >= a.min_margin
            rows.append(dict(yaw=y, ok=bool(ok), margin=round(m, 3), err=[float(e[0]), float(ei[0])], q=qs, qi=qi))
        good = [r for r in rows if r['ok']]
        best = good[0] if good else max(rows, key=lambda r: r['margin'] - 10 * max(r['err']))
        jq = [home + s * (best['q'] - home) for s in np.linspace(0, 1, a.n_way)]
        Fi = np.linalg.inv(F0)
        out[ep] = dict(yaw=best['yaw'], ok=best['ok'], margin=best['margin'], err=best['err'],
                       table={str(r['yaw']): [r['ok'], r['margin'], round(max(r['err']), 2)] for r in rows},
                       way_w=[(Twb @ arm.fk(qq)).tolist() for qq in jq], way=[(Fi @ Twb @ arm.fk(qq)).tolist() for qq in jq])
        print(ep, 'yaw0 %.0f' % refs[ep]['yaw_deg'], '-> grasp yaw', best['yaw'], 'ok' if best['ok'] else 'NONE', best['margin'],
              {r['yaw']: (int(r['ok']), r['margin']) for r in rows}, flush=True)
    Path(a.out.format(hand=a.hand)).write_text(json.dumps(out))
    import collections
    print('chosen yaw counts', dict(collections.Counter(v['yaw'] if v['ok'] else 'none' for v in out.values())))


if __name__ == '__main__':
    main()
