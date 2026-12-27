"""Pinch shape of a t43 ring-insertion grasp (t43_insert.py) solved again so that thumb, index, middle and palm are not in
each other on the whole squeeze way (the secure phase moves along q_insert -> q_pinch and past it). The palm pose and the
insert shape stay; only the thumb and index joints of the pinch shape change. The pinch tip targets put the two tips 14 mm
apart, which the link shapes cannot do without overlap (collide.py: about 10 mm at s = 1), so the tips stay as close to the
targets as the clearance allows.
Usage (mujoco + MJCF, black1 opfa): python t43_pinch_clear.py --hand sharpa --inp insnd/sharpa_y0_d0.004.json --out inse/sharpa_y0_d0.004.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from t43_author import HandMesh  # noqa: E402
from cross_dex.handson.skills.paired import collide as CO  # noqa: E402
from cross_dex.handson.skills.paired.hand import joint_names  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--inp', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--margin', type=float, default=0.001); ap.add_argument('--s', default='0.6,0.7,0.8,0.9,1.0,1.15,1.3,1.45,1.6')
    ap.add_argument('--w_col', type=float, default=0.02); ap.add_argument('--w_q', type=float, default=0.002)
    ap.add_argument('--bound', action='append', default=[], help='j:lo:hi (as given to t43_insert.py)')
    ap.add_argument('--no_back', action='store_true')
    a = ap.parse_args()
    g = json.loads(Path(a.inp).read_text())
    mesh = HandMesh(a.hand, 'right')
    assert [n.split('/')[-1] for n in mesh.names] == list(joint_names(a.hand, 'right')), mesh.names
    lo = np.array([mesh.m.joint(n).range[0] for n in mesh.names]); hi = np.array([mesh.m.joint(n).range[1] for n in mesh.names])
    lo_m, hi_m = lo.copy(), hi.copy()
    if a.no_back:
        lo[[2, 3, 6, 7]] = np.maximum(lo[[2, 3, 6, 7]], 0.0)
    for b in a.bound:
        j, l_, h_ = b.split(':'); lo[int(j)], hi[int(j)] = max(lo_m[int(j)], float(l_)), min(hi_m[int(j)], float(h_))
    C = CO.hand_collision(a.hand); S = [float(v) for v in a.s.split(',')]
    use = np.array([not (3 in p or 4 in p) for p in CO.PAIRS])
    G = np.asarray(g['G_insert']); qi, qp0 = np.asarray(g['q_insert']), np.asarray(g['q_pinch'])
    tgt = {f: np.asarray(v) / 1000 for f, v in g['targets_pinch_mm'].items()}

    def tips(q):
        pts = mesh.points(q)
        return {f: G[:3, :3] @ v[np.argmax(np.linalg.norm(v, axis=1))] + G[:3, 3] for f, v in pts.items() if f in tgt}

    def full(x):
        q = qp0.copy(); q[:8] = x; return q

    def resid(x):
        qp = full(x); tp = tips(qp)
        r = [2.0 * (tp[f] - t) for f, t in tgt.items()] + [a.w_q * (x - qp0[:8])]
        r += [a.w_col * C.residual(np.clip(qi + s * (qp - qi), lo_m, hi_m), a.margin)[use] for s in S]
        return np.concatenate(r)

    worst = lambda qp: {f's{s}': round(float((-C.distance(np.clip(qi + s * (qp - qi), lo_m, hi_m)[None]) * 1e3)[0, use].max()), 1) for s in S}  # noqa: E731
    best = None
    for x0 in (np.clip(qp0[:8], lo[:8], hi[:8]), np.clip(qi[:8] + 0.6 * (qp0[:8] - qi[:8]), lo[:8], hi[:8])):   # second start: the last clear point of the old way
        sol = least_squares(resid, x0, bounds=(lo[:8], hi[:8]), x_scale=0.05, diff_step=1e-3)
        if best is None or sol.cost < best.cost:
            best = sol
    qp = full(best.x); tp = tips(qp)
    g['q_pinch_old'] = g['q_pinch']; g['q_pinch'] = qp.tolist()
    g['pinch_clear'] = dict(margin_mm=a.margin * 1e3, overlap_before_mm=worst(qp0), overlap_after_mm=worst(qp), moved_rad=(qp - qp0)[:8].round(2).tolist(),
                            tip_err_mm={f: round(float(np.linalg.norm(tp[f] - t) * 1e3), 1) for f, t in tgt.items()},
                            tips_mm={f: (tp[f] * 1e3).round(1).tolist() for f in tgt})
    Path(a.out).write_text(json.dumps(g, indent=1)); print(Path(a.out).name, json.dumps(g['pinch_clear']))


if __name__ == '__main__':
    main()
