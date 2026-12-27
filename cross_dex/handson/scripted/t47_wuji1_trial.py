"""Inputs of the Wuji1 trial (12-26: is the distance to the author's demos the hand or our skill?), way B: approach and grasp of Wuji1 are not read from the author's
recording but from OUR confirmed Wuji2 recording of the same layout, moved to the Wuji1 hand: palm path relative to the drill's start (inverse of the Wuji1 -> Wuji2
palm offset) and, per frame, the Wuji1 joints whose finger points (link origins and tips) are where the Wuji2 fingers were.
  t47_wuji1_trial.py <select_wuji2.json> <aspire dir> <ep,ep,..>   -> author_tcp_w1b.json, author_templates_w1b.json, rt_all_w1b_wuji1.json (entries of these layouts replaced)"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retarget_grasp import WEIGHTS, HandFK  # noqa: E402


def T(p):
    p = np.asarray(p, float); M = np.eye(4); M[:3, :3] = R.from_quat(p[[4, 5, 6, 3]]).as_matrix(); M[:3, 3] = p[:3]
    return M


def P7(M):
    q = R.from_matrix(M[:3, :3]).as_quat()
    return np.r_[M[:3, 3], q[3], q[:3]].round(6).tolist()


def main():
    sel, A, eps = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), sys.argv[3].split(',')
    tcp, rt, tpl = json.loads((A / 'author_tcp.json').read_text()), json.loads((A / 'rt_all_wuji1.json').read_text()), json.loads((A.parent / 'author_templates.json').read_text())
    X = np.asarray(json.loads((A / 'rt_all_wuji2.json').read_text())['X_palm_offset'], float); Xi = np.linalg.inv(X)
    src, dst = HandFK('wuji2'), HandFK('wuji1'); keys = sorted(dst.points(np.zeros(20))); w = np.sqrt([WEIGHTS[k[1]] for k in keys])
    for ep in eps:
        d = Path(sel[ep]['raw'] if 'raw' in sel[ep] else sel[ep]['dir']); s = json.loads((d / 'summary.json').read_text()); z = np.load(d / 'rollout.npz')
        k0 = [e[0] for e in s['log'] if isinstance(e, list) and e[1] == 'takeover'][0]; n = len(z['palm']); end = min(k0 + 12, n - 1)       # 12 steps on: the hand has closed
        Q = z['q'].reshape(n, 2, -1)[:, 0, 7:27].reshape(n, 4, 5).transpose(0, 2, 1).reshape(n, 20).astype(float); H, prev, err = [], None, []
        for i in range(end + 1):
            if i % 3 and i != end:
                H.append(None); continue
            G = src.points(Q[i]); tgt = np.array([X[:3, :3] @ G[k] + X[:3, 3] for k in keys]); x0 = np.clip(Q[i] if prev is None else prev, dst.lo, dst.hi)
            f = lambda q: (w[:, None] * (np.array([dst.points(q)[k] for k in keys]) - tgt)).ravel()  # noqa: E731
            r = least_squares(f, np.clip(x0, dst.lo + 1e-6, dst.hi - 1e-6), bounds=(dst.lo, dst.hi), max_nfev=40); prev = r.x; H.append(r.x)
            P = dst.points(r.x); err.append(max(np.linalg.norm(P[k] - t) for k, t in zip(keys, tgt) if k[1] == 'tip'))
        ix = [i for i, h in enumerate(H) if h is not None]; HH = np.stack([np.interp(np.arange(end + 1), ix, [H[i][j] for i in ix]) for j in range(20)], 1)
        tcp[ep] = dict(tcp[ep], tcp=[P7(T(p) @ Xi) for p in z['palm']], dr=[np.round(x, 6).tolist() for x in np.asarray(z['drill'], float)], wd0=np.round(np.asarray(z['wood'][0], float), 6).tolist())
        rt['templates'][ep] = HH.round(5).tolist() + [HH[-1].round(5).tolist()] * (n - end - 1)
        t = next(x for x in tpl if x['episode'] == ep); t['end'] = int(end); t['press_frame'] = int(min(n - 1, np.argmax(z['trigger'] >= .8) or n - 1))
        print(ep, 'from', d.name, 'frames to the grasp', end, 'tip error mm median %.1f max %.1f' % (1e3 * np.median(err), 1e3 * max(err)), flush=True)
    (A / 'author_tcp_w1b.json').write_text(json.dumps(tcp)); (A / 'rt_all_w1b_wuji1.json').write_text(json.dumps(rt)); (A / 'author_templates_w1b.json').write_text(json.dumps(tpl))


if __name__ == '__main__':
    main()
