"""t43: free-finger poses (ring, little: approach / scissors open / scissors closed) that do not overlap the other fingers.

PhysX does not collide a hand with itself and the collection environment has no MuJoCo, so the poses are planned here
(skills/paired/collide.py) and written into the params (free_fingers pre / open / closed). The other fingers' commands
are taken from recorded episodes of the same program: every recorded step gives the commands of thumb / index / middle
and the hinge angle; the free fingers of that step are pre (approach), open ... closed by the hinge angle (as
t43_post.free_finger_filter commands them), and on the approach every blend pre -> open is checked as well.
The poses stay as close to the given (author) poses as the margin allows.

usage: t43_clear.py --hand wuji2 --cfg free_fingers.json --out cleared.json [--margin 0.002] <episode dirs with raw.npz>"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cross_dex.handson.skills.paired import collide as CO  # noqa: E402


def frames(dirs, stride):
    out = []
    for d in dirs:
        z = np.load(Path(d) / 'raw.npz')
        cmd, h = z['command_hand'][:, 0], z['physx_task_articulation_dof_position'][:, 0, 0]
        arr = int(np.argmax(h < 0.62)) if (h < 0.62).any() else len(h)
        for t in range(0, len(h), stride):
            out.append((cmd[t].astype(float), float(h[t]), t < arr))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--cfg', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--margin', type=float, default=0.002); ap.add_argument('--stride', type=int, default=6)
    ap.add_argument('--w_dev', type=float, default=2.0, help='cost of leaving the given poses, per rad^2')
    ap.add_argument('episodes', nargs='+')
    a = ap.parse_args()
    cfg = json.loads(Path(a.cfg).read_text())
    idx = np.asarray(cfg.get('index', list(range(18, 26)))) - 6           # joints of the free fingers (0..19)
    pre0 = np.asarray(cfg['pre'], float)[idx]; op0, cl0 = np.asarray(cfg['open'], float), np.asarray(cfg['closed'], float)
    h_open, h_closed = cfg.get('h_open', 0.5), cfg.get('h_closed', 0.2)
    C = CO.hand_collision(a.hand)
    lo, hi = C.M.jnt_range[[int(np.where(C.M.jnt_qposadr == j)[0][0]) for j in C.QH[C.side]]].T
    F = frames(a.episodes, a.stride)
    free_f = sorted({int(j) // 4 for j in idx})
    use = np.array([any(f in p for f in free_f) for p in CO.PAIRS])      # pairs with a free finger
    n = len(idx)

    def poses(x, fr):
        """[(q20, d q_free / d x weights)] of one recorded step"""
        cmd, h, appr = fr
        pre, op, cl = x[:n], x[n:2 * n], x[2 * n:]
        out = []
        if appr:
            for w in (1.0, 0.75, 0.5, 0.25, 0.0):
                out.append((w, 1 - w, 0.0))
        else:
            s = float(np.clip((h_open - h) / (h_open - h_closed), 0.0, 1.0))
            out.append((0.0, 1 - s, s))
        res = []
        for wp, wo, wc in out:
            q = cmd.copy(); q[idx] = wp * pre + wo * op + wc * cl
            res.append((np.clip(q, lo, hi), (wp, wo, wc)))
        return res

    def worst(x):
        w = np.zeros(15); wa = np.zeros(15)
        for fr in F:
            for q, _ in poses(x, fr):
                d = -C.distance(q) * 1e3
                w = np.maximum(w, np.where(use, d, 0)); wa = np.maximum(wa, d)
        return w, wa

    def fun(x):
        c, g = a.w_dev * float(((x - x0) ** 2).sum()), 2 * a.w_dev * (x - x0)
        for fr in F:
            for q, (wp, wo, wc) in poses(x, fr):
                d, J = C._one(q, True)
                r = np.where(use, np.maximum(a.margin - d, 0) / .001, 0)
                if not r.any():
                    continue
                c += float(r @ r); gq = (-2 * (r / .001) @ J)[idx]
                g = g + np.r_[wp * gq, wo * gq, wc * gq]
        return c, g

    x0 = np.r_[pre0, op0, cl0]
    b = [(lo[j], hi[j]) for j in idx] * 3
    w0, wa0 = worst(x0)
    sol = minimize(fun, x0, jac=True, method='L-BFGS-B', bounds=b, options=dict(maxiter=200))
    x = sol.x; w1, wa1 = worst(x)
    pre = np.asarray(cfg['pre'], float).copy(); pre[idx] = x[:n]
    res = dict(cfg, pre=pre.round(4).tolist(), open=x[n:2 * n].round(4).tolist(), closed=x[2 * n:].round(4).tolist())
    res['_clear'] = dict(margin_mm=a.margin * 1e3, frames=len(F), episodes=len(a.episodes),
                         before_mm={CO.NAMES[i]: round(float(w0[i]), 1) for i in range(15) if w0[i] > 0.05},
                         after_mm={CO.NAMES[i]: round(float(w1[i]), 1) for i in range(15) if w1[i] > 0.05},
                         other_pairs_mm={CO.NAMES[i]: round(float(wa1[i]), 1) for i in range(15) if not use[i] and wa1[i] > 0.05},
                         moved_rad=dict(pre=(x[:n] - pre0).round(2).tolist(), open=(x[n:2 * n] - op0).round(2).tolist(), closed=(x[2 * n:] - cl0).round(2).tolist()))
    Path(a.out).write_text(json.dumps(res))
    print(json.dumps(res['_clear'], indent=0))


if __name__ == '__main__':
    main()
