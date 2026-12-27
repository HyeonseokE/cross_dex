"""Offline arm reachability of the t43 insertion palm pose (mujoco model of the arm + hand, no sim).
1. arm-base frame from one of our rollouts: T_world_base = palm_world(t) * FK(q_arm(t))^-1 (checked constant over frames).
2. per layout (scissors start pose from the author refs) and per yaw offset of the grasp about the scissors z axis through the
   thumb-ring target: IK (7 joints, limits) of  F0 * Rz(theta) * G_insert  from the home seed -> residual (cm, deg) and the
   joint-limit margin. Prints the reachable yaw interval per layout; --out writes {episode: best theta (deg)}.
Usage: python t43_reach.py --hand sharpa --rollout <rollout.npz> --refs author_t43_refs.json --insert insert_sharpa.json
                           --episodes e012200,e012237 [--out yaw.json]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from t45_ik_check import Arm, err  # noqa: E402


def T7(p):
    m = np.eye(4); m[:3, :3] = R.from_quat(np.asarray(p, float)[[4, 5, 6, 3]]).as_matrix(); m[:3, 3] = p[:3]
    return m


def rz_about(theta_deg, c):
    m = np.eye(4); m[:3, :3] = R.from_euler('z', theta_deg, degrees=True).as_matrix()
    m[:3, 3] = np.asarray(c) - m[:3, :3] @ np.asarray(c)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--rollout', required=True)
    ap.add_argument('--refs', required=True); ap.add_argument('--insert', required=True)
    ap.add_argument('--episodes', required=True); ap.add_argument('--thetas', default='-60:61:5')
    ap.add_argument('--lift_m', type=float, default=0.0, help='also check the pose raised by this height')
    ap.add_argument('--out', default=None)
    ap.add_argument('--paths', default=None, help='write {episode: palm-in-F waypoints} of a joint-space approach from the '
                    'home arm pose to the IK solution of the pre-insert pose (insert pose raised by --clear_m along F z)')
    ap.add_argument('--clear_m', type=float, default=0.06)
    ap.add_argument('--n_way', type=int, default=40)
    ap.add_argument('--to_insert', action='store_true')
    a = ap.parse_args()
    arm = Arm(a.hand)
    z = np.load(a.rollout)
    q, palm = z['q'][:, 0, :7].astype(float), z['palm'].astype(float)
    idx = range(5, len(q), max(1, len(q) // 20))
    Tw = [T7(palm[i]) @ np.linalg.inv(arm.fk(q[i])) for i in idx]
    P = np.array([x[:3, 3] for x in Tw])
    print(f'base frame: pos std {100 * P.std(0).max():.3f} cm over {len(P)} frames')
    Twb_inv = np.linalg.inv(Tw[0])
    home = q[0]
    refs = json.loads(Path(a.refs).read_text())
    lo, hi = arm.lo, arm.hi
    t0, t1, ts = (int(v) for v in a.thetas.split(':'))
    out, paths = {}, {}
    Twb = Tw[0]
    for ep in a.episodes.split(','):
        F0 = T7(refs[ep]['scissors0'])
        ins = json.loads(Path(a.insert.format(ep=ep, hand=a.hand)).read_text())     # {ep}: per-episode geometry
        G = np.asarray(ins['G_insert'], float)
        c = np.asarray(ins['targets_insert_mm']['f1'], float) / 1000.0       # thumb-ring target in F
        if a.paths:
            pre = F0 @ np.r_[np.c_[np.eye(3), [0, 0, a.clear_m]], [[0, 0, 0, 1]]] @ G
            qs, e = arm.ik(Twb_inv @ pre, home)
            qi, ei = arm.ik(Twb_inv @ (F0 @ G), qs)       # the insertion pose itself, seeded from the pre-insert solution
            Fi = np.linalg.inv(F0)
            jq = [home + s * (qs - home) for s in np.linspace(0, 1, a.n_way)]
            if a.to_insert:      # then the joint line down to the insertion pose (same branch, no wrist flip on the descent)
                jq += [qs + s * (qi - qs) for s in np.linspace(0, 1, a.n_way // 2)[1:]]
            way = [(Fi @ Twb @ arm.fk(qq)).tolist() for qq in jq]
            paths[ep] = dict(way=way, way_w=[(F0 @ np.asarray(w)).tolist() for w in way], q=qs.tolist(), q_insert=qi.tolist(),
                             err=e, err_insert=ei, dq_descent=float(np.abs(qi - qs).max()))
        rows = []
        for th in range(t0, t1, ts):
            Pw = F0 @ rz_about(th, c) @ G
            if a.lift_m:
                Pw = Pw.copy(); Pw[2, 3] += a.lift_m
            qs, e = arm.ik(Twb_inv @ Pw, home)
            margin = float(np.min(np.minimum(qs - lo, hi - qs)))
            rows.append((th, e[0], e[1], margin, np.round(qs, 2)))
        ok = [r for r in rows if r[1] < 0.5 and r[2] < 5]
        best = min(rows, key=lambda r: (r[1] + r[2] / 10 - min(r[3], 0.2), abs(r[0])))
        okb = min(ok, key=lambda r: (abs(r[0]), -r[3])) if ok else None
        print(f'{ep} yaw {refs[ep]["yaw_deg"]:.0f}  theta0: err {rows[(0 - t0) // ts][1]} cm {rows[(0 - t0) // ts][2]} deg '
              f'margin {rows[(0 - t0) // ts][3]:.2f}  | reachable thetas {[r[0] for r in ok]}  | best {best[0]} ({best[1]} cm, {best[2]} deg)'
              f'  q0 {rows[(0 - t0) // ts][4]}')
        out[ep] = okb[0] if okb else best[0]
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    if a.paths:
        Path(a.paths).write_text(json.dumps(paths))
        print('paths', {k: (v['err'], v['err_insert'], round(v['dq_descent'], 2)) for k, v in paths.items()})


if __name__ == '__main__':
    main()
