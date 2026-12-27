"""IK tracking check in the PhysX env: command the author's recorded right palm poses (world, per frame) with our hand and
measure the achieved palm pose (cm / deg) per frame, then hold the grasp-frame pose lowered by 0/3/6 cm.
Usage: run.sh t45_ik_track.py --hand wuji2 --out <dir> --states <dir> --episode e005600 --seed 329030765"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE.parents[3] / 'handson' / 'scripts' / 'physx_wuji1'))
from common import reset_episode  # noqa: E402
from t45_common import build_env  # noqa: E402
from states import read_episode  # noqa: E402
from cross_dex.handson.skills.core import pose_T, T_pose, pose_err  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--states', required=True); ap.add_argument('--episode', default='e005600'); ap.add_argument('--seed', type=int, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    _, st = read_episode(a.states, a.episode)
    tcp = st['physx_tcp_state'][:, :, :7]
    qa = st['physx_robot_joint_position'][:, 0, :7]
    rb = st['physx_task_rigid_body_state']
    lift = int(np.argmax(rb[:, 2, 2] > rb[0, 2, 2] + 0.01)); g = lift - 4
    env, wrapped, contract = build_env(a.hand, a.out, cameras=False)
    from handson.eef52 import EEF52Control, live_state
    try:
        reset_episode(env, wrapped, contract, a.seed, a.out / 'ep')
        s0 = np.asarray(live_state(env)[0], dtype=np.float64)
        ctl = EEF52Control(env)
        robot = env._robots['right']
        names = list(robot.joint_names)
        aj = [names.index(f'joint{i}_right') for i in range(1, 8)]
        rows = []

        def step(Tr, Tl=None):
            act = s0.copy()
            p = T_pose(Tr); act[0:3] = p[:3]; act[3:6] = R.from_quat(p[[4, 5, 6, 3]]).as_rotvec(); act[6:26] = 0.0
            if Tl is not None:
                p = T_pose(Tl); act[26:29] = p[:3]; act[29:32] = R.from_quat(p[[4, 5, 6, 3]]).as_rotvec()
            ctl.step(act)
            return pose_T(live_state(env)[1]['right']['palm_wxyz']), np.asarray(robot.data.joint_pos.detach().cpu().numpy())[0, aj]
        for i in range(0, g + 1):
            Tr = pose_T(tcp[i, 0]); Tl = pose_T(tcp[i, 1])
            meas, q = step(Tr, Tl)
            e = pose_err(meas, Tr)
            rows.append(dict(frame=i, err_cm=round(100 * e[0], 2), err_deg=round(e[1], 1), q_err=round(float(np.abs(q - qa[i]).max()), 3)))
        E = np.array([[r['err_cm'], r['err_deg']] for r in rows])
        print(f'TRACK author palm path 0..{g}: err cm median {np.median(E[:, 0]):.2f} p95 {np.percentile(E[:, 0], 95):.2f} max {E[:, 0].max():.2f}; '
              f'deg median {np.median(E[:, 1]):.1f} max {E[:, 1].max():.1f}; at grasp frame {rows[-1]}', flush=True)
        Tg = pose_T(tcp[g, 0]); Tl = pose_T(tcp[g, 1])
        for dz in (0.0, -0.03, -0.06):
            tgt = Tg.copy(); tgt[2, 3] += dz
            for k in range(45):
                cur = Tg.copy(); cur[2, 3] += dz * min(1.0, (k + 1) / 30)
                meas, q = step(cur, Tl)
            e = pose_err(meas, tgt)
            print(f'TRACK hold grasp pose dz={dz:+.2f}: err {100 * e[0]:.2f} cm {e[1]:.1f} deg, arm q - author q max {np.abs(q - qa[g]).max():.3f} rad', flush=True)
        (a.out / 'track.json').write_text(json.dumps(rows))
        print('T45A PROC DONE', flush=True)
    finally:
        import os
        os._exit(0)


if __name__ == '__main__':
    main()
