"""Fit the (unrecorded) explicit arm PD gains from the recorded per-substep explicit drive effort.

tau_explicit[j] = kp * (q_target[j] - q[j-1]) - kd * qd[j-1]   (least squares per arm joint)
Usage: python fit_arm_gains.py <episode_dir> [...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import zarr


def load(ep):
    store = zarr.storage.ZipStore(str(Path(ep) / 'replay.zarr.zip'), mode='r')
    return zarr.open(store, mode='r')['data']


def main():
    for ep in sys.argv[1:]:
        d = load(ep)
        print(Path(ep).name, sorted(k for k in d.keys() if 'substep' in k))
        tgt = np.asarray(d['next_newton_substep_robot_joint_target'])        # (T,5,2,27)
        qs = np.asarray(d['next_newton_substep_robot_joint_position'])       # (T,5,2,27)
        vs = np.asarray(d['next_newton_substep_robot_joint_velocity'])
        q0 = np.asarray(d['newton_robot_joint_position'])                    # (T,2,27)
        v0 = np.asarray(d['newton_robot_joint_velocity'])
        eff = np.asarray(d['next_newton_substep_steel_drive_explicit_effort'])  # (T,5,54)
        grav = np.asarray(d['next_newton_substep_steel_drive_gravity_effort'])
        app = np.asarray(d['next_newton_substep_steel_drive_applied_effort'])
        T = len(tgt)
        qprev = np.concatenate([q0[:, None], qs[:, :-1]], axis=1)
        vprev = np.concatenate([v0[:, None], vs[:, :-1]], axis=1)
        res = {}
        for side in range(2):
            for j in range(7):
                e = (tgt[:, :, side, j] - qprev[:, :, side, j]).ravel()
                v = vprev[:, :, side, j].ravel()
                y = eff[:, :, side * 27 + j].ravel()
                A = np.stack([e, -v], 1)
                sol, *_ = np.linalg.lstsq(A, y, rcond=None)
                r = y - A @ sol
                res[f's{side}j{j}'] = [round(float(sol[0]), 3), round(float(sol[1]), 3), float(np.abs(r).max()), float(np.abs(y).max())]
                # alternative: q after substep
        print(json.dumps(res))
        # finger effort check: applied vs gravity
        print('grav arm max', np.abs(grav[..., :7]).max(), 'finger grav max', np.abs(grav[..., 7:27]).max())
        print('applied-arm minus (explicit+grav) max', np.abs(app[..., :7] - np.clip(eff[..., :7] + grav[..., :7], -80, 80)).max())


if __name__ == '__main__':
    main()
