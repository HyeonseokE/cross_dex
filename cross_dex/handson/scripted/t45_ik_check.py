"""Offline arm reachability check for t45 (mujoco env, no sim): author Wuji1 arm joints vs our palm targets.
Usage: python t45_ik_check.py --states <physx_wuji1_states> --episode e005600 --author author_t45.json --retarget retarget_t45_{hand}.json
1. base frame: T_world_base = author tcp(world) * FK_wuji1(q_author)^-1 per frame (must be constant).
2. our palm at the author's arm joints: T_world_base * FK_hand(q_author) (hand-mount offset difference).
3. our program grasp target (spoon_at_grasp * G_R * X_R) and variants: IK (7 arm joints, limits) residual from the author seed and
   from the home seed -> reachable or not (cm / deg)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / 'handson' / 'scripts' / 'physx_wuji1'))
from states import read_episode  # noqa: E402

XML = HERE.parents[3] / 'handson' / 'handson' / 'handson' / 'sim' / 'envs' / 'xmls'


def T(p):
    m = np.eye(4); m[:3, :3] = R.from_quat(np.asarray(p)[[4, 5, 6, 3]]).as_matrix(); m[:3, 3] = p[:3]
    return m


class Arm:
    def __init__(self, hand):
        import mujoco
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(XML / f'rokae_{hand}_right.xml'))
        self.d = mujoco.MjData(self.m)
        self.j = [self.m.joint(f'joint{i}_right') for i in range(1, 8)]
        self.adr = [j.qposadr[0] for j in self.j]
        self.lo = np.array([j.range[0] for j in self.j]); self.hi = np.array([j.range[1] for j in self.j])
        self.palm = self.m.body('right_palm_link').id
        self.base = self.m.body(self.m.jnt_bodyid[self.j[0].id]).parentid

    def fk(self, q):
        self.d.qpos[:] = 0
        for a, v in zip(self.adr, q):
            self.d.qpos[a] = v
        self.mj.mj_kinematics(self.m, self.d)
        Tb = np.eye(4); Tb[:3, :3] = self.d.xmat[self.base].reshape(3, 3); Tb[:3, 3] = self.d.xpos[self.base]
        Tp = np.eye(4); Tp[:3, :3] = self.d.xmat[self.palm].reshape(3, 3); Tp[:3, 3] = self.d.xpos[self.palm]
        return np.linalg.inv(Tb) @ Tp            # palm in the arm-base frame

    def ik(self, target_b, q0, rot_w=0.1):
        def res(q):
            M = self.fk(q)
            return np.r_[M[:3, 3] - target_b[:3, 3], rot_w * R.from_matrix(target_b[:3, :3].T @ M[:3, :3]).as_rotvec()]
        r = least_squares(res, np.clip(q0, self.lo, self.hi), bounds=(self.lo, self.hi))
        M = self.fk(r.x)
        return r.x, err(M, target_b)


def err(A, B):
    return round(100 * float(np.linalg.norm(A[:3, 3] - B[:3, 3])), 2), round(float(np.degrees(np.linalg.norm(R.from_matrix(A[:3, :3].T @ B[:3, :3]).as_rotvec()))), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--states', required=True); ap.add_argument('--episode', default='e005600')
    ap.add_argument('--author', required=True); ap.add_argument('--retarget', required=True)
    a = ap.parse_args()
    meta, st = read_episode(a.states, a.episode)
    qa = st['physx_robot_joint_position'][:, 0, :7].astype(float)
    tcp = st['physx_tcp_state'][:, 0, :7]
    rb = st['physx_task_rigid_body_state']
    n = len(qa)
    z0 = rb[0, 2, 2]; lift = int(np.argmax(rb[:, 2, 2] > z0 + 0.01)); g = max(lift - 4, 0)
    w1 = Arm('wuji1')
    Twb = [T(tcp[i]) @ np.linalg.inv(w1.fk(qa[i])) for i in range(0, n, 10)]
    P = np.array([x[:3, 3] for x in Twb])
    print(f'base frame from author (every 10th frame): pos std {100 * P.std(0).max():.3f} cm, first {P[0].round(4)}')
    Twb = Twb[0]
    agg = json.loads(Path(a.author).read_text())['aggregate']
    Gw1 = np.asarray(agg['palm_r_in_spoon_grasp']['T'])
    S = T(rb[g, 2, :7])
    print(f'grasp frame {g} (lift {lift}); author palm-in-spoon here vs aggregate G: {err(np.linalg.inv(S) @ T(tcp[g]), Gw1)} (cm, deg)')
    q_home = qa[0]
    for hand in ('wuji2', 'sharpa'):
        arm = Arm(hand)
        rt = json.loads(Path(a.retarget.format(hand=hand)).read_text())
        X = np.asarray(rt['right']['X_palm_offset'])
        ours_at_qa = Twb @ arm.fk(qa[g])
        target = S @ Gw1 @ X
        print(f'== {hand}: our palm at the author arm joints vs author Wuji1 palm: {err(ours_at_qa, T(tcp[g]))}; '
              f'program target (S*G*X_R) vs our palm at author joints: {err(target, ours_at_qa)}')
        for name, tgt in (('target', target), ('target-3cm', _dz(target, -0.03)), ('target-6cm', _dz(target, -0.06)),
                          ('author_palm_pose', T(tcp[g])), ('author_palm-3cm', _dz(T(tcp[g]), -0.03))):
            tb = np.linalg.inv(Twb) @ tgt
            qs, es = arm.ik(tb, qa[g])
            qh, eh = arm.ik(tb, q_home)
            lim = np.minimum(qs - arm.lo, arm.hi - qs).min()
            print(f'   IK {name:16s} seed=author {es} seed=home {eh}  min joint margin {lim:.3f} rad  q={np.round(qs, 2).tolist()}')
    print('author arm joints at grasp', np.round(qa[g], 3).tolist(), 'home', np.round(q_home, 3).tolist())


def _dz(M, dz):
    M = M.copy(); M[2, 3] += dz
    return M


if __name__ == '__main__':
    main()
