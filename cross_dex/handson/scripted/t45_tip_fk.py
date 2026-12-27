"""Fingertip heights (above the spoon origin) at the author's grasp frame: author Wuji1 (recorded joints) vs our hands with
the same arm joints and the same hand20 packet (MuJoCo FK, xml joint order per finger). Also the lowest tip height reachable
by any hand20 in joint limits with the arm fixed (random search)."""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / 'handson' / 'scripts' / 'physx_wuji1'))
from states import read_episode  # noqa: E402
XML = HERE.parents[3] / 'handson' / 'handson' / 'handson' / 'sim' / 'envs' / 'xmls'


def T(p):
    m = np.eye(4); m[:3, :3] = R.from_quat(np.asarray(p)[[4, 5, 6, 3]]).as_matrix(); m[:3, 3] = p[:3]; return m


class H:
    def __init__(self, hand):
        import mujoco
        self.mj = mujoco; self.m = mujoco.MjModel.from_xml_path(str(XML / f'rokae_{hand}_right.xml')); self.d = mujoco.MjData(self.m)
        hinge = [j for j in range(self.m.njnt) if self.m.jnt_type[j] == 3]
        self.arm = hinge[:7]; self.hand = hinge[7:27]
        self.lo = self.m.jnt_range[self.hand, 0]; self.hi = self.m.jnt_range[self.hand, 1]
        self.palm = self.m.body('right_palm_link').id
        self.base = self.m.body(self.m.jnt_bodyid[self.arm[0]]).parentid
        kids = {}
        for b in range(self.m.nbody):
            kids.setdefault(self.m.body_parentid[b], []).append(b)
        leaves = [b for b in range(self.m.nbody) if b not in kids and self._under(b, self.palm)]
        self.tips = leaves
        self.names = [self.m.body(b).name for b in leaves]

    def _under(self, b, a):
        while b > 0:
            if b == a:
                return True
            b = self.m.body_parentid[b]
        return False

    def fk(self, qa, qh):
        self.d.qpos[:] = 0
        for j, v in zip(self.arm, qa):
            self.d.qpos[self.m.jnt_qposadr[j]] = v
        for j, v in zip(self.hand, qh):
            self.d.qpos[self.m.jnt_qposadr[j]] = v
        self.mj.mj_kinematics(self.m, self.d)
        Tb = np.eye(4); Tb[:3, :3] = self.d.xmat[self.base].reshape(3, 3); Tb[:3, 3] = self.d.xpos[self.base]
        Ti = np.linalg.inv(Tb)
        P = np.array([(Ti @ np.r_[self.d.xpos[b], 1])[:3] for b in self.tips])
        Tp = np.eye(4); Tp[:3, :3] = self.d.xmat[self.palm].reshape(3, 3); Tp[:3, 3] = self.d.xpos[self.palm]
        return P, Ti @ Tp


ap = argparse.ArgumentParser(); ap.add_argument('--states', required=True); ap.add_argument('--episode', default='e005600'); a = ap.parse_args()
_, st = read_episode(a.states, a.episode)
qa = st['physx_robot_joint_position'][:, 0, :7].astype(float)
qh = st['physx_robot_joint_position'][:, 0, 7:].reshape(-1, 4, 5).transpose(0, 2, 1).reshape(-1, 20).astype(float)
tcp = st['physx_tcp_state'][:, 0, :7]; rb = st['physx_task_rigid_body_state']
lift = int(np.argmax(rb[:, 2, 2] > rb[0, 2, 2] + 0.01))
w1 = H('wuji1')
for g in (lift - 12, lift - 4, lift + 7):
    P, Tp = w1.fk(qa[g], qh[g]); Twb = T(tcp[g]) @ np.linalg.inv(Tp)
    z0 = rb[0, 2, 2]
    out = {}
    for hand in ('wuji1', 'wuji2', 'sharpa'):
        h = w1 if hand == 'wuji1' else H(hand)
        P, _ = h.fk(qa[g], qh[g]); Pw = (Twb[:3, :3] @ P.T).T + Twb[:3, 3]
        rng = np.random.default_rng(0); best = 9
        for _ in range(3000):
            P2, _ = h.fk(qa[g], rng.uniform(h.lo, h.hi)); best = min(best, ((Twb[:3, :3] @ P2.T).T + Twb[:3, 3])[:, 2].min())
        out[hand] = (np.round(Pw[:, 2] - z0, 3).tolist(), round(best - z0, 3))
    print('frame', g, 'spoon rise', round(rb[g, 2, 2] - z0, 3), 'palm h', round(tcp[g, 2] - z0, 3))
    for k, v in out.items():
        print('   ', k, 'tips z above spoon origin', v[0], ' min reachable tip z', v[1])
print('tip bodies wuji2', H('wuji2').names)
