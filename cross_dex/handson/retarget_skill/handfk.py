"""MuJoCo forward kinematics of one robot hand (palm frame), any side, for kinematic retargeting.

Key points per finger f=1..5 (1 = thumb): link2/link3/link4 origins and the distal fingertip point (link4 collision-mesh
vertex farthest from the link4 origin), all in the {side}_palm_link frame. Joint vector = EEF52 hand20 order
(thumb..pinky x joint1..4), i.e. the hand's native names from hand_specs.native_hand_joint_names.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[4] / 'handson' / 'handson'))
XML_DIR = HERE.parents[4] / 'handson' / 'handson' / 'handson' / 'sim' / 'envs' / 'xmls'
POINTS = [(f, k) for f in range(1, 6) for k in ('link2', 'link3', 'link4', 'tip')]


class HandFK:
    def __init__(self, hand, side='right'):
        import mujoco
        from handson.sim.envs.hand_specs import native_hand_joint_names
        self.mj, self.hand, self.side = mujoco, hand, side
        self.m = mujoco.MjModel.from_xml_path(str(XML_DIR / f'rokae_{hand}_{side}.xml'))
        self.d = mujoco.MjData(self.m)
        self.names = list(native_hand_joint_names(hand, side))
        self.qadr = np.array([self.m.joint(n).qposadr[0] for n in self.names])
        self.lo = np.array([self.m.joint(n).range[0] for n in self.names])
        self.hi = np.array([self.m.joint(n).range[1] for n in self.names])
        self.palm = self.m.body(f'{side}_palm_link').id
        self.bodies = {(f, k): self.m.body(f'{side}_finger{f}_link{k}').id for f in range(1, 6) for k in (2, 3, 4)}
        self.tip_local = {}
        for f in range(1, 6):
            b = self.bodies[(f, 4)]
            best, bestd = np.zeros(3), -1.0
            for g in range(self.m.ngeom):
                if self.m.geom_bodyid[g] != b or self.m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                    continue
                mid = self.m.geom_dataid[g]
                v = self.m.mesh_vert[self.m.mesh_vertadr[mid]:self.m.mesh_vertadr[mid] + self.m.mesh_vertnum[mid]]
                gm = R.from_quat(self.m.geom_quat[g][[1, 2, 3, 0]]).as_matrix()
                vl = v @ gm.T + self.m.geom_pos[g]
                dist = np.linalg.norm(vl, axis=1)
                i = int(np.argmax(dist))
                if dist[i] > bestd:
                    best, bestd = vl[i], dist[i]
            self.tip_local[f] = best

    def clip(self, q):
        return np.clip(q, self.lo, self.hi)

    def points(self, q):
        """(20, 3) array in POINTS order, palm frame."""
        self.d.qpos[:] = 0
        self.d.qpos[self.qadr] = q
        self.mj.mj_kinematics(self.m, self.d)
        Pp, Rp = self.d.xpos[self.palm], self.d.xmat[self.palm].reshape(3, 3)
        out = np.empty((20, 3))
        i = 0
        for f in range(1, 6):
            for k in (2, 3, 4):
                out[i] = Rp.T @ (self.d.xpos[self.bodies[(f, k)]] - Pp)
                i += 1
            b = self.bodies[(f, 4)]
            w = self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ self.tip_local[f]
            out[i] = Rp.T @ (w - Pp)
            i += 1
        return out


def tips(P):
    return P[3::4]


def tip_dirs(P):
    """Unit distal direction per finger (link4 origin -> tip)."""
    d = P[3::4] - P[2::4]
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


def thumb_dists(P):
    t = tips(P)
    return np.linalg.norm(t[1:] - t[0], axis=1)
