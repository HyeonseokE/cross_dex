"""Hand descriptions and fingertip-pad kinematics. Source: evodex skills/t50_skill.py Hand2 (Wuji2 only there).

EEF52 hand20 order for every hand: thumb..pinky x (flexion, abduction, middle joint, distal joint)."""
import json
from pathlib import Path

import mujoco
import numpy as np

_F = ['thumb', 'index_finger', 'middle_finger', 'ring_finger', 'pinky']
_S = ['thumb', 'index', 'middle', 'ring', 'pinky']
DRIVES = Path(__file__).resolve().parent / 'drives'


def joint_names(hand, side='right'):
    c = side[0]
    if hand == 'wuji1':
        return [f'{side}_finger{f}_joint{k}' for f in range(1, 6) for k in range(1, 5)]
    if hand == 'wuji2':
        return [f'{c}_{f}_{j}' for f in _F for j in (('cmc_flex', 'cmc_abd', 'mcp', 'ip') if f == 'thumb' else ('mcp_flex', 'mcp_abd', 'pip', 'dip'))]
    if hand == 'sharpa':
        return [f'{c}_sharpa_{f}_{j}' for f in _S for j in (('cmc_fe', 'cmc_aa', 'mcp_fe', 'ip') if f == 'thumb' else ('mcp_fe', 'mcp_aa', 'pip', 'dip'))]
    raise ValueError(hand)


# pad: fingertip pad centre in the link4 frame (thumb, other fingers), ~1 cm before the tip; distal: link4 direction to the tip;
# neutral: relaxed closed hand (start and regularisation of the contact IK); no_hyper: keep the two distal joints >= 0 in reach()
HAND = dict(
    wuji2=dict(pad=[(0, 0, -.0185)] + [(0, 0, -.0165)] * 4, distal=(0, 0, -1.), extra=['{side}_wuji2_wrist_link'],
               neutral=np.r_[[.3, -.2, .3, .4], np.tile([.6, 0, .7, .5], 4)]),
    sharpa=dict(pad=[(.0177, 0, 0)] + [(.0166, 0, 0)] * 4, distal=(1., 0, 0), extra=['attachment_{side}'], no_hyper=True,
                neutral=np.r_[[.8, .3, .3, .4], np.tile([.6, 0, .7, .5], 4)]),
    wuji1=dict(pad=[(0, 0, .0297)] + [(0, 0, .0255)] * 4, distal=(0, 0, 1.), extra=['attachment_{side}'], no_hyper=True,
               neutral=np.r_[[1.1, -.1, 0, .1], np.tile([.6, 0, .6, .5], 4)]),
)


def drives(hand, side='right'):
    """{joint name: dict(kp, kv, armature, effort)} as read from the Isaac articulation (arm + hand)."""
    return json.loads((DRIVES / f'{hand}_{side}.json').read_text())


def quat_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


_U = np.random.default_rng(0).normal(size=(200, 3))
_U /= np.linalg.norm(_U, axis=1)[:, None]


def geom_points(M, g):
    """Surface points of a collision geom in its own frame (mesh vertices; sampled for sphere / capsule / box corners)."""
    t, s = M.geom_type[g], M.geom_size[g]
    G = mujoco.mjtGeom
    if t == G.mjGEOM_MESH:
        m = M.geom_dataid[g]
        return M.mesh_vert[M.mesh_vertadr[m]:M.mesh_vertadr[m] + M.mesh_vertnum[m]]
    if t == G.mjGEOM_SPHERE:
        return _U * s[0]
    if t == G.mjGEOM_CAPSULE:
        return _U * s[0] + np.where(_U[:, 2:] > 0, 1, -1) * np.array([0, 0, s[1]])
    if t == G.mjGEOM_BOX:
        return np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]) * s
    raise ValueError(f'geom type {t}')


class PadHand:
    """Fingertip pads, their normals and jacobians in the palm frame, from an ArmHandSim's model."""

    def __init__(self, sim):
        self.im = sim
        M = self.M = sim.M
        D = self.D = mujoco.MjData(M)
        h = HAND[sim.hand]
        side = sim.side
        self.neutral = np.asarray(h['neutral'], float)
        self.QH = np.array(sim.QH)
        J = [M.joint(n).id for n in joint_names(sim.hand, side)]
        self.V = np.array([M.jnt_dofadr[j] for j in J])
        self.lo, self.hi = M.jnt_range[J].T
        self.B = [M.body(f'{side}_finger{f}_link4').id for f in range(1, 6)]
        self.P = sim.PALM
        mujoco.mj_kinematics(M, D)
        self.pad = np.array(h['pad'], float)
        d = np.array(h['distal'])
        k = int(np.argmax(np.abs(d)))
        self.ax, self.r = [], []
        for f, b in enumerate(self.B):
            Rl = D.xmat[b].reshape(3, 3)
            a = np.cross(Rl.T @ D.xaxis[J[4 * f + 3]], d)       # flexion moves the tip along +a: outward normal of the pad
            a /= np.linalg.norm(a)
            self.ax.append(a)
            v = np.concatenate([geom_points(M, i) @ quat_mat(M.geom_quat[i]).T + M.geom_pos[i]
                                for i in range(M.ngeom) if M.geom_bodyid[i] == b and M.geom_contype[i]])
            near = np.abs(v[:, k] - self.pad[f, k]) < .005
            self.r.append(float((v[near] @ a).max()))            # pad thickness: contact point = pad + r * normal
        self.rlo = self.lo.copy()
        if h.get('no_hyper'):
            self.rlo[2::4], self.rlo[3::4] = np.maximum(self.rlo[2::4], 0), np.maximum(self.rlo[3::4], 0)
        extra = [M.body(n.format(side=side)).id for n in h['extra']]   # rigid parts behind the palm that can hit the object
        self.G = {b: [i for i in range(M.ngeom) if M.geom_bodyid[i] == b and M.geom_contype[i]] for b in list(sim.FB) + [self.P] + extra}
        self.pts = {g: self._thin(geom_points(M, g)) for L in self.G.values() for g in L}

    @staticmethod
    def _thin(v, n=4000):
        """dense collision meshes (sharpa: 231k vertices): keep the convex-hull vertices only"""
        if len(v) <= n:
            return v
        from scipy.spatial import ConvexHull
        return v[ConvexHull(v).vertices]

    def fk(self, q, jac=False):
        M, D = self.M, self.D
        D.qpos[self.QH] = q
        mujoco.mj_kinematics(M, D)
        Rp, p0 = D.xmat[self.P].reshape(3, 3), D.xpos[self.P]
        w = [D.xpos[b] + D.xmat[b].reshape(3, 3) @ p for b, p in zip(self.B, self.pad)]
        c = (np.array(w) - p0) @ Rp
        a = np.array([D.xmat[b].reshape(3, 3) @ x for b, x in zip(self.B, self.ax)]) @ Rp
        if not jac:
            return c, a
        mujoco.mj_comPos(M, D)
        J, jp = [], np.zeros((3, M.nv))
        for b, x in zip(self.B, w):
            mujoco.mj_jac(M, D, jp, None, x, b)
            J.append(Rp.T @ jp[:, self.V])
        return c, a, np.array(J)

    def reach(self, tgt, q0, qref, fs, it=25, w=.012, clip=.25):
        """Joint-only IK: pads fs -> tgt[f] (palm frame), staying near qref."""
        q = q0.copy()
        for _ in range(it):
            c, _a, J = self.fk(q, True)
            for f in fs:
                k = slice(4 * f, 4 * f + 4)
                Jf = J[f][:, k]
                q[k] = np.clip(q[k] + np.clip(np.linalg.solve(Jf.T @ Jf + (w ** 2 + 1e-6) * np.eye(4),
                                                              Jf.T @ (tgt[f] - c[f]) + w ** 2 * (qref[k] - q[k])), -clip, clip),
                               self.rlo[k], self.hi[k])
        return q
