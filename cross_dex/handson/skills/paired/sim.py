"""MuJoCo model of the HandsOn control loop: one arm + hand + task objects. Source: evodex imag/sim50.py, imag/simw2.py.

Same control law as the benchmark env: 30 Hz EEF command, 4 physics substeps of 1/120 s, damped-least-squares arm IK on the
measured joints, PD drives (gains, armature, effort read from Isaac: drives/<hand>_<side>.json), no robot self-collision.
Task specifics are a TaskScene; everything Isaac wrote into <run>/scene-cache/.../mjcf can be used as scene_xml / robot xml."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from .hand import drives, joint_names


class TaskScene:
    """Object names of a task scene and its physics. Override configure()/after() for task drives, friction, damping."""
    scene_xml = None            # <task>_scene_isaac.xml
    obj, obj_joint = None, None       # body and free joint of the tool the hand uses
    aux_joint, aux_body = None, None  # its moving part (trigger, slider); None if there is none
    aux_scale = 1.0             # state()['trig'] = joint value / aux_scale
    table = 'table'
    fixed = {}                  # {name: body}: posed by set() through body_pos (static in the scene)
    free = {}                   # {name: (body, free joint)}: further free objects, posed by set() and read by state()
    hyp0 = dict(mu=.9, mass=1., trig=1., kp=1., com=0.)

    def configure(self, s, h, robot):
        """edit the MjSpec before compile; robot(name) tells robot bodies. Default: friction mu everywhere."""
        for x in s.geoms:       # as in the env: no robot self-collision
            if not (x.contype or x.conaffinity):
                continue
            x.contype, x.conaffinity = (1, 0) if robot(x.parent.name) else (2, 3)
            x.friction = [h['mu'], .003, .0001]
            x.condim = 4

    def after(self, M, h):
        """edit the compiled model"""


def swap_robot(s, robot_xml, side='right'):
    """Replace base_<side> of the scene by the robot of another MJCF (the one Isaac itself imported for that hand)."""
    b = s.body(f'base_{side}')
    pos, quat = np.array(b.pos), np.array(b.quat)
    s.delete(b)
    other = s.body('base_left' if side == 'right' else 'base_right')
    if other is not None:
        s.delete(other)
    c = mujoco.MjSpec.from_file(robot_xml)
    names = {k: {x.name for x in getattr(c, k)} for k in ('meshes', 'materials', 'textures')}
    used = {g.meshname for g in s.geoms} | {g.material for g in s.geoms}
    for k in names:
        for x in list(getattr(s, k)):
            if x.name in names[k]:
                assert x.name not in used or k != 'meshes', x.name
                s.delete(x)
    for L in (c.actuators, c.sensors, c.keys):
        for a in list(L):
            c.delete(a)
    s.worldbody.add_frame().attach_body(c.body(f'base_{side}'), '', '')
    b = s.body(f'base_{side}')
    b.pos, b.quat = pos, quat
    return s


def build(task, hand, h, sub=4, side='right', robot_xml=None):
    s = mujoco.MjSpec.from_file(task.scene_xml)
    if robot_xml:
        swap_robot(s, robot_xml, side)
    b = s.body('base_left' if side == 'right' else 'base_right')
    if b is not None:
        s.delete(b)
    for a in list(s.actuators):
        s.delete(a)
    s.option.timestep = 1 / 120 / sub
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = 10
    s.option.gravity = [0, 0, -9.81]
    robot = lambda n: n.endswith(f'_{side}') or n.startswith(f'{side}_')  # noqa: E731
    for b in s.bodies:
        if robot(b.name):
            b.gravcomp = 1
    k, hn = drives(hand, side), joint_names(hand, side)
    for n in [f'joint{i}_{side}' for i in range(1, 8)] + hn:
        j, d = s.joint(n), k[n]
        j.damping, j.armature, j.frictionloss = [0, 0, 0], d['armature'], 0
        f = h.get('kp', 1.) if n in hn else 1.
        a = s.add_actuator(name='a_' + n, target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=d['kp'] * f, kv=d['kv'] * f)
        a.forcelimited, a.forcerange = 1, [-d['effort'], d['effort']]
    task.configure(s, h, robot)
    M = s.compile()
    task.after(M, h)
    return M


class ArmHandSim:
    def __init__(self, task, hand, h=None, sub=4, side='right', robot_xml=None):
        self.task, self.hand, self.side, self.sub = task, hand, side, sub
        self.h = dict(task.hyp0, **(h or {}))
        M = self.M = build(task, hand, self.h, sub, side, robot_xml)
        self.D = mujoco.MjData(M)
        J = lambda n: M.joint(n).id  # noqa: E731
        an, hn = [f'joint{i}_{side}' for i in range(1, 8)], joint_names(hand, side)
        self.QA, self.VA = [M.jnt_qposadr[J(n)] for n in an], [M.jnt_dofadr[J(n)] for n in an]
        self.QH = [M.jnt_qposadr[J(n)] for n in hn]
        self.SQ = M.jnt_qposadr[J(task.obj_joint)]
        self.TQ = M.jnt_qposadr[J(task.aux_joint)] if task.aux_joint else None
        self.CA, self.CH = [M.actuator('a_' + n).id for n in an], [M.actuator('a_' + n).id for n in hn]
        self.PALM, self.SP = M.body(f'{side}_palm_link').id, M.body(task.obj).id
        self.LO, self.HI = M.jnt_range[[J(n) for n in an]].T
        self.jp = np.zeros((3, M.nv)); self.jr = self.jp.copy()
        i0 = len(side) + 7                                    # '<side>_finger' -> finger digit
        self.FB = {i: int(M.body(i).name[i0 - 0]) for i in range(M.nbody) if M.body(i).name.startswith(f'{side}_finger')}
        self.OBJ = {i for i in range(M.nbody) if self._root(i) == self.SP}
        self.TR = M.body(task.aux_body).id if task.aux_body else -1
        self.TB = M.body(task.table).id
        self.TB0 = M.body_pos[self.TB].copy()
        self.FIX = {k: M.body(v).id for k, v in task.fixed.items()}
        self.FREE = {k: (M.body(b).id, M.jnt_qposadr[J(j)]) for k, (b, j) in task.free.items()}

    def _root(self, i):
        while i and i != self.SP:
            i = self.M.body_parentid[i]
        return i

    def keep_until_touched(self, obj0, force=.05):
        """Option for planning rollouts, call after every step() until it returns False: the lying object stays exactly at its recorded pose obj0
        until the hand touches it. MuJoCo lets a lying mesh object settle onto a neighbouring facet (t45 spoon: 2 deg), PhysX does not; the
        raised edge let fingertips slip under it, and picks that worked here failed in PhysX. Default behaviour is unchanged if not called."""
        if self.forces()[0].sum() > force:
            return False
        v = self.M.jnt_dofadr[self.M.joint(self.task.obj_joint).id]
        self.D.qpos[self.SQ:self.SQ + 7], self.D.qvel[v:v + 6] = obj0, 0
        mujoco.mj_forward(self.M, self.D)
        return True

    def set(self, arm, hand, obj, others=None, table_z=None, trig=0., hand_t=None):
        """others: {name: wxyz pose7} of the task's fixed / free objects; trig in state() units."""
        M, D = self.M, self.D
        mujoco.mj_resetData(M, D)
        if table_z is not None:
            M.body_pos[self.TB] = self.TB0 + [0, 0, table_z - self.TB0[2]]
        D.qpos[self.QA], D.qpos[self.QH], D.qpos[self.SQ:self.SQ + 7] = arm, hand, obj
        for k, v in (others or {}).items():
            if k in self.FIX:
                M.body_pos[self.FIX[k]], M.body_quat[self.FIX[k]] = v[:3], v[3:7]
            else:
                a = self.FREE[k][1]
                D.qpos[a:a + 7] = v
        if self.TQ is not None:
            D.qpos[self.TQ] = trig * self.task.aux_scale
        D.ctrl[self.CA], D.ctrl[self.CH] = arm, hand if hand_t is None else hand_t
        mujoco.mj_forward(M, D)

    def step(self, cmd):
        """one 30 Hz control step; cmd = palm xyz, rotvec, 20 finger targets (this side's half of EEF52)"""
        M, D = self.M, self.D
        T, Rt = np.asarray(cmd[:3]), R.from_rotvec(cmd[3:6]).as_matrix()
        D.ctrl[self.CH] = cmd[6:26]
        for _k in range(4):
            mujoco.mj_jacBody(M, D, self.jp, self.jr, self.PALM)
            J = np.vstack([self.jp, self.jr])[:, self.VA]
            e = np.r_[T - D.xpos[self.PALM], R.from_matrix(Rt @ D.xmat[self.PALM].reshape(3, 3).T).as_rotvec()]
            D.ctrl[self.CA] = np.clip(D.qpos[self.QA] + J.T @ np.linalg.solve(J @ J.T + .04 ** 2 * np.eye(6), e), self.LO, self.HI)
            for _ in range(self.sub):
                mujoco.mj_step(M, D)

    def state(self):
        D = self.D
        o = dict(obj=np.r_[D.xpos[self.SP], D.xquat[self.SP]].copy(), arm=D.qpos[self.QA].copy(), hand=D.qpos[self.QH].copy(),
                 palm=np.r_[D.xpos[self.PALM], R.from_matrix(D.xmat[self.PALM].reshape(3, 3)).as_rotvec()],
                 trig=float(D.qpos[self.TQ] / self.task.aux_scale) if self.TQ is not None else 0.)
        for k, (b, _a) in self.FREE.items():
            o[k] = np.r_[D.xpos[b], D.xquat[b]].copy()
        return o

    def forces(self):
        """normal force per finger (0 = palm) on the object body and on its moving part"""
        o, t, f = np.zeros(6), np.zeros(6), np.zeros(6)
        for i in range(self.D.ncon):
            c = self.D.contact[i]
            a, b = self.M.geom_bodyid[c.geom1], self.M.geom_bodyid[c.geom2]
            for x, y in ((a, b), (b, a)):
                if y in self.OBJ and (x in self.FB or x == self.PALM):
                    mujoco.mj_contactForce(self.M, self.D, i, f)
                    (t if y == self.TR else o)[self.FB.get(x, 0)] += f[0]
        return o, t

    def touches(self, body):
        """anything but the body itself in contact with it"""
        return any((a == body) != (b == body) for a, b in self.M.geom_bodyid[self.D.contact.geom[:self.D.ncon]])
