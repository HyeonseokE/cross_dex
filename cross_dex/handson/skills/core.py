"""Observation, arm command state and the bimanual runner (env-agnostic apart from the small adapter in Obs.read)."""
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation as R


def pose_T(p):
    p = np.asarray(p, dtype=np.float64)
    m = np.eye(4); m[:3, :3] = R.from_quat(p[[4, 5, 6, 3]]).as_matrix(); m[:3, 3] = p[:3]
    return m


def T_pose(m):
    q = R.from_matrix(m[:3, :3]).as_quat()
    return np.r_[m[:3, 3], q[3], q[:3]]


def step_towards(cur, goal, max_lin, max_rot):
    d = goal[:3, 3] - cur[:3, 3]
    n = np.linalg.norm(d)
    out = np.eye(4)
    out[:3, 3] = cur[:3, 3] + (d if n <= max_lin else d * max_lin / n)
    rc, rg = R.from_matrix(cur[:3, :3]), R.from_matrix(goal[:3, :3])
    rel = (rg * rc.inv()).as_rotvec()
    a = np.linalg.norm(rel)
    if a > max_rot:
        rel = rel * max_rot / a
    out[:3, :3] = (R.from_rotvec(rel) * rc).as_matrix()
    return out


def pose_err(a, b):
    return (float(np.linalg.norm(a[:3, 3] - b[:3, 3])),
            float(np.degrees(np.linalg.norm((R.from_matrix(a[:3, :3]) * R.from_matrix(b[:3, :3]).inv()).as_rotvec()))))


def align(a, b):
    """Minimal rotation matrix taking unit vector a onto b."""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else R.from_rotvec(np.pi * np.array([1.0, 0, 0])).as_matrix()
    return R.from_rotvec(v / np.linalg.norm(v) * math.atan2(np.linalg.norm(v), c)).as_matrix()


@dataclass
class Result:
    ok: bool
    cause: str = ''
    data: dict = field(default_factory=dict)


class Obs:
    """Per-step sim state: object poses (4x4), palm poses, fingertip positions (5x3, thumb..little), contact force per side,
    hand joint readback (hand20 order). Built by Obs.read(env, object_names)."""

    def __init__(self, step, objects, palm, tips, force, q):
        self.step, self.objects, self.palm, self.tips, self.force, self.q = step, objects, palm, tips, force, q

    @staticmethod
    def read(env, object_names, step, tip_bodies):
        objs = {n: pose_T(env._pose(n)) for n in object_names}
        palm, tips, q = {}, {}, {}
        for side in ('right', 'left'):
            robot = env._robots[side]
            st = np.asarray(robot.data.body_state_w.detach().cpu().numpy())[0, :, :7].copy()
            if getattr(env, '_isaaclab_uses_xyzw', False):
                st[:, 3:] = st[:, [6, 3, 4, 5]]
            names = list(robot.body_names)
            palm[side] = pose_T(st[names.index(f'{side}_palm_link')])
            tips[side] = np.array([st[names.index(b), :3] for b in tip_bodies[side]])
        force = {s: float(env._b320_contact_force[s]) for s in ('right', 'left')}
        return Obs(step, objs, palm, tips, force, q)


def tip_bodies(env):
    """Distal link of each finger (thumb..little) per side, from the robot body names (hand independent)."""
    out = {}
    for side in ('right', 'left'):
        names = list(env._robots[side].body_names)
        out[side] = []
        for f in range(1, 6):
            cand = sorted(n for n in names if n.startswith(f'{side}_finger{f}_link'))
            out[side].append(cand[-1])
    return out


class Arm:
    """Commanded palm pose + hand targets of one arm (the runner moves cmd toward each yielded goal with step limits;
    with feedback=True the goal is corrected by the measured tracking error: goal_cmd = goal * meas^-1 * cmd)."""

    def __init__(self, side, cfg):
        self.side, self.cfg = side, cfg
        self.cmd = None
        self.hand = np.zeros(20)


def _left_correct(goal, meas, cmd, max_corr=0.03):
    """World-frame correction: apply (goal * meas^-1) to cmd; the translation offset from goal is capped at max_corr
    (a blocked palm must not drive the command away)."""
    out = (goal @ np.linalg.inv(meas)) @ cmd
    d = out[:3, 3] - goal[:3, 3]
    n = np.linalg.norm(d)
    if n > max_corr:
        out[:3, 3] = goal[:3, 3] + d * max_corr / n
    return out


class Runner:
    """Steps a bimanual program: two arm generators (right, left) yield dicts
    {goal: 4x4 palm goal, hand: (20,), lin: m/step, rot: rad/step, feedback: bool} and receive Obs."""

    def __init__(self, env, object_names, cfg):
        self.env, self.names, self.cfg = env, object_names, cfg
        self.tips = tip_bodies(env)
        self.arms = {s: Arm(s, cfg) for s in ('right', 'left')}

    def obs(self, step):
        return Obs.read(self.env, self.names, step, self.tips)

    def start(self, programs, obs):
        self.gens = dict(programs)
        self.last = {}
        for s, arm in self.arms.items():
            arm.cmd = obs.palm[s].copy()
        for s, g in self.gens.items():
            self.last[s] = next(g)
        self.done = {s: None for s in self.gens}

    def action(self, obs, s0):
        a = np.asarray(s0, dtype=np.float64).copy()
        for s, off in (('right', 0), ('left', 26)):
            arm = self.arms[s]
            c = self.last.get(s)
            if c is not None and self.done.get(s) is None:
                goal = c['goal']
                if c.get('feedback') == 'pos':          # translation-only correction (orientation stays as asked)
                    g2 = goal.copy(); g2[:3, 3] = _left_correct(goal, obs.palm[s], arm.cmd)[:3, 3]
                    goal = g2
                elif c.get('feedback'):
                    goal = _left_correct(goal, obs.palm[s], arm.cmd)
                arm.cmd = step_towards(arm.cmd, goal, c.get('lin', self.cfg['max_lin_step']), c.get('rot', math.radians(self.cfg['max_rot_step_deg'])))
                arm.hand = np.asarray(c['hand'], float)
            pose = T_pose(arm.cmd)
            a[off:off + 3] = pose[:3]
            a[off + 3:off + 6] = R.from_quat(pose[[4, 5, 6, 3]]).as_rotvec()
            a[off + 6:off + 26] = arm.hand
        return a

    def advance(self, obs):
        for s, g in self.gens.items():
            if self.done[s] is not None:
                continue
            try:
                self.last[s] = g.send(obs)
            except StopIteration as e:
                self.done[s] = e.value if e.value is not None else Result(True)
