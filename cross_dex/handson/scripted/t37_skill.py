"""Scripted expert for HandsOn t37_scrub_bottle (PhysX, bimanual), layout-independent, imitating the Wuji1 author demos.

Author behaviour (videos + states, see scripted_collect/t37/REFERENCE.md): the left hand is laid open against the side of the
standing bottle (backstop, no lift); the right hand comes down on the brush handle near the bristle head and wraps it; the brush
is lifted, its bristle end brought to the robot-right side of the bottle and swept upward once (lower -> middle -> upper band),
then the brush is let go in the basin and both hands back off.

All targets are object-relative: left palm in the bottle cylinder frame (bottle position, world up, azimuth phi), right palm in
the brush frame, brush motion as the predicate's bristle point (r, z, azimuth) + brush long-axis direction in the bottle
cylinder frame (24 author knots). Brush motion is servoed on the measured brush pose through the grasp (palm command moved by
the world transform that takes the measured brush to its target).

Phases: reach -> place -> close -> lift -> carry -> scrub (radial advance until the PhysX brush/bottle contact, then upward
sweep) -> retract -> lower -> release_r -> release_l -> wait (until native success).
"""
import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (read-only reuse; TASK is set for this process below)
from common import jdump, pose_T, T_pose, SubstepRecorder  # noqa: E402

TASK = 't37_scrub_bottle'
PHASES = ['reach', 'grasp', 'lift', 'carry', 'scrub', 'retract', 'lower', 'release_r', 'release_l', 'wait', 'done']
BRISTLE_LOCAL = np.array([-0.088, 0.0, 0.0])

DEFAULT = dict(
    max_lin_step=0.006, max_rot_step_deg=4.0,
    servo_gain=0.5,
    reach_tol_m=0.015, reach_tol_deg=10.0,
    L_phi_deg=None,            # None: author median
    L_press_m=0.004,           # extra inward push after the first left/bottle contact
    L_advance_mps=0.03, L_min_r_m=0.09,
    pre_up_m=0.04,             # right reach target: first author grasp knot raised by this much
    grasp_time_scale=1.5,      # author grasp motion (16 knots over ~grasp_frames) played this much slower
    grasp_dz=0.0,              # world-z offset added to the author grasp palm path
    settle_steps=6,
    lift_m=0.08, lift_steps=25, min_lift_m=0.02,
    scrub_phi_offset_deg=0.0,
    scrub_r_start=None,        # None: author prescrub radius
    scrub_advance_mps=0.03, scrub_press_m=0.004, scrub_min_r=0.03,
    sweep_mps=0.07, sweep_z0=0.045, sweep_z1=0.205,
    retract_r=0.13, lower_dz=0.05,
    timeouts=dict(reach=120, place=60, carry=200, scrub_contact=90, sweep=150, retract=60, lower=120, release_r=40,
                  release_l=60, wait=120),
    squeeze_r=[0.0] * 20, squeeze_l=[0.0] * 20,
)


# ----------------------------------------------------------------------------------------------- geometry helpers
def cyl(phi):
    c, s = math.cos(phi), math.sin(phi)
    m = np.eye(4); m[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return m


def trans(p):
    m = np.eye(4); m[:3, 3] = p; return m


def rot_align(a, b):
    a = np.asarray(a, float) / np.linalg.norm(a); b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b); s = np.linalg.norm(v); c = float(np.dot(a, b))
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        perp = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0])
        return R.from_rotvec(math.pi * perp / np.linalg.norm(perp)).as_matrix()
    return R.from_rotvec(v / s * math.atan2(s, c)).as_matrix()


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


def blend(a, b, t):
    """Pose interpolation a->b, t in [0,1]."""
    out = np.eye(4)
    out[:3, 3] = (1 - t) * a[:3, 3] + t * b[:3, 3]
    rel = (R.from_matrix(b[:3, :3]) * R.from_matrix(a[:3, :3]).inv()).as_rotvec()
    out[:3, :3] = (R.from_rotvec(rel * t) * R.from_matrix(a[:3, :3])).as_matrix()
    return out


# ----------------------------------------------------------------------------------------------- author targets
def load_author(params, keyframes_path, retarget_path):
    kf = json.loads(Path(keyframes_path).read_text())['aggregate']
    rt = json.loads(Path(retarget_path).read_text())
    XR, XL = np.asarray(rt['right']['X_palm_offset']), np.asarray(rt['left']['X_palm_offset'])
    T = lambda k: np.asarray(kf[k]['T'])  # noqa: E731
    params['author'] = dict(
        L_phi=kf['L_phi']['median'],
        L_hold=(T('L_in_cyl_hold') @ XL).tolist(), L_pre=(T('L_in_cyl_pre') @ XL).tolist(),
        R_grasp=(T('R_in_brush_grasp') @ XR).tolist(), R_pre=(T('R_in_brush_pre') @ XR).tolist(),
        grasp_path=[(np.asarray(m) @ XR).tolist() for m in kf['grasp_palm_in_brush0']['T']],
        grasp_frames=kf['grasp_frames'],
        scrub_phi=kf['scrub_phi']['median'], scrub_rz=kf['scrub_bristle_rz'], scrub_axis=kf['scrub_axis_cyl'],
        prescrub_rz=kf['prescrub_bristle_rz'], prescrub_axis=kf['prescrub_axis_cyl'], prescrub_dphi=kf['prescrub_dphi'],
    )
    q = {k: np.asarray(v['q']) for s in ('right', 'left') for k, v in rt[s]['keyframes'].items()}
    params['hand'] = dict(qR_pre=q['qR_pre'].tolist(), qR_grasp=q['qR_grasp'].tolist(),
                          qR_hold=(q['qR_hold'] + np.asarray(params['squeeze_r'])).tolist(),
                          qL_pre=q['qL_pre'].tolist(), qL_hold=(q['qL_hold'] + np.asarray(params['squeeze_l'])).tolist(),
                          open=[0.0] * 20,
                          grasp_q=[rt['right']['keyframes'][f'grasp_q{i:02d}']['q'] for i in range(len(kf['grasp_q']))])
    params['predicate_tip_offsets'] = {s: rt[s]['predicate_tip_offsets'] for s in ('right', 'left')}
    params['author_source'] = dict(keyframes=str(keyframes_path), retarget=str(retarget_path),
                                   n=json.loads(Path(keyframes_path).read_text())['n'])
    return params


# ----------------------------------------------------------------------------------------------- env
def install_predicate_tips(hand, offsets):
    """Per-hand fingertip points for the hs005 predicate: one implementation in t37_predicate.install."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import t37_predicate
    return t37_predicate.install(hand, offsets)


def pin_gpu_kit(env_cls):
    """common.pin_gpu with a separate Kit (Vulkan) index: CROSSHAND_KIT_GPU (defaults to CROSSHAND_GPU). On servers whose
    Vulkan order differs from CUDA order (p1: physical GPU3 = Vulkan 0) the renderer must get the Vulkan index."""
    from isaaclab.app import AppLauncher
    gpu = os.environ.get('CROSSHAND_GPU')
    if gpu is None or os.environ.get('CROSSHAND_DEVICE') == 'cpu':
        return _orig_pin_gpu(env_cls)
    kit = int(os.environ.get('CROSSHAND_KIT_GPU', gpu))
    orig = AppLauncher._create_app

    def create_app(app, *a, **k):
        app._sim_app_config['active_gpu'] = kit
        app._sim_app_config['physics_gpu'] = 0
        app._sim_app_config['multi_gpu'] = False
        return orig(app, *a, **k)
    AppLauncher._create_app = create_app


_orig_pin_gpu = common.pin_gpu


def build(hand, construction_seed, cameras):
    """common.build_env with this task; its scene cache / trace files go to a shared per-hand build dir (not the run dir)."""
    common.TASK = TASK
    common.pin_gpu = pin_gpu_kit
    ws = Path(os.environ.get('WORKSPACE', '/workspace'))
    bdir = ws / '.cache' / 'crosshand_t37_build' / f'{hand}_{construction_seed}_{int(cameras)}'
    bdir.mkdir(parents=True, exist_ok=True)
    env, wrapped, contract = common.build_env(hand, bdir, construction_seed=construction_seed, cameras=cameras)
    return env, wrapped, contract


def tip_debug(env):
    """Predicate fingertips vs the hand's own link origins (palm frame), to check the wrapped offsets in the live sim."""
    out = {}
    for side in ('right', 'left'):
        P = palm_T(env, side); inv = np.linalg.inv(P)
        tips = env._wuji_fingertip_positions(side)
        for f in range(1, 6):
            l3 = common.body_world(env, side, f'{side}_finger{f}_link3'); l4 = common.body_world(env, side, f'{side}_finger{f}_link4')
            t = tips.get(f'{side}_finger{f}_tip')
            loc = lambda w: (inv @ np.r_[np.asarray(w)[:3], 1.0])[:3].round(4).tolist()  # noqa: E731
            out[f'{side}{f}'] = dict(link3=loc(l3), link4=loc(l4), tip=None if t is None else loc(t),
                                     tip_minus_link4_mm=None if t is None else float(np.linalg.norm(np.asarray(t) - l4[:3]) * 1000),
                                     tip_minus_link3_mm=None if t is None else float(np.linalg.norm(np.asarray(t) - l3[:3]) * 1000),
                                     link4_minus_link3_mm=float(np.linalg.norm(l4[:3] - l3[:3]) * 1000))
    return out


def body_T(env, name):
    m = env._current_body_matrix(name)
    return None if m is None else np.asarray(m, dtype=np.float64).reshape(4, 4).copy()


def palm_T(env, side):
    return pose_T(common.body_world(env, side, f'{side}_palm_link'))


def bottle_frame(Bm):
    """Bottle position + world axes (the bottle is a yaw-symmetric cylinder)."""
    return trans(Bm[:3, 3])


# ----------------------------------------------------------------------------------------------- skill
class Skill:
    def __init__(self, env, p):
        self.env, self.p = env, p
        a = p['author']
        self.a = a
        self.phase, self.t_phase = 'reach', 0
        self.events = []
        self.cmd = {}
        self.hand = {'right': np.zeros(20), 'left': np.zeros(20)}
        self.L_phi = math.radians(p['L_phi_deg']) if p['L_phi_deg'] is not None else a['L_phi']
        self.L_extra = 0.0          # inward advance of the left palm (m)
        self.L_contact_extra = None
        self.r_off = None           # scrub radial target of the bristle point
        self.r_contact = None
        self.z = None
        self.flags = {}

    def set_phase(self, name, step):
        self.events.append((step, self.phase, name))
        self.phase, self.t_phase = name, -1   # incremented to 0 at the end of this act()

    # -- targets
    def left_target(self, Bf, key):
        T = np.asarray(self.a[key])
        m = Bf @ cyl(self.L_phi) @ T
        if key == 'L_hold':
            m[:3, 3] += -cyl(self.L_phi)[:3, 0] * self.L_extra
        return m

    def brush_target(self, Bf, Brm, phi, r, z, axis_cyl):
        """World brush pose with the bristle point at (phi, r, z) in the bottle frame and the long axis along axis_cyl,
        keeping the current roll (minimal rotation of the measured brush axis)."""
        C = Bf @ cyl(phi)
        p = (C @ np.r_[r, 0.0, z, 1.0])[:3]
        a_w = C[:3, :3] @ np.asarray(axis_cyl, float)
        Rd = rot_align(Brm[:3, 0], a_w) @ Brm[:3, :3]
        out = np.eye(4); out[:3, :3] = Rd; out[:3, 3] = p - Rd @ BRISTLE_LOCAL
        return out

    def knot(self, z):
        """Author scrub knot interpolated by bristle height."""
        zs = np.array([k[1] for k in self.a['scrub_rz']])
        zs = np.maximum.accumulate(zs)
        i = int(np.clip(np.searchsorted(zs, z), 1, len(zs) - 1))
        t = float(np.clip((z - zs[i - 1]) / max(zs[i] - zs[i - 1], 1e-6), 0, 1))
        ax = (1 - t) * np.asarray(self.a['scrub_axis'][i - 1]) + t * np.asarray(self.a['scrub_axis'][i])
        phi = (1 - t) * self.a['scrub_phi'][i - 1] + t * self.a['scrub_phi'][i]
        r = (1 - t) * self.a['scrub_rz'][i - 1][0] + t * self.a['scrub_rz'][i][0]
        return phi + math.radians(self.p['scrub_phi_offset_deg']), r, ax / np.linalg.norm(ax)

    def servo_brush(self, Brm, Bd):
        """Move the right palm command by the world transform taking the measured brush to Bd (gain, rate-limited)."""
        D = Bd @ np.linalg.inv(Brm)
        Dp = blend(np.eye(4), D, self.p['servo_gain'])
        return Dp @ self.cmd['right']

    def act(self, step, s0, m):
        p, env, a = self.p, self.env, self.a
        Bm, Brm = body_T(env, 'hs005_bottle'), body_T(env, 'hs005_brush')
        Bf = bottle_frame(Bm)
        palms = {s: palm_T(env, s) for s in ('right', 'left')}
        for s in palms:
            self.cmd.setdefault(s, palms[s].copy())
        H = {k: np.asarray(v, float) for k, v in p['hand'].items()}
        maxl, maxr = p['max_lin_step'], math.radians(p['max_rot_step_deg'])
        to = p['timeouts']
        goal = {s: self.cmd[s] for s in palms}
        ph = self.phase
        lf = float(m.get('hs005_left_contact_force', 0.0))
        sf = float(m.get('hs005_scrub_contact_force', 0.0))
        # ---- left arm: reach -> hold (with inward advance until contact) for every phase up to release_l
        if ph in ('reach',):
            goal['left'] = self.left_target(Bf, 'L_pre')
            self.hand['left'] = H['qL_pre']
        elif ph != 'release_l' and ph != 'wait' and ph != 'done':
            goal['left'] = self.left_target(Bf, 'L_hold')
            self.hand['left'] = H['qL_hold']
            if pose_err(palms['left'], goal['left'])[0] < 0.02:
                if self.L_contact_extra is None:
                    if lf > 1e-6:
                        self.L_contact_extra = self.L_extra
                    elif self.L_extra < (self._L_r0() - p['L_min_r_m']):
                        self.L_extra += p['L_advance_mps'] / 30.0
                else:
                    self.L_extra = self.L_contact_extra + p['L_press_m']
        # ---- right arm / phase machine
        if ph == 'reach':
            if not hasattr(self, 'Br0'):
                self.Br0 = Brm.copy()
            pre = trans([0, 0, p['grasp_dz'] + p['pre_up_m']]) @ self.Br0 @ np.asarray(a['grasp_path'][0])
            goal['right'] = pre
            self.hand['right'] = np.asarray(H['grasp_q'][0])
            eR, eL = pose_err(palms['right'], pre), pose_err(palms['left'], goal['left'])
            if (eR[0] < p['reach_tol_m'] and eR[1] < p['reach_tol_deg'] and eL[0] < 2 * p['reach_tol_m']) or self.t_phase >= to['reach']:
                self.set_phase('grasp', step)
        elif ph == 'grasp':
            # author grasp motion replayed in the initial brush frame (palm path + hand joints), time-scaled
            n_k = len(a['grasp_path'])
            dur = max(int(a['grasp_frames'] * p['grasp_time_scale']), n_k)
            u = min(self.t_phase / dur, 1.0) * (n_k - 1)
            i = min(int(u), n_k - 2); t = u - i
            P = blend(np.asarray(a['grasp_path'][i]), np.asarray(a['grasp_path'][i + 1]), t)
            goal['right'] = trans([0, 0, p['grasp_dz']]) @ self.Br0 @ P
            self.hand['right'] = (1 - t) * np.asarray(H['grasp_q'][i]) + t * np.asarray(H['grasp_q'][i + 1]) \
                + np.asarray(p['squeeze_r']) * (u / (n_k - 1))
            if self.t_phase >= dur + p['settle_steps']:
                self.set_phase('lift', step)
        elif ph == 'lift':
            if not hasattr(self, '_lift0'):
                self._lift0 = self.cmd['right'].copy()
                self._brush_z0 = self.Br0[2, 3]
            k = min(1.0, (self.t_phase + 1) / p['lift_steps'])
            goal['right'] = trans([0, 0, p['lift_m'] * k]) @ self._lift0
            self.hand['right'] = np.asarray(H['grasp_q'][-1]) + np.asarray(p['squeeze_r'])
            if self.t_phase >= p['lift_steps'] + 5:
                self.flags['brush_lift_m'] = float(Brm[2, 3] - self._brush_z0)
                if Brm[2, 3] - self._brush_z0 < p['min_lift_m']:
                    self.flags['grasp_failed'] = True
                    self.set_phase('done', step)
                elif p.get('stop_after_lift'):
                    self.flags['lift_ok'] = True
                    self.set_phase('done', step)
                else:
                    self.set_phase('carry', step)
        if ph in ('carry', 'scrub', 'retract'):
            rf = float(m.get('hs005_right_contact_force', 0.0))
            self._norf = 0 if rf > 1e-6 else getattr(self, '_norf', 0) + 1
            if self._norf > 20 and Brm[2, 3] - self.Br0[2, 3] < 0.01:
                self.flags['brush_dropped'] = ph
                self.set_phase('done', step)
                ph = 'done'
        if ph == 'carry':
            phi0 = a['scrub_phi'][0] + math.radians(p['scrub_phi_offset_deg']) + a['prescrub_dphi']
            r0 = p['scrub_r_start'] or a['prescrub_rz'][0]
            Bd = self.brush_target(Bf, Brm, phi0, r0, max(a['prescrub_rz'][1], p['sweep_z0']), a['prescrub_axis'])
            # keep the brush above the bottle-side approach height while far away (avoid the basin rim)
            goal['right'] = self.servo_brush(Brm, Bd)
            e = pose_err(Brm, Bd)
            if (e[0] < 0.012 and e[1] < 12) or self.t_phase >= to['carry']:
                self.r_off = r0
                self.z = p['sweep_z0']
                self.set_phase('scrub', step)
        elif ph == 'scrub':
            if self.r_contact is None:
                if sf > 1e-6:
                    self.r_contact = self.r_off
                    self.flags['contact_step'] = step
                else:
                    self.r_off = max(self.r_off - p['scrub_advance_mps'] / 30.0, p['scrub_min_r'])
                    if self.t_phase >= to['scrub_contact']:
                        self.r_contact = self.r_off
                        self.flags['contact_timeout'] = True
            else:
                self.z = min(self.z + p['sweep_mps'] / 30.0, p['sweep_z1'])
                if sf <= 1e-6:      # lost contact: push in a bit more
                    self.r_contact = max(self.r_contact - 0.0005, p['scrub_min_r'])
            phi, r_auth, ax = self.knot(self.z)
            r = self.r_off if self.r_contact is None else self.r_contact - p['scrub_press_m']
            Bd = self.brush_target(Bf, Brm, phi, r, self.z, ax)
            goal['right'] = self.servo_brush(Brm, Bd)
            if (self.r_contact is not None and self.z >= p['sweep_z1'] and int(m.get('hs005_order_progress', 0)) >= 3) \
                    or self.t_phase >= to['scrub_contact'] + to['sweep']:
                self.phi_end, self.ax_end = phi, ax
                self.set_phase('retract', step)
        elif ph == 'retract':
            Bd = self.brush_target(Bf, Brm, self.phi_end, p['retract_r'], p['sweep_z1'] + 0.01, self.ax_end)
            goal['right'] = self.servo_brush(Brm, Bd)
            if pose_err(Brm, Bd)[0] < 0.015 or self.t_phase >= to['retract']:
                self.set_phase('lower', step)
        elif ph == 'lower':
            # brush back over its reset spot, lying flat (author: let go into the basin)
            r0 = self.reset_brush
            Bd = trans([0, 0, p['lower_dz']]) @ r0
            Bd[:3, :3] = rot_align(Brm[:3, 0], r0[:3, 0]) @ Brm[:3, :3]
            goal['right'] = self.servo_brush(Brm, Bd)
            if pose_err(Brm, Bd)[0] < 0.02 or self.t_phase >= to['lower']:
                self.set_phase('release_r', step)
        elif ph == 'release_r':
            self.hand['right'] = H['open']
            if self.t_phase > 8:
                goal['right'] = trans([0, 0, 0.12]) @ self.cmd['right']
            if self.t_phase >= to['release_r']:
                self.set_phase('release_l', step)
        elif ph == 'release_l':
            self.hand['left'] = H['open']
            if self.t_phase > 8:
                out = cyl(self.L_phi)[:3, 0] * 0.10 + np.array([0.0, 0.0, 0.06])
                goal['left'] = trans(out) @ self.cmd['left'] if self.t_phase < 30 else self.cmd['left']
            if self.t_phase >= to['release_l']:
                self.set_phase('wait', step)
        elif ph == 'wait':
            if self.t_phase >= to['wait']:
                self.set_phase('done', step)
        for s in ('right', 'left'):
            self.cmd[s] = step_towards(self.cmd[s], goal[s], maxl, maxr)
        self.t_phase += 1
        act = np.asarray(s0, dtype=np.float64).copy()
        for i, s in enumerate(('right', 'left')):
            pose = T_pose(self.cmd[s])
            act[26 * i:26 * i + 3] = pose[:3]
            act[26 * i + 3:26 * i + 6] = R.from_quat(pose[[4, 5, 6, 3]]).as_rotvec()
            act[26 * i + 6:26 * i + 26] = self.hand[s]
        return act

    def _L_r0(self):
        return float(np.hypot(*np.asarray(self.a['L_hold'])[:2, 3]))

    def cmd_at_lift(self):
        if not hasattr(self, '_lift0'):
            self._lift0 = self.cmd['right'].copy()
        return self._lift0


# ----------------------------------------------------------------------------------------------- episode
EVENT_PNGS = ('left_grasp', 'right_grasp', 'lift', 'scrub_low', 'scrub_mid', 'scrub_high', 'release', 'end')


def run_episode(env, wrapped, contract, seed, params, ep_dir, max_steps, png=False, job=None, full=True, video=0):
    from handson.eef52 import EEF52Control, live_state
    ep_dir.mkdir(parents=True, exist_ok=True)
    common.reset_episode(env, wrapped, contract, seed, ep_dir)
    trace = env._physx_ground_truth_trace
    if full:
        snap0 = {k: np.asarray(v).copy() for k, v in trace.snapshot().items()}
        np.savez_compressed(ep_dir / 't0_state.npz', **snap0)
    s0 = np.asarray(live_state(env)[0], dtype=np.float64)
    bottle0, brush0 = body_T(env, 'hs005_bottle'), body_T(env, 'hs005_brush')
    skill = Skill(env, params)
    skill.reset_brush = brush0.copy()
    ctl = EEF52Control(env)
    rec = SubstepRecorder(env) if full else None
    cols = {k: [] for k in ('action', 'q', 'qd', 'bottle', 'brush', 'palm_r', 'palm_l', 'phase', 'left_f', 'right_f',
                            'scrub_f', 'band', 'progress', 'path', 'safe_grasp', 'stage', 'bottle_disp', 'bottle_up',
                            'bristle_z', 'bristle_rerr', 'order_violation')}
    if full:
        cols.update(sub_target=[], sub_q=[], sub_qd=[])
    first_success, info, failure = None, {}, None
    if (png or video) and job is not None:
        from handson.evaluation.cameras import render_probe
        from handson.evaluation.native import capture
    shots = {}

    def shoot(name, k):
        if png and job is not None and name not in shots:
            shots[name] = k
            render_probe(env, job, ep_dir, k, seed, name, capture)

    vlog = []

    def vframe(k):
        # comparison video: all three views rendered, only main is used; phase name logged per frame
        if video and job is not None:
            (ep_dir / 'video').mkdir(parents=True, exist_ok=True)
            render_probe(env, job, ep_dir / 'video', k, seed, 'vid', capture)
            vlog.append([k, skill.phase])

    m = env._hs005_metrics()
    if png:
        jdump(ep_dir / 'tip_debug_t0.json', tip_debug(env))
    vframe(0)
    k = -1
    err = None
    for k in range(max_steps):
        try:
            a = skill.act(k, s0, m)
            _, _, term, trunc, info = ctl.step(a)
        except Exception as exc:
            err = f'error: {exc!r}'
            print(traceback.format_exc(), flush=True)
            break
        m = env._hs005_metrics()
        robot_r, robot_l = env._robots['right'], env._robots['left']
        if full:
            sub = rec.pop()
            cols['sub_target'].append(sub['physx_robot_joint_target'].astype(np.float32))
            cols['sub_q'].append(sub['physx_robot_joint_position'].astype(np.float32))
            cols['sub_qd'].append(sub['physx_robot_joint_velocity'].astype(np.float32))
        cols['action'].append(a.astype(np.float32))
        cols['q'].append(np.concatenate([np.asarray(robot_r.data.joint_pos.detach().cpu().numpy())[0],
                                         np.asarray(robot_l.data.joint_pos.detach().cpu().numpy())[0]]).astype(np.float32))
        cols['qd'].append(np.concatenate([np.asarray(robot_r.data.joint_vel.detach().cpu().numpy())[0],
                                          np.asarray(robot_l.data.joint_vel.detach().cpu().numpy())[0]]).astype(np.float32))
        Bm, Brm = body_T(env, 'hs005_bottle'), body_T(env, 'hs005_brush')
        cols['bottle'].append(T_pose(Bm).astype(np.float32)); cols['brush'].append(T_pose(Brm).astype(np.float32))
        cols['palm_r'].append(common.body_world(env, 'right', 'right_palm_link').astype(np.float32))
        cols['palm_l'].append(common.body_world(env, 'left', 'left_palm_link').astype(np.float32))
        cols['phase'].append(PHASES.index(skill.phase))
        cols['left_f'].append(m['hs005_left_contact_force']); cols['right_f'].append(m['hs005_right_contact_force'])
        cols['scrub_f'].append(m['hs005_scrub_contact_force']); cols['band'].append(m['hs005_current_band'])
        cols['progress'].append(m['hs005_order_progress']); cols['path'].append(m['hs005_path_length'])
        cols['safe_grasp'].append(m['hs005_right_safe_grasp_seen']); cols['stage'].append(m['hs005_stage_index'])
        cols['bottle_disp'].append(m['hs005_bottle_displacement']); cols['bottle_up'].append(m['hs005_bottle_up_alignment'])
        cols['bristle_z'].append(m['hs005_bristle_local_z']); cols['bristle_rerr'].append(m['hs005_bristle_radial_error'])
        cols['order_violation'].append(m['hs005_order_violation'])
        # event PNGs (same event names as the author reference frames)
        if png:
            if skill.phase == 'grasp' and skill.t_phase == 1:
                shoot('left_grasp', k + 1)
            if skill.phase == 'lift' and skill.t_phase == 1:
                shoot('right_grasp', k + 1)
            if skill.phase == 'carry' and skill.t_phase == 1:
                shoot('lift', k + 1)
            for b, name in enumerate(('scrub_low', 'scrub_mid', 'scrub_high')):
                if m['hs005_order_progress'] > b:
                    shoot(name, k + 1)
            if skill.phase == 'release_r' and skill.t_phase == 10:
                shoot('release', k + 1)
        if video and (k + 1) % video == 0:
            vframe(k + 1)
        if skill.events and skill.events[-1][0] == k and os.environ.get('T37_VERBOSE'):
            print('T37 PHASE', k, skill.events[-1][2], flush=True)
        if info.get('succeed', False) and first_success is None:
            first_success = k + 1
            break
        if info.get('failed', False) or trunc or skill.phase == 'done':
            failure = info.get('terminal_reason') or ('skill_timeout' if skill.phase == 'done' else 'truncated')
            break
    if rec is not None:
        rec.close()
    if png:
        shoot('end', k + 1)
    if video:
        if not vlog or vlog[-1][0] != k + 1:
            vframe(k + 1)
        jdump(ep_dir / 'video' / 'frames.json', dict(stride=video, frames=vlog))
    arr = {key: np.asarray(v) for key, v in cols.items()}
    success = first_success is not None
    fm = dict(m)
    summary = dict(
        seed=int(seed), success=success, first_success_step=first_success, steps=k + 1,
        failure=None if success else (err or failure or 'skill_timeout'), last_phase=skill.phase, phase_events=skill.events,
        stage=int(fm['hs005_stage_index']), left_contact_seen=fm['hs005_left_contact_seen'],
        right_contact_seen=fm['hs005_right_contact_seen'], safe_grasp_seen=fm['hs005_right_safe_grasp_seen'],
        grasp_tip_count=fm['hs005_right_grasp_tip_count'], grasp_surface_error=fm['hs005_right_grasp_surface_error'],
        coverage=list(fm['hs005_coverage_mask']), order_progress=fm['hs005_order_progress'],
        order_violation=fm['hs005_order_violation'], path_length=fm['hs005_path_length'],
        release_seen=fm['hs005_release_seen'], left_clear=fm['hs005_left_clear'], right_clear=fm['hs005_right_clear'],
        bottle_disp_final=fm['hs005_bottle_displacement'], bottle_up_final=fm['hs005_bottle_up_alignment'],
        bottle_disp_max=float(np.max(arr['bottle_disp'])) if len(arr['bottle_disp']) else None,
        any_scrub_contact=bool((arr['scrub_f'] > 1e-6).any()) if len(arr['scrub_f']) else False,
        any_left_contact=bool((arr['left_f'] > 1e-6).any()) if len(arr['left_f']) else False,
        flags=skill.flags, L_extra=skill.L_extra, r_contact=skill.r_contact, shots=shots,
        bottle0=T_pose(bottle0).tolist(), brush0=T_pose(brush0).tolist())
    summary['diagnosis'] = diagnose(summary)
    np.savez_compressed(ep_dir / 'rollout.npz', seed=seed, success=success,
                        first_success_step=-1 if first_success is None else first_success, s0=s0,
                        phase_names=np.array(PHASES), params=json.dumps(params), **arr)
    jdump(ep_dir / 'summary.json', summary)
    return summary


def diagnose(s):
    """First unmet stage of the official predicate."""
    if s['success']:
        return 'success'
    if s.get('flags', {}).get('grasp_failed'):
        return 'grasp_failed'
    if s.get('flags', {}).get('brush_dropped'):
        return 'brush_dropped_' + s['flags']['brush_dropped']
    if not s['any_left_contact']:
        return 'left_no_contact'
    if not s['right_contact_seen']:
        return 'right_no_brush_contact'
    if not s['safe_grasp_seen']:
        return 'no_safe_grasp'
    if not s['any_scrub_contact']:
        return 'no_brush_bottle_contact'
    if s['order_violation']:
        return 'order_violation'
    if s['order_progress'] < 3:
        return f'bands_{s["order_progress"]}of3'
    if s['path_length'] <= 0.08:
        return 'short_path'
    if not s['release_seen']:
        return 'not_released'
    if s['bottle_disp_final'] > 0.025 or s['bottle_up_final'] < math.cos(math.radians(15)):
        return 'bottle_moved'
    return 'not_stable'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--layouts', required=True, help='author_keyframes.json (episodes with construction/reset seeds)')
    ap.add_argument('--range', default='0:50')
    ap.add_argument('--params', default=None)
    ap.add_argument('--author', required=True)
    ap.add_argument('--retarget', required=True, help='t37_retarget_{hand}.json')
    ap.add_argument('--max-steps', type=int, default=1300)
    ap.add_argument('--png', type=int, default=0)
    ap.add_argument('--full', type=int, default=0, help='record per-substep drive targets / joints and t0 snapshot')
    ap.add_argument('--construction-seed', type=int, default=None)
    ap.add_argument('--episode-timeout', type=float, default=900)
    ap.add_argument('--stop-after-success', type=int, default=0, help='stop after this many successes (collection)')
    ap.add_argument('--variants', default=None, help='JSON list of {name, params}: one iteration folder each (next to --out)')
    ap.add_argument('--iter-start', type=int, default=1)
    ap.add_argument('--video', type=int, default=0, help='render main view every N steps for the comparison video (episode 0 only)')
    a = ap.parse_args()
    params = json.loads(json.dumps(DEFAULT))
    if a.params:
        over = json.loads(Path(a.params).read_text())
        params.update(over.get('common', {}))
        params.update(over.get(a.hand, {}))
    load_author(params, a.author, a.retarget.format(hand=a.hand))
    rows = json.loads(Path(a.layouts).read_text())['episodes']
    s, e = (int(x) for x in a.range.split(':'))
    rows = rows[s:e]
    cseed = a.construction_seed if a.construction_seed is not None else rows[0]['construction_seed']
    # variants: one iteration folder per (variant, layout row) -- single-layout skill polishing
    if a.variants:
        variants = json.loads(Path(a.variants).read_text())
    else:
        variants = [dict(name='base', params={})]
    stamp = time.strftime('%Y%m%d-%H%M')
    a.out.mkdir(parents=True, exist_ok=True)
    env, wrapped, contract = build(a.hand, cseed, cameras=a.png > 0 or a.video > 0)
    tips = install_predicate_tips(a.hand, params['predicate_tip_offsets'])
    print('T37 PREDICATE TIPS', a.hand, json.dumps(tips), flush=True)
    job = dict(task=TASK, paper_variant=None)
    import shutil
    import signal

    def on_alarm(sig, frm):
        raise TimeoutError('episode timeout')
    signal.signal(signal.SIGALRM, on_alarm)
    ok, n = 0, 0
    try:
        for vi, var in enumerate(variants):
            vp = json.loads(json.dumps(params))
            vp.update(var.get('params', {}))
            vp['construction_seed'] = cseed
            vp['variant'] = var.get('name', str(vi))
            if a.variants:
                out = a.out.parent / f'iter{a.iter_start + vi:02d}_{stamp}_{a.hand}'
            else:
                out = a.out
            out.mkdir(parents=True, exist_ok=True)
            jdump(out / 'params.json', vp)
            for i, row in enumerate(rows):
                seed = row['reset_seed']
                t = time.monotonic()
                signal.alarm(int(a.episode_timeout))
                try:
                    r = run_episode(env, wrapped, contract, seed, vp, out / f'ep{i:03d}_s{seed}', a.max_steps,
                                    png=i < a.png, job=job, full=bool(a.full), video=a.video if i == 0 else 0)
                except Exception as exc:
                    r = dict(seed=seed, success=False, failure=f'error: {exc!r}', diagnosis='error', traceback=traceback.format_exc())
                    print(r['traceback'], flush=True)
                finally:
                    signal.alarm(0)
                r['wall_s'] = time.monotonic() - t
                r['author_episode'] = row['episode']
                r['variant'] = vp['variant']
                ok += bool(r['success']); n += 1
                with open(out / 'results.jsonl', 'a') as fh:
                    fh.write(json.dumps({k: v for k, v in r.items() if k != 'traceback'}, default=str) + '\n')
                # dashboard comparison frames: <event>_main.png at the run-folder root (same names as reference/ref_<event>_main.png)
                for ev, kk in (r.get('shots') or {}).items():
                    src = out / f'ep{i:03d}_s{seed}' / f'{ev}_{kk:03d}_main.png'
                    if i == 0 and src.exists():
                        shutil.copy(src, out / f'{ev}_main.png')
                print('T37 EP', vp['variant'], i, json.dumps({k: r.get(k) for k in ('seed', 'success', 'first_success_step', 'diagnosis',
                      'last_phase', 'stage', 'order_progress', 'path_length', 'bottle_disp_max', 'safe_grasp_seen', 'flags', 'wall_s')},
                      default=str), flush=True)
                if a.stop_after_success and ok >= a.stop_after_success:
                    break
        print(f'T37 DONE {a.hand} {ok}/{n}', flush=True)
    finally:
        wrapped.close()


if __name__ == '__main__':
    main()
