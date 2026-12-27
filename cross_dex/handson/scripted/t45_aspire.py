"""ASPIRE-style closed-loop program for HandsOn t45_stir_pot (PhysX, bimanual), built from cross_dex.handson/skills.

Program (VERSION below; history in <t45>/aspire/VERSIONS.md):
  left : brace the pot (open hand against the near-left wall, Wuji1 style) -> hold with force regulation.
  right: palm-down power grasp across the spoon (Wuji1 style) -> lift with slip check (retry with shifted grasp on
         failure) -> turn upright (bowl down) -> over the pot -> lower -> stir circles (closed loop on the measured head).
Grasp style and hand shapes are hints from the Wuji1 author demos (author_t45.json + retarget_t45_<hand>.json), not a
trajectory to copy. Usage: run.sh t45_aspire.py --hand wuji2 --out <dir> --seeds a,b,c --author .. --retarget ..
"""
import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
from common import reset_episode, jdump, SubstepRecorder  # noqa: E402
from t45_common import build_env  # noqa: E402
from cross_dex.handson.skills.core import Runner, Result, align  # noqa: E402
from cross_dex.handson.skills import manip as S  # noqa: E402
from cross_dex.handson.skills.grasp import pinch_grasp, power_grasp_press, follow_object_path, overhang_fist_grasp, rod_fist_palm
from cross_dex.handson.skills import articulated as AR  # noqa: E402
from cross_dex.handson.skills.assist import push_object, finger_down_orientation, tip_push, paddle_orientation, palm_for_tip  # noqa: E402

VERSION = 'f1'
HEAD_LOCAL = np.array([0.0, 0.0, -0.10])
OBJECTS = ('dutch_oven', 'spoon')

DEFAULT = dict(
    max_lin_step=0.008, max_rot_step_deg=5.0,
    # left (support)
    left_dz=0.0, left_touch_jump=0.0, left_approach_up=0.0, left_soft_step=0.0, left_hold_fmin=0.15, left_hold_step=0.0005, left_hold_max=0.01, left_out_m=0.05, left_push_m=0.006, left_force_min=0.3, left_pre_frac=0.6,
    # right grasp
    pre_clear_m=0.06, close_steps=15, settle_steps=10, grasp_force_min=0.3,
    squeeze_R=[0.15, 0.1, 0.25, 0.25] * 5,
    lift_dz=0.05, lift_follow=0.6,
    grasp_retries=[[0.0, 0.0, -0.06], [0.0, 0.0, -0.045], [0.0, 0.0, -0.075]],   # v2: squeeze centre (spoon frame) per attempt
    tip_clear=0.008, hover_m=0.04, upright_rot_deg=2.0, upright_timeout=200, upright_accept_deg=0.0, carry_accept_m=0.0, over_free_rot=0, upright_spin=0, stir_fixed_center=0, stir_yield_force=None, stir_yield_pot=0.0, upright_spin_max=90.0, drop_tol_m=0.03, drop_force=None,
    grasp_mode='power',                                   # v4: 'power' = author palm pose + press + close; 'pinch' = v2/v3
    power_retries=[[0.0, 0.0, 0.0], [0.0, -0.003, 0.015], [0.0, -0.003, -0.015]],   # spoon-frame palm offsets per attempt
    press_max=0.025, drop_m=0.005, squeeze_extra=0.15, lift_steps=40,
    # carry / stir
    up_clear_m=0.10, over_clear_m=0.10, stir_radius_m=0.037, stir_dz_m=0.06, stir_deg_per_step=3.0, stir_total_deg=900.0,
    stir_dir=-1.0,
    # v5 'author' grasp: this episode's author palm path in the spoon frame (frames lift-path_pre .. lift+path_post) +
    # per-hand palm offset (palm frame) and hand20 bias/scale (variant), ramped in over ramp_steps
    # v6 'edge': assist = push the spoon (one fingertip) so its handle points to the nearest table edge and overhangs it,
    # then the Wuji1-style palm-down fist grasp on the overhanging handle (fingers curl under it)
    edge_side='front', edge_head=180.0, edge_front_x=0.57, edge_overhang_front=0.06, edge_fist='author', edge_need_wrap=0, edge_wrap_ok=0, edge_lift_follow=0.6, edge_y=0.64, edge_shift_x=0.10, edge_kh_side=-0.15, edge_retreat=0.12, edge_tip_h=0.018, edge_tilt=55.0, edge_kh=0.12, edge_kh_clip=0.02, edge_slide_hw=0.0, edge_lead=0.008, edge_push_step=0.003, edge_min_overhang=0.0, edge_slide_mode='push', edge_slide_heading='author', edge_slide_fallback='', paddle_shape=[0.0] * 20, paddle_tilt=75.0, edge_drag_pt=0.0, edge_drag_f=3.0, edge_drag_dist=0.35, edge_drag_step=0.003, edge_drag_retries=2, edge_slide_max_steps=600, edge_slide_reapproach=3, edge_stall_exit=0, edge_stall_steps=40, over_obj_lin=0.008, lower_obj_lin=0.004, lower_block_accept=0.0, stage_xy=None, wait_scale=1.0, edge_rot_step=0.003, grasp_move_guard=0.0, grasp_need_above=0, grasp_reach_rot=0, slide_shape=None, stop_after='', edge_push_z=-0.11, edge_push_finger=1, edge_spin_stop=0.0, edge_respin=0, follow_rtref='', pd_dir='', pd_round=0, pd_py='/workspace/envs/dexverse/opfa/bin/python', follow_slow=2.0, follow_slow_app=1.5, follow_rise_m=0.005, follow_pre_m=0.03, follow_lift_frames=40, follow_lift_dz=0.03, follow_lift_ok=0.03, follow_lin=0.02, follow_rot_deg=8.0, follow_off=[0.0, 0.0, 0.0], follow_grip=[0.0] * 20, follow_fingers='author', left_guard=0, left_guard_zl=-0.03, left_guard_lat=0.02, left_guard_h=0.012, left_guard_tilt=70.0, left_guard_release=0.5, left_guard_pot_m=0.015, left_guard_rarm_m=0.02, left_guard_wait=250, left_guard_rot=[0.047, -0.799, 2.697], left_guard_clear_z=0.08, follow_gate=0, follow_gate_tol_deg=10.0, follow_gate_tol_m=0.02, follow_gate_rate=0.03, follow_gate_max=0.6, follow_gate_dir=[0.2, 0.0, 0.2, 0.2] + [0.5, 0.0, 0.5, 0.5] * 4, stage_min_m=0.08, stage_dz=0.03, lower_retries=0, lower_retry_deg=90.0, lower_retry_fixrot=0, edge_align_com_m=0.0, edge_align_dist=0.08, edge_align_stop=4.0, edge_align_deg=0.0, edge_overhang=0.09, edge_grasp_z=0.075, edge_press_max=0.01, edge_wrap_max=0.045, edge_perp=0, edge_frac=0.45, edge_height=0.045, edge_lift_dz=0.10, edge_pre_squeeze=0.25, edge_grasp_dy=0.0,
    point_shape=[0.4, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 1.4, 0.0, 1.2, 1.0, 1.4, 0.0, 1.2, 1.0, 1.4, 0.0, 1.2, 1.0],
    path_pre=35, path_post=5, ramp_steps=15, path_anchor='live',
    variant=dict(dx=0.0, dy=0.0, dz=0.0, rx=0.0, ry=0.0, rz=0.0, f1=0.0, f2=0.0, f3=0.0, f4=0.0, t1=0.0, t2=0.0, t3=0.0, t4=0.0, scale=1.0),
)


FOLLOW_REFS = []     # kinematic retarget references of the author episodes (cross_dex/handson/retarget_skill/reference.py)


def _T7(q):
    from scipy.spatial.transform import Rotation as Rot
    m = np.eye(4); m[:3, :3] = Rot.from_quat(np.asarray(q)[[4, 5, 6, 3]]).as_matrix(); m[:3, 3] = q[:3]; return m


def load_follow_refs(rtref):
    """All <episode>.npz/json of one hand: author right palm (tcp) per frame, spoon pose per frame, retargeted hand20 q2(t),
    palm offset X (Wuji1 palm -> this hand's palm)."""
    d = Path(rtref)
    for fz in sorted(d.glob('e*.npz')):
        z = np.load(fz); meta = json.loads(fz.with_suffix('.json').read_text())
        X = meta['X']['right'] if isinstance(meta['X'], dict) else json.loads(meta['X'].replace("'", '"'))['right']
        FOLLOW_REFS.append(dict(ep=fz.stem, palm=z['right_palm'], tool=z['right_tool'], q2=z['right_q2'], X=np.asarray(X, float)))


def author_path(p, eef52_dir, states_dir, episode):
    """Per-episode grasp template from the author's EEF52 commands: palm pose in the (author) spoon frame per step + hand20."""
    from scipy.spatial.transform import Rotation as Rot
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'handson' / 'scripts' / 'physx_wuji1'))
    from states import read_episode
    _, st = read_episode(states_dir, episode)
    rb = st['physx_task_rigid_body_state'][:, 2, :7]
    act = np.load(Path(eef52_dir) / f'{episode}.npz')['actions']
    lift = int(np.argmax(rb[:, 2] > rb[0, 2] + 0.01))
    v = p['variant']
    D = np.eye(4); D[:3, :3] = Rot.from_euler('xyz', [v['rx'], v['ry'], v['rz']], degrees=True).as_matrix(); D[:3, 3] = [v['dx'], v['dy'], v['dz']]
    bias = np.array([v['t1'], v['t2'], v['t3'], v['t4']] + [v['f1'], v['f2'], v['f3'], v['f4']] * 4)
    G, H = [], []
    i0 = max(lift - p['path_pre'], 0)
    for j, i in enumerate(range(i0, min(lift + p['path_post'], len(act) - 1) + 1)):
        S = np.eye(4); S[:3, :3] = Rot.from_quat(rb[i, [4, 5, 6, 3]]).as_matrix(); S[:3, 3] = rb[i, :3]
        A = np.eye(4); A[:3, :3] = Rot.from_rotvec(act[i, 3:6]).as_matrix(); A[:3, 3] = act[i, :3]
        ramp = min(1.0, (j + 1) / p['ramp_steps'])
        Ti = np.linalg.inv(S) @ A
        Ti = Ti @ (np.eye(4) + ramp * (D - np.eye(4))) if ramp < 1 else Ti @ D
        Ti[:3, :3] = Rot.from_matrix(Ti[:3, :3]).as_matrix()   # re-orthonormalise the ramp blend
        h = act[i, 6:26]
        G.append(Ti.tolist()); H.append((h + ramp * ((v['scale'] - 1.0) * h + bias)).tolist())
    p['author_path'] = dict(episode=episode, lift=lift, start=i0, G=G, hand=H)
    return p


def load_hints(p, author_path, retarget_path):
    agg = json.loads(Path(author_path).read_text())['aggregate']
    rt = json.loads(Path(retarget_path).read_text())
    A = lambda m: np.asarray(m, float)  # noqa: E731
    p['G'] = (A(agg['palm_r_in_spoon_grasp']['T']) @ A(rt['right']['X_palm_offset'])).tolist()
    p['L_hold'] = (A(agg['palm_l_in_pot_hold']['T']) @ A(rt['left']['X_palm_offset'])).tolist()
    p['spoon_in_pot'] = agg['spoon_in_pot_stir']['T']
    kr, kl = rt['right']['keyframes'], rt['left']['keyframes']
    p['hand_R_pre'], p['hand_R_grasp'] = kr['qR_pre']['q'], kr['qR_grasp']['q']
    p['hand_L_pre'], p['hand_L_hold'] = kl['qL_pre']['q'], kl['qL_hold']['q']
    return p


class Program:
    """Holds per-episode state shared by the two arm programs (stage log, failure mode)."""

    def w(self, n):
        """Fixed settle/retreat step counts scaled by wait_scale (speed tuning)."""
        return max(3, int(round(n * self.p['wait_scale'])))

    def __init__(self, p, runner):
        self.p, self.runner = p, runner
        self.stage = {'right': 'start', 'left': 'start'}
        self.log = []
        self.failure = None
        self.step = 0          # current control step (set by run_episode)
        self.last_cause = ''
        self.gs = None             # slide info shared by the right arm for the left guard
        self.guard_state = 'off'
        self.pd_left = None

    def enter(self, side, name, obs=None):
        self.stage[side] = name
        self.log.append((self.step, side, name))

    def left(self):
        p, arm = self.p, self.runner.arms['left']
        obs = yield S.cmd(arm.cmd, np.zeros(20))
        if p['grasp_mode'] == 'paired':          # commands of the paired-demo skill (served together with the right hand)
            while True:
                c = self.pd_left
                if c is None:
                    obs = yield S.cmd(arm.cmd, np.zeros(20))
                else:
                    from scipy.spatial.transform import Rotation as Rot
                    G = np.eye(4); G[:3, :3] = Rot.from_rotvec(c[3:6]).as_matrix(); G[:3, 3] = c[:3]
                    obs = yield S.cmd(G, c[6:26], 1.0, 10.0)
        if p['left_guard']:
            yield from self.left_guard(arm)
            obs = yield S.cmd(arm.cmd, np.zeros(20))
        self.enter('left', 'brace', obs)
        LH = np.asarray(p['L_hold'], float).copy(); LH[2, 3] += p['left_dz']        # pot frame z = up
        r = yield from S.brace(arm, 'dutch_oven', LH, np.asarray(p['hand_L_pre']) * p['left_pre_frac'],
                               np.asarray(p['hand_L_hold']), p['left_out_m'], p['left_push_m'], p['left_force_min'],
                               approach_up=p['left_approach_up'], soft_step=p['left_soft_step'], touch_jump=p['left_touch_jump'])
        self.log.append((self.step, 'left', f'brace ok={r.ok} force={r.data.get("force", 0):.2f} pushed={r.data.get("pushed", 0):.3f}'))
        self.enter('left', 'hold', obs)
        yield from S.hold_brace(arm, r.data['hold'], r.data['out'], np.asarray(p['hand_L_hold']), force_min=p['left_hold_fmin'],
                               step=p['left_hold_step'], max_extra=p['left_hold_max'])

    def left_guard(self, arm):
        """Left fingertip as a stop beside the handle neck (spoon local z = left_guard_zl, left_guard_lat on the side the
        neck swings to when the right push over-rotates the spoon) during the first part of the right-hand slide.
        The stop follows the spoon's translation with the slide's reference heading fixed, so a spin presses the neck
        against it. Released at left_guard_release of the slide distance. Never touches the pot (a pot touch that later
        breaks latches 'left contact lost'): live pot / right-arm clearance checks abort the guard."""
        p = self.p
        shape = np.asarray(p['point_shape'], float)
        obs = yield S.cmd(arm.cmd, shape)
        for _ in range(self.w(10)):
            obs = yield S.cmd(arm.cmd, shape)
        from scipy.spatial.transform import Rotation as Rot
        Rg = Rot.from_rotvec(p['left_guard_rot']).as_matrix()     # palm in the (handle, side, -up) frame, from the offline IK

        def rpalm(a):
            ax = a.copy(); ax[2] = 0.0; ax /= max(np.linalg.norm(ax), 1e-9)
            lat = np.array([ax[1], -ax[0], 0.0])
            return np.column_stack([ax, lat, np.cross(ax, lat)]) @ Rg
        tz = float(obs.objects['spoon'][2, 3])
        self.enter('left', 'guard:hover', obs)

        def gpt(o, a=None):
            Sp = o.objects['spoon']
            ax = (Sp[:3, 2] if a is None else a).copy(); ax[2] = 0.0; ax /= max(np.linalg.norm(ax), 1e-9)
            lat = np.array([ax[1], -ax[0], 0.0])
            c = Sp[:3, 3] + p['left_guard_zl'] * ax + p['left_guard_lat'] * lat
            c[2] = tz + p['left_guard_h']
            return c

        def unsafe(o):
            P = o.objects['dutch_oven']; top = P[2, 3] + 0.105
            pts = np.vstack([o.tips[arm.side], o.palm[arm.side][:3, 3][None]])
            r = np.linalg.norm(pts[:, :2] - P[:2, 3], axis=1)
            if ((r < 0.072 + p['left_guard_pot_m']) & (pts[:, 2] < top + p['left_guard_pot_m'])).any():
                return 'pot_body'
            ax = P[:3, 0].copy(); ax[2] = 0.0; ax /= max(np.linalg.norm(ax), 1e-9)
            for sg in (1.0, -1.0):
                h = P[:3, 3] + sg * 0.09 * ax; h[2] = P[2, 3] + 0.09
                if (np.linalg.norm(pts - h, axis=1) < 0.022 + p['left_guard_pot_m']).any():
                    return 'pot_handle'
            if o.force[arm.side] > 0.02:
                return 'pot_force'
            other = np.vstack([o.tips['right'], o.palm['right'][:3, 3][None]])
            if np.min(np.linalg.norm(pts[:, None, :] - other[None], axis=2)) < p['left_guard_rarm_m']:
                return 'right_arm'
            return ''

        def lift_out(o):
            up = o.palm[arm.side].copy(); up[2, 3] += 0.06
            for _ in range(self.w(12)):
                o = yield S.cmd(up, shape)
            return o
        z_safe = float(obs.objects['dutch_oven'][2, 3]) + 0.105 + p['left_guard_clear_z']
        for wp in ('up', 'over'):                                  # tips above the pot first, then across, then down
            for t in range(150):
                c = (obs.palm[arm.side][:3, 3] if wp == 'up' else gpt(obs)).copy(); c[2] = z_safe
                if wp == 'up' and t == 0:
                    c0 = c.copy()
                tgt = c0 if wp == 'up' else c
                if float(np.linalg.norm(tgt - obs.tips[arm.side][1])) < 0.015 and t > 3:
                    break
                if obs.force[arm.side] > 0.02:
                    self.guard_state = 'aborted'
                    self.log.append((self.step, 'left', f'guard abort travel {wp} pot_force'))
                    return
                obs = yield S.cmd(palm_for_tip(obs, arm.side, 1, rpalm(obs.objects['spoon'][:3, 2] if self.gs is None else self.gs['a_ref']), tgt), shape, lin=0.01)
        t = 0
        while self.gs is None and t < 1500:                       # hover above the stop point until the slide starts
            tgt = gpt(obs) + np.array([0.0, 0.0, 0.06])
            if unsafe(obs) in ('pot_body', 'pot_handle', 'pot_force'):
                self.guard_state = 'aborted'
                self.log.append((self.step, 'left', f'guard abort hover {unsafe(obs)}'))
                return
            obs = yield S.cmd(palm_for_tip(obs, arm.side, 1, rpalm(obs.objects['spoon'][:3, 2] if self.gs is None else self.gs['a_ref']), tgt), shape, lin=0.01)
            t += 1
        if self.gs is None:
            self.guard_state = 'timeout'
            return
        a_ref = self.gs['a_ref']
        g0 = gpt(obs, a_ref)                    # stop point at the slide start: afterwards it only moves along the slide
        o0 = obs.objects['spoon'][:3, 3].copy()
        adv = [0.0]

        def gline(o):                            # never chases the spoon sideways or backwards (no pushing it around)
            adv[0] = max(adv[0], float((o.objects['spoon'][:3, 3] - o0) @ a_ref))
            return g0 + adv[0] * a_ref
        self.enter('left', 'guard:place', obs)
        err = 1.0
        for t in range(60):
            tgt = gline(obs)
            u = unsafe(obs)
            if u and u != 'right_arm':
                self.guard_state = 'aborted'
                self.log.append((self.step, 'left', f'guard abort place {u}'))
                obs = yield from lift_out(obs)
                return
            err = float(np.linalg.norm(tgt - obs.tips[arm.side][1]))
            if err < 0.008 and t > 5:
                break
            obs = yield S.cmd(palm_for_tip(obs, arm.side, 1, rpalm(a_ref), tgt), shape, lin=0.006, feedback='pos')
        self.guard_state = 'placed'
        self.log.append((self.step, 'left', f'guard placed err={err:.3f}'))
        self.enter('left', 'guard:hold', obs)
        prog, cause = 0.0, 'right_left_slide'
        for t in range(1500):
            g = self.gs
            prog = (g['end'](obs) @ g['dir'] - g['s0']) / max(g['lim'] - g['s0'], 1e-6)
            if prog >= p['left_guard_release']:
                cause = 'release'
                break
            if self.stage['right'] != 'assist:slide':
                break
            u = unsafe(obs)
            tgt = gline(obs)
            if u == 'right_arm':                 # keep clear of the pushing hand: step up out of its way this step
                tgt = tgt + np.array([0.0, 0.0, 0.03])
            elif u:
                cause = 'abort_' + u
                break
            obs = yield S.cmd(palm_for_tip(obs, arm.side, 1, rpalm(a_ref), tgt), shape, lin=0.006, feedback='pos')
        self.guard_state = 'done'
        self.log.append((self.step, 'left', f'guard end {cause} prog={prog:.2f}'))
        obs = yield from lift_out(obs)

    def edge_assist(self, arm, G0):
        """Assist: slide the spoon (one-fingertip planar pushes, heading-corrected) so the handle end overhangs the table
        edge it already points at (edge_side 'right': y = -edge_y, handle kept along y so the natural palm-down fist
        crosses it). Optional side push first (edge_shift_x) to bring it into easy reach. Returns ok."""
        p = self.p
        shape = np.asarray(p['point_shape'])
        obs = None
        for _ in range(self.w(15)):
            obs = yield S.cmd(arm.cmd, shape)
        Sp = obs.objects['spoon']
        tz = Sp[2, 3]
        R_palm = finger_down_orientation(obs, arm.side, 1, (Sp @ G0)[:3, :3], p['edge_tilt'])
        ax0 = Sp[:3, 2].copy(); ax0[2] = 0.0; ax0 /= np.linalg.norm(ax0)       # handle direction now
        if p['edge_side'] == 'front':            # handle to the front edge (towards the robot, -x)
            tgt_head = p['edge_head']
            edge_dir = np.array([-1.0, 0.0, 0.0]); lim = p['edge_front_x'] + p['edge_overhang_front']
        else:                                    # handle to the side edge it already points at
            tgt_head = np.degrees(np.arctan2(ax0[1], ax0[0]))
            edge_dir = np.array([0.0, -1.0, 0.0]) if ax0[1] < 0 else np.array([0.0, 1.0, 0.0])
            lim = p['edge_y'] + p['edge_overhang']

        def herr(o):
            h = np.degrees(np.arctan2(o.objects['spoon'][1, 2], o.objects['spoon'][0, 2]))
            return ((h - tgt_head + 180) % 360) - 180
        end_w = lambda o: (o.objects['spoon'] @ np.array([0, 0.008, 0.10, 1.0]))[:3]
        if p['edge_side'] == 'front' and abs(herr(obs)) > 12.0:   # rotate: push the handle end towards -x until it points at the edge
            self.enter('right', 'assist:rotate', obs)
            r = yield from push_object(arm, 'spoon', [0.0, 0.0, 0.085], 1, shape, R_palm, lambda o: [-1.0, 0.0, 0.0], 0.4,
                                       0.01, tz, tip_h=p['edge_tip_h'], step=p['edge_rot_step'], stop_fn=lambda o: abs(herr(o)) < 12.0)
            obs = yield S.cmd(arm.cmd, shape)
            self.log.append((self.step, 'right', f'assist rotate ok={r.ok} travel={r.data.get("travel", 0):.3f} herr={herr(obs):.0f}'))
            if not r.ok:
                self.last_cause = 'assist:rotate_' + r.cause
                return False
            up = obs.palm[arm.side].copy(); up[2, 3] += 0.06
            for _ in range(self.w(15)):
                obs = yield S.cmd(up, shape)
        if p['edge_side'] != 'front' and p['edge_shift_x'] > 0:          # side push towards the robot (-x) at the middle, heading-corrected along the axis
            self.enter('right', 'assist:shift', obs)
            x0 = obs.objects['spoon'][0, 3]

            def pt_side(o):
                return [0.0, 0.0, float(np.clip(-p['edge_kh_side'] * np.radians(herr(o)), -0.05, 0.05)) - 0.02]
            r = yield from push_object(arm, 'spoon', pt_side, 1, shape, R_palm, lambda o: [-1.0, 0.0, 0.0], 0.3, 0.01, tz,
                                       tip_h=p['edge_tip_h'], stop_fn=lambda o: o.objects['spoon'][0, 3] < x0 - p['edge_shift_x'])
            obs = yield S.cmd(arm.cmd, shape)
            self.log.append((self.step, 'right', f'assist shift ok={r.ok} dx={obs.objects["spoon"][0, 3] - x0:.3f} herr={herr(obs):.0f}'))
            up = obs.palm[arm.side].copy(); up[2, 3] += 0.06
            for _ in range(self.w(15)):
                obs = yield S.cmd(up, shape)

        def pt(o):
            return [float(np.clip(p['edge_kh'] * np.radians(herr(o)), -p['edge_kh_clip'], p['edge_kh_clip'])), 0.0, p['edge_push_z']]
        self.enter('right', 'assist:slide', obs)
        if p['left_guard'] and self.guard_state == 'off':
            ax = obs.objects['spoon'][:3, 2].copy(); ax[2] = 0.0; ax /= np.linalg.norm(ax)
            self.gs = dict(a_ref=ax, end=end_w, dir=edge_dir, s0=float(end_w(obs) @ edge_dir), lim=lim)
            for _ in range(p['left_guard_wait']):
                if self.guard_state not in ('off',):
                    break
                obs = yield S.cmd(arm.cmd, shape)
            self.log.append((self.step, 'right', f'slide start guard={self.guard_state}'))
        if p['slide_shape'] is not None:      # pushing-finger shape for the slide only (e.g. pre-flexed so it cannot hyperextend)
            shape = np.asarray(p['slide_shape'], float)
        def slide_orientation(o, mode):
            if mode not in ('push', 'side'):
                return R_palm
            # 'push': finger heading along the push (palm trails the tip, away from the robot body);
            # 'side': finger across the push, palm on the side away from the pot (-y)
            P = o.palm[arm.side]; dp = P[:3, :3].T @ (o.tips[arm.side][1] - P[:3, 3])
            dw = R_palm @ dp; u = o.objects['spoon'][:3, 2].copy()
            if mode == 'side':
                u = np.array([-u[1], u[0], 0.0]); u = u if u[1] > 0 else -u
            yaw = math.atan2(u[1], u[0]) - math.atan2(dw[1], dw[0])
            Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
            return finger_down_orientation(o, arm.side, 1, Rz @ R_palm, p['edge_tilt'])
        R_slide = slide_orientation(obs, p['edge_slide_heading'])
        if p['edge_slide_mode'] == 'drag':
            # drag: press a fingertip on top of the spoon near its centre and pull it along its axis (friction, no torque)
            for kd in range(1 + p['edge_drag_retries']):
                r = yield from tip_push(arm, 'spoon', [0.0, 0.008, p['edge_drag_pt']], 1, shape, R_palm,
                                        lambda o: o.objects['spoon'][:3, 2], p['edge_drag_dist'], f_target=p['edge_drag_f'],
                                        step=p['edge_drag_step'], stop_fn=lambda o: end_w(o) @ edge_dir > lim)
                obs = yield S.cmd(arm.cmd, shape)
                done = end_w(obs) @ edge_dir > lim
                r = Result(bool(done), '' if done else (r.cause or 'stalled'), r.data)
                self.log.append((self.step, 'right', f'assist drag{kd} ok={r.ok} cause={r.cause} yaw={r.data.get("yaw_deg", 0):.0f} f={r.data.get("f_mean", 0):.1f} disp={np.round(r.data.get("disp", [0, 0, 0]), 3).tolist()} moved={r.data.get("moved", 0):.2f}'))
                if r.ok:
                    break
                obs = yield S.cmd(arm.cmd, shape)
                up = obs.palm[arm.side].copy(); up[2, 3] += 0.04
                for _ in range(self.w(12)):
                    obs = yield S.cmd(up, shape)
        elif p['edge_slide_mode'] == 'paddle':
            # paddle: flat hand, finger plane facing the push direction (wide contact, the bowl end cannot spin away)
            flat = np.asarray(p['paddle_shape'], float)
            for _ in range(self.w(15)):
                obs = yield S.cmd(arm.cmd, flat)
            R_pad = paddle_orientation(obs, arm.side, obs.objects['spoon'][:3, 2], p['paddle_tilt'])
            r = yield from push_object(arm, 'spoon', pt, 2, flat, R_pad, lambda o: o.objects['spoon'][:3, 2], 0.6, 0.0, tz,
                                       tip_h=p['edge_tip_h'], lead=p['edge_lead'], step=p['edge_push_step'], stop_fn=lambda o: end_w(o) @ edge_dir > lim,
                                       max_steps=p['edge_slide_max_steps'], max_reapproach=p['edge_slide_reapproach'],
                                       stall_exit=bool(p['edge_stall_exit']), stall_steps=p['edge_stall_steps'])
        else:
            def slide_stop(o):     # reached the edge, or the spoon spins away from the push (contact about to be lost)
                return end_w(o) @ edge_dir > lim or (p['edge_spin_stop'] > 0 and abs(herr(o)) > p['edge_spin_stop'])
            r = yield from push_object(arm, 'spoon', pt, p['edge_push_finger'], shape, R_slide, lambda o: o.objects['spoon'][:3, 2], 0.6, p['edge_slide_hw'], tz,
                                       tip_h=p['edge_tip_h'], lead=p['edge_lead'], step=p['edge_push_step'], stop_fn=slide_stop,
                                       max_steps=p['edge_slide_max_steps'], max_reapproach=p['edge_slide_reapproach'],
                                       stall_exit=bool(p['edge_stall_exit']), stall_steps=p['edge_stall_steps'])
            for fb in [h for h in str(p['edge_slide_fallback']).split(',') if h and h != p['edge_slide_heading']]:
                if r.ok or r.cause != 'stalled':
                    break
                obs = yield S.cmd(arm.cmd, shape)       # stalled (contact lost / reach): lift and push again with another finger heading
                self.log.append((self.step, 'right', f'assist slide stalled end={np.round(end_w(obs), 3).tolist()} -> fallback {fb}'))
                up = obs.palm[arm.side].copy(); up[2, 3] += 0.05
                for _ in range(self.w(12)):
                    obs = yield S.cmd(up, shape)
                r = yield from push_object(arm, 'spoon', pt, p['edge_push_finger'], shape, slide_orientation(obs, fb), lambda o: o.objects['spoon'][:3, 2], 0.6,
                                           p['edge_slide_hw'], tz, tip_h=p['edge_tip_h'], lead=p['edge_lead'], step=p['edge_push_step'],
                                           stop_fn=lambda o: end_w(o) @ edge_dir > lim, max_steps=p['edge_slide_max_steps'], max_reapproach=1,
                                           stall_exit=bool(p['edge_stall_exit']), stall_steps=p['edge_stall_steps'])
            for kr in range(p['edge_respin'] if p['edge_slide_mode'] == 'push' else 0):
                obs = yield S.cmd(arm.cmd, shape)
                if end_w(obs) @ edge_dir > lim:
                    r = Result(True, '', r.data)
                    break
                # spun / stalled before the edge: lift, re-aim the spoon with the rotate push, slide again
                self.log.append((self.step, 'right', f'assist respin{kr} herr={herr(obs):.0f} end={np.round(end_w(obs), 3).tolist()}'))
                up = obs.palm[arm.side].copy(); up[2, 3] += 0.05
                for _ in range(self.w(12)):
                    obs = yield S.cmd(up, shape)
                if abs(herr(obs)) > 8.0:
                    r0 = yield from push_object(arm, 'spoon', [0.0, 0.0, 0.085], 1, np.asarray(p['point_shape']), R_palm, lambda o: [-1.0, 0.0, 0.0], 0.3,
                                                0.01, tz, tip_h=p['edge_tip_h'], step=p['edge_rot_step'], stop_fn=lambda o: abs(herr(o)) < 6.0,
                                                max_steps=200, max_reapproach=1, stall_exit=True)
                    obs = yield S.cmd(arm.cmd, shape)
                    up = obs.palm[arm.side].copy(); up[2, 3] += 0.05
                    for _ in range(self.w(12)):
                        obs = yield S.cmd(up, shape)
                r = yield from push_object(arm, 'spoon', pt, p['edge_push_finger'], shape, slide_orientation(obs, p['edge_slide_heading']),
                                           lambda o: o.objects['spoon'][:3, 2], 0.6, p['edge_slide_hw'], tz, tip_h=p['edge_tip_h'], lead=p['edge_lead'],
                                           step=p['edge_push_step'], stop_fn=slide_stop, max_steps=p['edge_slide_max_steps'], max_reapproach=1,
                                           stall_exit=True, stall_steps=p['edge_stall_steps'])
            if p['edge_slide_mode'] == 'push':
                obs = yield S.cmd(arm.cmd, shape)
                if r.ok and not end_w(obs) @ edge_dir > lim:
                    r = Result(False, 'stalled', r.data)       # stopped on spin, not at the edge
        obs = yield S.cmd(arm.cmd, shape)
        self.log.append((self.step, 'right', f'assist slide ok={r.ok} end={np.round(end_w(obs), 3).tolist()} herr={herr(obs):.0f} z={obs.objects["spoon"][2, 3] - tz:.3f} ' + ' '.join(f'{k}={np.round(v, 3) if isinstance(v, float) else v}' for k, v in r.data.items())[:200]))
        if (not r.ok and r.cause == 'stalled' and p['edge_min_overhang'] > 0 and obs.objects['spoon'][2, 3] - tz > -0.02
                and end_w(obs) @ edge_dir > lim - p['edge_overhang_front'] + p['edge_min_overhang']):
            self.log.append((self.step, 'right', f'assist slide soft-accept overhang={end_w(obs) @ edge_dir - (lim - p["edge_overhang_front"]):.3f}'))
            r = Result(True, '', r.data)            # stalled, but the handle already overhangs enough to grasp
        if r.ok and p['edge_align_deg'] > 0 and abs(herr(obs)) > p['edge_align_deg']:
            # heading touch-up: push the bowl end sideways (the handle end overhangs, so the spoon turns about it)
            up = obs.palm[arm.side].copy(); up[2, 3] += 0.05
            for _ in range(self.w(12)):
                obs = yield S.cmd(up, shape)
            a = obs.objects['spoon'][:3, 2].copy(); a[2] = 0.0; a /= np.linalg.norm(a)
            sgn = 1.0 if herr(obs) < 0 else -1.0                 # heading must increase -> bowl end moves along -perp_ccw
            d = -sgn * np.array([-a[1], a[0], 0.0])
            r2 = yield from push_object(arm, 'spoon', [0.0, 0.0, -0.10], 1, shape, R_palm, lambda o, d=d: d, p['edge_align_dist'], 0.02, tz,
                                        tip_h=p['edge_tip_h'], stop_fn=lambda o, h0=abs(herr(obs)): abs(herr(o)) < p['edge_align_stop'] or abs(herr(o)) > h0 + 5.0 or end_w(o)[2] < tz - 0.01 or (p['edge_align_com_m'] > 0 and o.objects['spoon'][:3, 3] @ edge_dir > p['edge_front_x'] - p['edge_align_com_m']),
                                        max_steps=150)
            obs = yield S.cmd(arm.cmd, shape)
            self.log.append((self.step, 'right', f'assist align ok={r2.ok} herr={herr(obs):.0f} end={np.round(end_w(obs), 3).tolist()}'))
        up = obs.palm[arm.side].copy(); up[2, 3] += p['edge_retreat']
        for _ in range(self.w(25)):
            obs = yield S.cmd(up, shape)
        if not r.ok or obs.objects['spoon'][2, 3] - tz < -0.02:
            self.last_cause = 'assist:slide_' + (r.cause or 'fell')
            return False
        return True

    def follow_grasp(self, arm, obs):
        """Author roll grasp replayed on this hand: author palm path (tcp, through the per-hand offset X) in the LIVE spoon
        frame, retargeted author fingers q2(t), follow_slow control steps per author frame, palm position feedback; then the
        author lift path (world, re-anchored at the grasp) + follow_lift_dz. Reference = this episode's, else the author
        episode with the nearest spoon start pose. Records spoon rotation and rise (privileged)."""
        p = self.p
        S0 = obs.objects['spoon'].copy()
        def key(T):
            a = T[:3, 2]; return np.array([T[0, 3] / 0.05, T[1, 3] / 0.05, math.degrees(math.atan2(a[1], a[0])) / 20.0])
        own = [r for r in FOLLOW_REFS if r['ep'] == p.get('_episode')]
        ref = own[0] if own else min(FOLLOW_REFS, key=lambda r: float(np.linalg.norm(key(_T7(r['tool'][0])) - key(S0))))
        n = len(ref['palm']); X = ref['X']
        PF = [np.linalg.inv(_T7(ref['tool'][j])) @ _T7(ref['palm'][j]) @ X for j in range(n)]
        PW = [_T7(ref['palm'][j]) @ X for j in range(n)]
        Q = np.asarray(ref['q2'], float)
        sz = np.asarray(ref['tool'], float)[:, 2]
        upm = sz > sz[0] + p['follow_rise_m']
        rise = int(np.argmax(upm)) if upm.any() else n - 1
        dpre = [np.linalg.norm(PF[t][:3, 3] - PF[rise][:3, 3]) for t in range(rise + 1)]
        pre = max([t for t in range(rise) if dpre[t] > p['follow_pre_m']] or [0])
        L = min(rise + p['follow_lift_frames'], n - 1)
        self.log.append((self.step, 'right', f'follow ref={ref["ep"]} n={n} pre={pre} rise={rise} L={L}'))

        def interp(A, B, w):
            from scipy.spatial.transform import Rotation as Rot, Slerp
            T = np.eye(4); T[:3, 3] = (1 - w) * A[:3, 3] + w * B[:3, 3]
            T[:3, :3] = Slerp([0, 1], Rot.from_matrix([A[:3, :3], B[:3, :3]]))([w]).as_matrix()[0]; return T

        def at(seq, u):
            j0 = int(math.floor(u)); j1 = min(j0 + 1, n - 1); return interp(seq[j0], seq[j1], u - j0)

        def qf(u):
            if p['follow_fingers'] == 'open':        # control: same palm path, fingers kept at the first frame
                return Q[0].copy()
            j0 = int(math.floor(u)); j1 = min(j0 + 1, n - 1); w = u - j0
            return (1 - w) * Q[j0] + w * Q[j1] + np.asarray(p['follow_grip'], float) * min(1.0, max(0.0, (u - pre) / max(rise - pre, 1)))
        off = np.eye(4); off[:3, 3] = p['follow_off']
        live = lambda o, u: o.objects['spoon'] @ at(PF, u) @ off   # noqa: E731
        lin, rot = p['follow_lin'], math.radians(p['follow_rot_deg'])
        rot_max = [0.0]

        def track(o, u):
            R0 = S0[:3, :3]; Rn = o.objects['spoon'][:3, :3]
            rot_max[0] = max(rot_max[0], math.degrees(math.acos(float(np.clip((np.trace(R0.T @ Rn) - 1) / 2, -1, 1)))))
            return False
        self.enter('right', 'follow:approach', obs)
        r = yield from AR.follow_demo(arm, n, live, lambda o, u: qf(u), slow=p['follow_slow_app'], lead=1, feedback=True,
                                      lin=lin, rot=rot, stop_fn=track, u_end=pre)
        self.enter('right', 'follow:grasp', obs)
        r = yield from AR.follow_demo(arm, n, live, lambda o, u: qf(u), slow=p['follow_slow'], lead=1, feedback=True,
                                      lin=lin, rot=rot, stop_fn=track, u0=pre, u_end=rise)
        obs = yield S.cmd(arm.cmd, arm.hand)
        hand = np.asarray(arm.hand, float).copy()
        Fl = obs.objects['spoon'] @ np.linalg.inv(_T7(ref['tool'][rise]))
        z0 = float(S0[2, 3])

        def lift_pose(o, u):
            G = Fl @ at(PW, u) @ off
            G = G.copy(); G[2, 3] += p['follow_lift_dz'] * min(1.0, (u - rise) / max(L - rise, 1)); return G
        self.enter('right', 'follow:lift', obs)
        if p['follow_gate'] <= 0:
            r = yield from AR.follow_demo(arm, n, lift_pose, lambda o, u: qf(u), slow=p['follow_slow'], lead=1, feedback=True,
                                          lin=lin, rot=rot, stop_fn=track, u0=rise, u_end=L)
        else:
            # contact-wait closed loop: advance the author frame only while our spoon keeps up with the author's roll
            # (rotation from its start pose) and rise; while it lags, hold the frame and close the fingers further.
            TA = [_T7(t) for t in ref['tool']]; T0a = TA[0]
            def a_rot(u):
                Ta = at(TA, u)
                return math.degrees(math.acos(float(np.clip((np.trace(T0a[:3, :3].T @ Ta[:3, :3]) - 1) / 2, -1, 1))))
            gdir = np.asarray(p['follow_gate_dir'], float)
            extra, u, k, waits, wtot = 0.0, float(rise), 0, 0, 0
            while u < L and k < p['follow_gate'] * (L - rise + 1):
                o_rot = math.degrees(math.acos(float(np.clip((np.trace(S0[:3, :3].T @ obs.objects['spoon'][:3, :3]) - 1) / 2, -1, 1))))
                o_dz = float(obs.objects['spoon'][2, 3] - S0[2, 3])
                a_dz = float(ref['tool'][int(u)][2] - ref['tool'][0][2])
                lag = o_rot < a_rot(u) - p['follow_gate_tol_deg'] or o_dz < a_dz - p['follow_gate_tol_m']
                if lag and waits < p['follow_gate']:
                    waits += 1; wtot += 1
                    extra = min(p['follow_gate_max'], extra + p['follow_gate_rate'])
                else:
                    waits = 0; u = min(u + 1.0 / p['follow_slow'], L)
                k += 1
                uc = min(u + 1, n - 1)
                obs = yield S.cmd(lift_pose(obs, uc), qf(uc) + extra * gdir, lin, rot, True)
                track(obs, u)
            self.log.append((self.step, 'right', f'follow gate u={u:.1f}/{L} waits={wtot} extra={extra:.2f}'))
        for _ in range(10):
            obs = yield S.cmd(arm.cmd, arm.hand)
            track(obs, 0)
        rise_m = float(obs.objects['spoon'][2, 3] - z0)
        self.log.append((self.step, 'right', f'follow lift rise={rise_m:.3f} rot_max={rot_max[0]:.0f} f={float(obs.force[arm.side]):.1f}'))
        pio = np.linalg.inv(obs.objects['spoon']) @ obs.palm[arm.side]
        ok = rise_m > p['follow_lift_ok']
        cause = f'probe:lift rise={rise_m:.3f} rot={rot_max[0]:.0f}' if p['stop_after'] == 'lift' else ('' if ok else 'follow:no_lift')
        return Result(ok and p['stop_after'] != 'lift', cause, dict(pio=pio, hand=np.asarray(arm.hand, float).tolist(), rise=rise_m, rot=rot_max[0]))

    def paired(self, arm, obs):
        """Paired-demo skill (t45_paired.py serve, a MuJoCo-side process): author style pick across the bowl, let go in the
        pot, grasp the standing handle, stir. Every command comes from the live spoon / pot / palm poses."""
        import subprocess
        from scipy.spatial.transform import Rotation as Rot
        from cross_dex.handson.skills.core import T_pose
        p, ep = self.p, int(self.p['_episode'][1:])
        q = subprocess.Popen([p['pd_py'], '-W', 'ignore', str(HERE / 't45_paired.py'), 'serve', '--hand', p['pd_hand'], '--out', p['pd_dir'].format(hand=p['pd_hand'])],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=dict(__import__('os').environ, OMP_NUM_THREADS='1', PYTHONPATH=''))

        def ask(op, o, **k):
            W = o.palm[arm.side]
            rb = self.runner.env._robots[arm.side]; names = list(rb.joint_names)
            ja = np.asarray(rb.data.joint_pos.detach().cpu().numpy())[0, [names.index(f'joint{i}_{arm.side}') for i in range(1, 8)]]
            WL, la = o.palm['left'], self.runner.arms['left']
            from handson.eef52 import live_state
            st = dict(arm=ja.tolist(), hand_q=np.asarray(live_state(self.runner.env)[0], float)[6:26].tolist(), force=float(o.force[arm.side]), palm_l=np.r_[WL[:3, 3], Rot.from_matrix(WL[:3, :3]).as_rotvec()].tolist(), hand_l=np.asarray(la.hand, float).tolist(), obj=T_pose(o.objects['spoon']).tolist(), pot=T_pose(o.objects['dutch_oven']).tolist(),
                      palm=np.r_[W[:3, 3], Rot.from_matrix(W[:3, :3]).as_rotvec()].tolist(), hand=np.asarray(arm.hand, float).tolist())
            q.stdin.write(json.dumps(dict(op=op, st=st, **k)) + '\n'); q.stdin.flush()
            r = json.loads(q.stdout.readline())
            if 'error' in r:
                raise RuntimeError(r['error'])
            return r
        r = ask('start', obs, ep=ep, round=p['pd_round'], variant=p.get('pd_variant', ''), limit=p.get('pd_limit', 628), again=p.get('pd_again', 0), avoid=p.get('pd_avoid', []))
        self.log.append((self.step, 'right', f'paired start donors={r["donors"]} good={r["good"]}'))
        stage, retries, grip = None, [0, 0], None
        try:
            while True:
                r = ask('act', obs)
                if r.get('grip_from') not in (None, grip):
                    grip = r['grip_from']; self.log.append((self.step, 'right', f'paired grip_from={grip}'))
                if r['retries'] != retries:
                    retries = r['retries']; self.log.append((self.step, 'right', f'paired retries pick={retries[0]} handle={retries[1]}'))
                if r['stage'] != stage:
                    stage = r['stage']
                    self.enter('right', f'pd:{stage}', obs)
                c = np.asarray(r['cmd'])
                if 'cmd_l' in r:
                    if r['stage_l'] != self.stage['left']:
                        self.enter('left', r['stage_l'], obs)
                    self.pd_left = np.asarray(r['cmd_l'])
                G = np.eye(4); G[:3, :3] = Rot.from_rotvec(c[3:6]).as_matrix(); G[:3, 3] = c[:3]
                obs = yield S.cmd(G, c[6:26], 1.0, 10.0)
                if r['last']:
                    break
        finally:
            q.kill()
        dz = float(obs.objects['spoon'][2, 3] - obs.objects['dutch_oven'][2, 3])
        return Result(False, f'paired:no_success spoon_dz={dz:.2f}')

    def right(self):
        p, arm = self.p, self.runner.arms['right']
        G0 = np.asarray(p['G'])
        pre = np.asarray(p['hand_R_pre']); grasp = np.asarray(p['hand_R_grasp']) + np.asarray(p['squeeze_R'])
        obs = yield S.cmd(arm.cmd, pre * 0.5)
        pio = None
        table_z = obs.objects['spoon'][2, 3]
        if p['grasp_mode'] == 'paired':
            r = yield from self.paired(arm, obs)
            return r
        if p['grasp_mode'] == 'edge':
            ok = yield from self.edge_assist(arm, G0)
            if not ok:
                return Result(False, self.last_cause)
            if p['stop_after'] == 'slide':    # short probe run: score the assist (rotate + slide) only
                return Result(False, 'probe:slide_ok')
        if p['grasp_mode'] == 'follow':
            r = yield from self.follow_grasp(arm, obs)
            if p['stop_after'] == 'lift' or not r.ok:
                return r
            pio, grasp = r.data['pio'], np.asarray(r.data['hand'], float)
        tries = [] if p['grasp_mode'] == 'follow' else p['power_retries'] if p['grasp_mode'] in ('power', 'edge') else [[0, 0, 0], [0, 0, 0]] if p['grasp_mode'] == 'author' else p['grasp_retries']
        for k, c in enumerate(tries):
            if k > 0 and p['grasp_mode'] == 'edge':        # recovery: spoon back on the table -> redo the assist push
                obs = yield S.cmd(arm.cmd, pre * 0.5)
                zs = obs.objects['spoon'][2, 3]
                if zs < table_z - 0.05:
                    return Result(False, 'recover:spoon_off_table')
                end_x = (obs.objects['spoon'] @ np.array([0, 0.008, 0.10, 1.0]))[0]
                if end_x > -(p['edge_front_x'] + 0.03):
                    self.log.append((self.step, 'right', f'recover: re-assist end_x={end_x:.3f}'))
                    ok = yield from self.edge_assist(arm, G0)
                    if not ok:
                        return Result(False, 'recover:' + self.last_cause)
            self.enter('right', f'grasp{k}:{p["grasp_mode"]}')
            if p['grasp_mode'] == 'author':
                ap_ = p['author_path']
                r = yield from follow_object_path(arm, 'spoon', ap_['G'], ap_['hand'], anchor=p['path_anchor'], force_min=p['grasp_force_min'])
                if r.ok:
                    grasp = np.asarray(ap_['hand'][-1])
            elif p['grasp_mode'] in ('power', 'edge'):
                G = G0.copy()
                if p['grasp_mode'] == 'edge':                 # same author palm pose, moved along the handle to the overhang
                    G[:3, 3] += [0.0, 0.0, p['edge_grasp_z'] - G0[2, 3]]
                    G[:3, 3] += G0[:3, :3] @ np.array([0.0, p['edge_grasp_dy'], 0.0])
                G[:3, 3] += np.asarray(c)
                edge = p['grasp_mode'] == 'edge'
                if edge and p['edge_fist'] == 'author':
                    r = yield from overhang_fist_grasp(arm, 'spoon', G, pre * 0.5, grasp, press_max=p['edge_press_max'],
                                                       wrap_max=p['edge_wrap_max'], close_steps=p['close_steps'] + 5,
                                                       settle=p['settle_steps'], force_min=p['grasp_force_min'],
                                                       need_wrap=p['edge_need_wrap'])
                elif edge:
                    for _ in range(self.w(12)):
                        obs = yield S.cmd(arm.cmd, np.zeros(20))            # open flat hand: tips at palm level
                    Sp = obs.objects['spoon']
                    G = rod_fist_palm(obs, 'right', 'spoon', (Sp @ G0)[:3, :3], [0.0, 0.008, p['edge_grasp_z']],
                                      frac=p['edge_frac'], height=p['edge_height'], perp_sign=p['edge_perp'])
                    G[:3, 3] += np.asarray(c)
                    r = yield from overhang_fist_grasp(arm, 'spoon', G, np.zeros(20), grasp, press_max=0.05, wrap_max=p['edge_wrap_max'],
                                                       close_steps=p['close_steps'] + 5, settle=p['settle_steps'],
                                                       force_min=p['grasp_force_min'], need_wrap=p['edge_need_wrap'], wrap_ok=bool(p['edge_wrap_ok']), move_guard=p['grasp_move_guard'], need_above=bool(p['grasp_need_above']), reach_rot=bool(p['grasp_reach_rot']))
                else:
                  r = yield from power_grasp_press(arm, 'spoon', G, pre * 0.5, grasp, p['pre_clear_m'],
                                                 p['edge_press_max'] if edge else p['press_max'], 0.0 if edge else p['drop_m'],
                                                 p['close_steps'], p['settle_steps'], p['grasp_force_min'])
            else:
                r = yield from pinch_grasp(arm, 'spoon', G0[:3, :3], np.asarray(c), pre * 0.5, grasp, table_z,
                                           hover_m=p['hover_m'], tip_clear=p['tip_clear'], close_steps=p['close_steps'],
                                           settle=p['settle_steps'], force_min=p['grasp_force_min'])
            self.log.append((self.step, 'right', f'grasp{k} ok={r.ok} {r.cause} ' + ' '.join(f'{kk}={vv}' for kk, vv in r.data.items() if kk not in ('palm', 'palm_axes_world'))[:600]))
            self.enter('right', f'grasp{k}:result')
            if not r.ok:
                self.last_cause = f'grasp:{r.cause}'
                yield from S.release_gentle(arm, grasp, pre * 0.5)
                continue
            self.enter('right', f'grasp{k}:lift')
            gl = grasp
            if p['grasp_mode'] == 'edge':      # squeeze (flex mask) before lifting: the spoon hangs from the handle end
                gl = grasp + p['edge_pre_squeeze'] * np.array([1.0, 0.0, 1.0, 1.0] * 5)
                for _ in range(self.w(8)):
                    obs = yield S.cmd(arm.cmd, gl)
            dz = p['edge_lift_dz'] if p['grasp_mode'] == 'edge' else p['lift_dz']
            r = yield from S.lift_with_slip_check(arm, 'spoon', gl, dz, steps=p['lift_steps'],
                                                  follow=p['edge_lift_follow'] if p['grasp_mode'] == 'edge' else p['lift_follow'])
            self.log.append((self.step, 'right', f'lift{k} rise={r.data.get("rise", 0):.3f} force={r.data.get("force", 0):.2f}'))
            if r.ok:
                pio = r.data['palm_in_obj']; grasp = gl
                break
            self.last_cause = f'lift:{r.cause}'
            yield from S.release_gentle(arm, gl, pre * 0.5)
        if pio is None:
            return Result(False, self.last_cause)
        # re-grip harder before turning the spoon upright
        grasp = grasp + p['squeeze_extra'] * np.array([1.0, 0.0, 1.0, 1.0] * 5)   # v5: flex mask (j1 flex, j2 abduction)
        for _ in range(self.w(8)):
            obs = yield S.cmd(arm.cmd, grasp)
        obs = yield S.cmd(arm.cmd, grasp)
        if p['stage_xy'] is not None:
            # stage: carry the lifted spoon (orientation kept) towards a reachable spot before turning it upright
            # (spoons pushed far to the side end up where the arm cannot turn them)
            S0 = obs.objects['spoon'].copy(); st = np.asarray(p['stage_xy'], float)
            if float(np.linalg.norm(S0[:2, 3] - st)) > p['stage_min_m']:
                G = S0.copy(); G[:2, 3] = st; G[2, 3] += p['stage_dz']
                self.enter('right', 'stage', obs)
                r = yield from S.carry_object(arm, 'spoon', lambda o: G, grasp, pio, 0.03, 15.0, 120,
                                              drop_tol_m=p['drop_tol_m'], drop_force=p['drop_force'])
                self.log.append((self.step, 'right', f'stage ok={r.ok} {r.cause} err={r.data.get("err")}'))
                if r.cause == 'dropped':
                    return Result(False, 'stage:dropped')
                obs = yield S.cmd(arm.cmd, grasp)
        # upright: spoon axis -> author stir axis (pot frame), keep spin; raise
        P, Sp = obs.objects['dutch_oven'], obs.objects['spoon']
        z_goal = (P[:3, :3] @ np.asarray(p['spoon_in_pot'])[:3, :3])[:, 2]
        R_up = align(Sp[:3, 2], z_goal) @ Sp[:3, :3]
        if p['upright_spin']:      # spin about the stir axis so the palm sits on the arm side of the spoon (reachable stir)
            Pm = obs.palm['right']; c = P[:3, 3]
            want = Pm[:3, 3] - c; want[2] = 0.0
            off = R_up @ (np.linalg.inv(Sp) @ Pm)[:3, 3]; off[2] = 0.0
            if np.linalg.norm(want) > 1e-3 and np.linalg.norm(off) > 1e-3:
                ang = math.atan2(np.cross(off, want)[2], off @ want)
                ang = float(np.clip(ang, -math.radians(p['upright_spin_max']), math.radians(p['upright_spin_max'])))
                from scipy.spatial.transform import Rotation as Rot
                R_up = Rot.from_rotvec(z_goal / np.linalg.norm(z_goal) * ang).as_matrix() @ R_up
                self.log.append((self.step, 'right', f'upright spin {math.degrees(ang):.0f}'))
        up = Sp.copy(); up[:3, :3] = R_up; up[2, 3] += p['up_clear_m']
        self.enter('right', 'upright', obs)
        r = yield from S.carry_object(arm, 'spoon', lambda o: up, grasp, pio, 0.02, 8.0, p['upright_timeout'],
                                      obj_rot=math.radians(p['upright_rot_deg']), drop_tol_m=p['drop_tol_m'], drop_force=p['drop_force'])
        obs = yield S.cmd(arm.cmd, grasp)
        ax_err = math.degrees(math.acos(float(np.clip(obs.objects['spoon'][:3, 2] @ z_goal, -1, 1))))
        self.log.append((self.step, 'right', f'upright ok={r.ok} {r.cause} axis_err={ax_err:.0f} err={r.data.get("err")}'))
        if not r.ok and not (r.cause == 'timeout' and ax_err < p['upright_accept_deg']):
            return Result(False, f'upright:{r.cause}')
        if not r.ok:                                  # soft accept: keep the reached orientation for the stir
            R_up = obs.objects['spoon'][:3, :3].copy()
        pio = np.linalg.inv(obs.objects['spoon']) @ obs.palm['right']      # re-measure the grip after the turn (pivot)

        th_off = [None]
        fix_rot = [False]

        def head_goal(o, dz):
            c = o.objects['dutch_oven'][:3, 3]
            h = (o.objects['spoon'] @ np.r_[HEAD_LOCAL, 1])[:3] - c
            th = math.atan2(h[1], h[0]) if th_off[0] is None else th_off[0]   # fixed angle while re-positioning
            tgt = c + np.array([p['stir_radius_m'] * math.cos(th), p['stir_radius_m'] * math.sin(th), p['stir_dz_m'] + dz])
            R = o.objects['spoon'][:3, :3] if (p['over_free_rot'] and not fix_rot[0]) else R_up   # free: position only, keep the held tilt
            G = np.eye(4); G[:3, :3] = R; G[:3, 3] = tgt - R @ HEAD_LOCAL
            return G
        self.enter('right', 'over', obs)
        r = yield from S.carry_object(arm, 'spoon', lambda o: head_goal(o, p['over_clear_m']), grasp, pio, 0.015, 8.0, 150, obj_lin=p['over_obj_lin'], drop_tol_m=p['drop_tol_m'], drop_force=p['drop_force'])
        self.log.append((self.step, 'right', f'over ok={r.ok} {r.cause} err={r.data.get("err")}'))
        if not r.ok and not (r.cause == 'timeout' and r.data['err'][0] < p['carry_accept_m']):
            return Result(False, f'over:{r.cause}')
        if not r.ok:                                  # soft accept: stir with the orientation the arm reaches
            obs = yield S.cmd(arm.cmd, grasp)
            R_up = obs.objects['spoon'][:3, :3].copy()
        self.enter('right', 'lower', obs)
        for k_low in range(1 + p['lower_retries']):
            r = yield from S.carry_object(arm, 'spoon', lambda o: head_goal(o, 0.0), grasp, pio, 0.012, 8.0, 100, obj_lin=p['lower_obj_lin'], drop_tol_m=p['drop_tol_m'], drop_force=p['drop_force'])
            self.log.append((self.step, 'right', f'lower{k_low} ok={r.ok} {r.cause} err={r.data.get("err")}'))
            if r.ok or r.cause != 'timeout' or r.data['err'][0] < p['carry_accept_m'] or k_low == p['lower_retries']:
                break
            # blocked: rise and come down at another angle around the pot (the hand clears the rim elsewhere)
            obs = yield S.cmd(arm.cmd, grasp)
            h_now = (obs.objects['spoon'] @ np.r_[HEAD_LOCAL, 1])[:3] - obs.objects['dutch_oven'][:3, 3]
            th_off[0] = math.atan2(h_now[1], h_now[0]) + math.radians(p['lower_retry_deg'])
            if p['lower_retry_fixrot']:     # blocked with a tilted shaft: also turn the spoon back to the stir axis (R_up)
                fix_rot[0] = True
            r = yield from S.carry_object(arm, 'spoon', lambda o: head_goal(o, p['over_clear_m'] * 0.5), grasp, pio, 0.02, 10.0, 80, drop_tol_m=p['drop_tol_m'], drop_force=p['drop_force'])
            th_off[0] = None
            if r.cause == 'dropped':
                break
        dz_stir = p['stir_dz_m']
        if not r.ok and r.cause == 'timeout' and p['lower_block_accept'] > 0:
            # blocked on the way down (bowl on the pot bottom / wall): stir at the height reached if the head is inside the pot
            obs = yield S.cmd(arm.cmd, grasp)
            hw = (obs.objects['spoon'] @ np.r_[HEAD_LOCAL, 1])[:3] - obs.objects['dutch_oven'][:3, 3]
            if float(np.hypot(hw[0], hw[1])) < p['lower_block_accept']:
                dz_stir = float(hw[2]) + 0.005
                self.log.append((self.step, 'right', f'lower blocked-accept head_rel={np.round(hw, 3).tolist()} stir_dz={dz_stir:.3f}'))
                r = Result(True, '', r.data)
        if not r.ok and not (r.cause == 'timeout' and r.data['err'][0] < p['carry_accept_m']):
            return Result(False, f'lower:{r.cause}')
        self.enter('right', 'stir', obs)
        prev = [obs.objects['dutch_oven'][:3, 3].copy()]

        def pot_moving(o):           # the spoon is dragging / tipping the pot (> 1 mm per step)
            c = o.objects['dutch_oven'][:3, 3]
            v = float(np.linalg.norm(c - prev[0])); prev[0] = c.copy()
            return v > p['stir_yield_pot']
        if p['over_free_rot']:
            obs = yield S.cmd(arm.cmd, grasp)
            R_up = obs.objects['spoon'][:3, :3].copy()
        r = yield from S.stir_circle(arm, 'spoon', HEAD_LOCAL, (lambda o, c0=obs.objects['dutch_oven'][:3, 3].copy(): c0) if p['stir_fixed_center'] else (lambda o: o.objects['dutch_oven'][:3, 3]), R_up, p['stir_radius_m'],
                                     dz_stir, grasp, pio, p['stir_deg_per_step'], p['stir_total_deg'], p['stir_dir'],
                                     drop_tol_m=p['drop_tol_m'], drop_force=p['drop_force'], yield_force=p['stir_yield_force'],
                                     yield_fn=pot_moving if p['stir_yield_pot'] else None)
        if not r.ok:
            return Result(False, f'stir:{r.cause}')
        return Result(False, 'stir:no_success')


def run_episode(env, wrapped, contract, seed, p, ep_dir, max_steps, png=False, video_stride=0):
    from handson.eef52 import EEF52Control, live_state
    ep_dir.mkdir(parents=True, exist_ok=True)
    reset_episode(env, wrapped, contract, seed, ep_dir)
    s0 = np.asarray(live_state(env)[0], dtype=np.float64)
    runner = Runner(env, OBJECTS, p)
    prog = Program(p, runner)
    obs = runner.obs(0)
    spoon0 = obs.objects['spoon'].copy()
    runner.start({'right': prog.right(), 'left': prog.left()}, obs)
    ctl = EEF52Control(env)
    rec = SubstepRecorder(env)
    cols = {k: [] for k in ('action', 'sub_target', 'sub_q', 'sub_qd', 'pot', 'spoon', 'palm_r', 'palm_l', 'force_l', 'force_r',
                            'stir_deg', 'sectors', 'flags', 'head_r', 'pot_drift')}
    first_success, failure, k, end_wait = None, None, -1, None
    raw = None
    if p.get('record_raw'):
        from t45_raw import RawRecorder
        raw = RawRecorder(env)
    if png:
        from handson.evaluation.cameras import render_probe
        from handson.evaluation.native import capture
        job = dict(task='t45_stir_pot', paper_variant=None)
    n_rendered = 0
    for k in range(max_steps):
        a = runner.action(obs, s0)
        if raw:
            raw.frame()
        eobs, _, term, trunc, info = ctl.step(a)
        if raw:
            raw.command(eobs, prog.stage['right'], prog.stage['left'], env)
        HEARTBEAT[0] = time.monotonic()
        sub = rec.pop()
        obs = runner.obs(k + 1)
        m = dict(env._b320_last_metrics or {})
        cols['action'].append(a.astype(np.float32))
        if sub is not None:
            cols['sub_target'].append(sub['physx_robot_joint_target'].astype(np.float32))
            cols['sub_q'].append(sub['physx_robot_joint_position'].astype(np.float32))
            cols['sub_qd'].append(sub['physx_robot_joint_velocity'].astype(np.float32))
        from cross_dex.handson.skills.core import T_pose
        cols['pot'].append(T_pose(obs.objects['dutch_oven']).astype(np.float32)); cols['spoon'].append(T_pose(obs.objects['spoon']).astype(np.float32))
        cols['palm_r'].append(T_pose(obs.palm['right']).astype(np.float32)); cols['palm_l'].append(T_pose(obs.palm['left']).astype(np.float32))
        cols['force_l'].append(obs.force['left']); cols['force_r'].append(obs.force['right'])
        cols['stir_deg'].append(float(m.get('stir_accumulated_deg', np.nan))); cols['sectors'].append(int(m.get('stir_checkpoint_count', -1)))
        cols['head_r'].append(float(m.get('spoon_radius_m', np.nan))); cols['pot_drift'].append(float(m.get('pot_drift_m', np.nan)))
        cols['flags'].append(np.asarray(env._b320_condition_flags, dtype=bool))
        if info.get('succeed', False):
            first_success = k + 1
            break
        if info.get('failed', False) or trunc:
            failure = 'env:' + str(info.get('terminal_reason') or info.get('truncated_reason') or 'truncated')
            break
        prog.step = k + 1
        runner.advance(obs)
        if png and video_stride and (k + 1) % video_stride == 0:
            from t45_skill import _video_frame
            imgs = render_probe(env, job, ep_dir, k + 1, seed, 'video', capture, save_png=False)
            _video_frame(ep_dir, imgs['main'], k + 1, f'R:{prog.stage["right"]}')
        if png and len(prog.log) > n_rendered and not video_stride:
            for (_, side, name) in prog.log[n_rendered:]:
                if side == 'right' and ':' in name and ' ' not in name:
                    render_probe(env, job, ep_dir, k + 1, seed, name.replace(':', '_'), capture)
            n_rendered = len(prog.log)
        rr = runner.done.get('right')
        if rr is not None:
            end_wait = k if end_wait is None else end_wait
            if not rr.ok or k - end_wait > 60:
                failure = rr.cause or 'right_done'
                break
    rec.close()
    arr = {key: np.asarray(v) for key, v in cols.items()}
    success = first_success is not None
    if raw and success:
        raw.save(ep_dir, dict(success=True, hand_type=p['pd_hand'], reset_seed=int(seed), episode=p['_episode'], construction_seed=p.get('_cs'), skill='t45_paired'))
    if not success and failure is None:
        failure = f'timeout@{prog.stage["right"]}'
    flags = arr['flags'][-1].tolist() if len(arr['flags']) else []
    fl, fr = arr['force_l'], arr['force_r']
    first_l = int(np.argmax(fl >= 0.1)) if (fl >= 0.1).any() else None
    summary = dict(seed=int(seed), version=VERSION, success=success, first_success_step=first_success, steps=k + 1,
                   failure=None if success else failure, mode=None if success else failure.split('@')[0].split(' ')[0],
                   stage_right=prog.stage['right'], stage_left=prog.stage['left'], log=prog.log, final_flags=flags,
                   stir_deg_max=float(np.nanmax(arr['stir_deg'])) if np.isfinite(arr['stir_deg']).any() else None,
                   sectors_max=int(arr['sectors'].max()) if len(arr['sectors']) else None,
                   pot_drift_max=float(np.nanmax(arr['pot_drift'])) if np.isfinite(arr['pot_drift']).any() else None,
                   spoon_lift_max_m=float(arr['spoon'][:, 2].max() - spoon0[2, 3]) if len(arr['spoon']) else None,
                   left_contact_lost=bool(first_l is not None and (fl[first_l:] < 0.05).any()),
                   left_first_contact=first_l, left_lost_step=(first_l + int(np.argmax(fl[first_l:] < 0.05))) if first_l is not None and (fl[first_l:] < 0.05).any() else None,
                   right_contact_seen=bool((fr >= 0.1).any()))
    np.savez_compressed(ep_dir / 'rollout.npz', seed=seed, success=success, s0=s0, params=json.dumps(p), **arr)
    jdump(ep_dir / 'summary.json', summary)
    return summary


HEARTBEAT = [time.monotonic()]


def watchdog(limit_s):
    import os
    import threading

    def loop():
        while True:
            time.sleep(10)
            if time.monotonic() - HEARTBEAT[0] > limit_s:
                print(f'T45 WATCHDOG no progress for {limit_s}s, exiting', flush=True)
                os._exit(3)
    threading.Thread(target=loop, daemon=True).start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--seeds', required=True, help='comma list of reset seeds')
    ap.add_argument('--episodes', default='', help='comma list of author episode names (same order as seeds, for the record)')
    ap.add_argument('--author', required=True); ap.add_argument('--retarget', required=True)
    ap.add_argument('--params', default=None, help='JSON {common:{..}, <hand>:{..}} overriding DEFAULT')
    ap.add_argument('--max-steps', type=int, default=1200)
    ap.add_argument('--eef52', default='', help='author EEF52 commands dir (<episode>.npz) for grasp_mode author')
    ap.add_argument('--states', default='', help='physx_wuji1_states dir for grasp_mode author')
    ap.add_argument('--png', type=int, default=0, help='render main/wrist PNGs at every right-arm stage entry')
    ap.add_argument('--video-stride', type=int, default=0, help='with --png 1: main-camera video frames every N steps instead of stage PNGs')
    a = ap.parse_args()
    p = load_hints(json.loads(json.dumps(DEFAULT)), a.author, a.retarget.format(hand=a.hand))
    if a.params:
        over = json.loads(Path(a.params).read_text())
        p.update(over.get('common', {})); p.update(over.get(a.hand, {}))
    seeds = [int(x) for x in a.seeds.split(',')]
    eps = a.episodes.split(',') if a.episodes else [''] * len(seeds)
    a.out.mkdir(parents=True, exist_ok=True)
    jdump(a.out / f'params_{VERSION}.json', p)
    if p['grasp_mode'] == 'follow':
        load_follow_refs(p['follow_rtref'].format(hand=a.hand))
    watchdog(600)
    env, wrapped, contract = build_env(a.hand, a.out, cameras=a.png > 0)
    try:
        for i, (seed, ep) in enumerate(zip(seeds, eps)):
            t = time.monotonic()
            try:
                p['_episode'] = ep; p['pd_hand'] = a.hand
                if p['grasp_mode'] == 'author':
                    author_path(p, a.eef52, a.states, ep)
                r = run_episode(env, wrapped, contract, seed, p, a.out / f'{ep or "s"}_{seed}', a.max_steps, png=a.png > 0, video_stride=a.video_stride)
            except Exception as exc:
                r = dict(seed=seed, version=VERSION, success=False, failure=f'error:{exc!r}', mode='error', traceback=traceback.format_exc())
                print(r['traceback'], flush=True)
            r['episode'] = ep; r['hand'] = a.hand; r['wall_s'] = round(time.monotonic() - t, 1)
            with open(a.out / 'results.jsonl', 'a') as fh:
                fh.write(json.dumps({k: v for k, v in r.items() if k != 'traceback'}, default=str) + '\n')
            print('T45A EP', json.dumps({k: r.get(k) for k in ('episode', 'seed', 'success', 'failure', 'stage_right', 'spoon_lift_max_m',
                                                             'stir_deg_max', 'sectors_max', 'final_flags', 'wall_s')}, default=str), flush=True)
        print('T45A PROC DONE', flush=True)
    finally:
        import os
        os._exit(0)


if __name__ == '__main__':
    main()
