"""Scripted expert for HandsOn t47_trigger_drill_on_block (PhysX), layout-independent.

Every target is expressed in the drill / wood-block frames read from the live env each step, so one parameter
set serves all layouts. Phases:
  approach  palm -> pre-grasp (grasp pose offset in the drill frame), hand open
  descend   palm -> grasp pose G (palm in drill frame), hand open
  close     hand -> grasp pose (thumb + middle/ring/pinky wrap the handle, index off the trigger)
  lift      drill (as measured, with the measured palm-in-drill G_act) raised by `lift_m`
  carry     drill -> standoff in front of the block's near end face (yaw aligned with the block), palm = D*G_act
  advance   drill pushed along the block axis until the PhysX drill-block contact reports, then `push_m` further
  press     once the task is armed (contact + trigger released), index -> press pose; hold until native success

Records per episode (npz): EEF52 action per control step, per-substep drive targets actually written (read back
from the PhysX trace after every substep), per-substep and per-step measured joint pos/vel, drill/wood poses,
trigger fraction, task stage, contact flags, phase; plus the full t0 trace snapshot for replay.
"""
import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_env, reset_episode, object_poses, body_world, jdump, pose_T, T_pose, SubstepRecorder  # noqa

PHASES = ['demo', 'hook', 'turn', 'approach', 'descend', 'close', 'lift', 'carry', 'advance', 'press', 'done', 'graspapp']
AUTHOR_HAND_KEYS = ('q_hook', 'q_before_grasp', 'q_grasp', 'q_prepress', 'q_press')

# Drill-local geometry (source collision meshes, ycb05): +y barrel/forward, +z up, +x right.
BASE_FRONT_LOCAL = np.array([0.0, 0.042, -0.077])
WOOD_NEAR_FACE_LOCAL = np.array([0.0, -0.100369, 0.0])

DEFAULT = dict(
    # palm (right_palm_link) pose in the drill frame at grasp: palm normal (+x_p) -> -x_d, fingers (+z_p) forward/up
    G_pos=[0.075, -0.100, -0.045],
    G_finger_dir=[0.0, 0.90, 0.43],
    G_normal_dir=[-1.0, 0.0, 0.0],
    pre_offset=[0.07, -0.03, 0.04],     # pre-grasp offset in drill frame
    lift_m=0.02,
    standoff_m=0.03,
    push_m=0.012,
    advance_mps=0.02,
    max_lin_step=0.006, max_rot_step_deg=4.0, hold_lin_step=0.003, hold_rot_step_deg=1.0,
    close_steps=20, settle_steps=10, lift_steps=25, press_ramp=15,
    reach_tol_m=0.012, reach_tol_deg=8.0,
    timeouts=dict(hook=200, turn=150, approach=240, descend=60, carry=200, advance=300, press=400),
    # hand20 (EEF52 order: thumb, index, middle, ring, pinky x (flex, abd, pip/mcp, dip/ip)) in radians
    press_idx_rate=0.01, press_idx_max=1.1, press_sweep_amp=0.25, press_sweep_period=60, press_push_rate=0.0003, press_push_max=0.03,
    hand_open=[0.0] * 20,
    hand_pre=[0.3, -0.4, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0],
    hand_grasp=[1.0, -0.4, 0.5, 0.5,  0.3, 0.0, 0.2, 0.1,  1.3, 0.0, 1.2, 0.8,  1.3, 0.0, 1.2, 0.8,  1.3, 0.0, 1.2, 0.8],
    hand_press=[1.0, -0.4, 0.5, 0.5,  1.1, 0.0, 1.3, 0.9,  1.3, 0.0, 1.2, 0.8,  1.3, 0.0, 1.2, 0.8,  1.3, 0.0, 1.2, 0.8],
    # author imitation (filled by load_author): palm-in-drill grasp G (4x4), drill-in-wood goal (4x4)
    G_T=None, goal_in_wood_T=None,
    pre_back_m=0.06, pre_up_m=0.03,     # pre-grasp: back off along -palm normal and up (drill frame z)
    # approach via points (palm position in the drill frame, orientation = grasp G): pass behind the drill (-y_d)
    # and come to its right side, as the Wuji1 demos do (palm path x_d -0.2 -> +0.08 at y_d ~ -0.2)
    via_behind_y=-0.22, via_up_m=0.06, via_tol_m=0.025,
    # drill turn before the grasp (67/100 Wuji1 demos): palm hooks the back-left of the handle and turns the drill
    # clockwise about a pivot near its base until its forward axis reaches the demos' grasp yaw (world, deg)
    hook_T=None, turn_pivot=[0.036, 0.073, -0.086], turn_yaw_deg=29.0, turn_rate_deg=1.5, turn_tol_deg=6.0,
    hook_up_m=0.06,
    # turn template (author_turn_template.json): palm poses in the drill-t0 frame, played at `tpl_slow` steps/frame
    tpl_palm=None, tpl_hand=None, tpl_slow=2,
    # per-layout demo templates (author_templates.json + retargeted hands): replay the nearest Wuji1 demo's
    # pre-grasp motion (turn in the drill-t0 frame, then reach in the live drill frame) up to its grasp frame
    demo_turn_mode='d0_shift', demo_shift_gain=1.0, demo_track_tol=0.02, demo_max_wait=20,
    demo_yaw_lead_deg=3.0, demo_tilt_guard_deg=5.0, demo_turn_dz=-0.01, demo_turn_settle_deg=5.0, demo_turn_redo_deg=15.0, demo_turn_redo_max=2, demo_turn_redo_back=10, demo_turn_in_m=0.0, demo_block_lag_m=0.02, demo_block_max_m=0.04, demo_end_wait=40, demo_preapproach=True, demo_pre_back_m=0.04, demo_pre_up_m=0.03, demo_pre_open=0.3, demo_pre_lift_m=0.0, regrasp_max=0, grasp_bank_yaw_w=0.003, demo_pre_steps=80,
    demo_templates=None, demo_hands=None, demo_slow=2, demo_yaw_w=0.003, squeeze_close=0.5,
    approach_hand_frac=0.3,             # approach with this fraction of the author pre-grasp hand shape
    squeeze=[0.0] * 20,                 # added to the author grasp/press joints (commanded beyond measured contact)
    goal_back_m=0.04, goal_up_m=0.02,   # carry target = author goal backed off from the block (horizontal) and raised
)


def load_demo_templates(params, templates_path, retarget_path):
    rt = json.loads(Path(retarget_path).read_text())
    X = np.asarray(rt['X_palm_offset'])
    tpls = json.loads(Path(templates_path).read_text())
    for e in tpls:
        e['palm_in_drill0'] = [(np.asarray(m) @ X).tolist() for m in e['palm_in_drill0']]   # drill_in_drill0 unchanged
        e['palm_in_drill'] = [(np.asarray(m) @ X).tolist() for m in e['palm_in_drill']]
    params['demo_templates'] = tpls
    params['demo_hands'] = rt['templates']
    params.setdefault('author_source', {})['templates'] = str(templates_path)
    return params


def load_grasp_bank(params, templates_path, retarget_path):
    """Author grasps of all demos: (drill pose at the end of the demo's turn in world: x, y, yaw) -> palm in drill at the
    grasp (palm offset X applied). Used to pick a reachable author grasp for the drill pose we actually ended up with."""
    X = np.asarray(json.loads(Path(retarget_path).read_text())['X_palm_offset'])
    bank = []
    for e in json.loads(Path(templates_path).read_text()):
        if not e['palm_in_drill'] and not e['palm_in_drill0']:
            continue
        x0, y0, yaw0 = e['drill0']
        th = math.radians(yaw0 - 90.0)
        D0 = np.eye(4); D0[:3, :3] = R.from_euler('z', th).as_matrix(); D0[:2, 3] = (x0, y0)
        Dg = D0 @ np.asarray(e['drill_in_drill0'][min(e['turn_end'], len(e['drill_in_drill0']) - 1)], float)
        G = np.asarray(e['palm_in_drill'][-1] if e['palm_in_drill'] else e['palm_in_drill0'][-1], float) @ X
        bank.append(dict(episode=e['episode'], x=float(Dg[0, 3]), y=float(Dg[1, 3]), yaw=math.degrees(yaw_of(Dg)), G=G.tolist()))
    params['grasp_bank'] = bank
    params.setdefault('author_source', {})['grasp_bank'] = str(templates_path)
    return params


def nearest_grasp(params, D):
    x, y, yaw = D[0, 3], D[1, 3], math.degrees(yaw_of(D))
    def dist(b):
        return math.hypot(b['x'] - x, b['y'] - y) + params['grasp_bank_yaw_w'] * abs((b['yaw'] - yaw + 180) % 360 - 180)
    return min(params['grasp_bank'], key=dist)


BULKY = ('demo_templates', 'demo_hands', 'tpl_palm', 'tpl_hand', 'grasp_bank')


def slim(params):
    return {k: v for k, v in params.items() if k not in BULKY}


def nearest_template(params, D):
    x, y, yaw = D[0, 3], D[1, 3], math.degrees(yaw_of(D))
    best, bd = None, 1e9
    for e in params['demo_templates']:
        dx, dy, dyaw = x - e['drill0'][0], y - e['drill0'][1], (yaw - e['drill0'][2] + 180) % 360 - 180
        dist = math.hypot(dx, dy) + params['demo_yaw_w'] * abs(dyaw)
        if dist < bd:
            best, bd = e, dist
    return best, bd


def load_author(params, keyframes_path, retarget_path, template_path=None):
    """Object-relative targets from the released Wuji1 demos (aggregate over all t47 episodes), retargeted."""
    kf = json.loads(Path(keyframes_path).read_text())['aggregate']
    rt = json.loads(Path(retarget_path).read_text())
    params['author_source'] = dict(keyframes=str(keyframes_path), retarget=str(retarget_path), n=json.loads(Path(keyframes_path).read_text())['n'])
    X = np.asarray(rt['X_palm_offset'])
    params['G_T'] = (np.asarray(kf['palm_in_drill_grasp']['T']) @ X).tolist()
    if 'hook_in_drill' in kf:
        params['hook_T'] = (np.asarray(kf['hook_in_drill']['T']) @ X).tolist()
        params['turn_pivot'] = kf['turn_pivot_in_drill']['median']
        params['turn_yaw_deg'] = kf['yaw_at_grasp_turned_deg']['median']
    params['goal_in_wood_T'] = np.asarray(kf['drill_in_wood_prepress']['T']).tolist()
    q = {k: np.asarray(rt['keyframes'][k]['q']) for k in AUTHOR_HAND_KEYS}
    sq = np.asarray(params['squeeze'])
    params['hand_pre'] = q['q_before_grasp'].tolist()
    params['hand_hook'] = q['q_hook'].tolist()
    if template_path and 'template' in rt:
        tpl = json.loads(Path(template_path).read_text())
        params['tpl_palm'] = [(np.asarray(m) @ X).tolist() for m in tpl['palm_in_drill0']]
        params['tpl_hand'] = rt['template']['hand20']
        params['author_source']['template'] = dict(path=str(template_path), episode=tpl['episode'])
    params['hand_grasp'] = (q['q_grasp'] + sq).tolist()
    params['hand_prepress'] = (q['q_prepress'] + sq).tolist()
    params['hand_press'] = (q['q_press'] + sq).tolist()
    return params


def frame_from_dirs(finger, normal):
    z = np.asarray(finger, float); z /= np.linalg.norm(z)
    x = np.asarray(normal, float); x = x - z * np.dot(x, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def make_G(p):
    if p.get('G_T') is not None:
        return np.asarray(p['G_T'], float)
    G = np.eye(4)
    G[:3, :3] = frame_from_dirs(p['G_finger_dir'], p['G_normal_dir'])
    G[:3, 3] = p['G_pos']
    return G


def offset_T(v):
    m = np.eye(4); m[:3, 3] = v; return m


def step_towards(cur, goal, max_lin, max_rot):
    """Rate-limit a 4x4 pose target."""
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


def yaw_of(m):
    f = m[:3, 1]
    return math.atan2(f[1], f[0])


def drill_goal(D, W, p, extra=0.0):
    """Drill pose with its forward axis along the block axis, base front `standoff - extra` before the near face."""
    fwd_w = W[:3, 1].copy(); fwd_w[2] = 0; fwd_w /= np.linalg.norm(fwd_w)
    dyaw = math.atan2(fwd_w[1], fwd_w[0]) - yaw_of(D)
    Rg = R.from_euler('z', dyaw).as_matrix() @ D[:3, :3]
    face = (W @ np.r_[WOOD_NEAR_FACE_LOCAL, 1.0])[:3]
    base = Rg @ BASE_FRONT_LOCAL
    goal = np.eye(4); goal[:3, :3] = Rg
    goal[:3, 3] = face - base - fwd_w * (p['standoff_m'] - extra)
    goal[2, 3] = D[2, 3]
    return goal, fwd_w


class Skill:
    def __init__(self, env, params, rng):
        self.env, self.p, self.rng = env, dict(params), rng   # shallow copy: per-episode grasp keys are reassigned
        self.G = make_G(params)
        self.phase = 'demo' if params.get('demo_templates') else 'turn' if params.get('tpl_palm') is not None else ('hook' if params.get('hook_T') is not None else 'approach')
        self.tpl_k = 0
        self.t_phase = 0
        self.palm_cmd = None
        self.hand = np.asarray(params['hand_open'], float)
        self.events = []
        self.press_k = 0
        self.advance_extra = 0.0
        self.contact_extra = None
        self.via_i = 0

    def vias(self, D):
        """Palm via poses (world) for the approach, all with the grasp orientation, ending at the pre-grasp."""
        p = self.p
        g = D @ self.G
        pre = self.pregrasp(D)
        if not hasattr(self, 'palm0_d'):
            self.palm0_d = (np.linalg.inv(D) @ self.palm_cmd)[:3, 3]
        out = []
        gd = self.G[:3, 3]
        up = gd[2] + p['via_up_m']
        x0 = self.palm0_d[0]
        if x0 < gd[0] - 0.05:   # palm starts on the other side of the drill: go around behind it
            for x in (x0, gd[0] + p['pre_back_m']):
                m = g.copy(); m[:3, 3] = (D @ np.r_[x, p['via_behind_y'], up, 1.0])[:3]; out.append(m)
        elif self.palm0_d[1] < gd[1] - 0.05:   # palm behind the handle (after the turn): come forward along its right side
            m = g.copy(); m[:3, 3] = (D @ np.r_[gd[0] + 0.01, self.palm0_d[1], gd[2] + 0.01, 1.0])[:3]; out.append(m)
        m = pre.copy(); m[:3, 3] += D[:3, 2] * (p['via_up_m'] - p['pre_up_m']); out.append(m)
        out.append(pre)
        return out

    def pregrasp(self, D):
        g = D @ self.G
        pre = g.copy()
        pre[:3, 3] += -g[:3, 0] * self.p['pre_back_m'] + D[:3, 2] * self.p['pre_up_m']
        return pre

    def drill_target(self, W, extra=0.0):
        """Author drill-in-wood goal, backed off horizontally from the block by goal_back_m - extra, raised by goal_up_m*(remaining)."""
        p = self.p
        if p.get('goal_in_wood_T') is None:
            return drill_goal(self.Dcmd, W, p, extra=extra)[0]
        g = W @ np.asarray(p['goal_in_wood_T'], float)
        away = g[:3, 3] - W[:3, 3]; away[2] = 0; away /= max(np.linalg.norm(away), 1e-6)
        back = p['goal_back_m'] - extra
        g[:3, 3] += away * back + np.array([0, 0, p['goal_up_m'] * max(back, 0.0) / max(p['goal_back_m'], 1e-6)])
        return g

    def set_phase(self, name, step):
        self.events.append((step, self.phase, name))
        self.phase, self.t_phase = name, 0

    def _begin_close(self, e, D, goal, step):
        p = self.p
        # grasp: the demo's own final hand + squeeze, palm held in the live drill frame
        self.G = getattr(self, 'app_G', None)
        if self.G is None:
            self.G = np.asarray(e['palm_in_drill'][-1], float) if e['palm_in_drill'] else np.linalg.inv(D) @ goal
        hg = self.demo_hand[-1] + p['squeeze_close'] * np.r_[1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1]
        p['hand_pre'] = self.demo_hand[-1].tolist()
        p['hand_grasp'] = hg.tolist()
        # keep this grasp while carrying; for the press only the index changes (demos: index flexes onto the trigger)
        hp = hg.copy(); hp[4:8] = np.asarray(p['hand_press'])[4:8]
        p['hand_prepress'] = hg.tolist()
        p['hand_press'] = hp.tolist()
        if e.get('press_drill_in_wood') is not None and p.get('demo_press_pose', True):
            p['goal_in_wood_T'] = e['press_drill_in_wood']   # this demo's own drill pose at its trigger press
        self.D_close = D.copy()
        self.set_phase('close', step)

    def phase_regrasp_ok(self):
        return hasattr(self, 'demo') and self.p.get('demo_preapproach', False)

    def act(self, step, s_meas, m):
        p, env = self.p, self.env
        drill, wood = object_poses(env)
        D, W = pose_T(drill), pose_T(wood)
        palm = pose_T(body_world(env, 'right', 'right_palm_link'))
        if self.palm_cmd is None:
            self.palm_cmd = palm.copy()
        maxl, maxr = p['max_lin_step'], math.radians(p['max_rot_step_deg'])
        if self.phase in ('carry', 'advance', 'press'):
            # holding the drill: move/turn slowly so it does not slip in the hand (iter16: 30-45 deg slip while carrying)
            maxl, maxr = p['hold_lin_step'], math.radians(p['hold_rot_step_deg'])
        to = p['timeouts']
        ph = self.phase
        goal = self.palm_cmd
        if (ph == 'demo' and p['demo_preapproach'] and hasattr(self, 'turn_end_eff')
                and min(self.tpl_k // p['demo_slow'], self.demo['end']) > self.turn_end_eff):
            # turn done: leave the demo frames and approach the demo's own grasp pose from above/behind
            self.set_phase('graspapp', step); ph = 'graspapp'; self.app_stage = 0
        if ph == 'demo':
            if not hasattr(self, 'demo'):
                self.demo, self.demo_dist = nearest_template(p, D)
                self.demo_D0 = D.copy()
                self.demo_hand = np.asarray(p['demo_hands'][self.demo['episode']], float)
                self.events.append((step, 'template', self.demo['episode']))
            e = self.demo
            i = min(self.tpl_k // p['demo_slow'], e['end'])
            if not hasattr(self, 'turn_end_eff'):
                # the demo's turn is over once its drill yaw settles (within 5 deg of the pre-grasp yaw); after that
                # the palm follows the demo relative to the live drill (no further pushing of the drill)
                ys = [math.degrees(math.atan2(np.asarray(m)[1, 1], np.asarray(m)[0, 1])) for m in e['drill_in_drill0']]
                yf = ys[-1] if ys else 0.0
                self.turn_end_eff = next((k for k, y in enumerate(ys) if abs((y - yf + 180) % 360 - 180) < p['demo_turn_settle_deg']), e['turn_end'])
            if i <= self.turn_end_eff:
                # yaw sync: if the real drill has already turned as far as the demo's drill at a later frame,
                # jump the demo clock there (pushing on would over-rotate / tip it)
                if not hasattr(self, 'demo_yaw'):
                    self.demo_yaw = [math.degrees(math.atan2(np.asarray(m)[1, 1], np.asarray(m)[0, 1])) for m in e['drill_in_drill0']]
                dy_ours = ((math.degrees(yaw_of(D)) - math.degrees(yaw_of(self.demo_D0))) + 180) % 360 - 180
                dy0 = self.demo_yaw[0]
                rel = lambda y: (y - dy0 + 180) % 360 - 180
                sg = -1.0 if rel(self.demo_yaw[self.turn_end_eff]) < 0 else 1.0   # demo turn direction
                j = i
                while j < self.turn_end_eff and sg * rel(self.demo_yaw[j]) < sg * dy_ours - p['demo_yaw_lead_deg']:
                    j += 1
                if j > i:
                    self.tpl_k = j * p['demo_slow']; i = j
                # under-turned at the end of the demo turn: re-anchor the demo at the frame whose drill yaw matches ours
                # and push again (the turn is what makes the author grasp reachable)
                self.rewinds = getattr(self, 'rewinds', 0)
                dy_end = rel(self.demo_yaw[self.turn_end_eff])
                if i >= self.turn_end_eff and sg * (dy_end - dy_ours) > p['demo_turn_redo_deg'] and self.rewinds < p['demo_turn_redo_max']:
                    j0 = next((k for k in range(self.turn_end_eff + 1) if sg * rel(self.demo_yaw[k]) >= sg * dy_ours), 0)
                    j0 = max(0, j0 - p['demo_turn_redo_back'])
                    self.demo_D0 = D @ np.linalg.inv(np.asarray(e['drill_in_drill0'][j0], float))
                    self.tpl_k = j0 * p['demo_slow']; i = j0; self.rewinds += 1
                    self.events.append((step, 'turn_redo', int(j0)))
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, D[2, 2]))))
            Gend = np.asarray(e['palm_in_drill'][-1], float) if e['palm_in_drill'] else None
            holding = Gend is not None and np.linalg.norm((np.linalg.inv(D) @ palm)[:3, 3] - Gend[:3, 3]) < 0.06
            self.fallen = getattr(self, 'fallen', 0) + 1 if (tilt > 60 and not holding) else 0
            if self.fallen > 30:   # the drill fell over before the grasp: give up early (saves rollout time)
                self.set_phase('done', step)
            if i > self.turn_end_eff and i <= e['turn_end']:
                Dd = np.asarray(e['drill_in_drill0'][i], float)
                goal = D @ np.linalg.inv(Dd) @ np.asarray(e['palm_in_drill0'][i], float)
            elif i <= e['turn_end']:
                # turn segment: palm relative to a virtual drill at the live drill position whose orientation follows
                # the demo's drill rotation from t0 (pushes toward the demo's yaw without drifting off the real drill)
                Dd = np.asarray(e['drill_in_drill0'][i], float)
                P0 = np.asarray(e['palm_in_drill0'][i], float)
                mode = p['demo_turn_mode']
                if mode == 'virtual':
                    V = np.eye(4); V[:3, :3] = self.demo_D0[:3, :3] @ Dd[:3, :3]; V[:3, 3] = D[:3, 3]
                    goal = V @ np.linalg.inv(Dd) @ P0
                else:
                    # demo palm in the drill-t0 frame; with 'd0_shift' the position also follows how far the real
                    # drill is from where the demo's drill was at this frame (horizontal only)
                    goal = self.demo_D0 @ P0
                    if mode == 'd0_shift':
                        off = D[:3, 3] - (self.demo_D0 @ Dd)[:3, 3]
                        off[2] = 0.0
                        goal[:3, 3] += p['demo_shift_gain'] * off
            else:
                goal = D @ np.asarray(e['palm_in_drill'][i - e['turn_end'] - 1], float)
            # tilt guard: the drill starts to tip -> raise the palm (and hold the clock) until it settles back
            self.tilt_up = getattr(self, 'tilt_up', 0.0)
            if tilt > p['demo_tilt_guard_deg']:
                self.tilt_up = min(self.tilt_up + 0.006, 0.05)
            else:
                self.tilt_up = max(self.tilt_up - 0.002, 0.0)
            goal = goal.copy()
            if i <= self.turn_end_eff:
                goal[2, 3] += p['demo_turn_dz']
                if p['demo_turn_in_m']:
                    # push from closer to the drill (hands whose fingers end up only poking the drill base)
                    tw = D[:3, 3] - goal[:3, 3]; tw[2] = 0.0
                    goal[:3, 3] += tw / max(np.linalg.norm(tw), 1e-6) * p['demo_turn_in_m']          # push lower on the drill than the demo (wider base, less tipping)
            away = goal[:3, 3] - D[:3, 3]; away[2] = 0.0; away /= max(np.linalg.norm(away), 1e-6)
            goal[:3, 3] += away * self.tilt_up             # tipping: back the palm off horizontally
            # block guard (after the turn): the hand is stuck against the drill -> back off and come over it
            self.block_off = getattr(self, 'block_off', 0.0)
            if i > self.turn_end_eff and pose_err(palm, self.palm_cmd)[0] > p['demo_block_lag_m']:
                self.block_off = min(self.block_off + 0.003, p['demo_block_max_m'])
            else:
                self.block_off = max(self.block_off - 0.0015, 0.0)
            goal[:3, 3] += away * self.block_off; goal[2, 3] += 0.5 * self.block_off
            self.hand = self.demo_hand[i]
            # time-warp: advance the demo clock only while the arm keeps up (or after a bounded wait)
            lag = pose_err(palm, goal)[0]
            self.demo_wait = getattr(self, 'demo_wait', 0)
            if lag < p['demo_track_tol'] or self.demo_wait >= p['demo_max_wait']:
                self.tpl_k += 1
                self.demo_wait = 0
            else:
                self.demo_wait += 1
            self.end_wait = getattr(self, 'end_wait', 0) + (1 if i == e['end'] else 0)
            if i == e['end'] and (pose_err(palm, goal)[0] < p['reach_tol_m'] or self.end_wait > p['demo_end_wait']):
                self._begin_close(e, D, goal, step)
        elif ph == 'hook':
            if not hasattr(self, 'hook_vias'):
                H = np.asarray(p['hook_T'], float)
                h = D @ H
                up = h.copy(); up[:3, 3] += D[:3, 2] * p['hook_up_m']
                self.hook_vias = [up, h]
                self.hook_i = 0
            if self.hook_i == 0 and np.linalg.norm(palm[:3, 3] - self.hook_vias[0][:3, 3]) < p['via_tol_m']:
                self.hook_i = 1
            goal = self.hook_vias[self.hook_i]
            self.hand = p['approach_hand_frac'] * np.asarray(p['hand_hook'], float) if self.hook_i == 0 else np.asarray(p['hand_hook'], float)
            e = pose_err(palm, goal)
            if (self.hook_i == 1 and e[0] < p['reach_tol_m'] * 1.5) or self.t_phase >= to.get('hook', 200):
                self.turn_D0, self.turn_palm0, self.turn_a = D.copy(), self.palm_cmd.copy(), 0.0
                self.turn_min = math.radians(((p['turn_yaw_deg'] - math.degrees(yaw_of(D)) + 180) % 360 - 180) - 20.0)
                self.set_phase('turn', step)
        elif ph == 'turn' and p.get('tpl_palm') is not None:
            # replay the Wuji1 demo's pre-grasp turn: palm poses in the drill-t0 frame, retargeted hand joints
            if not hasattr(self, 'tpl_D0'):
                self.tpl_D0 = D.copy()
            i = min(self.tpl_k // p['tpl_slow'], len(p['tpl_palm']) - 1)
            goal = self.tpl_D0 @ np.asarray(p['tpl_palm'][i], float)
            self.hand = np.asarray(p['tpl_hand'][i], float)
            self.tpl_k += 1
            if (i == len(p['tpl_palm']) - 1 and pose_err(palm, goal)[0] < p['reach_tol_m']) or self.t_phase >= to.get('turn', 150) + len(p['tpl_palm']) * p['tpl_slow']:
                self.palm0_d = (np.linalg.inv(D) @ palm)[:3, 3]
                self.set_phase('approach', step)
        elif ph == 'turn':
            # rotate the commanded palm about the pivot's vertical axis (pivot fixed at its turn-start world point)
            yaw_now = math.degrees(yaw_of(D))
            dyaw = (p['turn_yaw_deg'] - yaw_now + 180) % 360 - 180
            if dyaw < 0 and self.turn_a > self.turn_min:
                self.turn_a -= math.radians(p['turn_rate_deg'])
            piv = (self.turn_D0 @ np.r_[p['turn_pivot'], 1.0])[:3]
            Rz = R.from_euler('z', self.turn_a).as_matrix()
            goal = self.turn_palm0.copy()
            goal[:3, :3] = Rz @ self.turn_palm0[:3, :3]
            goal[:3, 3] = piv + Rz @ (self.turn_palm0[:3, 3] - piv)
            self.hand = np.asarray(p['hand_hook'], float)
            if abs(dyaw) < p['turn_tol_deg'] or self.t_phase >= to.get('turn', 150):
                self.palm0_d = (np.linalg.inv(D) @ palm)[:3, 3]
                self.set_phase('approach', step)
        elif ph == 'approach':
            vias = self.vias(D)
            while self.via_i < len(vias) - 1 and np.linalg.norm(palm[:3, 3] - vias[self.via_i][:3, 3]) < p['via_tol_m']:
                self.via_i += 1
            goal = vias[self.via_i]
            self.hand = p['approach_hand_frac'] * np.asarray(p['hand_pre'], float)
            e = pose_err(palm, goal)
            if (self.via_i == len(vias) - 1 and e[0] < p['reach_tol_m'] * 1.5 and e[1] < p['reach_tol_deg'] * 1.5) or self.t_phase >= to['approach']:
                self.set_phase('descend', step)
        elif ph == 'descend':
            goal = D @ self.G
            self.hand = np.asarray(p['hand_pre'], float)
            e = pose_err(palm, goal)
            if (e[0] < p['reach_tol_m'] * 0.6 and e[1] < p['reach_tol_deg']) or self.t_phase >= to['descend']:
                self.D_close = D.copy()
                self.set_phase('close', step)
        elif ph == 'graspapp':
            e = self.demo
            if not hasattr(self, 'app_G'):
                if p.get('grasp_bank'):
                    # the author grasp from the demo whose drill (after its turn) was posed most like ours now
                    b = nearest_grasp(p, D); self.app_G = np.asarray(b['G'], float)
                    self.events.append((step, 'grasp_from', b['episode']))
                else:
                    self.app_G = np.asarray(e['palm_in_drill'][-1] if e['palm_in_drill'] else e['palm_in_drill0'][-1], float)
            G = self.app_G
            Gw = D @ G
            self.hand = p['demo_pre_open'] * self.demo_hand[-1]
            away = Gw[:3, 3] - D[:3, 3]; away[2] = 0.0; away /= max(np.linalg.norm(away), 1e-6)
            if self.app_stage == 0 and p['demo_pre_lift_m'] <= 0:
                self.app_up = palm.copy(); self.app_stage = 1
            if self.app_stage == 0:
                # lift straight up off the drill (no sweep through it) and turn the hand to the grasp orientation
                if not hasattr(self, 'app_up'):
                    self.app_up = palm.copy(); self.app_up[2, 3] += p['demo_pre_lift_m']
                goal = self.app_up.copy(); goal[:3, :3] = Gw[:3, :3]
                if pose_err(palm, goal)[0] < p['reach_tol_m'] or self.t_phase >= p['demo_pre_steps']:
                    self.app_stage = 1; self.t_phase = 0
            elif self.app_stage == 1:
                goal = Gw.copy(); goal[:3, 3] += away * p['demo_pre_back_m']
                goal[2, 3] = max(goal[2, 3] + p['demo_pre_up_m'], self.app_up[2, 3])
                if pose_err(palm, goal)[0] < p['reach_tol_m'] or self.t_phase >= p['demo_pre_steps']:
                    self.app_stage = 2; self.t_phase = 0
            else:
                goal = Gw
                if pose_err(palm, goal)[0] < p['reach_tol_m'] or self.t_phase >= p['demo_pre_steps']:
                    self._begin_close(e, D, goal, step)
                    p['hand_pre'] = self.hand.tolist()   # close from the open pre-grasp hand
        elif ph == 'close':
            goal = self.D_close @ self.G
            a = min(1.0, (self.t_phase + 1) / p['close_steps'])
            self.hand = (1 - a) * np.asarray(p['hand_pre']) + a * np.asarray(p['hand_grasp'])
            if self.t_phase >= p['close_steps'] + p['settle_steps']:
                self.G_act = np.linalg.inv(D) @ self.palm_cmd   # commanded palm held w.r.t. measured drill
                self.D_lift0 = D.copy()
                self.set_phase('lift', step)
        elif ph == 'lift':
            Dg = self.D_lift0.copy(); Dg[2, 3] += p['lift_m'] * min(1.0, (self.t_phase + 1) / p['lift_steps'])
            goal = Dg @ self.G_act
            self.Dcmd = Dg
            if self.t_phase >= p['lift_steps'] + 5:
                # grip check: the drill must have come up with the hand; otherwise open and grasp again
                held = (D[2, 3] - self.D_lift0[2, 3]) > 0.3 * p['lift_m']
                self.regrasps = getattr(self, 'regrasps', 0)
                if not held and self.phase_regrasp_ok() and self.regrasps < p['regrasp_max']:
                    self.regrasps += 1
                    self.events.append((step, 'regrasp', self.regrasps))
                    for k in ('app_up',):
                        if hasattr(self, k): delattr(self, k)
                    self.app_stage = 0
                    self.set_phase('graspapp', step)
                else:
                    self.set_phase('carry', step)
        elif ph == 'carry':
            Dg = self.drill_target(W)
            self.Dcmd = step_towards(self.Dcmd, Dg, maxl, maxr)
            goal = self.Dcmd @ self.G_act
            e = pose_err(self.Dcmd, Dg)
            if (e[0] < 1e-3 and e[1] < 0.5 and pose_err(palm, goal)[0] < p['reach_tol_m']) or self.t_phase >= to['carry']:
                self.set_phase('advance', step)
        elif ph in ('advance', 'press'):
            contact = bool(m.get('wood_drill_contact', False))
            if self.contact_extra is None:
                if contact:
                    self.contact_extra = self.advance_extra
                else:
                    self.advance_extra += p['advance_mps'] / 30.0
            target_extra = self.advance_extra if self.contact_extra is None else self.contact_extra + p['push_m']
            Dg = self.drill_target(W, extra=target_extra)
            self.Dcmd = step_towards(self.Dcmd, Dg, maxl, maxr)
            goal = self.Dcmd @ self.G_act
            if ph == 'advance':
                if 'hand_prepress' in p:
                    self.hand = np.asarray(p['hand_prepress'], float)
                if (self.contact_extra is not None and int(m.get('stage', 0)) == 3) or self.t_phase >= to['advance']:
                    self.set_phase('press', step)
            else:
                if not contact and self.contact_extra is not None:
                    self.contact_extra += 0.001  # lost contact while pressing: push a little further
                # keep loading the drill into the block while pressing (contact flickers when the index pulls)
                if self.contact_extra is not None:
                    self.press_push = getattr(self, 'press_push', 0.0)
                    if self.press_push < p['press_push_max']:
                        self.press_push += p['press_push_rate']; self.contact_extra += p['press_push_rate']
                if int(m.get('stage', 0)) != 3 and float(m.get('trigger_fraction', 0) or 0) > 0.2:
                    # not armed (contact lost / pressed too early): release the index and wait for the re-arm,
                    # as the predicate requires a release while touching the wood before a press counts
                    self.press_k = 0; self.idx_extra = 0.0
                    if 'hand_prepress' in p:
                        self.hand = np.asarray(p['hand_prepress'], float)
                    goal = self.Dcmd @ self.G_act
                    self.palm_cmd = step_towards(self.palm_cmd, goal, maxl, maxr)
                    self.t_phase += 1
                    if self.t_phase >= to['press']:
                        self.set_phase('done', step)
                    pose = T_pose(self.palm_cmd)
                    a = np.asarray(s_meas, dtype=np.float64).copy()
                    a[:3] = pose[:3]; a[3:6] = R.from_quat(pose[[4, 5, 6, 3]]).as_rotvec(); a[6:26] = self.hand
                    return a
                self.press_k += 1
                a = min(1.0, self.press_k / p['press_ramp'])
                h0 = np.asarray(p.get('hand_prepress', p['hand_grasp']))
                self.hand = (1 - a) * h0 + a * np.asarray(p['hand_press'])
                # closed-loop squeeze: keep curling the index (mcp, pip, dip) until the trigger is pressed
                self.idx_extra = getattr(self, 'idx_extra', 0.0)
                if a >= 1.0 and float(m.get('trigger_fraction', 0) or 0) < 0.85:
                    self.idx_extra = min(self.idx_extra + p['press_idx_rate'], p['press_idx_max'])
                self.hand = self.hand.copy()
                self.hand[[4, 6, 7]] += self.idx_extra
                if self.idx_extra >= p['press_idx_max'] - 1e-9:
                    # fully curled but the trigger is not in: sweep the index sideways to find it
                    self.sweep_k = getattr(self, 'sweep_k', 0) + 1
                    self.hand[5] += p['press_sweep_amp'] * math.sin(self.sweep_k * 2 * math.pi / p['press_sweep_period'])
                if self.t_phase >= to['press']:
                    self.set_phase('done', step)
        self.palm_cmd = step_towards(self.palm_cmd, goal, maxl, maxr)
        self.t_phase += 1
        pose = T_pose(self.palm_cmd)
        a = np.asarray(s_meas, dtype=np.float64).copy()   # left arm/hand held at the measured t0 state
        a[:3] = pose[:3]
        a[3:6] = R.from_quat(pose[[4, 5, 6, 3]]).as_rotvec()
        a[6:26] = self.hand
        return a


def _fast_main(env):
    """Main (head) camera only, one render product, for the comparison video (the paper capture renders all three views
    six passes each, about 10x slower). Physics is not stepped."""
    from handson.evaluation.cameras import SENSORS, role_render_products, has_frame
    cameras = env._cameras
    cam = cameras[SENSORS['main']]
    textures = role_render_products(cameras)
    for role, tex in textures.items():
        tex.set_updates_enabled(role == 'main')
    try:
        for _ in range(4):
            env._sim.render()
            if has_frame(cam):
                cam.update(0.0, force_recompute=True)
        return cam.data.output['rgb'][0].detach().cpu().numpy()[..., :3]
    finally:
        for tex in textures.values():
            tex.set_updates_enabled(True)


def _video_frame(ep_dir, rgb, step, phase):
    """Main-camera frame for the comparison video: 640x360 JPEG with the step and current phase overlaid."""
    from PIL import Image, ImageDraw
    d = ep_dir / 'video_frames'
    d.mkdir(exist_ok=True)
    im = Image.fromarray(rgb).resize((640, 360))
    dr = ImageDraw.Draw(im)
    dr.rectangle((0, 330, 260, 360), fill=(0, 0, 0))
    dr.text((8, 338), f'step {step:4d}  phase: {phase}', fill=(255, 255, 0))
    im.save(d / f'f{step:05d}.jpg', quality=85)


def _promote_png(ep_dir, event, step):
    """Copy the first episode-level <event>_<step>_main.png of a run to <run>/<event>_main.png (dashboard)."""
    import shutil
    src = ep_dir / f'{event}_{step}_main.png'
    dst = ep_dir.parent / f'{event}_main.png'
    if src.exists() and not dst.exists():
        shutil.copy(src, dst)


def run_episode(env, wrapped, contract, seed, params, ep_dir, max_steps, png=False, job=None, png_steps=(), video_stride=0):
    from handson.eef52 import EEF52Control, live_state
    ep_dir.mkdir(parents=True, exist_ok=True)
    reset_episode(env, wrapped, contract, seed, ep_dir)
    trace = env._physx_ground_truth_trace
    snap0 = {k: np.asarray(v).copy() for k, v in trace.snapshot().items()}
    np.savez_compressed(ep_dir / 't0_state.npz', **snap0)
    s0 = np.asarray(live_state(env)[0], dtype=np.float64)
    drill0, wood0 = object_poses(env)
    rng = np.random.default_rng(seed)
    skill = Skill(env, params, rng)
    replay = None
    if params.get('replay_dir'):
        # replay a recorded rollout's EEF52 actions open loop (same seed/layout); the phase shown is the recorded one
        src = sorted(Path(params['replay_dir']).glob(f'ep*_s{seed}/rollout.npz'))[0]
        rz = np.load(src)
        replay = (np.asarray(rz['action']), [str(rz['phase_names'][i]) for i in rz['phase']])
        skill.events.append((0, 'replay', str(src)))
    ctl = EEF52Control(env)
    rec = SubstepRecorder(env)
    cols = {k: [] for k in ('action', 'sub_target', 'sub_q', 'sub_qd', 'q', 'qd', 'drill', 'wood', 'trigger',
                            'stage', 'wood_contact', 'trig_contact', 'phase', 'palm')}
    first_success, info, failure = None, {}, None
    if png and job is not None:
        from handson.evaluation.cameras import render_probe
        from handson.evaluation.native import capture
    rendered = set()
    m = dict(getattr(env, '_last_ycb05_metrics', None) or {})
    k = -1
    for k in range(max_steps):
        try:
            if replay is not None:
                if k >= len(replay[0]):
                    failure = 'replay_end'
                    break
                a = replay[0][k]; skill.phase = replay[1][k]
            else:
                a = skill.act(k, s0, m)
            _, _, term, trunc, info = ctl.step(a)
            sub = rec.pop()
        except Exception as exc:   # keep the partial rollout for diagnosis
            failure = f'error: {exc!r}'[:300]
            k -= 1
            break
        m = dict(getattr(env, '_last_ycb05_metrics', None) or {})
        robot = env._robots['right']
        drill, wood = object_poses(env)
        cols['action'].append(a.astype(np.float32))
        cols['sub_target'].append(sub['physx_robot_joint_target'].astype(np.float32))
        cols['sub_q'].append(sub['physx_robot_joint_position'].astype(np.float32))
        cols['sub_qd'].append(sub['physx_robot_joint_velocity'].astype(np.float32))
        cols['q'].append(sub['physx_robot_joint_position'][-1].astype(np.float32))
        cols['qd'].append(sub['physx_robot_joint_velocity'][-1].astype(np.float32))
        cols['drill'].append(drill.astype(np.float32)); cols['wood'].append(wood.astype(np.float32))
        cols['trigger'].append(float(m.get('trigger_fraction', np.nan)))
        cols['stage'].append(int(m.get('stage', -9)))
        cols['wood_contact'].append(bool(m.get('wood_drill_contact', False)))
        cols['trig_contact'].append(bool(m.get('index_trigger_contact', False) or m.get('wrong_trigger_contact', False)))
        cols['phase'].append(PHASES.index(skill.phase))
        cols['palm'].append(body_world(env, 'right', 'right_palm_link').astype(np.float32))
        if png:
            # same events as the Wuji1 reference frames (reference/ref_<event>_main.png)
            ev = {'turn': skill.phase == 'demo' and skill.tpl_k // skill.p['demo_slow'] == max(getattr(skill, 'demo', {}).get('turn_end', 0), 1),
                  'approach': skill.phase == 'descend' or (skill.phase == 'demo' and skill.tpl_k // skill.p['demo_slow'] == max(getattr(skill, 'demo', {}).get('end', 0) - 25, 1)), 'grasp': skill.phase == 'lift',
                  'on_block': bool(m.get('wood_drill_contact', False)),
                  'press': float(m.get('trigger_fraction', 0) or 0) >= 0.8}
            for st_ in png_steps:   # extra diagnostic frames at fixed steps
                ev[f'step{st_:04d}'] = k + 1 == st_
            for name, hit in ev.items():
                if hit and name not in rendered:
                    rendered.add(name)
                    render_probe(env, job, ep_dir, k + 1, seed, name, capture)
                    _promote_png(ep_dir, name, k + 1)
        if png and video_stride and job is not None and (k + 1) % video_stride == 0:
            if not getattr(env, '_t47_video_ready', False):
                render_probe(env, job, ep_dir, k + 1, seed, 'video', capture, save_png=False)   # sets the camera poses
                env._t47_video_ready = True
            _video_frame(ep_dir, _fast_main(env), k + 1, skill.phase)
        if info.get('succeed', False) and first_success is None:
            first_success = k + 1
            break
        if info.get('failed', False) or trunc or skill.phase == 'done':
            failure = info.get('terminal_reason') or ('skill_timeout' if skill.phase == 'done' else 'truncated')
            break
    rec.close()
    if png and job is not None and not (failure or '').startswith('error'):
        render_probe(env, job, ep_dir, k + 1, seed, 'end', capture)
        _promote_png(ep_dir, 'end', k + 1)
    arr = {key: np.asarray(v) for key, v in cols.items()}
    success = first_success is not None
    # failure-mode summary from the trace
    summary = dict(seed=int(seed), template=getattr(skill, 'demo', {}).get('episode'), success=success, first_success_step=first_success, steps=k + 1,
                   failure=None if success else (failure or 'skill_timeout'),
                   last_phase=skill.phase, phase_events=skill.events,
                   drill_lift_max_m=float(np.max(arr['drill'][:, 2]) - drill0[2]) if len(arr['drill']) else None,
                   drill_final_rel_m=float(np.linalg.norm(arr['drill'][-1, :3] - drill0[:3])) if len(arr['drill']) else None,
                   any_wood_contact=bool(arr['wood_contact'].any()) if len(arr['wood_contact']) else False,
                   max_trigger=float(np.nanmax(arr['trigger'])) if len(arr['trigger']) else None,
                   any_trigger_contact=bool(arr['trig_contact'].any()) if len(arr['trig_contact']) else False,
                   max_stage=int(arr['stage'].max()) if len(arr['stage']) else None,
                   palm_in_drill_after_close=None)
    np.savez_compressed(ep_dir / 'rollout.npz', seed=seed, success=success,
                        first_success_step=-1 if first_success is None else first_success,
                        s0=s0, drill0=drill0, wood0=wood0, phase_names=np.array(PHASES),
                        params=json.dumps(slim(skill.p)), template=getattr(skill, 'demo', {}).get('episode', ''), **arr)
    jdump(ep_dir / 'summary.json', summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--seeds', required=True, help='comma list of reset seeds, or @file.json (author layouts) with [start:end]')
    ap.add_argument('--params', default=None, help='JSON file overriding DEFAULT params')
    ap.add_argument('--max-steps', type=int, default=1200)
    ap.add_argument('--grasp-bank', default=None, help='author_templates.json of all demos: pick the author grasp for the drill pose reached')
    ap.add_argument('--video-stride', type=int, default=0, help='render the main camera every N steps into <ep>/video_frames (comparison video)')
    ap.add_argument('--replay-dir', default=None, help='run dir whose ep*_s<seed>/rollout.npz actions are replayed open loop')
    ap.add_argument('--png-steps', default='', help='comma list of steps to also render (diagnostics)')
    ap.add_argument('--png', type=int, default=0, help='render phase PNGs for the first N episodes (enables cameras)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--author', default=None, help='author_keyframes.json (Wuji1 demos aggregate)')
    ap.add_argument('--retarget', default=None, help='retarget_<hand>.json (Wuji1 -> this hand); {hand} is substituted')
    ap.add_argument('--templates', default=None, help='author_templates.json (per-layout demo pre-grasp motions)')
    ap.add_argument('--template', default=None, help='author_turn_template.json (pre-grasp drill turn of one Wuji1 demo)')
    a = ap.parse_args()
    params = json.loads(json.dumps(DEFAULT))
    if a.replay_dir:
        params['replay_dir'] = a.replay_dir
    if a.params:
        over = json.loads(Path(a.params).read_text())
        params.update(over.get('common', {}))
        params.update(over.get(a.hand, {}))
    if a.author:
        load_author(params, a.author, a.retarget.format(hand=a.hand), a.template)
        if a.templates:
            load_demo_templates(params, a.templates, a.retarget.format(hand=a.hand))
        if a.grasp_bank:
            load_grasp_bank(params, a.grasp_bank, a.retarget.format(hand=a.hand))
    if a.seeds.startswith('@'):
        f, _, rng = a.seeds[1:].partition('[')
        rows = json.loads(Path(f).read_text())
        s, e = (int(x) if x else None for x in rng.rstrip(']').split(':')) if rng else (None, None)
        seeds = [r['reset_seed'] for r in rows[s:e]]
    else:
        seeds = [int(x) for x in a.seeds.split(',')]
    a.out.mkdir(parents=True, exist_ok=True)
    jdump(a.out / 'params.json', slim(params))
    env, wrapped, contract = build_env(a.hand, a.out, cameras=a.png > 0)
    job = dict(task='t47_trigger_drill_on_block', paper_variant=None)
    results = []
    try:
        for i, seed in enumerate(seeds):
            t = time.monotonic()
            try:
                r = run_episode(env, wrapped, contract, seed, params, a.out / f'ep{i:03d}_s{seed}', a.max_steps,
                                png=i < a.png, job=job, png_steps=[int(x) for x in a.png_steps.split(",") if x], video_stride=a.video_stride)
            except Exception as exc:
                r = dict(seed=seed, success=False, failure=f'error: {exc!r}', traceback=traceback.format_exc())
            r['wall_s'] = time.monotonic() - t
            results.append(r)
            with open(a.out / 'results.jsonl', 'a') as fh:
                fh.write(json.dumps({k: v for k, v in r.items() if k != 'traceback'}, default=str) + '\n')
            print('T47 EP', i, json.dumps({k: r.get(k) for k in ('seed', 'success', 'first_success_step', 'failure',
                  'last_phase', 'max_stage', 'any_wood_contact', 'max_trigger', 'drill_lift_max_m', 'wall_s')}, default=str), flush=True)
        ok = sum(r['success'] for r in results)
        print(f'T47 DONE {a.hand} {ok}/{len(results)}', flush=True)
    finally:
        import shutil
        shutil.rmtree(a.out / 'scene-cache', ignore_errors=True)   # ~0.3 GB per run, rebuilt on every start
        wrapped.close()


if __name__ == '__main__':
    main()
