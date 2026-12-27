"""Scripted expert for HandsOn t43_squeeze_scissors (PhysX), imitating the Wuji1 author demos, layout-independent.

Author grasp (videos + states, cross_dex/handson/scripted/t43_author.py, 144 right-hand-only episodes): palm above the flat
scissors facing down, thumb hooked through the FIXED-half ring, index (+ middle) into / onto the MOVING ring; lift;
cut by flexing/extending index+middle(+ring) while the thumb stays in its ring and the palm stays still.

All targets are in the live scissors-root (= fixed half) frame F read every step, so one parameter set serves every
layout. Phases:
  approach  palm -> pre-grasp (grasp pose raised by pre_up_m along world z), hand at a fraction of the pre-grasp shape
  descend   palm -> grasp pose G = author palm-in-F at grasp (retargeted with the hand's palm offset X)
  close     hand -> author grasp shape (thumb into the fixed ring, index/middle onto the moving ring)
  lift      F (as measured, palm held at the commanded palm-in-F) raised by lift_m
  cut       alternate author 'close' (hinge <= 0.20) / 'open' (hinge >= 0.52) hand shapes; the closing squeeze is
            increased per cycle when the hinge did not reach the threshold; until the native 3-cut success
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
import t43_guard  # noqa: E402
from common import pose_T, T_pose, jdump, body_world, SubstepRecorder  # noqa: E402

TASK = 't43_squeeze_scissors'
PHASES = ['approach', 'descend', 'close', 'lift', 'cut', 'done', 'raise', 'turn_in', 'turn', 'turn_out']
ROOT, FIXED, MOVING, HINGE = 'd05_scissors_root_body', 'd05_scissors_fixed', 'd05_scissors_moving', 'd05_scissors_hinge'

DEFAULT = dict(
    G_T=None,                 # palm in F at grasp (4x4), from the author aggregate @ retarget X
    G_offset=[0.0, 0.0, 0.0],  # extra grasp offset in F (m), harvested/tuned
    G_rot_offset=[0.0, 0.0, 0.0],  # extra rotation (rotvec, F frame applied on the left of G rotation)
    pre_up_m=0.08,
    approach_hand_frac=0.5,
    lift_m=0.10,
    lift_steps=40,
    max_lin_step=0.006, max_rot_step_deg=4.0, descend_lin_step=0.003,
    close_steps=20, settle_steps=10,
    reach_tol_m=0.012, reach_tol_deg=8.0,
    cut_ramp=8, cut_hold_max=30, cut_hold_ok=3,
    squeeze_gain=0.15, squeeze_max=0.6,
    squeeze_mask=[0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0],  # index/middle/ring flex joints
    timeouts=dict(approach=120, descend=60, cut=450),
    turn_deg=0.0, turn_file=None, turn_rate_deg=1.5, turn_settle=3, turn_up_m=0.05, turn_out_steps=10,   # table turn (per layout)
    hand_pre=[0.0] * 20, hand_grasp=[0.0] * 20, hand_open=[0.0] * 20, hand_close=[0.0] * 20,
    grasp_extra=[0.0] * 20, close_extra=[0.0] * 20, open_extra=[0.0] * 20,
    # insertion mode (t43_insert.py): hook = thumb mcp/ip + index pip/dip flexed after insertion
    hook_delta=[0.0, 0.0, 0.4, 0.4, 0.0, 0.0, 0.4, 0.4] + [0.0] * 12,
    close_gain=1.0,
    F_cut_yaw=None,           # author scissors pose at the first cut in the initial yaw-aligned frame (t43 cutpose)
    cut_mode='servo', cut_rate=0.04, open_thr=0.56, close_thr=0.18, s_min=-0.5, s_max=1.6, cut_thumb=1.0, deep_insert=None, sink_steps=40, sink_in_raise=False, close_dz=0.0, open_shape='q_open', tipctl=None, tip_open_x=0.036, tip_close_x=0.010, tip_y=-0.054, tip_z=-0.010, tip_gain=0.7, tip_step=0.004, tip_dq=0.06, tip_range=1.0, tip_wz=1.0, thumb_servo=False, thumb_open_x=-0.044, thumb_close_x=0.004, close_by_shape=False, over_rate=0.01, tip_hinge_ctl=False, h_open=0.62, h_close=0.08, depth_servo=0.0, depth_max=0.02, depth_use='index', raise_stall=0, hinge_integ=0.0, hinge_integ_max=0.3, via_stride=1, via_far_m=0.08, grasp_mode='phase', post_lib=False, secure_press_m=0.0, secure_h=0.55, secure_rate=0.03, secure_max=1.0, secure_timeout=40, secure_extra=0.0, secure_cap=1.0, secure_dq=0.03,
    close_ik=None, raise_frac=1.0, raise_lin_step=0.004, raise_rot_step_deg=2.5,
)


def load_insert(params, insert_path, retarget_path):
    """Ring-insertion grasp (t43_insert.py: thumb tip in the fixed ring, index tip in the moving ring, palm orientation
    near the author's) + hook (thumb/index flexed) + the author's open->close finger motion (retargeted) for cutting."""
    ins = json.loads(Path(insert_path).read_text())
    rt = json.loads(Path(retarget_path).read_text())
    q = {k: np.asarray(rt['keyframes'][k]['q']) for k in ('q_before_grasp', 'q_grasp', 'q_prepress', 'q_press')}
    params['G_T'] = ins['G_insert']
    qi = np.asarray(ins['q_insert'])
    params['hand_pre'] = qi.tolist()
    if 'q_pinch' in ins:   # pinch: thumb / index press the two inner bars (scissors closed, clamped); open: index
        pinch = np.asarray(ins['q_pinch'])   # presses the moving ring's outer bar (one palm pose for all shapes)
        # grasp_over: squeeze past the pinch shape along (pinch - insert) (pinch force = drive error, per hand)
        params['hand_grasp'] = (pinch + params.get('grasp_over', 0.0) * (pinch - qi) + np.asarray(params['grasp_extra'])).tolist()
        params['hand_open'] = (np.asarray(ins['q_open']) + np.asarray(params['open_extra'])).tolist()
        params['hand_close'] = (pinch + np.asarray(params['close_extra'])).tolist()
    else:
        grasp = qi + np.asarray(params['hook_delta'])
        params['hand_grasp'] = grasp.tolist()
        params['hand_open'] = (grasp + np.asarray(params['open_extra'])).tolist()
        params['hand_close'] = (grasp + params['close_gain'] * (q['q_press'] - q['q_prepress']) + np.asarray(params['close_extra'])).tolist()
    if params.get('deep_insert'):   # deeper thumb/index through the rings after lift (author: thumb ~26 mm deep while cutting)
        dp = json.loads(Path(str(params['deep_insert']).format(hand=params.get('hand', ''))).read_text())
        params['hand_close'] = (np.asarray(dp['q_pinch']) + np.asarray(params['close_extra'])).tolist()
        params['hand_open'] = (np.asarray(dp[params['open_shape']]) + np.asarray(params['open_extra'])).tolist()
        params['hand_sink_from'] = params['hand_grasp']
    params['insert_source'] = dict(insert=str(insert_path), retarget=str(retarget_path), tips_F_mm=ins.get('tips_insert_mm', ins.get('tips_F_mm')))
    return params


def author_via(ref, params, step=2):
    """Author palm path in world (retargeted palm = author palm @ X) from frame 0 until the palm first comes within
    via_far_m of the pre-grasp pose (author scissors frame @ G, raised by pre_up_m); every `step` frames."""
    z = np.load(ref + '.npz')
    X = np.asarray(json.loads(Path(ref + '.json').read_text())['X']['right'])

    def T7(q):
        m = np.eye(4); m[:3, :3] = R.from_quat(np.asarray(q)[[4, 5, 6, 3]]).as_matrix(); m[:3, 3] = q[:3]; return m
    G = make_G(params)
    out = []
    for i in range(0, len(z['right_palm']), step):
        P = T7(z['right_palm'][i]) @ X
        pre = T7(z['right_tool'][i]) @ G
        pre[2, 3] += params['pre_up_m']
        out.append(P.tolist())
        if np.linalg.norm(P[:3, 3] - pre[:3, 3]) < params['via_far_m']:
            break
    return out


def load_author(params, agg_path, retarget_path):
    """Object-relative targets from the released Wuji1 demos (aggregate over right-hand-only episodes), retargeted."""
    agg = json.loads(Path(agg_path).read_text())
    rt = json.loads(Path(retarget_path).read_text())
    X = np.asarray(rt['X_palm_offset'])
    params['G_T'] = (np.asarray(agg['right_palm_in_fixed_grasp']['T']) @ X).tolist()
    q = {k: np.asarray(rt['keyframes'][k]['q']) for k in ('q_before_grasp', 'q_grasp', 'q_prepress', 'q_press')}
    params['hand_pre'] = q['q_before_grasp'].tolist()
    params['hand_grasp'] = (q['q_grasp'] + np.asarray(params['grasp_extra'])).tolist()
    params['hand_open'] = (q['q_prepress'] + np.asarray(params['open_extra'])).tolist()
    params['hand_close'] = (q['q_press'] + np.asarray(params['close_extra'])).tolist()
    params['author_source'] = dict(agg=str(agg_path), retarget=str(retarget_path), n=agg['n'])
    return params


def pin(env_cls):
    """GPU pinning as common.pin_gpu (CUDA_VISIBLE_DEVICES=<i>, Kit activeGpu=<i>, physics cuda:0); with
    CROSSHAND_DEVICE=cpu the PhysX pipeline runs on CPU while Kit still renders on the pinned GPU."""
    from isaaclab.app import AppLauncher
    gpu = os.environ.get('CROSSHAND_GPU')
    if os.environ.get('CROSSHAND_DEVICE') == 'cpu':
        orig_launcher = AppLauncher.__init__

        def launcher(app, launcher_args=None, **kwargs):
            args = dict(vars(launcher_args) if hasattr(launcher_args, '__dict__') else launcher_args or {})
            args['device'] = 'cpu'
            return orig_launcher(app, args, **kwargs)
        AppLauncher.__init__ = launcher
        orig_init = env_cls.__init__

        def init(self, *a, **k):
            k['isaac_device'] = 'cpu'
            return orig_init(self, *a, **k)
        env_cls.__init__ = init
    if gpu is None:
        return
    orig = AppLauncher._create_app

    def create_app(app, *a, **k):
        # Kit/Vulkan enumerates GPUs in its own order, which can differ from CUDA's (CROSSHAND_RENDER_GPU overrides)
        app._sim_app_config['active_gpu'] = int(os.environ.get('CROSSHAND_RENDER_GPU', gpu))
        app._sim_app_config['physics_gpu'] = 0
        app._sim_app_config['multi_gpu'] = False
        return orig(app, *a, **k)
    AppLauncher._create_app = create_app


def build_env(hand, out, construction_seed=0, cameras=True):
    """common.build_env for t43 (same native construction path)."""
    os.environ['CROSSHAND_HAND_TYPE'] = hand
    from handson.evaluation.task_contracts import configure, install_native_trace
    from handson.evaluation.cameras import install_launcher, install_native_camera_creation
    from handson.evaluation.native import construct
    from handson.tasks.registry import TASKS
    contract = configure(TASK, None)
    os.environ['CROSSHAND_HAND_TYPE'] = hand
    os.environ['HANDSON_BACKGROUND_MODE'] = 'off'
    os.environ['HANDSON_ISAACLAB_CACHE'] = str((Path(out) / 'scene-cache').resolve())
    os.environ['HANDSON_ISAACLAB_DEFER_CAMERA_RENDER'] = '0' if cameras else '1'
    os.environ['HANDSON_ISAACLAB_REQUIRE_REAL_RECORDING_CAMERAS'] = '1' if cameras else '0'
    install_launcher()
    from handson.sim.isaaclab.abc_collection_env import HandsOnABCIsaacLabEnv
    install_native_camera_creation(HandsOnABCIsaacLabEnv)
    pin(HandsOnABCIsaacLabEnv)
    adapter = TASKS[TASK].evaluation_adapter(None)
    if cameras:
        adapter.prepare_cameras()
    install_native_trace(TASK, Path(out), None)
    adapter.prepare(Path(out))
    env, wrapped, _ = construct(TASK, construction_seed)
    if cameras and not env._cameras:
        env._init_recording_cameras()
    return env, wrapped, contract


def reset_episode(env, wrapped, contract, seed, ep_out):
    from handson.evaluation.task_contracts import initialize
    Path(ep_out).mkdir(parents=True, exist_ok=True)
    for f in ('ORIGIN_IMPLEMENTATION.json', 'ORIGIN_PARAMETERS.json', 'CHECKER_LAYOUT_PATCH.json'):
        (Path(ep_out) / f).unlink(missing_ok=True)
    obs, info = env.reset(seed=int(seed))
    obs, info = initialize(env, wrapped, obs, info, contract, Path(ep_out))
    t0 = AUTHOR_T0.get(str(int(seed)))
    if t0 is not None:   # author's recorded initial scissors pose + table height (the native sampler's hand-clearance
        # rejection depends on the hand model, so the same reset seed can give another layout than the author's)
        env.restore_recorded_initial_state({'scissors_pose': np.asarray(t0['scissors_pose'], np.float64),
                                            'table_delta_height': np.asarray([t0['table_delta_height']], np.float64)})
    return obs, info


AUTHOR_T0 = {}


def scissors(env):
    env._refresh_object_poses()
    p = {k: np.asarray(env._poses[k], dtype=np.float64).copy() for k in (ROOT, FIXED, MOVING) if k in env._poses}
    r = env._physics_dof_position(HINGE)
    h = float(r[0]) if r is not None else float('nan')
    return p, h


def predicate_probe(env):
    """Which contact views bound (native success needs hand<->fixed and hand<->moving PhysX contact)."""
    views = sorted(f'{s}:{n}' for s, n in getattr(env, '_d_hand_contact_views', {}).keys())
    errs = sorted(f'{s}:{n}' for s, n in getattr(env, '_d_contact_view_errors', set()))
    paths = {s: [p.rsplit('/', 1)[-1] for p in env._d_hand_body_paths(s)] for s in ('left', 'right')}
    return dict(views=views, errors=errs, hand_bodies=paths, warnings=list(getattr(env, '_task_state_warnings', []) or [])[-10:])


def offset_T(v):
    m = np.eye(4); m[:3, 3] = v; return m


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


def make_G(p):
    G = np.asarray(p['G_T'], float).copy()
    G[:3, :3] = R.from_rotvec(p['G_rot_offset']).as_matrix() @ G[:3, :3]
    G[:3, 3] += np.asarray(p['G_offset'], float)
    return G


class Skill:
    def __init__(self, env, params, F0=None):
        self.env, self.p = env, params
        self.F0 = F0
        self.G = make_G(params)
        self.phase, self.t_phase = 'approach', 0
        self.palm_cmd = None
        self.hand = np.zeros(20)
        self.events = []
        self.cut_target = 'close'
        self.cut_k = 0
        self.sink_k = 0
        self.hold_ok = 0
        self.squeeze = 0.0
        self.cycles = []
        # table turn (author: the scissors are moved on the table before the lift in 72 % of the demos): with the tips in
        # the rings at a reachable palm yaw (turn_file = t43_insert.py --yaw_deg) the palm turns turn_deg about the
        # vertical through the ring centre, dragging the scissors to a yaw where the aggregate grasp is in reach;
        # then out, and the normal approach on the live scissors pose
        self.turn_state = None
        if params.get('turn_deg'):
            tf = json.loads(Path(str(params['turn_file']).format(hand=params.get('hand', ''))).read_text())
            self.turn_state, self.Gt, self.turn_hand = 'pending', np.asarray(tf['G_insert'], float), np.asarray(tf['q_insert'], float)
            c = [np.asarray(tf['tips_insert_mm'][f], float) / 1000 for f in ('f1', 'f2')]
            self.turn_pivot_F = np.r_[(c[0] + c[1]) / 2, 1.0]

    def close_path(self, pre, grasp):
        """closing with thumb and index tips on straight lines at a fixed depth (close_ik = dict(z, thumb_z, thumb_x, index_x, y), m, in F) by
        hand IK per step. The straight joint blend swings the index of a long-fingered hand about 2 cm below the ring plane: on the
        table it lifts the palm and the thumb leaves its ring. The other fingers keep the blend."""
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from cross_dex.handson.skills.hand_ik import HandChain
        c, ch = self.p['close_ik'], HandChain(self.p['chain_file'].format(hand=self.p['hand'])); Gi = np.linalg.inv(self.G); n = self.p['close_steps']
        P0 = [(self.G @ np.r_[ch.tip(i, pre), 1])[:3] for i in (0, 1)]
        P1 = [np.array([c['thumb_x'], c['y'], c.get('thumb_z', c['z'])]), np.array([c['index_x'], c['y'], c['z']])]
        out, q = [], np.asarray(pre, float).copy()
        for k in range(n):
            a = (k + 1) / n; w = min(1.0, 3 * a); T = {}
            for i in ((0,) if c.get('index_blend') else (0, 1)):      # index_blend: the index keeps the joint blend (its dip lifts the rings off the table)
                t = (1 - a) * P0[i] + a * P1[i]; t[2] = (1 - w) * P0[i][2] + w * P1[i][2]
                T[i] = Gi[:3, :3] @ t + Gi[:3, 3]
            q = np.asarray(ch.solve(T, q, self.p.get('ff_wq', 0.004)), float); j = 4 if c.get('index_blend') else 8; q[j:] = (1 - a) * pre[j:] + a * np.asarray(grasp)[j:]
            out.append(q.copy())
        return out

    def set_phase(self, name, step):
        self.events.append((step, self.phase, name))
        self.phase, self.t_phase = name, 0

    def act(self, step, s_meas, F, h):
        p = self.p
        self._step = step
        palm = pose_T(body_world(self.env, 'right', 'right_palm_link'))
        if self.palm_cmd is None:
            self.palm_cmd = palm.copy()
        maxl, maxr = p['max_lin_step'], math.radians(p['max_rot_step_deg'])
        to = p['timeouts']
        ph = self.phase
        goal = self.palm_cmd
        pre, grasp = np.asarray(p['hand_pre']), np.asarray(p['hand_grasp'])
        if getattr(self, 'grasp_q', None) is not None:   # grasp_mode 'squeeze': the squeezed hand found at closing
            grasp = self.grasp_q
        if ph == 'approach':
            turning = self.turn_state == 'pending'
            goal = F @ (self.Gt if turning else self.G)
            goal[2, 3] += p['pre_up_m']
            self.hand = p['approach_hand_frac'] * (self.turn_hand if turning else pre)
            via = p.get('author_via') if self.turn_state != 'done' else None
            if via and self.t_phase < len(via) * p['via_stride']:
                # follow the author's palm path (world, retargeted palm) to the pre-grasp region first: keeps the
                # author's arm branch (straight reaches end at joint limits on some layouts)
                goal = np.asarray(via[min(len(via) - 1, self.t_phase // p['via_stride'])], float)
            following = bool(via) and self.t_phase < len(via) * p['via_stride']
            e = pose_err(palm, goal)
            if not following and (e[0] < p['reach_tol_m'] * 1.5 and e[1] < p['reach_tol_deg'] * 1.5) or self.t_phase >= to['approach'] + (len(via) * p['via_stride'] if via else 0):
                self.set_phase('turn_in' if self.turn_state == 'pending' else 'descend', step)
        elif ph == 'turn_in':
            goal = F @ self.Gt
            a = min(1.0, (self.t_phase + 1) / 15)
            self.hand = (p['approach_hand_frac'] + (1 - p['approach_hand_frac']) * a) * self.turn_hand
            e = pose_err(palm, goal)
            if (e[0] < p['reach_tol_m'] * 0.6 and e[1] < p['reach_tol_deg']) or self.t_phase >= to['descend']:
                self.turn_P0, self.turn_c = goal.copy(), (F @ self.turn_pivot_F)[:3]
                self.turn_F0 = F.copy()
                self.set_phase('turn', step)
        elif ph == 'turn':
            n = int(math.ceil(abs(p['turn_deg']) / p['turn_rate_deg']))
            th = math.radians(p['turn_deg']) * min(1.0, (self.t_phase + 1) / n)
            Z = np.eye(4); Z[:3, :3] = R.from_euler('z', th).as_matrix(); Z[:3, 3] = self.turn_c - Z[:3, :3] @ self.turn_c
            goal = Z @ self.turn_P0
            self.hand = self.turn_hand
            self.turn_goal = goal.copy()
            if self.t_phase >= n + p['turn_settle']:
                d = R.from_matrix(F[:3, :3] @ self.turn_F0[:3, :3].T).as_euler('zyx', degrees=True)[0]
                self.events.append((step, 'turn', f'scissors yaw {d:+.1f} deg (palm {p["turn_deg"]:+.1f})'))
                self.set_phase('turn_out', step)
        elif ph == 'turn_out':
            goal = self.turn_goal.copy()
            goal[2, 3] += p['turn_up_m'] * min(1.0, (self.t_phase + 1) / p['turn_out_steps'])
            self.hand = self.turn_hand
            if self.t_phase >= p['turn_out_steps'] + 2:
                self.turn_state = 'done'
                self.set_phase('approach', step)
        elif ph == 'descend':
            goal = F @ self.G
            a = min(1.0, (self.t_phase + 1) / 15)
            self.hand = (p['approach_hand_frac'] + (1 - p['approach_hand_frac']) * a) * pre
            e = pose_err(palm, goal)
            if (e[0] < p['reach_tol_m'] * 0.6 and e[1] < p['reach_tol_deg']) or self.t_phase >= to['descend']:
                self.F_close = F.copy()
                self.set_phase('close', step)
        elif ph == 'close' and p['grasp_mode'] == 'squeeze':
            # squeeze closing (both hands share every other phase): palm pressed secure_press_m along -z of F (tips
            # stay in the rings), hand moved from the insert shape along (pinch - insert) until both handles are held
            # and the hinge closed below secure_h (privileged contacts / hinge), then secure_extra more, settle
            goal = self.F_close @ self.G
            goal[:3, 3] -= self.F_close[:3, 2] * p['secure_press_m']
            sd = np.asarray(p['hand_grasp']) - pre
            if not hasattr(self, 'sq_g'):
                self.sq_g, self.sq_done = 0.0, None
            m = getattr(self.env, '_d_last_metrics', None) or {}
            held = bool(m.get('fixed_handle_contact')) and bool(m.get('moving_handle_contact')) and h <= p['secure_h']
            if self.sq_done is None:
                if held or self.sq_g >= p['secure_max'] or self.t_phase >= p['secure_timeout']:
                    self.sq_done = self.t_phase
                    self.sq_g = min(self.sq_g + p['secure_extra'], p['secure_cap'])
                else:
                    self.sq_g += p['secure_rate']
            tgt = pre + self.sq_g * sd
            self.hand = self.hand + np.clip(tgt - self.hand, -p['secure_dq'], p['secure_dq'])
            if self.sq_done is not None and self.t_phase >= self.sq_done + p['settle_steps']:
                self.grasp_q = tgt.copy()
                self.G_act = np.linalg.inv(F) @ palm   # measured palm (the press left the command below it)
                self.palm_cmd = palm.copy()
                self.F_lift0 = F.copy()
                self.set_phase('lift', step)
        elif ph == 'close':
            goal = self.F_close @ self.G
            a = min(1.0, (self.t_phase + 1) / p['close_steps'])
            goal[2, 3] -= a * p['close_dz']   # follow the curling fingertips down so they stay through the rings
            if p['close_ik'] and not hasattr(self, 'close_q'):
                self.close_q = self.close_path(pre, grasp); self.grasp_q = grasp = self.close_q[-1]
            self.hand = (1 - a) * pre + a * grasp
            if p['close_ik']:
                self.hand = self.close_q[min(self.t_phase, len(self.close_q) - 1)]
            if self.t_phase >= p['close_steps'] + p['settle_steps']:
                self.G_act = np.linalg.inv(F) @ self.palm_cmd
                self.F_lift0 = F.copy()
                self.set_phase('lift', step)
        elif ph == 'lift':
            Fg = self.F_lift0.copy(); Fg[2, 3] += p['lift_m'] * min(1.0, (self.t_phase + 1) / p['lift_steps'])
            goal = Fg @ self.G_act
            self.hand = grasp
            if self.t_phase >= p['lift_steps'] + 5:
                self.palm_hold = goal.copy()
                self.hand_from = grasp.copy()
                if p.get('F_cut_yaw') is not None or p['post_lib']:
                    self.Fcmd = Fg.copy()
                    self.set_phase('raise', step)
                else:
                    self.set_phase('cut', step)
        elif ph in ('raise', 'cut') and p['post_lib']:
            # shared post-lift program (t43_post.raise_servo, also used by t43_aspire) driven step by step
            from types import SimpleNamespace
            import t43_post
            obs = SimpleNamespace(objects={'F': F}, palm={'right': palm}, h=float(h),
                                  cuts=int(getattr(self.env, '_d05_cut_count', 0)),
                                  m=dict(getattr(self.env, '_d_last_metrics', None) or {}))
            goal, hand_ = self.palm_cmd, self.hand
            try:
                if not hasattr(self, 'post_gen'):
                    self.arm_stub = SimpleNamespace(side='right', cmd=self.palm_cmd.copy(), hand=np.asarray(self.hand, float).copy())
                    self.post_notes = []
                    self.post_gen = t43_post.raise_servo(self.arm_stub, p, self.F0, grasp, float(self.F0[2, 3]),
                                                         enter=lambda n: n != self.phase and self.set_phase(n, self._step),
                                                         note=lambda m: self.post_notes.append((self._step, m)),
                                                         G_rel=self.G_act, F_start=self.Fcmd)
                    d = next(self.post_gen)
                else:
                    d = self.post_gen.send(obs)
                goal, hand_ = np.asarray(d['goal'], float), np.asarray(d['hand'], float)
            except StopIteration:
                if obs.cuts < 3 and ph != 'done':     # the post program ended without its 3 cuts (dropped / timeout): end the episode
                    self.post_notes.append((step, 'post ended'))
                    self.set_phase('done', step)
            self.hand = hand_
            self.arm_stub.cmd, self.arm_stub.hand = goal.copy(), np.asarray(hand_, float).copy()
        elif ph == 'raise':
            # author motion after the lift: carry the scissors up and pitch them so the blades point up and the rings
            # stand vertical (fingers through the rings carry the weight); target = author median scissors pose at the
            # first cut, in the frame of the scissors' initial position and yaw
            F0 = self.F0
            Y = np.eye(4); Y[:3, :3] = R.from_euler('z', math.atan2(F0[1, 0], F0[0, 0])).as_matrix(); Y[:3, 3] = F0[:3, 3]
            Ft = Y @ np.asarray(p['F_cut_yaw'], float)
            Ft[:3, 3] = Y[:3, 3] + p['raise_frac'] * (Ft[:3, 3] - Y[:3, 3])
            self.Fcmd = step_towards(self.Fcmd, Ft, p['raise_lin_step'], math.radians(p['raise_rot_step_deg']))
            goal = self.Fcmd @ self.G_act
            self.hand = grasp
            if p['sink_in_raise'] and p.get('hand_sink_from') is not None:   # thread thumb / index deeper while pitching
                self.sink_k = min(p['sink_steps'], self.sink_k + 1)
                a_ = self.sink_k / p['sink_steps']
                self.hand = (1 - a_) * np.asarray(p['hand_sink_from']) + a_ * np.asarray(p['hand_close'])
            e = pose_err(self.Fcmd, Ft)
            stalled = False
            if p['raise_stall'] > 0 and (e[0] < 1e-3 and e[1] < 0.5):   # command at the target but the arm stopped short
                hist = self.__dict__.setdefault('raise_hist', [])        # (joint limit): cut from where the palm is
                hist.append(palm[:3, 3].copy())
                stalled = len(hist) > p['raise_stall'] and np.linalg.norm(hist[-1] - hist[-1 - p['raise_stall']]) < 0.002
            if (e[0] < 1e-3 and e[1] < 0.5) and pose_err(palm, goal)[0] < p['reach_tol_m'] or stalled or self.t_phase >= to.get('raise', 150):
                self.palm_hold = palm.copy() if stalled else goal.copy()
                self.set_phase('cut', step)
        elif ph == 'cut' and p['cut_mode'] == 'tip':
            # fingertip servo: after the sink, the index tip is driven in the MOVING ring frame (resolved rate with the
            # index Jacobian at the pinch shape, palm frame): open = push the ring's outer bar (author index tip
            # x_M 34 mm), close = pull the inner bar towards the thumb (author 20 mm), at a fixed depth through the ring
            goal = self.palm_hold
            close = np.asarray(p['hand_close'])
            if not hasattr(self, 'tip_ctl'):
                self.tip_ctl = json.loads(Path(str(p['tipctl']).format(hand=p['hand'])).read_text())
                self.cut_target = 'open'
                self.hand = np.asarray(p['hand_sink_from'] if p.get('hand_sink_from') is not None else close, float).copy()
            tc = self.tip_ctl
            if p.get('hand_sink_from') is not None and self.sink_k < p['sink_steps']:
                self.sink_k += 1
                a_ = self.sink_k / p['sink_steps']
                self.hand = (1 - a_) * np.asarray(p['hand_sink_from']) + a_ * close
            else:
                want_open = self.cut_target == 'open'
                reached = (h >= p['open_thr']) if want_open else (h <= p['close_thr'])
                self.hold_ok = self.hold_ok + 1 if reached else 0
                poses, _ = scissors(self.env)
                # index in the moving ring (open: push its outer bar, close: pull the inner bar); thumb in the fixed
                # ring (open: press its outer bar, close: press the inner bar) -> spread / pinch like a human cut
                specs = [(tc, pose_T(poses[MOVING]), p['tip_open_x'] if want_open else p['tip_close_x'])]
                if p['tip_hinge_ctl']:   # index rests on the moving ring's inner bar (gravity opens the hinge in the
                    # pitched pose): drive the tip in F to where that bar point sits at the desired hinge angle
                    # hinge_integ: if the hinge stalls short of the threshold, move the desired angle further
                    # (integral action, reset at every reached threshold)
                    self.hboost = 0.0 if reached else min(p['hinge_integ_max'], getattr(self, 'hboost', 0.0) + p['hinge_integ'])
                    hd = p['h_open'] + self.hboost if want_open else p['h_close'] - self.hboost
                    Rh = R.from_rotvec([0, 0, hd]).as_matrix()
                    hp = np.array([-0.0038435, 0.004882, -0.00021])
                    pt = Rh @ (np.array([p['tip_close_x'], p['tip_y'], p['tip_z']]) - hp) + hp
                    specs = [(tc, F, pt)]
                if p['thumb_servo'] and 'thumb' in tc:
                    specs.append((tc['thumb'], F,
                                  p['thumb_open_x'] if want_open else p['thumb_close_x']))
                logs = []
                if not want_open and p['close_by_shape']:   # close = return to the pinch shape (squeezes both rings)
                    at_shape = np.abs(self.hand - (close - getattr(self, 'over', 0.0) * (np.asarray(p['hand_open']) - close))).max() < 0.02
                    if not reached and at_shape:   # then squeeze past the pinch shape until the hinge closes
                        self.over = min(-p['s_min'], getattr(self, 'over', 0.0) + p['over_rate'])
                    ctgt = close - self.over * (np.asarray(p['hand_open']) - close)
                    self.hand = self.hand + np.clip(ctgt - self.hand, -p['tip_dq'], p['tip_dq'])
                    specs = specs[:1] if p['close_by_shape'] == 'index_log' else []
                    if not specs:
                        logs.append([float('nan')] * 3)
                for c_, Fr, xt in specs:
                    L = pose_T(body_world(self.env, 'right', c_['body']))
                    tip_w = L[:3, :3] @ np.asarray(c_['tip_local']) + L[:3, 3]
                    tip_m = Fr[:3, :3].T @ (tip_w - Fr[:3, 3])
                    err = (np.asarray(xt, float) if np.ndim(xt) else np.array([xt, p['tip_y'], p['tip_z']])) - tip_m
                    err[2] *= p['tip_wz']   # depth first: never pull the tip out of the ring
                    n = np.linalg.norm(err)
                    if n > p['tip_step']:
                        err *= p['tip_step'] / n
                    e_palm = palm[:3, :3].T @ (Fr[:3, :3] @ err)
                    J = np.asarray(c_['J_palm'])
                    dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), e_palm) * p['tip_gain']
                    dq = np.clip(dq, -p['tip_dq'], p['tip_dq'])
                    idx = list(c_['joints'])
                    self.hand[idx] = np.clip(self.hand[idx] + dq, close[idx] - p['tip_range'], close[idx] + p['tip_range'])
                    logs.append((tip_m * 1000).round(1).tolist())
                self.tip_log = logs
                if p['depth_servo'] > 0 and logs and np.isfinite(logs[0][2]):
                    # palm depth servo (privileged index tip depth in F): when the index tip rises out of the ring,
                    # push the palm along -z of F (through the rings) instead of letting the opening pull it out
                    zs = [l_[2] for l_ in (logs if p['depth_use'] == 'max' else logs[:1]) if np.isfinite(l_[2])]
                    zerr = max(zs) / 1000.0 - p['tip_z']
                    self.dz = float(np.clip(getattr(self, 'dz', 0.0) + p['depth_servo'] * zerr, -p['depth_max'], p['depth_max']))
                    goal = self.palm_hold.copy()
                    goal[:3, 3] -= F[:3, 2] * self.dz
                self.cut_k += 1
                if self.hold_ok >= p['cut_hold_ok']:
                    self.cycles.append(dict(step=step, target=self.cut_target, h=float(h), k=self.cut_k, tip_mm=self.tip_log))
                    self.cut_target = 'close' if want_open else 'open'
                    self.cut_k = self.hold_ok = 0
                    self.over = 0.0
        elif ph == 'cut' and p['cut_mode'] == 'servo':
            # hinge servo: blend s between the closed (pinch, s=0) and open (s=1) shapes, extrapolated to
            # [s_min, s_max], moved at cut_rate per step toward the current target until the hinge passes the
            # threshold (with margin) for cut_hold_ok steps, then reversed (author: index/middle flex <-> extend)
            goal = self.palm_hold
            close, opn = np.asarray(p['hand_close']), np.asarray(p['hand_open'])
            if not hasattr(self, 's'):
                self.s = 0.0
                self.cut_target = 'open'   # the predicate counts open -> close
            sinking = p.get('hand_sink_from') is not None and self.sink_k < p['sink_steps']
            if sinking:   # slide thumb / index deeper through the rings first (author: thumb ~26 mm deep while cutting)
                self.sink_k += 1
                a_ = self.sink_k / p['sink_steps']
                self.hand = (1 - a_) * np.asarray(p['hand_sink_from']) + a_ * close
            else:
                want_open = self.cut_target == 'open'
                reached = (h >= p['open_thr']) if want_open else (h <= p['close_thr'])
                self.hold_ok = self.hold_ok + 1 if reached else 0
                if not reached:
                    self.s = min(p['s_max'], self.s + p['cut_rate']) if want_open else max(p['s_min'], self.s - p['cut_rate'])
                m = np.ones(20); m[:4] = float(p['cut_thumb'])   # thumb stays hooked in the fixed ring (author: thumb still)
                self.hand = close + self.s * m * (opn - close)
                self.cut_k += 1
                if self.hold_ok >= p['cut_hold_ok']:
                    self.cycles.append(dict(step=step, target=self.cut_target, s=float(self.s), h=float(h), k=self.cut_k))
                    self.cut_target = 'close' if want_open else 'open'
                    self.cut_k = self.hold_ok = 0
        elif ph == 'cut':
            goal = self.palm_hold
            mask = np.asarray(p['squeeze_mask'], float)
            close = np.asarray(p['hand_close']) + mask * self.squeeze
            opn = np.asarray(p['hand_open'])
            tgt = close if self.cut_target == 'close' else opn
            self.cut_k += 1
            a = min(1.0, self.cut_k / p['cut_ramp'])
            self.hand = (1 - a) * self.hand_from + a * tgt
            reached = (h <= 0.17) if self.cut_target == 'close' else (h >= 0.56)
            self.hold_ok = self.hold_ok + 1 if reached else 0
            if self.hold_ok >= p['cut_hold_ok'] or self.cut_k >= p['cut_ramp'] + p['cut_hold_max']:
                self.cycles.append(dict(step=step, target=self.cut_target, reached=bool(self.hold_ok >= p['cut_hold_ok']),
                                        h=float(h), squeeze=float(self.squeeze)))
                if self.cut_target == 'close' and self.hold_ok < p['cut_hold_ok']:
                    self.squeeze = min(p['squeeze_max'], self.squeeze + p['squeeze_gain'])
                self.hand_from = self.hand.copy()
                self.cut_target = 'open' if self.cut_target == 'close' else 'close'
                self.cut_k = self.hold_ok = 0
            if self.t_phase >= to['cut']:
                self.set_phase('done', step)
        if ph in ('descend', 'close', 'turn_in'):
            maxl = p['descend_lin_step']
        self.palm_cmd = step_towards(self.palm_cmd, goal, maxl, maxr)
        self.t_phase += 1
        pose = T_pose(self.palm_cmd)
        a = np.asarray(s_meas, dtype=np.float64).copy()   # left arm/hand held at the measured t0 state
        a[:3] = pose[:3]
        a[3:6] = R.from_quat(pose[[4, 5, 6, 3]]).as_rotvec()
        a[6:26] = self.hand
        return a


EVENT_PNG = ('close', 'lift', 'raise', 'cut', 'done')


def fast_main_frame(env):
    """Main (head) camera only, same photometry as the paper capture (shutter / f-number / head ISO), for videos.
    The head camera pose is static and was set by the first render_probe; physics is not stepped."""
    import carb.settings
    from handson.evaluation.cameras import SENSORS, role_render_products, has_frame
    from handson.evaluation.camera_contracts import current
    ph = current()['photometry']
    st = carb.settings.get_settings()
    pre = '/rtx/post/tonemap/'
    keys = {pre + 'cameraShutter': ph['camera_shutter'], pre + 'fNumber': ph['f_number'],
            pre + 'filmIso': ph['film_iso_by_sensor'][SENSORS['main']]}
    old = {k_: st.get(k_) for k_ in keys}
    cams = env._cameras
    cam = cams[SENSORS['main']]
    textures = role_render_products(cams)
    try:
        for k_, v in keys.items():
            st.set(k_, float(v))
        for role, tex in textures.items():
            tex.set_updates_enabled(role == 'main')
        for _ in range(3):
            env._sim.render()
            if hasattr(cam, '_render_data'):
                from isaaclab_physx.renderers.isaac_rtx_renderer_utils import ensure_isaac_rtx_render_update
                ensure_isaac_rtx_render_update()
            if has_frame(cam):
                cam.update(0.0, force_recompute=True)
        return cam.data.output['rgb'][0].detach().cpu().numpy()[..., :3]
    finally:
        for tex in textures.values():
            tex.set_updates_enabled(True)
        for k_, v in old.items():
            if v is not None:
                st.set(k_, v)


def run_episode(env, wrapped, contract, seed, params, ep_dir, max_steps, png=False, job=None, main_dir=None):
    from handson.eef52 import EEF52Control, live_state
    ep_dir.mkdir(parents=True, exist_ok=True)
    reset_episode(env, wrapped, contract, seed, ep_dir)
    trace = env._physx_ground_truth_trace
    snap0 = {k: np.asarray(v).copy() for k, v in trace.snapshot().items()}
    np.savez_compressed(ep_dir / 't0_state.npz', **snap0)
    s0 = np.asarray(live_state(env)[0], dtype=np.float64)
    poses0, h0 = scissors(env)
    table_top0 = float(env._current_table_top_z())
    skill = Skill(env, params, pose_T(poses0[ROOT]))
    ctl = EEF52Control(env)
    rec = SubstepRecorder(env)
    cols = {k: [] for k in ('tips_mm', 'action', 'sub_target', 'sub_q', 'sub_qd', 'q', 'qd', 'root', 'fixed', 'moving', 'hinge',
                            'cuts', 'task_phase', 'lifted', 'fixed_contact', 'moving_contact', 'fixed_force',
                            'moving_force', 'phase', 'palm', 'state52', 'palm_cmd')}
    first_success, info, failure = None, {}, None
    if png and job is not None:
        from handson.evaluation.cameras import render_probe
        from handson.evaluation.native import capture
    rendered = set()
    poses, h = poses0, h0
    k = -1

    def shot(tag, k):
        render_probe(env, job, ep_dir, k, seed, tag, capture)
        if main_dir is not None:
            src = ep_dir / f'{tag}_{k}_main.png'
            if src.exists():
                # same event names as the author reference frames (reference/ref_<event>_main.png)
                alias = {'close': 'grasp', 'approach': 'approach'}.get(tag, tag)
                (main_dir / f'{alias}_main.png').write_bytes(src.read_bytes())
    raw = None
    if params.get('record_raw'):
        from t43_raw import RawRecorder
        raw = RawRecorder(env)
    free = None
    if params.get('free_fingers'):
        from t43_post import free_finger_filter
        free = free_finger_filter(params['free_fingers'])
    for k in range(max_steps):
        F = pose_T(poses[ROOT])
        a = skill.act(k, s0, F, h)
        if free is not None:
            a = free(a, h, F[:3, 3])
        if raw:
            raw.frame()
        eobs, _, term, trunc, info = ctl.step(a)
        t43_guard.disarm()
        if raw:
            raw.command(eobs, skill.phase)
        sub = rec.pop()
        poses, h = scissors(env)
        m = dict(getattr(env, '_d_last_metrics', None) or {})
        cols['action'].append(a.astype(np.float32))
        cols['sub_target'].append(sub['physx_robot_joint_target'].astype(np.float32))
        cols['sub_q'].append(sub['physx_robot_joint_position'].astype(np.float32))
        cols['sub_qd'].append(sub['physx_robot_joint_velocity'].astype(np.float32))
        cols['q'].append(sub['physx_robot_joint_position'][-1].astype(np.float32))
        cols['qd'].append(sub['physx_robot_joint_velocity'][-1].astype(np.float32))
        for key, name in (('root', ROOT), ('fixed', FIXED), ('moving', MOVING)):
            cols[key].append(poses.get(name, np.full(7, np.nan)).astype(np.float32))
        cols['hinge'].append(h)
        cols['cuts'].append(int(env._d05_cut_count))
        cols['task_phase'].append(int(env._d05_phase))
        cols['lifted'].append(bool(m.get('fully_lifted', False)))
        cols['fixed_contact'].append(bool(m.get('fixed_handle_contact', False)))
        cols['moving_contact'].append(bool(m.get('moving_handle_contact', False)))
        cols['fixed_force'].append(float(m.get('fixed_handle_contact_force', 0.0)))
        cols['moving_force'].append(float(m.get('moving_handle_contact_force', 0.0)))
        cols['phase'].append(PHASES.index(skill.phase))
        cols['palm'].append(body_world(env, 'right', 'right_palm_link').astype(np.float32))
        cols['state52'].append(np.asarray(live_state(env)[0], dtype=np.float32))
        cols['palm_cmd'].append(T_pose(skill.palm_cmd).astype(np.float32))
        vs = int(params.get('video_stride') or 0)
        if vs and png and job is not None and k % vs == 0:   # main (front) camera frames for comparison videos
            from PIL import Image
            vdir = Path(ep_dir) / 'vframes'
            vdir.mkdir(exist_ok=True)
            if not getattr(env, '_t43_video_ready', False):   # first frame: full paper capture sets poses / annotators
                rgb = render_probe(env, job, ep_dir, k, seed, 'video', capture, save_png=False)['main']
                env._t43_video_ready = True
            else:
                rgb = fast_main_frame(env)
            Image.fromarray(rgb).resize((640, 360)).save(vdir / f'{k:04d}.jpg', quality=88)
            with open(vdir / 'frames.jsonl', 'a') as fh:
                fh.write(json.dumps(dict(k=k, phase=skill.phase, hinge=round(float(h), 3), cuts=int(env._d05_cut_count))) + '\n')
        tl = getattr(skill, 'tip_log', None)   # index (moving frame) / thumb (fixed frame) tips, mm, tip servo only
        cols['tips_mm'].append(np.asarray((list(tl) + [[np.nan] * 3] * 2)[:2] if tl else [[np.nan] * 3] * 2, np.float32))
        if png and skill.phase not in rendered and skill.phase in EVENT_PNG:
            rendered.add(skill.phase)
            shot(skill.phase, k + 1)
        if png and 'cut_open' not in rendered and skill.phase == 'cut' and env._d05_cut_count >= 1 and h >= 0.52:
            rendered.add('cut_open'); shot('cut_open', k + 1)
        if png and 'cut_close' not in rendered and skill.phase == 'cut' and h <= 0.20:
            rendered.add('cut_close'); shot('cut_close', k + 1)
        if info.get('succeed', False) and first_success is None:
            first_success = k + 1
            break
        if info.get('failed', False) or trunc or skill.phase == 'done':
            failure = info.get('terminal_reason') or ('skill_timeout' if skill.phase == 'done' else 'truncated')
            break
    rec.close()
    if png and job is not None:
        shot('end', k + 1)
    arr = {key: np.asarray(v) for key, v in cols.items()}
    success = first_success is not None
    F0 = pose_T(poses0[ROOT])
    n = len(arr['hinge'])
    cutw = arr['phase'] == PHASES.index('cut') if n else np.zeros(0, bool)
    summary = dict(
        seed=int(seed), success=success, first_success_step=first_success, steps=k + 1,
        failure=None if success else (failure or 'skill_timeout'), last_phase=skill.phase, phase_events=skill.events,
        cuts=int(arr['cuts'].max()) if n else 0, cycles=skill.cycles, final_squeeze=skill.squeeze,
        post_notes=getattr(skill, 'post_notes', None),
        t0=dict(scissors=poses0[ROOT].tolist(), yaw_deg=float(np.degrees(np.arctan2(F0[1, 0], F0[0, 0]))),
                hinge=h0, table_top_z=table_top0),
        lift_max_m=float(np.max(arr['root'][:, 2]) - poses0[ROOT][2]) if n else None,
        hinge_min_cut=float(arr['hinge'][cutw].min()) if cutw.any() else None,
        hinge_max_cut=float(arr['hinge'][cutw].max()) if cutw.any() else None,
        frac_cut_fixed_contact=float(arr['fixed_contact'][cutw].mean()) if cutw.any() else None,
        frac_cut_moving_contact=float(arr['moving_contact'][cutw].mean()) if cutw.any() else None,
        frac_cut_lifted=float(arr['lifted'][cutw].mean()) if cutw.any() else None,
        dropped=bool(cutw.any() and arr['root'][-1, 2] - poses0[ROOT][2] < 0.02),
    )
    # palm in the scissors frame right after the hand closed (grasp-match evidence vs. the author target)
    ci = [e[0] for e in skill.events if e[2] == 'lift']
    if ci:
        i = min(ci[0], n - 1)
        Pm = pose_T(arr['palm'][i]); Fi = pose_T(arr['root'][i])
        rel = np.linalg.inv(Fi) @ Pm
        e = pose_err(rel, skill.G)
        summary['grasp_palm_in_F'] = rel.tolist()
        summary['grasp_match_err'] = dict(pos_m=e[0], rot_deg=e[1])
    np.savez_compressed(ep_dir / 'rollout.npz', seed=seed, success=success,
                        first_success_step=-1 if first_success is None else first_success,
                        s0=s0, phase_names=np.array(PHASES), params=json.dumps(params), **arr)
    jdump(ep_dir / 'summary.json', summary)
    if raw and success:
        raw.save(ep_dir, dict(success=True, hand_type=params['hand'], reset_seed=int(seed), episode=params.get('_ep'),
                              construction_seed=params.get('_construction_seed'), skill='t43_skill ' + str(params.get('version', ''))))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--seeds', required=True, help='comma list of reset seeds, or @layouts.json[start:end]')
    ap.add_argument('--params', default=None, help='JSON {common:{...}, <hand>:{...}} overriding DEFAULT')
    ap.add_argument('--max-steps', type=int, default=700)
    ap.add_argument('--video-stride', type=int, default=0, help='save main-camera frames every N control steps (needs --png)')
    ap.add_argument('--png', type=int, default=0, help='render event PNGs for the first N episodes (enables cameras)')
    ap.add_argument('--author', required=True, help='author_t43_right_only_agg.json')
    ap.add_argument('--retarget', required=True, help='retarget_{hand}.json')
    ap.add_argument('--construction-seed', type=int, default=None,
                    help='scene construction seed (author render-inputs); default: the layout file row of the first seed, else 0')
    ap.add_argument('--author-t0', default=None, help='author_t0.json: reset seed -> recorded scissors pose / table height')
    ap.add_argument('--fcut', default=None, help='author_F_cut.json (author scissors pose at the first cut)')
    ap.add_argument('--insert', default=None, help='insert_{hand}.json (t43_insert.py); replaces the author palm/joints')
    ap.add_argument('--jpath', default=None, help='t43_reach.py --paths file: approach along its joint-space waypoints (way_w)')
    ap.add_argument('--author-path', default=None, help='rt_ref/<hand>/{ep} (no suffix): approach along the author palm path')
    ap.add_argument('--target-success', type=int, default=0, help='stop once this many successes (collection)')
    a = ap.parse_args()
    t43_guard.arm()
    over = json.loads(Path(a.params).read_text()) if a.params else {}

    def make_params(ep=None):
        """DEFAULT <- common <- hand <- episodes[ep] (per-layout values of the collection: tried values are recorded
        in the run's params_ep.jsonl). Per-layout keys insert_file / jpath_file / author_path_file replace the CLI ones."""
        q = json.loads(json.dumps(DEFAULT))
        q.update(over.get('common', {}))
        q.update(over.get(a.hand, {}))
        q.update(over.get('episodes', {}).get(ep, {}) if ep else {})
        q['hand'] = a.hand
        load_author(q, a.author, a.retarget.format(hand=a.hand))
        if a.fcut:
            q['F_cut_yaw'] = json.loads(Path(a.fcut).read_text())['T']
        ins = q.get('insert_file') or a.insert
        if ins and ('{ep}' not in ins or ep):
            load_insert(q, ins.format(hand=a.hand, ep=ep), a.retarget.format(hand=a.hand))
        q['video_stride'] = a.video_stride
        return q
    params = make_params()
    if a.author_t0:
        AUTHOR_T0.update(json.loads(Path(a.author_t0).read_text()))
    if a.seeds.startswith('@'):
        f, _, rng = a.seeds[1:].partition('[')
        rows = json.loads(Path(f).read_text())
        s, e = (int(x) if x else None for x in rng.rstrip(']').split(':')) if rng else (None, None)
        seeds = [r['reset_seed'] for r in rows[s:e]]
        ep_of = {int(r['reset_seed']): r.get('episode') for r in rows[s:e]}
        if a.construction_seed is None:
            a.construction_seed = int(rows[s:e][0]['construction_seed'])
    else:
        seeds = [int(x) for x in a.seeds.split(',')]
        ep_of = {}
    a.out.mkdir(parents=True, exist_ok=True)
    jdump(a.out / 'params.json', params)
    env, wrapped, contract = build_env(a.hand, a.out, construction_seed=a.construction_seed or 0, cameras=a.png > 0)
    jdump(a.out / 'construction.json', dict(construction_seed=a.construction_seed or 0, seeds=seeds))
    jdump(a.out / 'predicate_probe.json', predicate_probe(env))
    print('T43 PREDICATE', json.dumps(predicate_probe(env)), flush=True)
    job = dict(task=TASK, paper_variant=None)
    results = []
    done = set()
    rf = a.out / 'results.jsonl'
    if rf.exists():   # resume
        for line in rf.read_text().splitlines():
            r = json.loads(line); results.append(r); done.add(int(r['seed']))
    try:
        for i, seed in enumerate(seeds):
            if seed in done:
                continue
            if a.target_success and sum(r['success'] for r in results) >= a.target_success:
                break
            t = time.monotonic()
            ep = ep_of.get(int(seed))
            params = make_params(ep)
            params['_ep'] = ep
            params['_construction_seed'] = int(a.construction_seed or 0)
            apath, jpath = params.get('author_path_file') or a.author_path, params.get('jpath_file') or a.jpath
            if apath:   # author palm path (rt_ref npz + json) up to the pre-grasp region, every via_step frames
                params['author_via'] = author_via(apath.format(hand=a.hand, ep=ep), params)
            if jpath:   # joint-space approach to the pre-insert pose of this layout (world palm waypoints, IK offline)
                params['author_via'] = json.loads(Path(jpath.format(hand=a.hand)).read_text())[ep]['way_w']
            with open(a.out / 'params_ep.jsonl', 'a') as fh:
                fh.write(json.dumps(dict(episode=ep, seed=int(seed), override=over.get('episodes', {}).get(ep, {}))) + '\n')
            try:
                r = run_episode(env, wrapped, contract, seed, params, a.out / f'ep{i:03d}_s{seed}', a.max_steps,
                                png=i < a.png, job=job, main_dir=a.out if i == 0 else None)
            except Exception as exc:
                r = dict(seed=seed, success=False, failure=f'error: {exc!r}', last_phase='error', traceback=traceback.format_exc())
            r['episode_index'] = i
            r['wall_s'] = time.monotonic() - t
            results.append(r)
            with open(rf, 'a') as fh:
                fh.write(json.dumps({k: v for k, v in r.items() if k != 'traceback'}, default=str) + '\n')
            print('T43 EP', i, json.dumps({k: r.get(k) for k in ('seed', 'success', 'first_success_step', 'failure', 'last_phase',
                  'cuts', 'lift_max_m', 'hinge_min_cut', 'hinge_max_cut', 'frac_cut_fixed_contact', 'frac_cut_moving_contact',
                  'grasp_match_err', 'wall_s')}, default=str), flush=True)
            if 'traceback' in r:
                print(r['traceback'], flush=True)
        ok = sum(r['success'] for r in results)
        print(f'T43 DONE {a.hand} {ok}/{len(results)}', flush=True)
    finally:
        wrapped.close()


if __name__ == '__main__':
    main()
