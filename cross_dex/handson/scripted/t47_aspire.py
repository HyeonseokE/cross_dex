"""ASPIRE-style closed-loop program for HandsOn t47_trigger_drill_on_block (PhysX), built from cross_dex.handson/skills.

Program (right arm; left arm stays at its start pose), same code and order for every hand (hand differences = params):
  turn   : this layout's own Wuji1 author turn (palm path in the drill's start frame, hand retargeted per frame);
           postcondition: drill upright and turned to the author's post-turn yaw (retry the turn tail if under-turned).
  grasp  : author grasp (this episode's final palm-in-drill pose, live drill frame) -> close -> lift with slip check;
           retry the approach on failure.
  carry  : move the held drill above the block, then to this episode's author drill-in-wood press pose (closed loop on
           the measured drill pose; in-hand slip corrected).
  press  : armed-only trigger press: push the tip onto the block until the task registers wood contact and the trigger
           is released (stage 3), then flex the index until the trigger is in (privileged trigger fraction) and hold.
Usage: run.sh t47_aspire.py --hand wuji2 --out <dir> --seeds a,b --episodes e016800,e016801 --templates .. --retarget ..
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
from common import build_env, reset_episode, object_poses, jdump, SubstepRecorder, pose_T  # noqa: E402
from cross_dex.handson.skills.core import Runner, Obs, Result, T_pose, pose_err  # noqa: E402
from cross_dex.handson.skills import manip as S  # noqa: E402
from cross_dex.handson.skills.core import step_towards  # noqa: E402

VERSION = 'p1'
# hand20 order per finger: mcp flex, mcp abd, pip, dip (Wuji2 and Sharpa)
IDX_FLEX, IDX_ABD = [4, 6, 7], 5
DRILL_TIP_LOCAL = np.array([0.0, 0.0916, 0.060])      # ycb05 drill tip in the drill frame
SQUEEZE_MASK = np.r_[1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1].astype(float)

DEFAULT = dict(
    max_lin_step=0.008, max_rot_step_deg=5.0,
    # turn
    turn_lin=0.02, turn_rot=0.2, turn_tilt_max_deg=12.0, turn_yaw_tol_deg=15.0, turn_retries=0, turn_tail_frac=0.5, turn_under_fatal=0,
    turn_dz=-0.01, turn_tilt_guard_deg=6.0, turn_live_w=0.0, turn_cut_frac=0.9, turn_in_m=0.0,
    # grasp
    pre_open=0.3, pre_clear_m=0.04, squeeze=0.5, close_steps=15, settle_steps=10, lift_dz=0.05, lift_steps=30,
    lift_follow=0.3, grasp_retries=2, grasp_timeout=150, app_settle=5, app_anchor='start', app_open=0.5, app_out_m=0.0, app_in_frames=15, app_tilt_guard_deg=90.0, app_out_max=0.03, retry_back=[-0.04, 0.0, 0.02], retry_up_m=0.06, grasp_mode='author', replay_tcp_file=None, replay_hand_frac=0.0, replay_hold=30, replay_hand='open', replay_open_last=0, replay_full=False, carry_tcp_scale=1, carry_lift_m=0.0, squeeze_ramp=15, lift_check_k=10**6, lift_check_m=0.01, replay_off=[0.0, 0.0, 0.0], carry_settle=40, carry_settle_m=0.008, replay_source='self', near_xy_m=0.05, near_yaw_deg=10.0, replay_settle=5, guard_trig=0.1, guard_min=0.0, guard_rate=0.04, replay_idx_lead=10, replay_lin=0.05, app_final_frames=10, app_final_m=0.05, app_final_up=0.08, guard_timeout=80, guard_move_m=0.004, guard_move_deg=3.0, guard_back_m=0.004, app_dz=0.0, grasp_dz=0.0, seek_offsets=[[0.0, -0.01], [0.01, -0.01], [0.0, -0.02], [0.01, 0.0]], app_side_m=0.05, app_side_up=0.01, app_side_lin=0.003,
    # carry
    carry_up_m=0.12, carry_over_m=0.08, carry_obj_lin=0.003, carry_obj_rot_deg=1.5, carry_timeout=300, drop_tol_m=0.04, drop_tips=1.0, grip_tol_m=0.03, carry_mode='author', carry_time_scale=2, carry_path_frac=0.9,
    # press
    press_back_m=0.0, push_down=0.3, press_lin=0.003, push_step=0.0002, push_loss_jump=0.002, push_max=0.02, press_mode='servo', down_xy_max=0.01, down_align_m=0.03, reach=False, onset_file=None, press_grip=False, carry_hand='end', grip_file=None, good_file=None, pool_file=None, seat_max_m=0.0, seat_min_n=5.0, seat_other_n=0.0, tg_deg=0.0, tg_step=0.002, tg_max=0.04, tg_decay=0.97, tg_open=0.0, rp_open=0.0, rp_close=20, grip_shift_d=[0.0, 0.0, 0.0], grip_shift_frames=30, idx_hook=0.0, hook_steps=15, trig_servo=False, off_release=0, env_trig_lift=0.0, carry_extra=0, press_retries=0, precurl=0.0, repress_timeout=230, repress_up_m=0.03, repress_steps=20, repress_abd=[0.0, -0.25, 0.25], env_lift_steps=15, push_on_press=0.0, other_min_n=0.0, grip_adapt_m=0.0, grip_adapt_axes=[1.0, 1.0, 1.0], other_extra_max=1.0, servo_hold=0.85, servo_back=0.03, grip_blend=20, grip_open=0.4, grip_pre_out=0.05, grip_back_m=0.04, grip_up_m=0.04, grip_guard_m=0.006, grip_timeout=80, grip_lin=0.004, close_squeeze=0.0, carry_squeeze=0.5, press_grip_blend=20, press_grip_min_m=0.03, press_grip_guard_m=0.015, press_grip_guard_deg=8.0, regrip_max=0, regrip_tol=0.012, regrip_gain=1.0, regrip_open=0.4, reach_every=6, reach_step=0.08, down_scale=5.0, idx_rate=0.02, idx_rate_fast=0.05, idx_rate_contact=0.01, stall_steps=10**6, stall_jump=0.1, stall_abd=0.1, lock_lost_steps=20, idx_max=1.6, sweep_after=1.3, sweep_amp=0.3, sweep_period=60, press_timeout=400,
    hold_release_trigger=0.2,
)


def yaw_deg(T):
    return math.degrees(math.atan2(T[1, 1], T[0, 1]))


def tilt_deg(T):
    return math.degrees(math.acos(np.clip(T[2, 2], -1, 1)))


def load_episode(p, templates, rt, episode):
    """This layout's author template, with the target hand's palm offset X and retargeted hand20 per frame."""
    X = np.asarray(rt['X_palm_offset'], float)
    e = next(t for t in templates if t['episode'] == episode)
    H = np.asarray(rt['templates'][episode], float)
    kf = rt['keyframes']
    # cut the author turn where its drill has done turn_cut_frac of its rotation: frames up to the cut are played in the
    # drill's START frame (they push the drill round), the rest of the approach in the LIVE drill frame (relative pose
    # palm-in-drill), so a drill that turned less than the author's is approached where it actually is
    cut = e['turn_end']
    if e['turn_end'] > 0 and p['turn_cut_frac'] < 1.0:
        yaws = np.unwrap([math.atan2(m[1][1], m[0][1]) for m in e['drill_in_drill0']])
        prog = (yaws - yaws[0]) / (yaws[-1] - yaws[0]) if abs(yaws[-1] - yaws[0]) > 1e-3 else np.ones(len(yaws))
        cut = int(np.argmax(prog >= p['turn_cut_frac']))
    rel = [np.linalg.inv(np.asarray(dm)) @ np.asarray(pm) for dm, pm in zip(e['drill_in_drill0'][cut + 1:], e['palm_in_drill0'][cut + 1:])]
    e = dict(e, turn_end=cut, palm_in_drill0=e['palm_in_drill0'][:cut + 1], drill_in_drill0=e['drill_in_drill0'][:cut + 1],
             palm_in_drill=[m.tolist() for m in rel] + list(e['palm_in_drill']))
    ax = np.array([0.0, 1.0, 0.0])          # drill barrel axis (drill frame), = YCB05_DRILL_AXIS_LOCAL
    p['ep'] = dict(tip_axis=ax,
        episode=episode, turn_end=e['turn_end'],
        turn_path=[(np.asarray(m) @ X) for m in e['palm_in_drill0']] if e['turn_end'] > 0 else [],
        turn_hand=H[:e['turn_end'] + 1] if e['turn_end'] > 0 else H[:1],
        drill_turned=np.asarray(e['drill_in_drill0'][-1], float),
        drill_path=[np.asarray(m, float) for m in e['drill_in_drill0']],
        app_path=[(np.asarray(m) @ X) for m in e['palm_in_drill']],
        app_hand=H[e['turn_end'] + 1:] if len(e['palm_in_drill']) else H[-1:],
        G=(np.asarray(e['palm_in_drill'][-1] if e['palm_in_drill'] else e['palm_in_drill0'][-1]) @ X),
        hand_grasp=H[-1],
        press_in_wood=np.asarray(e['press_drill_in_wood'], float),
        hand_press_idx=np.asarray(kf['q_press']['q'] if isinstance(kf['q_press'], dict) else kf['q_press'], float)[4:8],
    )
    return p


class T47Runner(Runner):
    """Runner whose observation also carries the task metrics (privileged: stage, trigger fraction, contact flags)."""

    def obs(self, step):
        drill, wood = object_poses(self.env)
        st = {}
        palm, tips = {}, {}
        for side in ('right', 'left'):
            robot = self.env._robots[side]
            b = np.asarray(robot.data.body_state_w.detach().cpu().numpy())[0, :, :7].copy()
            if getattr(self.env, '_isaaclab_uses_xyzw', False):
                b[:, 3:] = b[:, [6, 3, 4, 5]]
            names = list(robot.body_names)
            palm[side] = pose_T(b[names.index(f'{side}_palm_link')])
            tips[side] = np.array([b[names.index(n), :3] for n in self.tips[side]])
        m = dict(getattr(self.env, '_last_ycb05_metrics', None) or {})
        D = pose_T(drill)
        m = dict(getattr(self.env, '_last_ycb05_metrics', None) or {})
        # privileged hand/handle contact force (task sensors): thumb + other non-index fingers on the drill handle
        near = float(m.get('thumb_handle_force_n', 0.0) or 0.0) + float(m.get('nonindex_handle_force_n', 0.0) or 0.0)
        force = {'right': float(near), 'left': 0.0}
        o = Obs(step, {'drill': D, 'wood': pose_T(wood)}, palm, tips, force, st)
        o.m = m
        if not hasattr(self, 'trig_in_drill'):
            # privileged: trigger position in the drill frame from the USD scene (rigid except its 4 mm travel)
            from common import prim_world
            from handson.sim.isaaclab.ycb05_semantics import YCB05_DRILL_NAME, YCB05_TRIGGER_BODY_NAME
            Dm, Tm = prim_world(self.env, YCB05_DRILL_NAME), prim_world(self.env, YCB05_TRIGGER_BODY_NAME)
            self.trig_in_drill = None
            if Dm is not None and Tm is not None:
                Dm = Dm.copy(); Dm[:3, :3] /= np.linalg.norm(Dm[:3, :3], axis=0)
                self.trig_in_drill = (np.linalg.inv(Dm) @ Tm[:, 3])[:3]
        o.trig = None if self.trig_in_drill is None else (D @ np.r_[self.trig_in_drill, 1.0])[:3]
        return o


class Program:
    def __init__(self, p, runner):
        self.p, self.runner = p, runner
        self.stage = 'start'
        self.log = []
        self.step = 0

    def enter(self, name):
        self.stage = name
        self.log.append((self.step, name))

    def note(self, s):
        self.log.append((self.step, s))

    # ---- phases ----
    def turn(self, arm, obs):
        p, e = self.p, self.p['ep']
        if not e['turn_path']:
            return Result(True, data=dict(skipped=True)), obs
        D0 = obs.objects['drill'].copy()
        path = [m.copy() for m in e['turn_path']]
        for m in path:
            m[2, 3] += p['turn_dz']
            inward = -m[:3, 3].copy(); inward[2] = 0      # toward the drill's start origin (start frame), horizontal
            m[:3, 3] += inward / max(np.linalg.norm(inward), 1e-6) * p['turn_in_m']
        target_yaw = yaw_deg(D0 @ e['drill_turned'])
        for attempt in range(1 + p['turn_retries']):
            i0 = 0 if attempt == 0 else int(len(path) * (1 - p['turn_tail_frac']))
            seg, hseg = path[i0:], e['turn_hand'][i0:]
            # path is in the drill's START frame (author turn); a retry replays the tail re-anchored so that the current
            # drill takes the place of the author's drill at the tail start
            anchor = D0 if attempt == 0 else obs.objects['drill'] @ np.linalg.inv(e['drill_path'][i0])
            if attempt:
                r = yield from S.move_palm(arm, lambda o: anchor @ seg[0] @ _up(0.03), hseg[0], tol_m=0.03, tol_deg=20.0, timeout=120, feedback='pos')
            for j, (G, h) in enumerate(zip(seg, hseg)):
                # anchor between the drill's start frame and the frame in which the LIVE drill sits where the author's
                # drill was at this frame (w = turn_live_w): a lagging drill pulls the path back instead of the palm
                # pushing through (and tipping) it
                live = obs.objects['drill'] @ np.linalg.inv(e['drill_path'][min(i0 + j, len(e['drill_path']) - 1)])
                obs = yield S.cmd(blendT(anchor, live, p['turn_live_w']) @ G, h, p['turn_lin'], p['turn_rot'])
                n_guard = 0
                while tilt_deg(obs.objects['drill']) > p['turn_tilt_guard_deg'] and n_guard < 30:
                    n_guard += 1          # tilt guard: hold the path and back the palm up until the drill settles
                    obs = yield S.cmd(anchor @ G @ _up(0.01 * min(n_guard, 10) / 10), h, p['turn_lin'], p['turn_rot'])
                if n_guard:
                    self.guards = getattr(self, 'guards', 0) + 1
                if tilt_deg(obs.objects['drill']) > p['turn_tilt_max_deg'] + 10:
                    return Result(False, 'turn_tipped', dict(tilt=tilt_deg(obs.objects['drill']))), obs
            for _ in range(10):
                obs = yield S.cmd(arm.cmd, hseg[-1])
            D = obs.objects['drill']
            dy = (yaw_deg(D) - target_yaw + 180) % 360 - 180
            self.note(f'turn{attempt} dyaw={dy:.1f} tilt={tilt_deg(D):.1f}')
            if tilt_deg(D) > p['turn_tilt_max_deg']:
                return Result(False, 'turn_tipped', dict(tilt=tilt_deg(D))), obs
            if abs(dy) <= p['turn_yaw_tol_deg']:
                return Result(True, data=dict(dyaw=dy)), obs
        return Result(not p['turn_under_fatal'], 'turn_under', dict(dyaw=dy)), obs

    def grasp(self, arm, obs):
        p, e = self.p, self.p['ep']
        hg = np.asarray(e['hand_grasp']) + p['squeeze'] * SQUEEZE_MASK
        pre = p['pre_open'] * np.asarray(e['hand_grasp'])
        G = e['G'].copy(); G[2, 3] += p['grasp_dz']     # drill frame z (up while standing)
        used = {e['episode']}
        last = Result(False, 'grasp_none')
        for attempt in range(1 + p['grasp_retries']):
            if attempt == 0 and p['grasp_mode'] == 'side':
                # straight side approach onto the author grasp: retreat outward if the palm is close, go to a stand-off
                # pose (author grasp pose moved app_side_m outward + app_side_up up, drill frame), open hand, then in
                out = G[:3, 3].copy(); out[2] = 0
                out /= max(np.linalg.norm(out), 1e-6)
                so = np.eye(4); so[:3, 3] = out * p['app_side_m'] + np.array([0, 0, p['app_side_up']])
                Pin = np.linalg.inv(obs.objects['drill']) @ obs.palm[arm.side]
                if np.linalg.norm(Pin[:2, 3]) < np.linalg.norm(G[:2, 3]) + 0.03:
                    rr = Pin.copy(); rr[:3, 3] += out * p['app_side_m'] + np.array([0, 0, p['app_side_up']])
                    Dr = obs.objects['drill'].copy()
                    r = yield from S.move_palm(arm, lambda o: Dr @ rr, pre, tol_m=0.02, tol_deg=20.0, timeout=40, feedback='pos')
                Da = obs.objects['drill'].copy()
                r = yield from S.move_palm(arm, lambda o: o.objects['drill'] @ so @ G, pre, tol_m=0.015, tol_deg=12.0, timeout=120, feedback='pos')
                self.note(f'side standoff ok={r.ok} err={r.data.get("err")}')
                r = yield from S.move_palm(arm, lambda o: o.objects['drill'] @ G, pre, tol_m=0.008, tol_deg=8.0, timeout=80, feedback='pos', lin=p['app_side_lin'])
                obs = yield S.cmd(arm.cmd, pre)
                self.note(f'side in ok={r.ok} err={r.data.get("err")} tilt={tilt_deg(obs.objects["drill"]):.1f}')
            elif attempt == 0 and p['grasp_mode'] == 'final':
                # author's FINAL approach only: the last app_final_frames of its palm path give the approach vector v
                # (drill frame); go high above the pre-grasp (G - v * app_final_m), down to it, then in along v
                path = e['app_path'] if len(e['app_path']) > 1 else e['turn_path']
                k0 = max(0, len(path) - 1 - p['app_final_frames'])
                v = G[:3, 3] - np.asarray(path[k0])[:3, 3]
                v = v / max(np.linalg.norm(v), 1e-6)
                Pre = G.copy(); Pre[:3, 3] -= v * p['app_final_m']
                Hi = Pre.copy(); Hi[2, 3] += p['app_final_up']
                for name, Tg, tol in (('hi', Hi, 0.02), ('pre', Pre, 0.012)):
                    r = yield from S.move_palm(arm, lambda o, Tg=Tg: o.objects['drill'] @ Tg, pre, tol_m=tol, tol_deg=12.0, timeout=120, feedback='pos')
                    self.note(f'final_{name} ok={r.ok} err={r.data.get("err")}')
                # guarded move in: stop as soon as the drill starts to move (privileged pose), back off a little
                obs = yield S.cmd(arm.cmd, pre)
                Dg = obs.objects['drill'].copy()
                Gw = Dg @ G
                moved = False
                for t in range(p['guard_timeout']):
                    dp, da = pose_err(obs.objects['drill'], Dg)
                    if dp > p['guard_move_m'] or da > p['guard_move_deg']:
                        moved = True
                        break
                    if pose_err(obs.palm[arm.side], Gw)[0] < 0.006:
                        break
                    obs = yield S.cmd(Gw, pre, p['app_side_lin'], None, 'pos')
                if moved:
                    back = arm.cmd.copy(); back[:3, 3] -= (Dg[:3, :3] @ v) * p['guard_back_m']
                    for _ in range(8):
                        obs = yield S.cmd(back, pre)
                    G = np.linalg.inv(obs.objects['drill']) @ obs.palm[arm.side]     # grasp where we are
                self.note(f'final_in moved={moved} t={t} palm_err={pose_err(obs.palm[arm.side], obs.objects["drill"] @ e["G"])} tilt={tilt_deg(obs.objects["drill"]):.1f}')
            elif attempt == 0:
                # author approach: this episode's palm path in the LIVE drill frame (after its turn), hand streamed with it
                obs = yield S.cmd(arm.cmd, e['app_hand'][0])
                Da = obs.objects['drill'].copy()     # approach anchored at the drill pose when it starts ('start'):
                out = G[:3, 3].copy(); out[2] = 0    # a drill nudged by the fingers is not chased around.
                out /= max(np.linalg.norm(out), 1e-6)   # outward (drill frame, horizontal from the handle to the palm)
                n, extra = len(e['app_path']), 0.0
                for i, (Gi, h) in enumerate(zip(e['app_path'], e['app_hand'])):
                    # stand off app_out_m outward, closing in over the last app_in_frames; + extra while the drill tilts
                    if tilt_deg(obs.objects['drill']) > p['app_tilt_guard_deg']:
                        extra = min(extra + 0.002, p['app_out_max'])
                    off = np.eye(4); off[:3, 3] = out * (p['app_out_m'] * min(1.0, (n - 1 - i) / max(p['app_in_frames'], 1)) + extra)
                    off[2, 3] += p['app_dz']        # world-ish (drill frame z = up while the drill stands) height offset
                    base = Da if p['app_anchor'] == 'start' else obs.objects['drill']
                    obs = yield S.cmd(base @ off @ Gi, p['app_open'] * np.asarray(h), p['turn_lin'], p['turn_rot'])
                self.note(f'app done tilt={tilt_deg(obs.objects["drill"]):.1f} extra={extra:.3f}')
                for _ in range(p['app_settle']):
                    obs = yield S.cmd(obs.objects['drill'] @ G, p['app_open'] * np.asarray(e['app_hand'][-1]))
            else:
                # retry with another author grasp: the bank entry whose drill yaw (world, at its grasp) is closest to
                # the live drill's, not used yet; approach from above (world z) and descend
                Dl = obs.objects['drill']
                cand = sorted((b for b in p['bank'] if b['episode'] not in used),
                              key=lambda b: abs((b['yaw'] - yaw_deg(Dl) + 180) % 360 - 180))
                if cand:
                    used.add(cand[0]['episode'])
                    G = np.asarray(cand[0]['G'], float)
                    hg = np.asarray(cand[0]['hand'], float) + p['squeeze'] * SQUEEZE_MASK
                    pre = p['pre_open'] * np.asarray(cand[0]['hand'], float)
                r = yield from S.move_palm(arm, lambda o: o.objects['drill'] @ G @ _up(0.0) + _lift(p['retry_up_m']), pre, tol_m=0.02, tol_deg=15.0, timeout=120, feedback='pos')
                r = yield from S.move_palm(arm, lambda o: o.objects['drill'] @ G, pre, tol_m=0.01, tol_deg=10.0, timeout=80, feedback='pos', lin=0.004)
                self.note(f'reapproach{attempt} {cand[0]["episode"] if cand else "-"} ok={r.ok} err={r.data.get("err")}')
            hfrom = pre if (attempt or p['grasp_mode'] in ('side', 'final')) else p['app_open'] * np.asarray(e['app_hand'][-1])
            goal = obs_drill(arm, G, (yield S.cmd(arm.cmd, hfrom)))
            r2 = yield from S.close_grasp(arm, goal, hfrom, hg, steps=p['close_steps'], settle=p['settle_steps'], force_min=0.0)
            # privileged handle contact sensors: a grasp needs thumb AND another finger on the handle; if not, reopen,
            # shift the palm (drill frame offsets, e.g. lower / closer to the handle) and close again
            o = yield S.cmd(arm.cmd, hg)
            ok_c = bool(o.m.get('thumb_handle_contact')) and bool(o.m.get('nonindex_handle_contact'))
            self.note(f'close{attempt} palm_err={pose_err(o.palm[arm.side], o.objects["drill"] @ G)} thumb={o.m.get("thumb_handle_force_n", 0):.1f} other={o.m.get("nonindex_handle_force_n", 0):.1f} stable={o.m.get("stable_grasp")}')
            out = G[:3, 3].copy(); out[2] = 0; out /= max(np.linalg.norm(out), 1e-6)
            for j, (din, dz) in enumerate(p['seek_offsets'] if not ok_c else []):
                Gs = G.copy(); Gs[:3, 3] += -out * din + np.array([0, 0, dz])
                for _ in range(10):
                    o = yield S.cmd(arm.cmd, pre)
                r = yield from S.move_palm(arm, lambda oo: oo.objects['drill'] @ Gs, pre, tol_m=0.006, tol_deg=8.0, timeout=40, feedback='pos', lin=0.003)
                goal = o.objects['drill'] @ Gs
                r2 = yield from S.close_grasp(arm, goal, pre, hg, steps=p['close_steps'], settle=p['settle_steps'], force_min=0.0)
                o = yield S.cmd(arm.cmd, hg)
                ok_c = bool(o.m.get('thumb_handle_contact')) and bool(o.m.get('nonindex_handle_contact'))
                self.note(f'seek{j} in={din} dz={dz} thumb={o.m.get("thumb_handle_force_n", 0):.1f} other={o.m.get("nonindex_handle_force_n", 0):.1f}')
                if ok_c:
                    break
            r3 = yield from S.lift_with_slip_check(arm, 'drill', hg, dz=p['lift_dz'], steps=p['lift_steps'], follow=p['lift_follow'], force_min=0.0)
            self.note(f'lift{attempt} ok={r3.ok} rise={r3.data["rise"]:.3f}')
            if r3.ok:
                o = yield S.cmd(arm.cmd, hg)
                self.runner.tip_ref = (np.linalg.inv(o.objects['drill']) @ np.c_[o.tips['right'], np.ones(5)].T).T[:, :3]
                return r3, hg
            last = Result(False, 'grasp_' + r3.cause, r3.data)
            # put it down and reopen before the next attempt
            obs = yield S.cmd(arm.cmd, hg)
            g = arm.cmd.copy(); g[2, 3] -= p['lift_dz']
            for _ in range(20):
                obs = yield S.cmd(g, hg)
            for _ in range(15):
                obs = yield S.cmd(g, pre)
            gu = g.copy(); gu[2, 3] += 0.06
            for _ in range(20):
                obs = yield S.cmd(gu, pre)
            if tilt_deg(obs.objects['drill']) > 30:
                return Result(False, 'grasp_knocked_over'), hg
        return last, hg

    def carry(self, arm, pio, hand):
        p, e = self.p, self.p['ep']
        rot = math.radians(p['carry_obj_rot_deg'])

        def final(o):
            return o.objects['wood'] @ e['press_in_wood']

        def above(o):
            g = final(o).copy()
            away = g[:3, 3] - o.objects['wood'][:3, 3]; away[2] = 0
            away /= max(np.linalg.norm(away), 1e-6)
            g[:3, 3] += away * p['carry_over_m'] + np.array([0, 0, p['carry_up_m']])
            return g
        path = e.get('carry_path')
        stages = (('carry_above', above, 0.02), ('carry_final', final, 0.012))
        if path is not None and p['carry_mode'] == 'author':
            # follow this episode's author drill path (wood frame, grasp -> press), each frame held carry_time_scale
            # steps; object setpoint limited per step; palm = setpoint * measured palm-in-object (slip corrected).
            # Keeps the arm on the author's joint branch (a direct re-orientation can flip the wrist to its limit).
            obs = yield S.cmd(arm.cmd, hand)
            sp = obs.objects['drill'].copy()
            stop = int(len(path) * p['carry_path_frac'])
            for i in range(stop):
                for _ in range(p['carry_time_scale']):
                    if not S.in_hand(obs, arm, 'drill', pio, p['drop_tol_m']) and obs.force[arm.side] < p['drop_tips']:
                        self.note('carry_path dropped')
                        return Result(False, 'carry_dropped')
                    sp = step_towards(sp, obs.objects['wood'] @ path[i], p['carry_obj_lin'] * 2, rot * 2)
                    pio_m = np.linalg.inv(obs.objects['drill']) @ obs.palm[arm.side]
                    obs = yield S.cmd(sp @ pio_m, hand, None, None, True)
            self.note(f'carry_path done err={pose_err(obs.objects["drill"], obs.objects["wood"] @ path[stop - 1])}')
            stages = (('carry_final', final, 0.012),)
        for name, fn, tol in stages:
            r = yield from S.carry_object(arm, 'drill', fn, hand, pio, tol_m=tol, tol_deg=8.0, timeout=p['carry_timeout'],
                                          obj_lin=p['carry_obj_lin'], obj_rot=rot, drop_tol_m=p['drop_tol_m'], drop_force=p['drop_tips'])
            self.note(f'{name} ok={r.ok} {r.cause} err={r.data.get("err")}')
            if not r.ok and r.cause == 'dropped':
                return Result(False, 'carry_dropped')
        return Result(True)

    def press(self, arm, hand):
        p, e = self.p, self.p['ep']
        obs = yield S.cmd(arm.cmd, hand)
        push, idx, had_wood = 0.0, 0.0, False
        lock, lost, sweep, ts = False, 0, 0.0, 0
        trig_hist = []; hook_t = 0; tbest, ibest = 0.0, 0.0; env_lift = 0; notc = 0
        push_hold = 0.0
        dmin, reach_best, reach_q, reach_k, reach_dir, reach_t = 9.0, 9.0, [0.0, 0.0], 0, 0.0, 0
        h0 = np.asarray(hand, float)
        hp = h0.copy(); hp[4:8] = e['hand_press_idx']
        for t in range(p['press_timeout'] if getattr(self, 'press_att', 0) == 0 else p['repress_timeout']):
            m = obs.m
            stage = int(m.get('stage', 0))
            trig = float(m.get('trigger_fraction', 0) or 0)
            wood = bool(m.get('wood_drill_contact', False))
            # keep a firm tip/block contact (a flickering contact resets the task's arming): push deeper while there is
            # no contact, and on every contact loss after contact was seen; hold the depth once armed
            if not wood:
                push = min(push + (p['push_loss_jump'] if had_wood else p['push_step']), p['push_max'])
            elif stage != 3:
                push = min(push + p['push_step'] * 0.5, p['push_max'])
            had_wood = wood
            tcon = bool(m.get('index_trigger_contact')) or bool(m.get('wrong_trigger_contact'))
            notc = 0 if tcon else notc + 1
            if p['push_on_press'] > 0 and stage == 3 and trig > 0.3 and wood:
                # pressing the trigger pushes the drill up out of the hand/off the block: lean in while pressing
                push = min(push + p['push_on_press'], p['push_max'])
            if p['env_trig_lift'] > 0 and trig > 0.3 and notc > p['env_lift_steps']:
                # the trigger is pressed by the block/table, not by a finger (no finger-trigger contact): this blocks
                # the arming (needs trigger <= 0.2 at block contact). Back the drill off a little
                push = max(push - p['env_trig_lift'], 0.0); push_hold = push
                env_lift += 1
            W = obs.objects['wood']
            if p['press_mode'] == 'down':
                # keep the palm orientation reached by the author-path carry (no wrist re-solve), move the drill tip
                # over the block centre and lower it until the drill touches the block (any drill/block contact arms)
                if t == 0:
                    P0 = obs.palm[arm.side].copy()
                tip = obs.objects['drill'] @ np.r_[DRILL_TIP_LOCAL, 1.0]
                if np.linalg.norm(W[:2, 3] - tip[:2]) > p['down_align_m'] and not wood:
                    push = push_hold          # not over the block yet: do not lower
                push_hold = push
                palm_goal = P0.copy()
                palm_goal[:2, 3] = obs.palm[arm.side][:2, 3] + np.clip(W[:2, 3] - tip[:2], -p['down_xy_max'], p['down_xy_max'])
                palm_goal[2, 3] = P0[2, 3] - push * p['down_scale']
            else:
                goal = W @ e['press_in_wood']
                d = goal[:3, :3] @ e['tip_axis']
                goal = goal.copy(); goal[:3, 3] += d * push - np.array([0, 0, p['push_down'] * push])
                # palm goal = object goal * measured palm-in-object (in-hand slip corrected, like carry_object)
                palm_goal = goal @ (np.linalg.inv(obs.objects['drill']) @ obs.palm[arm.side])
            if stage == 3:
                # stall: on the trigger but it is not moving -> curl harder and shift the contact sideways a little
                trig_hist.append(trig)
                if lock and len(trig_hist) > p['stall_steps'] and trig - min(trig_hist[-p['stall_steps']:]) < 0.05 and trig < 0.9:
                    idx = min(idx + p['stall_jump'], p['idx_max']); sweep += p['stall_abd'] * (1 if (len(trig_hist) // p['stall_steps']) % 2 else -1)
                    trig_hist.clear()
                fast = idx < 1.0 and not lock      # slow down once the index is on the trigger (keeps the tip contact)
                if p['trig_servo'] and lock:
                    # privileged trigger angle: remember the index command that gave the deepest press; stop curling
                    # once it is pressed (curling on slides the tip off the trigger's edge); on a slip, go back to it
                    if trig > tbest + 0.02:
                        tbest, ibest = trig, idx
                    if trig >= p['servo_hold']:
                        pass
                    elif tbest > 0.5 and trig < tbest - 0.3:
                        idx = ibest - p['servo_back']; tbest = trig
                    else:
                        idx = min(max(idx, 0.0) + p['idx_rate_contact'], p['idx_max'])
                else:
                    idx = min(max(idx, 0.0) + (p['idx_rate_fast'] if fast else p['idx_rate_contact'] if lock else p['idx_rate']), p['idx_max'])
            elif p['precurl'] > 0 and trig < 0.1:
                # while lowering onto the block, pre-curl the index part way (not to the trigger) so the press after
                # arming is short; the trigger stays released (arming needs <= 0.2)
                idx = min(max(idx, 0.0) + p['idx_rate_fast'], p['precurl'])
            elif trig > p['hold_release_trigger']:
                idx = max(idx - 2 * p['idx_rate'], -1.0)      # below 0: open the index under its grasp value
            if idx >= 0:
                h = h0 + min(idx, 1.0) * (hp - h0)
                if idx > 1.0:
                    h[IDX_FLEX] += (idx - 1.0)
                if p['idx_hook'] > 0 and stage == 3:
                    # curl the index PIP/DIP first (hook): its tip then meets the trigger lower, at a larger MCP flex,
                    # and pulls it instead of sliding off its front edge with a straight finger
                    h[IDX_FLEX[1:]] += p['idx_hook'] * min(1.0, hook_t / p['hook_steps'])
                    hook_t += 1
                tc = bool(m.get('index_trigger_contact')) or bool(m.get('wrong_trigger_contact'))
                if obs.trig is not None:
                    dtip = float(np.linalg.norm(obs.tips[arm.side][1] - obs.trig))
                    dmin = min(dmin, dtip)
                    if p['reach'] and stage == 3 and not tc and not lock:
                        # coordinate search on (index abduction, extra flex) minimising the index-tip/trigger distance
                        if t - reach_t >= p['reach_every']:
                            if dtip < reach_best - 1e-4:
                                reach_best = dtip                     # keep the last move
                            else:
                                reach_q[reach_k % 2] -= reach_dir     # undo it, try the next move
                                reach_k += 1
                            reach_dir = p['reach_step'] * (1 if (reach_k // 2) % 2 == 0 else -1)
                            reach_q[reach_k % 2] += reach_dir
                            reach_t = t
                        h[IDX_ABD] += reach_q[0]; h[IDX_FLEX] += reach_q[1]
                if tc:
                    lock, lost = True, 0          # privileged trigger contact: freeze the sweep where the index found it
                elif lock:
                    lost += 1
                    if lost > p['lock_lost_steps']:
                        lock = False
                h[IDX_ABD] += p['repress_abd'][getattr(self, 'press_att', 0) % len(p['repress_abd'])]
                if lock:
                    h[IDX_ABD] += sweep
                elif idx > p['sweep_after'] and stage == 3 and trig < 0.3:
                    # index fully curled but not on the trigger: sweep it sideways (abduction) to find it
                    ts += 1
                    sweep = p['sweep_amp'] * math.sin(2 * math.pi * ts / p['sweep_period'])
                    h[IDX_ABD] += sweep
            else:
                h = h0.copy(); h[IDX_FLEX] = h0[IDX_FLEX] * (1.0 + idx)
            obs = yield S.cmd(palm_goal, h, p['press_lin'], None, True)
        self.note(f'press dmin={dmin:.3f} reach={np.round(reach_q, 2).tolist()}')
        self.note(f'press idxF={obs.m.get("index_trigger_force_n", 0):.1f} wrongF={obs.m.get("wrong_trigger_force_n", 0):.1f}')
        self.note(f'press env_lift={env_lift}')
        self.note(f'press end stage={int(obs.m.get("stage", 0))} trig={float(obs.m.get("trigger_fraction", 0) or 0):.2f} push={push:.3f} idx={idx:.2f}')
        return Result(False, 'press_timeout', dict(stage=int(obs.m.get('stage', 0))))

    def grasp_replay(self, arm):
        # same layout as the author's episode: follow its measured TCP path (world, our hand offset X) with its
        # retargeted per-frame hand up to its grasp end. Keeps the author's arm branch and drill motion (turn by finger
        # contact); then squeeze (hand-specific) and lift with the usual slip check
        p, e = self.p, self.p['ep']
        tcp, H = p['_replay_tcp'], p['_rt_hand']
        X = np.asarray(p['_X'], float)
        obs = None
        p['_off'] = np.eye(4); p['_off'][:3, 3] = p['replay_off']        # hand-specific palm-frame offset
        Gp = p.get('_G_press')
        n = len(tcp)
        if p['grasp_mode'] == 'replay3':
            return (yield from self.grasp_grip(arm, tcp, H, X))
        self.note(f'press_grip={Gp is not None}')
        Db, wmax, guard_hit = None, 0.0, False
        tilt0, tg_off, tg_hits = None, np.zeros(3), 0
        adapt_d = None
        for k in range(n):
            off = p['_off']
            if p['off_release'] > 0:
                # hand-specific approach offset, given back over the last off_release frames (final grip = author's)
                w = min(1.0, max(0.0, (n - k) / p['off_release']))
                off = np.eye(4); off[:3, 3] = w * p['_off'][:3, 3]
            Tw = pose_T(np.asarray(tcp[k], float)) @ X @ off
            if Gp is not None and k >= n - p['press_grip_blend']:
                # the author re-gripped after lifting (palm moved > press_grip_min_m on the drill between its grasp end
                # and its trigger press). Grasp straight at its press-time grip instead: blend the last frames of its
                # path into (live drill) @ (author palm-in-drill at the trigger press)
                if Db is None and obs is not None:
                    Db = obs.objects['drill'].copy()
                if obs is not None and wmax > 0 and (pose_err(obs.objects['drill'], Db)[0] > p['press_grip_guard_m']
                                                    or tilt_deg(obs.objects['drill']) > tilt_deg(Db) + p['press_grip_guard_deg']):
                    guard_hit = True                  # the blend is pushing the drill over: stop moving towards Gp
                if not guard_hit:
                    wmax = (k - (n - p['press_grip_blend']) + 1) / p['press_grip_blend']
                Tw = blendT(Tw, Db @ Gp @ X @ p['_off'] if Db is not None else Tw, wmax)
            if obs is not None and p['grip_adapt_m'] > 0 and p.get('_grip') is not None:
                # adaptive grip correction (privileged drill pose): at k0 = n - grip_shift_frames predict our end grip
                # = live palm-in-drill + the author's own palm-in-drill change from k0 to its grasp end; shift the rest
                # of the approach (live drill frame) by the clamped difference to the per-hand success grip G*
                k0 = n - p['grip_shift_frames']
                if k == k0:
                    ad = p['_author_dr']
                    Ga = lambda j: np.linalg.inv(pose_T(np.asarray(ad[j], float))) @ pose_T(np.asarray(p['_author_tcp_src'][j], float)) @ X
                    live = np.linalg.inv(obs.objects['drill']) @ obs.palm[arm.side]
                    pred = live[:3, 3] + (Ga(n - 1)[:3, 3] - Ga(k0)[:3, 3])
                    Gs_ = np.asarray(p['_grip']['G'], float)
                    if p.get('grip_palm_shift'):
                        # hold the handle further out (palm frame, m). Handle centre from the knuckles at the pull, out of the palm / along the fingers:
                        # author 65 / +9 mm, Wuji2 61 / -13, Sharpa 36 / -24: so deep that thumb and fingers closed over each other
                        Gs_ = Gs_ @ blendT(np.eye(4), np.block([[np.eye(3), np.asarray(p['grip_palm_shift'], float)[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]), 1.)
                    dvec = Gs_[:3, 3] - pred
                    dvec = dvec * np.asarray(p['grip_adapt_axes'], float)
                    if np.linalg.norm(dvec) > p['grip_adapt_m']:
                        dvec *= p['grip_adapt_m'] / np.linalg.norm(dvec)
                    adapt_d = dvec
                    self.note(f'grip_adapt pred={np.round(pred * 1000).tolist()} shift={np.round(dvec * 1000).tolist()}')
                if adapt_d is not None:
                    w = min(1.0, (k - k0 + 1) / p['grip_shift_frames'])
                    Tw = Tw.copy(); Tw[:3, 3] += w * obs.objects['drill'][:3, :3] @ adapt_d
            if obs is not None and np.any(p['grip_shift_d']):
                # shift the end of the approach by a fixed vector in the live drill frame (our grip lands ~2-4 cm short
                # of the success grip along drill x, where the index cannot reach the trigger)
                w = min(1.0, max(0.0, (k - (n - p['grip_shift_frames'])) / p['grip_shift_frames']))
                Tw = Tw.copy(); Tw[:3, 3] += w * obs.objects['drill'][:3, :3] @ np.asarray(p['grip_shift_d'], float)
            if p['tg_deg'] > 0 and obs is not None:
                # tilt guard: when the drill starts to tip during the author's approach/turn, back the palm off
                # (horizontally away from the drill, and up); give the offset back once it is upright again
                tl = tilt_deg(obs.objects['drill'])
                at = p['_author_tilt'][min(k, len(p['_author_tilt']) - 1)] - p['_author_tilt'][0] + tilt0
                if tl > at + p['tg_deg']:
                    rad = obs.palm[arm.side][:3, 3] - obs.objects['drill'][:3, 3]; rad[2] = 0
                    rad /= max(np.linalg.norm(rad), 1e-6)
                    tg_off = tg_off + p['tg_step'] * np.r_[rad[:2], 0.5]
                    if np.linalg.norm(tg_off) > p['tg_max']:
                        tg_off *= p['tg_max'] / np.linalg.norm(tg_off)
                    tg_hits += 1
                elif tl < at + p['tg_deg'] / 2:
                    tg_off = tg_off * p['tg_decay']
                Tw = Tw.copy(); Tw[:3, 3] += tg_off
                # open the hand in proportion to the backing-off (fingers, not only the palm, push the drill over)
                hk = np.asarray(H[min(k, len(H) - 1)], float) * (1 - p['tg_open'] * min(1.0, np.linalg.norm(tg_off) / p['tg_max']))
            else:
                hk = np.asarray(H[min(k, len(H) - 1)], float)
            if p['rp_open'] > 0:
                # hand-specific: keep the hand partly open on the approach (its fingers tip the drill), close over the
                # last pre_close frames into the author's hand
                hk = hk * (1 - p['rp_open'] * min(1.0, max(0.0, (n - p['rp_close'] - k) / p['rp_close'] + 1)))
            obs = yield S.cmd(Tw, hk, p['replay_lin'], None, False)
            if tilt0 is None:
                tilt0 = tilt_deg(obs.objects['drill'])
        if p['tg_deg'] > 0:
            self.note(f'tilt_guard hits={tg_hits} off_end={np.round(tg_off * 1000).tolist()}')
        h_end = np.asarray(H[min(len(tcp), len(H)) - 1], float)       # hand at the author's grasp end
        if p.get('author_grasp'):
            # author-style grasp: our replay turned the drill; the same-layout author's final grasp (contact IK on the
            # live drill pose, MuJoCo) takes over from here (run_episode hands control to PairedCtl in 'grasp' mode)
            p['_ag_now'] = True
            while True:
                obs = yield S.cmd(Tw, hk, p['replay_lin'], None, False)
        hg = h_end + p['squeeze'] * SQUEEZE_MASK
        if p['grasp_mode'] == 'replay2':
            # no separate close/lift (they twisted the drill in the hand 30-60 deg): the author's own path after its
            # grasp end lifts it; we only confirm contact and hand over with the author's end hand
            o = yield S.cmd(Tw, h_end, p['replay_lin'], None, False)
            # regrip: privileged trigger position. If the closed index tip is off the trigger, open, shift the palm by
            # the measured tip->trigger vector (in the drill frame, so a drill nudge does not matter) and close again
            for j in range(p['regrip_max']):
                if o.trig is None:
                    break
                d = o.trig - o.tips[arm.side][1]
                self.note(f'regrip{j} dtip={np.linalg.norm(d):.3f}')
                if np.linalg.norm(d) < p['regrip_tol']:
                    break
                Pin = np.linalg.inv(o.objects['drill']) @ Tw
                din = o.objects['drill'][:3, :3].T @ (d * p['regrip_gain'])
                ho = p['regrip_open'] * h_end
                for i in range(10):
                    o = yield S.cmd(Tw, h_end + (ho - h_end) * (i + 1) / 10, p['replay_lin'], None, False)
                Pin2 = Pin.copy(); Pin2[:3, 3] += din
                for i in range(15):
                    Tw = o.objects['drill'] @ Pin2
                    o = yield S.cmd(Tw, ho, p['replay_lin'], None, 'pos')
                for i in range(15):
                    o = yield S.cmd(Tw, ho + (h_end - ho) * (i + 1) / 15, p['replay_lin'], None, 'pos')
                for i in range(5):
                    o = yield S.cmd(Tw, h_end, p['replay_lin'], None, False)
            if p['close_squeeze'] > 0:
                # hand-specific: close harder in place (the drill still on the table) when the retargeted end hand does
                # not load the handle (Sharpa: thumb/other handle force ~0 at the author's grasp end)
                for i in range(p['close_steps']):
                    o = yield S.cmd(Tw, h_end + (i + 1) / p['close_steps'] * p['close_squeeze'] * SQUEEZE_MASK, p['replay_lin'], None, False)
                h_end = h_end + p['close_squeeze'] * SQUEEZE_MASK
                # privileged handle force: keep curling the other three fingers until they load the handle
                om = SQUEEZE_MASK.copy(); om[:8] = 0
                extra = 0.0
                while (p['other_min_n'] > 0 and o.m.get('nonindex_handle_force_n', 0) < p['other_min_n']
                       and o.m.get('thumb_handle_force_n', 0) > 1.0 and extra < p['other_extra_max']):
                    extra += 0.05
                    o = yield S.cmd(Tw, h_end + extra * om, p['replay_lin'], None, False)
                h_end = h_end + extra * om
                self.note(f'close_in_place other_extra={extra:.2f} thumb={o.m.get("thumb_handle_force_n", 0):.1f} other={o.m.get("nonindex_handle_force_n", 0):.1f}')
            fsum = o.m.get('thumb_handle_force_n', 0) + o.m.get('nonindex_handle_force_n', 0)
            if p['seat_max_m'] > 0 and (fsum < p['seat_min_n'] or o.m.get('nonindex_handle_force_n', 0) < p['seat_other_n']) and p.get('_grip') is not None:
                # hand did not load the handle: reopen, shift the palm (position only, orientation kept) towards the
                # per-hand seat point G* (drill frame, from our own successful grasps), close again
                hs = h_end - p['close_squeeze'] * SQUEEZE_MASK
                ho = hs * p['grip_open']
                for i in range(8):
                    o = yield S.cmd(Tw, h_end + (ho - h_end) * (i + 1) / 8, p['replay_lin'], None, False)
                D = o.objects['drill']
                tgt = (D @ np.asarray(p['_grip']['G'], float))[:3, 3]
                d = tgt - o.palm[arm.side][:3, 3]
                d = d / max(np.linalg.norm(d), 1e-6) * min(np.linalg.norm(d), p['seat_max_m'])
                Ts = Tw.copy(); Ts[:3, 3] = o.palm[arm.side][:3, 3] + d
                for i in range(p['grip_timeout']):
                    o = yield S.cmd(Ts, ho, p['grip_lin'], None, 'pos')
                    if np.linalg.norm(o.palm[arm.side][:3, 3] - Ts[:3, 3]) < 0.006:
                        break
                for i in range(p['close_steps']):
                    o = yield S.cmd(Ts, ho + (h_end - ho) * (i + 1) / p['close_steps'], p['replay_lin'], None, False)
                Tw = Ts
                self.note(f'seat shift={np.round(d * 1000).tolist()} thumb={o.m.get("thumb_handle_force_n", 0):.1f} other={o.m.get("nonindex_handle_force_n", 0):.1f}')
            self.note(f'replay2 thumb={o.m.get("thumb_handle_force_n", 0):.1f} other={o.m.get("nonindex_handle_force_n", 0):.1f} tilt={tilt_deg(o.objects["drill"]):.1f}')
            pio = np.linalg.inv(o.objects['drill']) @ o.palm[arm.side]
            self.runner.tip_ref = (np.linalg.inv(o.objects['drill']) @ np.c_[o.tips['right'], np.ones(5)].T).T[:, :3]
            return Result(True, '', dict(palm_in_obj=pio)), h_end
        for _ in range(p['replay_settle']):
            obs = yield S.cmd(Tw, h_end, p['replay_lin'], None, False)
        self.note(f'replay done tilt={tilt_deg(obs.objects["drill"]):.1f} palm_err={pose_err(obs.palm[arm.side], Tw)}')
        r2 = yield from S.close_grasp(arm, obs.palm[arm.side], h_end, hg, steps=p['close_steps'], settle=p['settle_steps'], force_min=0.0)
        o = yield S.cmd(arm.cmd, hg)
        self.note(f'close thumb={o.m.get("thumb_handle_force_n", 0):.1f} other={o.m.get("nonindex_handle_force_n", 0):.1f} stable={o.m.get("stable_grasp")} tilt={tilt_deg(o.objects["drill"]):.1f}')
        r3 = yield from S.lift_with_slip_check(arm, 'drill', hg, dz=p['lift_dz'], steps=p['lift_steps'], follow=p['lift_follow'], force_min=0.0)
        self.note(f'lift ok={r3.ok} rise={r3.data.get("rise", 0):.3f} cause={r3.cause}')
        if r3.ok:
            # index guard: the trigger must be released before the tip touches the block (the task arms on a released
            # trigger); open the index flex joints until it is
            o = yield S.cmd(arm.cmd, hg)
            f = 1.0
            while float(o.m.get('trigger_fraction', 0) or 0) > p['guard_trig'] and f > p['guard_min']:
                f -= p['guard_rate']
                hg = hg.copy(); hg[IDX_FLEX] = h_end[IDX_FLEX] * f
                o = yield S.cmd(arm.cmd, hg)
            self.note(f'index guard f={f:.2f} trig={float(o.m.get("trigger_fraction", 0) or 0):.2f}')
            self.runner.tip_ref = (np.linalg.inv(o.objects['drill']) @ np.c_[o.tips['right'], np.ones(5)].T).T[:, :3]
            return r3, hg
        return Result(False, 'grasp_' + r3.cause, r3.data), hg

    def grasp_grip(self, arm, tcp, H, X):
        # author path (its turn/approach, its hand) up to grip_blend frames before its grasp end; then open the hand,
        # move the palm onto a fixed per-hand grip G* (drill frame, from our own successful grasps: index reaches the
        # trigger from there) and close. G* replaces the author's per-episode end grip, which in some layouts it
        # re-gripped during the carry (our hand does not reproduce that re-grip)
        p = self.p
        G = np.asarray(p['_grip']['G'], float)
        hgrip = np.asarray(p['_grip']['hand'], float)
        n = len(tcp)
        nb = max(1, n - p['grip_blend'])
        obs = None
        for k in range(nb):
            Tw = pose_T(np.asarray(tcp[k], float)) @ X
            obs = yield S.cmd(Tw, np.asarray(H[min(k, len(H) - 1)], float), p['replay_lin'], None, False)
        h0 = np.asarray(H[min(nb - 1, len(H) - 1)], float)
        ho = p['grip_open'] * hgrip
        for i in range(10):                                # open in place
            obs = yield S.cmd(Tw, h0 + (ho - h0) * (i + 1) / 10, p['replay_lin'], None, False)
        Db = obs.objects['drill'].copy()
        # back out first (away from the drill axis, and up), then to a stand-off of G*, then in with a guard
        Pin = np.linalg.inv(Db) @ obs.palm[arm.side]
        rad = Pin[:3, 3].copy(); rad[2] = 0; rad /= max(np.linalg.norm(rad), 1e-6)
        back = Pin.copy(); back[:3, 3] += rad * p['grip_back_m'] + np.array([0, 0, p['grip_up_m']])
        out = G[:3, 3].copy(); out[2] = 0; out /= max(np.linalg.norm(out), 1e-6)
        pre = G.copy(); pre[:3, 3] += out * p['grip_pre_out'] + np.array([0, 0, p['grip_up_m']])
        pre2 = G.copy(); pre2[:3, 3] += out * p['grip_pre_out']
        for goal, tol in ((back, 0.015), (pre, 0.012), (pre2, 0.01)):
            r = yield from S.move_palm(arm, lambda o, g=goal: Db @ g, ho, tol_m=tol, tol_deg=10.0, timeout=p['grip_timeout'], feedback='pos', lin=p['grip_lin'])
        Dg = None
        for t in range(p['grip_timeout']):                 # guarded move in: stop when the drill starts to move
            obs = yield S.cmd(obs.objects['drill'] @ G if Dg is None else arm.cmd, ho, p['grip_lin'], None, 'pos')
            if Dg is None:
                Dg = obs.objects['drill'].copy()
            if pose_err(obs.objects['drill'], Dg)[0] > p['grip_guard_m'] or pose_err(obs.palm[arm.side], obs.objects['drill'] @ G)[0] < 0.006:
                break
        obs = yield S.cmd(arm.cmd, ho)
        self.note(f'grip reach ok={r.ok} err={pose_err(obs.palm[arm.side], obs.objects["drill"] @ G)} drill_moved={pose_err(obs.objects["drill"], Db)}')
        hg = hgrip + p['close_squeeze'] * SQUEEZE_MASK
        for i in range(p['close_steps']):
            obs = yield S.cmd(arm.cmd, ho + (hg - ho) * (i + 1) / p['close_steps'], p['replay_lin'], None, False)
        for i in range(p['settle_steps']):
            obs = yield S.cmd(arm.cmd, hg, p['replay_lin'], None, False)
        self.note(f'grip close thumb={obs.m.get("thumb_handle_force_n", 0):.1f} other={obs.m.get("nonindex_handle_force_n", 0):.1f} tilt={tilt_deg(obs.objects["drill"]):.1f}')
        pio = np.linalg.inv(obs.objects['drill']) @ obs.palm[arm.side]
        self.runner.tip_ref = (np.linalg.inv(obs.objects['drill']) @ np.c_[obs.tips['right'], np.ones(5)].T).T[:, :3]
        return Result(True, '', dict(palm_in_obj=pio)), hg

    def carry_tcp(self, arm, pio, hand):
        # author's measured TCP from its grasp end to its press frame (world; moved onto our block when the reference
        # episode is another one), our hand offset X. Keeps the author's arm branch (an object-space carry made the
        # IK flip the wrist: j7 +0.8 -> -0.6, j5 -0.9 -> -2.4), then the closed-loop press corrects the rest
        p = self.p
        tcp = p['_carry_tcp']
        X = np.asarray(p['_X'], float)
        obs = yield S.cmd(arm.cmd, hand)
        Tw = obs.palm[arm.side]
        dr = p['_carry_dr']
        h0c = np.asarray(hand, float).copy(); fidx = 1.0; z0 = None
        for k in range(len(tcp)):
            if p['grasp_mode'] in ('replay2', 'replay3'):
                a = min(1.0, (k + 1) / p['squeeze_ramp'])
                Hk = p['_rt_hand'][p['_tend'] + 1 + k] if (p['carry_hand'] == 'author' and p['_tend'] + 1 + k < len(p['_rt_hand'])) else None
                # author's own (retargeted) hand during its carry: reproduces its re-grip on the drill
                hand = (np.asarray(Hk, float) if Hk is not None else h0c) + a * p['carry_squeeze'] * SQUEEZE_MASK
                h0c_k = np.asarray(Hk, float) if Hk is not None else h0c
                if obs is not None and float(obs.m.get('trigger_fraction', 0) or 0) > p['guard_trig']:
                    fidx = max(p['guard_min'], fidx - p['guard_rate'])          # index guard while carrying
                hand = hand.copy(); hand[IDX_FLEX] = h0c_k[IDX_FLEX] * fidx
                if obs is not None and z0 is None:
                    z0 = obs.objects['drill'][2, 3]
                if k == p['lift_check_k'] and obs is not None and obs.objects['drill'][2, 3] - z0 < p['lift_check_m']:
                    return Result(False, 'grasp_no_lift', {})
            if p['carry_mode'] == 'tcpobj':
                # the author's DRILL path (world, moved onto our block) held with OUR in-hand pose: same drill poses as
                # the author even when the drill sits differently in our hand
                Tw = p['_Mw'] @ pose_T(np.asarray(dr[k], float)) @ pio
            else:
                Tw = p['_Mw'] @ pose_T(np.asarray(tcp[k], float)) @ X
            # clearance: carry the drill a little higher than the author did (our in-hand pose differs, so the
            # author's low path can drag the drill on the table); the press lowers it onto the block
            Tw = Tw.copy(); Tw[2, 3] += p['carry_lift_m'] * min(1.0, (k + 1) / p['squeeze_ramp'])
            for _ in range(p['carry_tcp_scale']):
                obs = yield S.cmd(Tw, hand, p['replay_lin'], None, False)
            if not S.in_hand(obs, arm, 'drill', pio, p['drop_tol_m']) and obs.force[arm.side] < p['drop_tips']:
                return Result(False, 'carry_dropped', {})
        for t in range(p['carry_settle']):          # converge on the author's press-frame TCP before pressing
            if pose_err(obs.palm[arm.side], Tw)[0] < p['carry_settle_m']:
                break
            obs = yield S.cmd(Tw, hand, p['replay_lin'], None, False)
        self.note(f'carry_tcp done n={len(tcp)} palm_err={pose_err(obs.palm[arm.side], Tw)} fidx={fidx:.2f}')
        self.carry_hand = hand
        return Result(True, '', {})

    def replay(self, arm):
        # analysis mode: command the author's measured TCP path (world, same layout) frame by frame with our hand
        # offset X, fingers at replay_hand_frac of the author approach hand; then hold the last frame
        p, e = self.p, self.p['ep']
        tcp = p['_replay_tcp']
        X = np.asarray(p['_X'], float)
        h = p['replay_hand_frac'] * np.asarray(e['app_hand'][-1], float)
        obs = None
        H = p.get('_rt_hand')
        for k in range(len(tcp) + p['replay_hold']):
            kk = min(k, len(tcp) - 1)
            Tw = pose_T(np.asarray(tcp[kk], float)) @ X
            if p['replay_hand'] == 'author' and H is not None and kk >= len(H):
                # after the author's grasp end: hold its grasp hand, curl the index to its press shape before press
                h = np.asarray(H[-1], float).copy()
                pf = p['_press_frame']
                a = np.clip((kk - (pf - p['replay_idx_lead'])) / max(p['replay_idx_lead'], 1), 0.0, 1.0)
                h[4:8] = (1 - a) * h[4:8] + a * np.asarray(e['hand_press_idx'], float)
            elif p['replay_hand'] == 'author' and H is not None:
                # author's retargeted hand per frame, opened to replay_hand_frac at the final (grasp-closing) frames
                h = np.asarray(H[min(kk, len(H) - 1)], float)
                if kk >= len(tcp) - 1 - p['replay_open_last']:
                    h = p['replay_hand_frac'] * h
            obs = yield S.cmd(Tw, h, p['replay_lin'], None, False)
        return Result(False, 'replay_end', {})

    def right(self):
        p = self.p
        arm = self.runner.arms['right']
        obs = yield S.cmd(arm.cmd, arm.hand)
        if p.get('replay_tcp_file') and p['grasp_mode'] in ('replay', 'replay2', 'replay3'):
            self.enter('grasp')
            r, hand = yield from self.grasp_replay(arm)
            if not r.ok:
                return r
            self.hold_hand = np.asarray(hand, float).copy()
            self.enter('carry')
            if p['carry_mode'] in ('tcp', 'tcpobj'):
                self.carry_hand = None
                r = yield from self.carry_tcp(arm, r.data['palm_in_obj'], hand)
            else:
                r = yield from self.carry(arm, r.data['palm_in_obj'], hand)
            if not r.ok:
                return r
            self.enter('press')
            self.press_att = 0
            ph = self.carry_hand if self.carry_hand is not None else hand
            for att in range(1 + p['press_retries']):
                self.press_att = att
                r = yield from self.press(arm, ph)
                if r.ok or r.cause != 'press_timeout' or att == p['press_retries']:
                    return r
                # re-press: lift the drill off the block, open the index, then press again with a different index
                # abduction (privileged: the task's stage/trigger tell us the first try failed)
                self.enter(f'repress{att + 1}')
                obs = yield S.cmd(arm.cmd, ph)
                up = obs.palm[arm.side].copy(); up[2, 3] += p['repress_up_m']
                hop = np.asarray(ph, float).copy(); hop[IDX_FLEX] = 0.0
                for _ in range(p['repress_steps']):
                    obs = yield S.cmd(up, hop, p['press_lin'], None, True)
            return r
        if p.get('replay_tcp_file'):
            self.enter('replay')
            return (yield from self.replay(arm))
        self.enter('turn')
        r, obs = yield from self.turn(arm, obs)
        if not r.ok:
            return r
        self.enter('grasp')
        r, hand = yield from self.grasp(arm, obs)
        if not r.ok:
            return r
        pio = r.data['palm_in_obj']
        self.enter('carry')
        r = yield from self.carry(arm, pio, hand)
        if not r.ok:
            return r
        self.enter('press')
        return (yield from self.press(arm, hand))


def _yaw0(x):
    m = pose_T(np.asarray(x, float))
    return math.degrees(math.atan2(m[1, 0], m[0, 0]))


def nearest_episode(replay, ep, p):
    # closest author drill start pose (xy distance / near_xy_m + yaw difference / near_yaw_deg), excluding ep itself
    d0 = replay[ep]['dr'][0]

    def cost(k):
        d = replay[k]['dr'][0]
        dyaw = abs((_yaw0(d) - _yaw0(d0) + 180) % 360 - 180)
        return math.hypot(d[0] - d0[0], d[1] - d0[1]) / p['near_xy_m'] + dyaw / p['near_yaw_deg']
    return min((k for k in replay if k != ep), key=cost)


def blendT(A, B, w):
    if w <= 0:
        return A
    out = np.eye(4); out[:3, 3] = (1 - w) * A[:3, 3] + w * B[:3, 3]
    ra, rb = R.from_matrix(A[:3, :3]), R.from_matrix(B[:3, :3])
    out[:3, :3] = (R.from_rotvec(w * (rb * ra.inv()).as_rotvec()) * ra).as_matrix()
    return out


def _lift(dz):
    m = np.zeros((4, 4)); m[2, 3] = dz      # added to a 4x4 pose: world +z
    return m


def _up(dz):
    m = np.eye(4); m[2, 3] = dz
    return m


def obs_drill(arm, G, obs):
    return obs.objects['drill'] @ G


def _meas(env):
    from handson.eef52 import live_state
    return np.asarray(live_state(env)[0], dtype=np.float64)[6:26].tolist()


class PairedCtl:
    """t47_paired.py (author demo of the same layout + parameters tuned in MuJoCo) served by a MuJoCo python; closed loop on the
    live drill / wood / palm state (paired_dir, paired_python, paired_round in params)."""
    proc = None

    def __init__(self, p, ep, hand, hold=None, mode=None):
        import subprocess
        import os
        d = Path(p['paired_dir']); self.did = int(ep[1:]); rd = p.get('paired_round'); self.hold, self.th = hold, p.get('_paired_th') or {}
        self.mode = mode
        if hold is not None or mode == 'grasp':
            rd = -1
        elif rd is None:
            c = [json.loads(f.read_text()) for f in sorted(d.glob(f'{self.did}_r*.json'))]
            if not c:
                raise RuntimeError(f'no tuned parameters for {ep}')
            rd = min(c, key=lambda x: (-sum(x['good']), x['J']))['round']
        self.round, self.started, self.stage, self.events = rd, False, 'start', []
        if PairedCtl.proc is None or PairedCtl.proc.poll() is not None:
            env = dict(PATH='/usr/bin:/bin', HOME=os.environ.get('TMPDIR', '/tmp'), OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', **({'T47_WUJI1_SKILL': '1'} if hand == 'wuji1' else {}))
            PairedCtl.proc = subprocess.Popen([p['paired_python'], '-W', 'ignore', str(Path(__file__).with_name('t47_paired.py')), 'serve',
                                               '--hand', hand, '--out', str(d)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)

    def call(self, **k):
        PairedCtl.proc.stdin.write(json.dumps(k, default=lambda x: np.asarray(x).tolist()) + '\n'); PairedCtl.proc.stdin.flush()
        o = json.loads(PairedCtl.proc.stdout.readline())
        if 'error' in o:
            raise RuntimeError(o['error'])
        return o

    def action(self, env, obs, step):
        from handson.eef52 import live_state
        sm = np.asarray(live_state(env)[0], dtype=np.float64); P = obs.palm['right']; m = obs.m
        st = dict(obj=T_pose(obs.objects['drill']), wood=T_pose(obs.objects['wood']),
                  palm=np.r_[P[:3, 3], R.from_matrix(P[:3, :3]).as_rotvec()], hand=sm[6:26],
                  trig=max(0.0, float(m.get('trigger_fraction', 0.0) or 0.0)), wood_f=float(bool(m.get('wood_drill_contact', False))),
                  ft=float(bool(m.get('index_trigger_contact', False))), jstage=int(m.get('stage', -9) if m.get('stage') is not None else -9))
        try:
            st['arm'] = env._robots['right'].data.joint_pos[0, :7].detach().cpu().numpy().astype(float)
        except Exception:
            pass
        if not self.started:
            if self.mode == 'grasp':
                o = self.call(op='grasp', did=self.did, st=st, th=self.th)
                self.events.append((step, 'grasp ' + json.dumps(o.get('info'), default=str)[:200]))
            elif self.hold is not None:
                if getattr(self, 'hand_cmd', None) is not None:
                    st['hand_cmd'] = self.hand_cmd          # the hand as it was last commanded (not the lagging measured one)
                o = self.call(op='takeover', did=self.did, st=st, hold=self.hold, th=self.th)
                self.events.append((step, 'aim ' + json.dumps(dict(thumb=(o.get('aim') or {}).pop('thumb', None), little=(o.get('aim') or {}).pop('little', None), **(o.get('aim') or {})), default=str)[:500]))
            else:
                self.call(op='start', did=self.did, round=self.round, st=st)
            self.started = True
        o = self.call(op='act', st=st)
        if o.get('note'):
            self.events.append((step, 'note ' + o['note']))
        if o['stage'] != self.stage:
            self.events.append((step, o['stage'])); self.stage = o['stage']
        a = sm.copy(); a[:26] = o['cmd']
        return a


def run_episode(env, wrapped, contract, seed, p, ep_dir, max_steps, budget, png=False):
    from handson.eef52 import EEF52Control, live_state
    ep_dir.mkdir(parents=True, exist_ok=True)
    # The env's layout sampler re-draws a layout whose drill / wood box is within 3 mm of the hand envelope AS THE ROBOT STANDS
    # WHEN reset() IS CALLED (abc_collection_env._reset_box_clears_hands): after a try that ended over the table, the same seed
    # then gives another layout than the author's. So: reset once to bring the robot home, then the real reset; if the layout
    # still differs from the author's first frame (our hand at home is larger than Wuji1), raise the hand and reset again.
    # Before the real reset the hand is moved (by ordinary actions) to the first of a few retreat poses at which the env's own
    # check (_reset_box_clears_hands, read only) accepts the author's drill and wood boxes; the objects are never touched.
    lay_err, lay_try, lay_clear = None, 0, None
    OFFS = [(0, 0, 0), (0, 0, .2)]   # (8 more retreat poses were tried on 21 layouts: the env's check passes at home, yet the layout stays different)
    chk = bool(p.get('layout_check', 1)) and p.get('_author_t0') is not None
    for lay_try in range(len(OFFS) if chk else 1):
        if p.get('layout_check', 1):
            env.reset(seed=int(seed))
            if lay_try:
                ctl0 = EEF52Control(env); a0 = np.asarray(live_state(env)[0], dtype=np.float64).copy()
                for i in range(30):
                    b0 = a0.copy(); b0[:3] += np.asarray(OFFS[lay_try]) * min(1., (i + 1) / 24); ctl0.step(b0)
            if chk:
                try:
                    lay_clear = bool(env._reset_box_clears_hands(np.asarray(p['_author_t0']['drill'], float), (.030, .092, .094))
                                     and env._reset_box_clears_hands(np.asarray(p['_author_t0']['wood'], float), (.044, .101, .043)))
                except Exception as e:
                    lay_clear = None; print('T47A LAYOUT check error', repr(e)[:200], flush=True)
                if lay_clear is False and lay_try < len(OFFS) - 1:
                    continue
        reset_episode(env, wrapped, contract, seed, ep_dir)
        if p.get('_author_t0') is None:
            break
        o0 = T47Runner(env, (), p).obs(0)
        lay_err = [float(np.linalg.norm(o0.objects[n][:3, 3] - pose_T(np.asarray(p['_author_t0'][n], float))[:3, 3])) for n in ('drill', 'wood')]
        print('T47A LAYOUT try', lay_try, 'off', OFFS[lay_try], 'clear', lay_clear, 'err mm', [round(1e3 * x, 1) for x in lay_err], flush=True)
        if max(lay_err) < 0.004:
            break
    lay_restored, lay_moved = False, None
    if lay_err is not None and max(lay_err) >= 0.004 and p.get('layout_restore'):
        # Before the episode starts (approved 12-25, same as t43_skill.reset_episode): the env's own recorded-initial-state
        # restore puts drill and wood at the author's first frame. The robot must stay at this hand's own start pose (checked:
        # layout_robot_moved = palm mm, joints rad). Marked as layout_restored in summary / ledger / raw.json.
        rb0 = np.asarray(live_state(env)[0], dtype=np.float64).copy()
        from handson.sim.isaaclab.ycb05_semantics import YCB05_SEMANTICS_REVISION
        dr0, wd0 = np.asarray(p['_author_t0']['drill'], np.float64)[:7], np.asarray(p['_author_t0']['wood'], np.float64)[:7]
        env.restore_recorded_initial_state({'ycb05_semantics_revision': np.array([float(YCB05_SEMANTICS_REVISION)]), 'drill_pose': dr0,
                                            'wood_block_pose': wd0, 'ycb05_sampled_reset_poses': np.stack([dr0, wd0]),
                                            'ycb05_reference_poses': np.stack([dr0, wd0])})
        o0 = T47Runner(env, (), p).obs(0)
        lay_err = [float(np.linalg.norm(o0.objects[n][:3, 3] - pose_T(np.asarray(p['_author_t0'][n], float))[:3, 3])) for n in ('drill', 'wood')]
        lay_restored = True
        rb1 = np.asarray(live_state(env)[0], dtype=np.float64)
        lay_moved = [round(1e3 * float(np.linalg.norm(rb1[:3] - rb0[:3])), 2), round(float(np.abs(rb1 - rb0)[3:].max()), 4)]
        print('T47A LAYOUT restored err mm', [round(1e3 * x, 1) for x in lay_err], 'robot moved (palm mm, rest max)', lay_moved, flush=True)
    s0 = np.asarray(live_state(env)[0], dtype=np.float64)
    runner = T47Runner(env, (), p)
    prog = Program(p, runner)
    obs = runner.obs(0)
    if lay_err is not None and max(lay_err) >= 0.004 and p.get('layout_check', 1):
        summary = dict(seed=int(seed), version=VERSION, success=False, first_success_step=None, steps=0, failure='layout_mismatch', mode='layout_mismatch',
                       stage='reset', log=[], layout_err_mm=[round(1e3 * x, 1) for x in lay_err], layout_resets=lay_try + 1, layout_off=list(OFFS[lay_try]), layout_clear=lay_clear)
        jdump(ep_dir / 'summary.json', summary)
        return summary
    if p.get('_probe_once'):
        robot = env._robots['right']
        names = list(robot.body_names)
        b = np.asarray(robot.data.body_state_w.detach().cpu().numpy())[0, :, :7].copy()
        if getattr(env, '_isaaclab_uses_xyzw', False):
            b[:, 3:] = b[:, [6, 3, 4, 5]]
        arm_links = [n for n in names if 'link' in n and 'finger' not in n and 'palm' not in n][:12]
        print('T47A PROBE bodies', names[:14], 'joints', list(robot.joint_names)[:9], flush=True)
        for n in arm_links[-3:]:
            M = np.linalg.inv(pose_T(b[names.index(n)])) @ pose_T(b[names.index('right_palm_link')])
            print('T47A PROBE palm_in', n, np.round(M, 4).tolist(), flush=True)
        p['_probe_once'] = False
    runner.start({'right': prog.right()}, obs)
    ctl = EEF52Control(env)
    rec = SubstepRecorder(env)
    D0 = obs.objects['drill'].copy()
    cols = {k: [] for k in ('action', 'drill', 'wood', 'palm', 'trigger', 'stage', 'wood_contact', 'trig_contact', 'q')}
    first_success, failure, k, end_wait = None, None, -1, None
    png_done, png_n = set(), [0]
    paired = PairedCtl(p, p['_ep_id'], p['_hand']) if p.get('paired_dir') and not p.get('paired_after_grasp') else None
    idx_off = 0.0; lost_n = 0; nocon_n = 0; turn_ref = None; stall_n = 0; p.pop('_stall_done', None)
    clean_log = []
    raw = None
    if p.get('record_raw'):
        from t47_raw import RawRecorder
        raw = RawRecorder(env)
    for k in range(max_steps):
        a = runner.action(obs, s0) if paired is None else paired.action(env, obs, k)
        if paired is None and p.get('idx_clear') and prog.stage in ('grasp', 'carry') and getattr(obs, 'trig', None) is not None:
            # keep the index straight before and during our grasp: tip >= idx_clear from the trigger (our grasp otherwise
            # holds the trigger in, and arming needs it released)
            d = float(np.linalg.norm(obs.tips['right'][1] - obs.trig))
            idx_off = min(1.2, idx_off + 0.05) if d < p['idx_clear'] else max(0.0, idx_off - 0.005)
            a = a.copy(); a[[6 + j for j in IDX_FLEX]] -= idx_off
        if p.get('close_abd') and paired is None:
            # while closing: middle and ring finger not further towards the little finger than this (rad): it has no room at the battery foot
            a = a.copy()
            for f_, v_ in zip((2, 3), p['close_abd']):
                a[6 + 4 * f_ + 1] = min(a[6 + 4 * f_ + 1], v_)
        if p.get('par_abd') is not None:
            # the three holding fingers side by side: their spread joints go to one value as they curl (measured on Sharpa e016876:
            # middle +0.25, ring +0.18, little finger -0.09 rad while wrapped round the handle -> ring and little finger 11 mm
            # into each other; with equal spread a curl at any depth keeps > 1 mm between neighbours)
            a = a.copy()
            for f_ in (2, 3, 4):
                w_ = float(np.clip((a[6 + 4 * f_] - 0.3) / 0.5, 0.0, 1.0)); a[6 + 4 * f_ + 1] = (1 - w_) * a[6 + 4 * f_ + 1] + w_ * p['par_abd']
                if p.get('par_flex') and f_ > 2:
                    # ring and little finger curl exactly like the middle finger (t45's 'beside'): no finger is stopped by the
                    # handle earlier than its neighbour and pushed into it
                    for j_ in (0, 2, 3):
                        a[6 + 4 * f_ + j_] = (1 - w_) * a[6 + 4 * f_ + j_] + w_ * a[6 + 8 + j_]
        if p.get('beside') is not None and k > 0:
            # ring and little finger follow the MEASURED middle finger (its curl less `beside` rad at the base, its spread), so they
            # stay next to it and stop where it stops instead of being driven on into the handle. Measured with their own commands
            # (Sharpa e016876, spread commanded equal): the handle pushed the ring finger 0.17 rad sideways into the middle finger
            # (7 mm overlap); the author's own recordings show the same 4-13 mm between these fingers.
            a = a.copy(); m_ = np.asarray(_meas(env), float); w_ = float(np.clip((a[6 + 8] - 0.3) / 0.5, 0.0, 1.0))
            for f_ in (3,) if paired is not None and p['_paired_th'].get('little') else (3, 4):
                for j_ in (0, 1, 2, 3):
                    a[6 + 4 * f_ + j_] = (1 - w_) * a[6 + 4 * f_ + j_] + w_ * (m_[8 + j_] - (p['beside'] if j_ == 0 else 0.0))
        if p.get('lead_max') and k > 0 and paired is not None:
            # squeeze no deeper than lead_max rad past where the handle stops each holding finger: driven 0.4 rad on, a finger slides sideways into the next
            a = a.copy(); m_ = np.asarray(_meas(env), float)
            for f_ in (2, 3, 4):
                for j_ in (0, 2, 3):
                    a[6 + 4 * f_ + j_] = min(a[6 + 4 * f_ + j_], m_[4 * f_ + j_] + p['lead_max'])
        if p.get('curl_max') and k > 0 and paired is not None:
            # a holding finger that closes past what the handle allows (mcp + pip + dip measured near curl_max deg) has missed the handle: stop it there.
            # Wuji2: middle or ring finger beside the handle rolled up to 220-260 deg (author's untouched fingers: at most 138-171)
            a = a.copy(); m_ = np.asarray(_meas(env), float); cm_ = math.radians(p['curl_max'])
            for f_ in (2, 3, 4):
                ix_ = [4 * f_, 4 * f_ + 2, 4 * f_ + 3]; c_ = float(sum(a[6 + j_] for j_ in ix_))
                if float(m_[ix_].sum()) > cm_ - math.radians(7) and c_ > cm_:
                    a[[6 + j_ for j_ in ix_]] *= cm_ / c_
        if p.get('no_overlap'):
            # fingers of one hand pass through each other in this simulator (no self-collision): every hand command goes through
            # t47_clean.py first (closest command with all links no_overlap m apart); what it changed is kept in the summary
            ckey = (p['no_overlap'], (p.get('no_overlap_robust') or 0.), (1. if p.get('no_overlap_wthumb') is None else p['no_overlap_wthumb']), int(p.get('no_overlap_free_index') or 0), p.get('no_overlap_fb_margin'), int(p.get('no_overlap_pred') or 0))
            if CLEAN[0] is not None and CLEAN[1] != ckey and CLEAN[0].poll() is None:
                CLEAN[0].stdin.close(); CLEAN[0].wait(timeout=10)       # other settings in this try: a new cleaner
            CLEAN[1] = ckey
            if CLEAN[0] is None or CLEAN[0].poll() is not None:
                import subprocess
                import os
                CLEAN[0] = subprocess.Popen([p['paired_python'], '-W', 'ignore', str(Path(__file__).with_name('t47_clean.py')), 'serve', '--hand', p['_hand'],
                                             '--margin', str(p['no_overlap']), '--robust', str((p.get('no_overlap_robust') or 0.)), '--wthumb', str((1. if p.get('no_overlap_wthumb') is None else p['no_overlap_wthumb'])),
                                             '--free-index', str(ckey[3]), '--pred', str(ckey[5])] + ([] if ckey[4] is None else [f'--fb-margin={ckey[4]}']), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                            env=dict(PATH='/usr/bin:/bin', HOME=os.environ.get('TMPDIR', '/tmp'), OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
                                                     HANDSON_MJCF=p.get('clean_mjcf', '/workspace/datasets/handson/paired/t47/mjcf')))
            CLEAN[0].stdin.write(json.dumps(dict(op='reset') if k == 0 else dict(q=np.asarray(a[6:26], float).tolist(), m=_meas(env), fb=bool(p.get('no_overlap_fb')), free=paired is None)) + '\n'); CLEAN[0].stdin.flush()
            oc = json.loads(CLEAN[0].stdout.readline())
            if k == 0:
                CLEAN[0].stdin.write(json.dumps(dict(q=np.asarray(a[6:26], float).tolist())) + '\n'); CLEAN[0].stdin.flush(); oc = json.loads(CLEAN[0].stdout.readline())
            if 'error' in oc:
                raise RuntimeError('t47_clean: ' + oc['error'])
            a = a.copy(); a[6:26] = oc['q']; clean_log.append((oc['d0'], oc['d1'], oc['moved'], oc['dm'] if oc.get('dm') is not None else np.nan))
        if raw:
            raw.frame()
        eobs, _, term, trunc, info = ctl.step(a)
        if raw:
            raw.command(eobs, paired.stage if paired is not None else prog.stage)
        HEARTBEAT[0] = time.monotonic()
        sub = rec.pop()
        obs = runner.obs(k + 1)
        if sub is not None:
            cols['q'].append(np.asarray(sub['physx_robot_joint_position'][-1], np.float32))
        m = obs.m
        cols['action'].append(a.astype(np.float32))
        cols['drill'].append(T_pose(obs.objects['drill']).astype(np.float32)); cols['wood'].append(T_pose(obs.objects['wood']).astype(np.float32))
        cols['palm'].append(T_pose(obs.palm['right']).astype(np.float32))
        cols['trigger'].append(float(m.get('trigger_fraction', np.nan))); cols['stage'].append(int(m.get('stage', -9)))
        cols['wood_contact'].append(bool(m.get('wood_drill_contact', False)))
        cols['trig_contact'].append(bool(m.get('index_trigger_contact', False)))
        if info.get('succeed', False) or m.get('success'):
            first_success = k + 1
            break
        if info.get('failed', False) or trunc:
            failure = 'env:' + str(info.get('terminal_reason') or info.get('truncated_reason') or 'truncated')
            break
        prog.step = k + 1
        if paired is not None:
            prog.stage = paired.stage
            if p.get('stall_probe', 1) and not p.get('_stall_done') and paired.stage in ('touch', 'arm', 'press'):
                # diagnosis only (reads): the arm stands still far from its command -> what target does the env apply, and
                # are the drives saturated or at a limit?
                e_ = float(np.linalg.norm(a[:3] - obs.palm['right'][:3, 3]))
                stall_n = stall_n + 1 if e_ > 0.04 else 0
                if stall_n >= 12:
                    p['_stall_done'] = True
                    try:
                        rb = env._robots['right']; ids = list(env._arm_joint_ids['right']); H_ = lambda x: np.asarray(x.detach().cpu().numpy())[0]  # noqa: E731
                        q_ = H_(rb.data.joint_pos)[ids]; out = dict(step=k, err_mm=round(1e3 * e_), q=np.round(np.degrees(q_), 1).tolist())
                        jt = env._joint_targets.get('right') if hasattr(env, '_joint_targets') else None
                        if jt is not None:
                            out['env_target_minus_q'] = np.round(np.degrees(H_(jt)[ids] - q_), 2).tolist()
                        for nm in ('joint_pos_target', 'applied_torque', 'computed_torque', 'joint_vel'):
                            if hasattr(rb.data, nm):
                                v = H_(getattr(rb.data, nm))[ids]; out[nm] = (np.round(np.degrees(v - q_), 2) if nm == 'joint_pos_target' else np.round(v, 2)).tolist()
                        for nm in ('soft_joint_pos_limits', 'joint_effort_limits'):
                            if hasattr(rb.data, nm):
                                v = H_(getattr(rb.data, nm))[ids]; out[nm] = np.round(np.degrees(v) if 'pos' in nm else v, 1).tolist()
                        out['env_attrs'] = [x for x in dir(env) if 'ik' in x.lower() and ('status' in x.lower() or 'backend' in x.lower())][:12]
                        for x in out['env_attrs']:
                            try:
                                out[x] = str(getattr(env, x))[:120]
                            except Exception:
                                pass
                        print('T47A STALL', json.dumps(out, default=str), flush=True); paired.events.append((k, 'note stall ' + json.dumps(out, default=str)[:1500]))
                    except Exception as exc:
                        print('T47A STALL probe error', repr(exc)[:300], flush=True)
            if p.get('paired_early_stop', 1):       # end a hopeless try early (a failed try otherwise runs to the step limit)
                gone = np.linalg.norm(obs.objects['drill'][:3, 3] - obs.palm['right'][:3, 3]) > 0.25
                lost_n = lost_n + 1 if gone else 0
                npr = sum(1 for e in paired.events if e[1] == 'press')
                t_to = next((e[0] for e in paired.events if str(e[1]).startswith('takeover')), k)
                jam = p.get('_jam_at_takeover') and k - t_to > 45 and float(m.get('trigger_fraction', 0) or 0) >= 0.9 and paired.stage in ('carry', 'lift')
                if p.get('turn_max') and paired.stage in ('carry', 'touch', 'arm') and not any(cols['wood_contact']):
                    Rr_ = obs.palm['right'][:3, :3].T @ obs.objects['drill'][:3, :3]
                    if turn_ref is None and paired.stage == 'carry':
                        turn_ref = Rr_
                    if turn_ref is not None and math.degrees(math.acos(max(-1., min(1., (np.trace(turn_ref.T @ Rr_) - 1) / 2)))) > p['turn_max']:
                        failure = 'turned_in_hand@' + str(paired.stage)      # Sharpa: 0 of 36 tries with more than 40 deg before the wood were confirmed, Wuji2 7 of 134
                        break
                nocon_n = 0 if bool(m.get('wood_drill_contact', False)) or paired.stage not in ('arm', 'press') else nocon_n + 1
                if nocon_n >= p.get('no_contact_max', 130):      # 15 of 15 Wuji2 tries that ended in 'arm' never touched the wood (wrist on the table, arm chain broken, drill dropped) and ran on to step 800
                    failure = 'no_wood_contact@' + str(paired.stage)
                    break
                if lost_n >= 10 or npr >= p.get('press_cycles_max', 5) or jam:
                    failure = ('paired_lost' if lost_n >= 10 else 'press_cycles' if npr >= p.get('press_cycles_max', 5) else 'jam') + '@' + str(paired.stage)
                    break
            continue
        runner.advance(obs)
        if paired is None and p.pop('_ag_now', False):
            paired = PairedCtl(p, p['_ep_id'], p['_hand'], mode='grasp'); prog.log.append((k + 1, 'paired author grasp'))
            paired.events.append((k + 1, 'takeover_grasp'))
            continue
        if paired is None and p.get('paired_after_grasp') and prog.stage == 'carry' and getattr(prog, 'hold_hand', None) is not None:
            # hybrid: our grasp (turn + grasp of this program), then carry / wood touch / press from the same-layout author demo
            hold = prog.hold_hand + p['carry_squeeze'] * SQUEEZE_MASK      # the same in-hand squeeze as our own carry
            p['_jam_at_takeover'] = float(m.get('trigger_fraction', 0) or 0) >= 0.9   # our grasp holds the trigger in
            paired = PairedCtl(p, p['_ep_id'], p['_hand'], hold=hold); prog.log.append((k + 1, 'paired takeover'))
            paired.hand_cmd = np.asarray(a[6:26], float)
            paired.events.append((k + 1, 'takeover'))
            continue
        if png:
            from handson.evaluation.cameras import render_probe
            from handson.evaluation.native import capture
            job = dict(task='t47_trigger_drill_on_block', paper_variant=None)
            tl = tilt_deg(obs.objects['drill'])
            if prog.stage in ('turn', 'grasp') and tl > 6.0 and 'tilt' not in png_done:
                png_done.add('tilt'); render_probe(env, job, ep_dir, k + 1, seed, f'tilt_{prog.stage}', capture)
            while png_n[0] < len(prog.log):
                key = prog.log[png_n[0]][1].split(' ')[0]
                png_n[0] += 1
                render_probe(env, job, ep_dir, k + 1, seed, f'{png_n[0]:02d}_{key}', capture)
        rr = runner.done.get('right')
        if rr is not None:
            end_wait = k if end_wait is None else end_wait
            if not rr.ok or k - end_wait > 30:
                failure = (rr.cause or 'right_done') + '@' + prog.stage
                break
    rec.close()
    arr = {key: np.asarray(v) for key, v in cols.items()}
    success = first_success is not None
    if not success and failure is None:
        failure = f'timeout@{prog.stage}'
    dr = arr['drill']
    LENS = np.array([.064, -.023, -.034])       # right wrist camera in the palm frame (paper_camera_contracts.json), without the episode's jitter of about 2 mm
    lens_min = None if not len(dr) else float((arr['palm'][:, 2] + R.from_quat(arr['palm'][:, [4, 5, 6, 3]]).apply(LENS)[:, 2]).min() - (arr['wood'][0, 2] - .0427))
    summary = dict(lens_min_m=lens_min, seed=int(seed), version=VERSION, src=p.get('_src'), success=success, first_success_step=first_success, steps=k + 1,
                   in_target=bool(success and first_success <= p['target_steps']), in_budget=bool(success and first_success <= budget),
                   failure=None if success else failure, mode=None if success else failure.split(' ')[0],
                   stage=prog.stage, log=prog.log if paired is None else [list(e) for e in paired.events], max_stage=int(arr['stage'].max()) if len(arr['stage']) else None,
                   max_trigger=float(np.nanmax(arr['trigger'])) if np.isfinite(arr['trigger']).any() else None,
                   any_wood_contact=bool(arr['wood_contact'].any()) if len(arr['wood_contact']) else False,
                   drill_lift_max_m=float(dr[:, 2].max() - D0[2, 3]) if len(dr) else None,
                   layout_err_mm=None if lay_err is None else [round(1e3 * x, 1) for x in lay_err], layout_resets=lay_try + 1, layout_off=list(OFFS[lay_try]), layout_restored=lay_restored, layout_robot_moved=lay_moved)
    if clean_log:
        cl = np.asarray(clean_log, float)   # commanded overlap before / after the cleaner (mm, negative = overlap), largest joint change (rad)
        summary['no_overlap'] = dict(margin=p['no_overlap'], cmd_min_before_mm=float(cl[:, 0].min()), cmd_min_after_mm=float(cl[:, 1].min()),
                                     steps_changed=int((cl[:, 2] > 1e-4).sum()), moved_max_rad=float(cl[:, 2].max()),
                                     meas_min_mm=None if np.isnan(cl[:, 3]).all() else float(np.nanmin(cl[:, 3])))     # executed posture, whole episode
    try:
        lim = np.asarray(env._robots['right'].data.soft_joint_pos_limits.detach().cpu().numpy())[0]
    except Exception:
        lim = np.zeros((0, 2))
    np.savez_compressed(ep_dir / 'rollout.npz', seed=seed, success=success, s0=s0, q_limits_right=lim, **arr)
    jdump(ep_dir / 'summary.json', summary)
    if raw and success:
        raw.save(ep_dir, dict(success=True, hand_type=p['_hand'], reset_seed=int(seed), episode=p.get('_ep_id'), first_success_step=first_success,
                              construction_seed=p.get('_construction_seed'), layout_restored=bool(summary.get('layout_restored')),
                              layout_err_mm=summary.get('layout_err_mm'), layout_robot_moved=summary.get('layout_robot_moved'), skill='t47_aspire ' + VERSION, paired_th=p.get('_paired_th'),
                              events=summary['log']))
    return summary


HEARTBEAT = [time.monotonic()]
CLEAN = [None, None]


def watchdog(limit_s):
    import os
    import threading

    def loop():
        while True:
            time.sleep(10)
            if time.monotonic() - HEARTBEAT[0] > limit_s:
                print(f'T47A WATCHDOG no progress for {limit_s}s, exiting', flush=True)
                os._exit(3)
    threading.Thread(target=loop, daemon=True).start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--seeds', required=True); ap.add_argument('--episodes', required=True)
    ap.add_argument('--templates', required=True, help='author_templates.json (all Wuji1 t47 episodes)')
    ap.add_argument('--carry', default='', help='author_carry.json (author drill-in-wood path grasp -> press per episode)')
    ap.add_argument('--retarget', required=True, help='rt_all_{hand}.json (X_palm_offset, keyframes, per-episode hand20)')
    ap.add_argument('--params', default=None, help='JSON {common:{..}, <hand>:{..}} overriding DEFAULT')
    ap.add_argument('--max-steps', type=int, default=1164)
    ap.add_argument('--png', type=int, default=0, help='debug: render camera PNGs at program events (cameras on, slow)')
    ap.add_argument('--target-steps', type=int, default=437)
    ap.add_argument('--construction-seed', type=int, default=0, help='scene construction seed (author render-inputs) of these layouts')
    a = ap.parse_args()
    p = json.loads(json.dumps(DEFAULT))
    if a.params:
        over = json.loads(Path(a.params).read_text())
        p.update(over.get('common', {})); p.update(over.get(a.hand, {}))
    p['target_steps'] = a.target_steps
    p['_probe_once'] = True
    templates = json.loads(Path(a.templates).read_text())
    rt = json.loads(Path(a.retarget.format(hand=a.hand)).read_text())
    carry = json.loads(Path(a.carry).read_text()) if a.carry else None
    X = np.asarray(rt['X_palm_offset'], float)
    if p.get('rt_min_flex') is not None:
        # no finger joint of the retargeted hand bends back past rt_min_flex (rad): the retarget put thumb mcp/ip and middle/ring
        # pip at -15..-32 deg where the person's hand has them straight (seen with natural.py / natural_view.py, all 6 checked)
        FL = [2, 3] + [4 * f + j for f in range(1, 5) for j in (0, 2, 3)]
        for kk, vv in rt['templates'].items():
            vv = np.asarray(vv, float); vv[:, FL] = np.maximum(vv[:, FL], float(p['rt_min_flex'])); rt['templates'][kk] = vv.tolist()
    p['_X'] = X.tolist()
    p['bank'] = []
    for t in templates:      # author grasps: palm in drill (target hand offset applied), hand, drill world yaw at the grasp
        x0, y0, yaw0 = t['drill0']
        D0 = np.eye(4); D0[:3, :3] = R.from_euler('z', math.radians(yaw0 - 90.0)).as_matrix()
        Dg = D0 @ np.asarray((t['drill_in_drill0'] or [np.eye(4).tolist()])[-1], float)
        Gt = np.asarray(t['palm_in_drill'][-1] if t['palm_in_drill'] else t['palm_in_drill0'][-1], float) @ X
        p['bank'].append(dict(episode=t['episode'], yaw=yaw_deg(Dg), G=Gt.tolist(), hand=list(rt['templates'][t['episode']][-1])))
    seeds = [int(x) for x in a.seeds.split(',')]
    eps = a.episodes.split(',')
    a.out.mkdir(parents=True, exist_ok=True)
    jdump(a.out / f'params_{VERSION}.json', p)
    replay = json.loads(Path(p['replay_tcp_file']).read_text()) if p.get('replay_tcp_file') else None
    onset = json.loads(Path(p['onset_file']).read_text()) if p.get('onset_file') else None
    good = set(json.loads(Path(p['good_file']).read_text())) if p.get('good_file') else set()
    pool = json.loads(Path(p['pool_file']).read_text()) if p.get('pool_file') else None
    if p.get('grip_file'):
        p['_grip'] = json.loads(Path(p['grip_file']).read_text())[a.hand]
    watchdog(300)
    env, wrapped, contract = build_env(a.hand, a.out, construction_seed=a.construction_seed, cameras=a.png > 0)
    jdump(a.out / 'construction.json', dict(construction_seed=a.construction_seed))
    try:
        for seed, ep in zip(seeds, eps):
            if (a.out.parent / 'STOP').exists():       # end by itself between layouts (a killed process takes others on the GPU down)
                print('T47A STOP', flush=True); break
            t = time.monotonic()
            try:
                # reference episode: our own author episode, or (replay_source='nearest', generalization check) the
                # author episode with the closest drill start pose, excluding our own; its TCP path is moved onto our
                # drill start pose (object frame), and all its author data (grasp, carry, press) are used
                src = ep
                if replay and p['replay_source'] == 'nearest':
                    src = nearest_episode(replay, ep, p)
                elif replay and p['replay_source'] == 'pool':
                    # per-hand pool: author demos that this hand actually succeeded with (selected on other batches);
                    # nearest start pose among them, never the episode's own demo
                    allowed = set(pool[a.hand][ep]) - {ep}
                    src = nearest_episode({k: v for k, v in replay.items() if k in allowed or k == ep}, ep, p)
                elif replay and p['replay_source'] in ('good', 'nearest_good'):
                    # own episode if its author did not re-grip during the carry, else (and always for nearest_good)
                    # the nearest-start-pose author episode among those without a re-grip
                    if p['replay_source'] == 'nearest_good' or ep not in good:
                        src = nearest_episode({k: v for k, v in replay.items() if k in good or k == ep}, ep, p)
                def use_src(src):
                    load_episode(p, templates, rt, src)
                    if replay:
                        tp = next(t for t in templates if t['episode'] == src)
                        tend = tp['end']                                                      # author grasp end frame
                        p['_press_frame'] = tp['press_frame']
                        p['_tend'] = tp['end']
                        tcp = replay[src]['tcp'] if p['replay_full'] else replay[src]['tcp'][:tend + 1]
                        M = pose_T(np.asarray(replay[ep]['dr'][0], float)) @ np.linalg.inv(pose_T(np.asarray(replay[src]['dr'][0], float)))
                        p['_replay_tcp'] = [T_pose(M @ pose_T(np.asarray(x, float))) for x in tcp] if src != ep else tcp
                        p['_rt_hand'] = rt['templates'][src]
                        p['_G_press'] = None
                        if onset and src in onset and p['press_grip']:
                            o = onset[src]
                            Gp = np.linalg.inv(pose_T(np.asarray(o['dr'], float))) @ pose_T(np.asarray(o['tcp'], float))
                            Ge = np.linalg.inv(pose_T(np.asarray(replay[src]['dr'][tend], float))) @ pose_T(np.asarray(replay[src]['tcp'][tend], float))
                            if np.linalg.norm(Gp[:3, 3] - Ge[:3, 3]) > p['press_grip_min_m']:
                                p['_G_press'] = Gp
                        pe = tp['press_frame'] + 1 + p['carry_extra']     # optionally follow the author into its press
                        p['_carry_tcp'] = replay[src]['tcp'][tend + 1:pe]
                        p['_carry_dr'] = replay[src]['dr'][tend + 1:pe]
                        p['_author_dr'] = replay[src]['dr'][:tend + 1]
                        p['_author_tcp_src'] = replay[src]['tcp'][:tend + 1]
                        p['_author_tilt'] = [tilt_deg(pose_T(np.asarray(x, float))) for x in replay[src]['dr'][:tend + 1]]
                        p['_Mw'] = pose_T(np.asarray(replay[ep]['wd0'], float)) @ np.linalg.inv(pose_T(np.asarray(replay[src]['wd0'], float)))
                        p['_src'] = src
                    p['ep']['carry_path'] = [np.asarray(m, float) for m in carry[src]['drill_in_wood']] if carry else None
                    p['_src'] = src

                use_src(src)
                p['_ep_id'], p['_hand'] = ep, a.hand
                p['_construction_seed'] = a.construction_seed
                p['_author_t0'] = dict(drill=replay[ep]['dr'][0], wood=replay[ep]['wd0']) if replay and ep in replay else None
                tries = (p.get('paired_tries_by_ep') or {}).get(ep) or p.get('paired_tries') or [None]; jammed = False   # rounds: one try per layout
                akeys = {kk for t in tries for kk in ((t or {}).get('_aspire') or {})}
                base = {kk: p.get(kk) for kk in akeys}
                for ti, tth in enumerate(tries):     # per-layout retries with other paired offsets; stop at the first success
                    tth = dict(tth or {}); asp = tth.pop('_aspire', {})
                    if jammed and not asp:
                        continue                     # after a grasp jam only retries that change our grasp can help
                    p.update(base); p.update(asp); p['_paired_th'] = tth
                    if p.get('src_rank') is not None and replay:
                        # this try follows the src_rank-th nearest reference demo of the pool (other start pose, other way to turn and take the drill)
                        q_ = [x for x in (pool[a.hand].get(ep) or []) if x != ep] if pool else [x for x in good if x != ep]; w_ = src
                        for _ in range(int(p['src_rank']) + 1):
                            w_ = nearest_episode({k: v for k, v in replay.items() if k in q_ or k == ep}, ep, p); q_ = [x for x in q_ if x != w_] or [w_]
                        if w_ != p['_src']:
                            use_src(w_)
                    print('T47A SRC', ep, ti, p['_src'], flush=True)
                    ms = min(a.max_steps, p.get('paired_try_steps') or a.max_steps)
                    r = run_episode(env, wrapped, contract, seed, p, a.out / (f'{ep}_{seed}' if ti == 0 else f'{ep}_{seed}_t{ti}'), ms, a.max_steps, png=a.png > 0)
                    r['src'] = p['_src']; r['try'] = ti; r['jam_at_takeover'] = bool(p.pop('_jam_at_takeover', False))
                    jammed = jammed or r['jam_at_takeover']
                    p.update(base)                   # per-try overrides must not leak into the next try / episode
                    if p.get('paired_all_tries') and ti < len(tries) - 1:
                        continue                     # comparison runs: every try, success or not
                    if r.get('success') and p.get('lens_min') is not None and (r.get('lens_min_m') if r.get('lens_min_m') is not None else 1.) < p['lens_min'] and ti < len(tries) - 1:
                        # official success, but the wrist camera (no collision shape) was in the table: black pictures (Sharpa e016838; author: never lower than 1 mm)
                        with open(a.out / 'results_tries.jsonl', 'a') as fh:
                            fh.write(json.dumps(dict(episode=ep, seed=seed, try_=ti, failure='lens', success_official=True, lens_min_mm=round(1e3 * r['lens_min_m'], 1), steps=r.get('steps')), default=str) + '\n')
                        continue
                    if r.get('success') and p.get('overlap_max') is not None and ((r.get('no_overlap') or {}).get('meas_min_mm') or 0.) < -1e3 * p['overlap_max'] and ti < len(tries) - 1:
                        # official success, but the fingers were deeper in each other than allowed: kept (its folder stays), not counted, next try
                        with open(a.out / 'results_tries.jsonl', 'a') as fh:
                            fh.write(json.dumps(dict(episode=ep, seed=seed, try_=ti, failure='overlap', success_official=True, meas_min_mm=r['no_overlap']['meas_min_mm'], steps=r.get('steps')), default=str) + '\n')
                        continue
                    if r.get('success') or ti == len(tries) - 1 or (jammed and not any((t or {}).get('_aspire') for t in tries[ti + 1:])):
                        break
                    with open(a.out / 'results_tries.jsonl', 'a') as fh:
                        fh.write(json.dumps(dict(episode=ep, seed=seed, try_=ti, failure=r.get('failure'), steps=r.get('steps')), default=str) + '\n')
            except Exception as exc:
                r = dict(seed=seed, version=VERSION, success=False, failure=f'error:{exc!r}'[:300], mode='error', traceback=traceback.format_exc())
                print(r['traceback'], flush=True)
            r['episode'] = ep; r['src'] = p.get('_src', ep); r['hand'] = a.hand; r['wall_s'] = round(time.monotonic() - t, 1)
            with open(a.out / 'results.jsonl', 'a') as fh:
                fh.write(json.dumps({k: v for k, v in r.items() if k != 'traceback'}, default=str) + '\n')
            print('T47A EP', json.dumps({k: r.get(k) for k in ('episode', 'success', 'first_success_step', 'failure', 'max_stage',
                                                             'max_trigger', 'any_wood_contact', 'drill_lift_max_m', 'wall_s', 'try')}, default=str), flush=True)
        print('T47A PROC DONE', flush=True)
    finally:
        import os
        os._exit(0)


if __name__ == '__main__':
    main()
