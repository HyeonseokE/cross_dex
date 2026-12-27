"""Scripted expert for HandsOn t45_stir_pot (PhysX, bimanual), layout-independent, imitating the Wuji1 author demos.

Reference (videos + released states, see t45/REFERENCE.md): the LEFT hand stays open and is laid against the near-left
side of the pot (thumb extended along the pot wall toward the near handle, fingers spread on the wall/rim) and keeps
light contact for the whole episode; the RIGHT hand takes the spoon lying on the table with a palm-down power grasp
across the handle, lifts it, turns it upright (bowl down, ~19 deg tilt), lowers the bowl into the pot and circles it
clockwise (seen from above) around the pot axis until > 650 deg.

All targets are object-relative: left palm = pot * L_hold * X_L (author median palm-in-pot, retargeted offset X_L),
right palm = spoon * G * X_R at grasp (author median palm-in-spoon), then palm = spoon_des * G_act (measured palm-in-spoon
after closing) while the spoon is carried/stirred; spoon_des comes from the pot frame (author spoon-in-pot tilt axis,
circle radius/height from the author head statistics). Hand shapes are the author medians retargeted per hand.

Records per episode (rollout.npz): EEF52 action per step, per-substep drive targets / joint pos / vel (both arms),
object poses, stir metrics, contact forces, success flags, phases; results.jsonl one line per episode.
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
from common import reset_episode, body_world, jdump, pose_T, T_pose, SubstepRecorder  # noqa: E402
from t45_common import build_env, poses  # noqa: E402

RPH = ['r_approach', 'r_descend', 'r_close', 'r_lift', 'r_upright', 'r_over', 'r_lower', 'r_stir', 'r_done']
LPH = ['l_approach', 'l_place', 'l_hold']
HEAD_LOCAL = np.array([0.0, 0.0, -0.10])

DEFAULT = dict(
    max_lin_step=0.008, max_rot_step_deg=5.0,
    reach_tol_m=0.012, reach_tol_deg=10.0,
    # left
    left_pre_out_m=0.05,        # pre-placement: palm backed off horizontally away from the pot axis
    left_push_m=0.006,          # hold: palm pushed toward the pot axis beyond the author pose (keeps >= 0.1 N)
    left_hand_frac_pre=0.6,
    # right
    pre_up_m=0.06,              # approach: author pre-grasp palm-in-spoon raised further in world z
    close_steps=15, settle_steps=10,
    squeeze_R=[0.15, 0.0, 0.1, 0.1, 0.15, 0.0, 0.1, 0.1, 0.15, 0.0, 0.1, 0.1, 0.15, 0.0, 0.1, 0.1, 0.15, 0.0, 0.1, 0.1],
    squeeze_L=[0.0] * 20,
    lift_m=0.10, lift_steps=20,
    G_off_spoon=[0.0, 0.0, 0.0],  # spoon-frame offset of the grasp palm (lying spoon: x fwd, y up, z = -world y)
    close_drop_m=0.0,             # palm lowered (world z) while the fingers close
    over_clear_m=0.10,          # head height above the stir height while moving over the pot
    stir_radius_m=0.037, stir_dz_m=0.06, stir_deg_per_step=3.5, stir_total_deg=900.0, stir_dir=-1.0,
    lower_steps=40,
    timeouts=dict(r_approach=120, r_descend=60, r_upright=90, r_over=120, l_approach=90, l_place=60),
    # author-derived (filled by load_author)
    L_hold=None, L_pre=None, X_L=None, G_R=None, G_R_pre=None, X_R=None, spoon_in_pot=None,
    hand_R_pre=None, hand_R_grasp=None, hand_R_stir=None, hand_L_pre=None, hand_L_hold=None,
)


def load_author(p, author_path, retarget_path):
    agg = json.loads(Path(author_path).read_text())['aggregate']
    rt = json.loads(Path(retarget_path).read_text())
    p['X_R'] = rt['right']['X_palm_offset']; p['X_L'] = rt['left']['X_palm_offset']
    p['G_R'] = agg['palm_r_in_spoon_grasp']['T']; p['G_R_pre'] = agg['palm_r_in_spoon_pre']['T']
    p['L_hold'] = agg['palm_l_in_pot_hold']['T']; p['L_pre'] = agg['palm_l_in_pot_pre']['T']
    p['spoon_in_pot'] = agg['spoon_in_pot_stir']['T']
    kr, kl = rt['right']['keyframes'], rt['left']['keyframes']
    p['hand_R_pre'] = kr['qR_pre']['q']; p['hand_R_grasp'] = kr['qR_grasp']['q']; p['hand_R_stir'] = kr['qR_stir']['q']
    p['hand_L_pre'] = kl['qL_pre']['q']; p['hand_L_hold'] = kl['qL_hold']['q']
    p['author_source'] = dict(author=str(author_path), retarget=str(retarget_path))
    return p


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
    """Rotation matrix taking unit vector a onto b (minimal)."""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else R.from_rotvec(np.pi * np.array([1.0, 0, 0])).as_matrix()
    return R.from_rotvec(v / np.linalg.norm(v) * math.atan2(np.linalg.norm(v), c)).as_matrix()


def head_of(S):
    return (S @ np.r_[HEAD_LOCAL, 1.0])[:3]


class Skill:
    def __init__(self, env, p):
        self.env, self.p = env, p
        A = lambda k: np.asarray(p[k], float)  # noqa: E731
        self.G = A('G_R') @ A('X_R'); self.Gpre = A('G_R_pre') @ A('X_R')
        self.G[:3, 3] += np.asarray(p['G_off_spoon'], float)     # grasp correction in the spoon frame (harvested)
        self.Lh = A('L_hold') @ A('X_L'); self.Lp = A('L_pre') @ A('X_L')
        self.rph, self.lph = 'r_approach', 'l_approach'
        self.rt = self.lt = 0
        self.cmdR = self.cmdL = None
        self.handR = np.asarray(p['hand_R_pre'], float) * 0.5
        self.handL = np.asarray(p['hand_L_pre'], float) * p['left_hand_frac_pre']
        self.events = []
        self.P_hold = None
        self.stir_deg = 0.0

    def rset(self, name, step):
        self.events.append((step, self.rph, name)); self.rph, self.rt = name, 0

    def lset(self, name, step):
        self.events.append((step, self.lph, name)); self.lph, self.lt = name, 0

    def left_goal(self, P, hold):
        g = P @ (self.Lh if hold else self.Lp)
        axis = P[:3, 3].copy()
        out = g[:3, 3] - axis; out[2] = 0; out /= max(np.linalg.norm(out), 1e-6)
        g = g.copy()
        g[:3, 3] += out * (-self.p['left_push_m'] if hold else self.p['left_pre_out_m'])
        return g

    def spoon_target(self, P, theta, dz_extra=0.0):
        """Upright spoon (fixed orientation R_up) whose head sits on the stir circle at angle theta."""
        c = P[:3, 3]
        head = c + np.array([self.p['stir_radius_m'] * math.cos(theta), self.p['stir_radius_m'] * math.sin(theta),
                             self.p['stir_dz_m'] + dz_extra])
        S = np.eye(4); S[:3, :3] = self.R_up
        S[:3, 3] = head - self.R_up @ HEAD_LOCAL
        return S

    def act(self, step, s0):
        p, env = self.p, self.env
        pot, spoon = poses(env)
        P, S = pose_T(pot), pose_T(spoon)
        palmR = pose_T(body_world(env, 'right', 'right_palm_link'))
        palmL = pose_T(body_world(env, 'left', 'left_palm_link'))
        if self.cmdR is None:
            self.cmdR, self.cmdL = palmR.copy(), palmL.copy()
        maxl, maxr = p['max_lin_step'], math.radians(p['max_rot_step_deg'])
        to = p['timeouts']
        # ---------------- left
        if self.lph == 'l_approach':
            gL = self.left_goal(P, hold=False)
            self.handL = np.asarray(p['hand_L_pre'], float) * p['left_hand_frac_pre']
            e = pose_err(palmL, gL)
            if (e[0] < p['reach_tol_m'] * 1.5 and e[1] < p['reach_tol_deg'] * 1.5) or self.lt >= to['l_approach']:
                self.lset('l_place', step)
        elif self.lph == 'l_place':
            gL = self.left_goal(P, hold=True)
            self.handL = np.asarray(p['hand_L_hold'], float) + np.asarray(p['squeeze_L'], float)
            e = pose_err(palmL, gL)
            if (e[0] < p['reach_tol_m'] and e[1] < p['reach_tol_deg']) or self.lt >= to['l_place']:
                self.P_hold = P.copy()
                self.lset('l_hold', step)
        else:
            gL = self.left_goal(self.P_hold, hold=True)   # fixed in the world: never chase pot drift
        self.cmdL = step_towards(self.cmdL, gL, maxl, maxr)
        self.lt += 1
        # ---------------- right
        ph = self.rph
        gR = self.cmdR
        if ph == 'r_approach':
            g = S @ self.G
            pre = S @ self.Gpre
            pre = pre.copy(); pre[2, 3] = max(pre[2, 3], g[2, 3]) + p['pre_up_m']
            pre[:3, :3] = g[:3, :3]
            gR = pre
            self.handR = np.asarray(p['hand_R_pre'], float) * 0.5
            e = pose_err(palmR, gR)
            if (e[0] < p['reach_tol_m'] * 1.5 and e[1] < p['reach_tol_deg'] * 1.5) or self.rt >= to['r_approach']:
                self.rset('r_descend', step)
        elif ph == 'r_descend':
            gR = S @ self.G
            self.handR = np.asarray(p['hand_R_pre'], float)
            e = pose_err(palmR, gR)
            if (e[0] < p['reach_tol_m'] * 0.6 and e[1] < p['reach_tol_deg']) or self.rt >= to['r_descend']:
                self.S_close = S.copy()
                self.rset('r_close', step)
        elif ph == 'r_close':
            a = min(1.0, (self.rt + 1) / p['close_steps'])
            gR = (self.S_close @ self.G).copy(); gR[2, 3] -= p['close_drop_m'] * a
            self.handR = (1 - a) * np.asarray(p['hand_R_pre']) + a * (np.asarray(p['hand_R_grasp']) + np.asarray(p['squeeze_R']))
            if self.rt >= p['close_steps'] + p['settle_steps']:
                self.G_act = np.linalg.inv(S) @ self.cmdR
                self.S0 = S.copy()
                self.rset('r_lift', step)
        elif ph == 'r_lift':
            Sg = self.S0.copy(); Sg[2, 3] += p['lift_m'] * min(1.0, (self.rt + 1) / p['lift_steps'])
            self.Sdes = Sg
            gR = Sg @ self.G_act
            if self.rt >= p['lift_steps'] + 5:
                # upright orientation: author spoon axis (in the pot frame), keep the current spin about the axis
                z_goal = (P[:3, :3] @ np.asarray(p['spoon_in_pot'], float)[:3, :3])[:, 2]
                self.R_up = align(S[:3, 2], z_goal) @ S[:3, :3]
                self.rset('r_upright', step)
        elif ph == 'r_upright':
            Sg = np.eye(4); Sg[:3, :3] = self.R_up; Sg[:3, 3] = self.Sdes[:3, 3]
            self.Sdes = step_towards(self.Sdes, Sg, maxl, maxr)
            gR = self.Sdes @ self.G_act
            if (pose_err(self.Sdes, Sg)[1] < 1.0 and pose_err(palmR, gR)[1] < p['reach_tol_deg']) or self.rt >= to['r_upright']:
                c = P[:3, 3]
                h = head_of(S) - c
                self.theta = math.atan2(h[1], h[0]) if np.linalg.norm(h[:2]) > 1e-3 else math.pi
                self.rset('r_over', step)
        elif ph == 'r_over':
            Sg = self.spoon_target(P, self.theta, p['over_clear_m'])
            self.Sdes = step_towards(self.Sdes, Sg, maxl, maxr)
            gR = self.Sdes @ self.G_act
            if (pose_err(self.Sdes, Sg)[0] < 1e-3 and pose_err(palmR, gR)[0] < p['reach_tol_m']) or self.rt >= to['r_over']:
                self.rset('r_lower', step)
        elif ph == 'r_lower':
            a = min(1.0, (self.rt + 1) / p['lower_steps'])
            Sg = self.spoon_target(P if self.P_hold is None else self.P_hold, self.theta, p['over_clear_m'] * (1 - a))
            self.Sdes = step_towards(self.Sdes, Sg, maxl, maxr)
            gR = self.Sdes @ self.G_act
            if self.rt >= p['lower_steps'] + 5:
                self.rset('r_stir', step)
        elif ph == 'r_stir':
            self.theta += p['stir_dir'] * math.radians(p['stir_deg_per_step'])
            self.stir_deg += p['stir_deg_per_step']
            Pref = P if self.P_hold is None else self.P_hold
            Sg = self.spoon_target(Pref, self.theta)
            self.Sdes = step_towards(self.Sdes, Sg, maxl * 2, maxr)
            gR = self.Sdes @ self.G_act
            if self.stir_deg >= p['stir_total_deg']:
                self.rset('r_done', step)
        elif ph == 'r_done':
            gR = self.cmdR
        self.cmdR = step_towards(self.cmdR, gR, maxl * (2 if ph == 'r_stir' else 1), maxr)
        self.rt += 1
        a = np.asarray(s0, dtype=np.float64).copy()
        for off, cmd, hand in ((0, self.cmdR, self.handR), (26, self.cmdL, self.handL)):
            pose = T_pose(cmd)
            a[off:off + 3] = pose[:3]
            a[off + 3:off + 6] = R.from_quat(pose[[4, 5, 6, 3]]).as_rotvec()
            a[off + 6:off + 26] = hand
        return a


HEARTBEAT = [time.monotonic()]


def watchdog(limit_s):
    """Exit the process when no control step happened for limit_s (Kit hangs do not raise)."""
    import os
    import threading

    def loop():
        while True:
            time.sleep(10)
            if time.monotonic() - HEARTBEAT[0] > limit_s:
                print(f'T45 WATCHDOG no progress for {limit_s}s, exiting', flush=True)
                os._exit(3)
    threading.Thread(target=loop, daemon=True).start()


def _video_frame(ep_dir, rgb, step, phase):
    """Main-camera frame for the comparison video: 640x360 JPEG with the step and current phases overlaid."""
    from PIL import Image, ImageDraw
    d = ep_dir / 'video_frames'
    d.mkdir(exist_ok=True)
    im = Image.fromarray(rgb).resize((640, 360))
    dr = ImageDraw.Draw(im)
    dr.rectangle((0, 330, 330, 360), fill=(0, 0, 0))
    dr.text((8, 338), f'step {step:4d}  {phase}', fill=(255, 255, 0))
    im.save(d / f'f{step:05d}.jpg', quality=85)


def run_episode(env, wrapped, contract, seed, params, ep_dir, max_steps, png=False, job=None, video_stride=0):
    from handson.eef52 import EEF52Control, live_state
    ep_dir.mkdir(parents=True, exist_ok=True)
    reset_episode(env, wrapped, contract, seed, ep_dir)
    s0 = np.asarray(live_state(env)[0], dtype=np.float64)
    pot0, spoon0 = poses(env)
    skill = Skill(env, params)
    ctl = EEF52Control(env)
    rec = SubstepRecorder(env)
    cols = {k: [] for k in ('action', 'sub_target', 'sub_q', 'sub_qd', 'q', 'qd', 'pot', 'spoon', 'stir_deg', 'sectors',
                            'force_l', 'force_r', 'flags', 'rphase', 'lphase', 'head_r', 'pot_drift', 'palm_r', 'palm_l')}
    first_success, info, failure = None, {}, None
    if png and job is not None:
        from handson.evaluation.cameras import render_probe
        from handson.evaluation.native import capture
    rendered = set()
    k = -1
    for k in range(max_steps):
        a = skill.act(k, s0)
        _, _, term, trunc, info = ctl.step(a)
        HEARTBEAT[0] = time.monotonic()
        sub = rec.pop()
        m = dict(env._b320_last_metrics or {})
        pot, spoon = poses(env)
        cols['action'].append(a.astype(np.float32))
        if sub is not None:
            cols['sub_target'].append(sub['physx_robot_joint_target'].astype(np.float32))
            cols['sub_q'].append(sub['physx_robot_joint_position'].astype(np.float32))
            cols['sub_qd'].append(sub['physx_robot_joint_velocity'].astype(np.float32))
            cols['q'].append(sub['physx_robot_joint_position'][-1].astype(np.float32))
            cols['qd'].append(sub['physx_robot_joint_velocity'][-1].astype(np.float32))
        cols['pot'].append(pot.astype(np.float32)); cols['spoon'].append(spoon.astype(np.float32))
        cols['palm_r'].append(body_world(env, 'right', 'right_palm_link').astype(np.float32))
        cols['palm_l'].append(body_world(env, 'left', 'left_palm_link').astype(np.float32))
        cols['stir_deg'].append(float(m.get('stir_accumulated_deg', np.nan)))
        cols['sectors'].append(int(m.get('stir_checkpoint_count', -1)))
        cols['head_r'].append(float(m.get('spoon_radius_m', np.nan)))
        cols['pot_drift'].append(float(m.get('pot_drift_m', np.nan)))
        cols['force_l'].append(float(env._b320_contact_force['left'])); cols['force_r'].append(float(env._b320_contact_force['right']))
        cols['flags'].append(np.asarray(env._b320_condition_flags, dtype=bool))
        cols['rphase'].append(RPH.index(skill.rph)); cols['lphase'].append(LPH.index(skill.lph))
        if png and skill.rph not in rendered and skill.rph in ('r_close', 'r_lift', 'r_upright', 'r_stir', 'r_done'):
            rendered.add(skill.rph)
            render_probe(env, job, ep_dir, k + 1, seed, skill.rph, capture)
        if png and skill.rph in ('r_close', 'r_lift') and skill.rt in tuple(params.get('png_phase_steps', ())):
            render_probe(env, job, ep_dir, k + 1, seed, f'{skill.rph}{skill.rt:02d}', capture)
        if png and video_stride and job is not None and (k + 1) % video_stride == 0:
            imgs = render_probe(env, job, ep_dir, k + 1, seed, 'video', capture, save_png=False)
            _video_frame(ep_dir, imgs['main'], k + 1, f'R:{skill.rph} L:{skill.lph}')
        if info.get('succeed', False) and first_success is None:
            first_success = k + 1
            break
        if info.get('failed', False) or trunc:
            failure = info.get('terminal_reason') or info.get('truncated_reason') or 'truncated'
            break
        if params.get('stop_phase') and skill.rph == params['stop_phase']:
            failure = 'stopped_at_' + skill.rph
            break
        if skill.rph == 'r_done' and skill.rt > 60:
            failure = 'skill_done_no_success'
            break
    rec.close()
    if png and job is not None:
        render_probe(env, job, ep_dir, k + 1, seed, 'final', capture)
    arr = {key: np.asarray(v) for key, v in cols.items()}
    success = first_success is not None
    flags = arr['flags'][-1].tolist() if len(arr['flags']) else []
    fl = np.asarray(arr['force_l']); fr = np.asarray(arr['force_r'])
    first_l = int(np.argmax(fl >= 0.1)) if (fl >= 0.1).any() else None
    lost_l = bool(first_l is not None and (fl[first_l:] < 0.05).any())
    summary = dict(seed=int(seed), success=success, first_success_step=first_success, steps=k + 1,
                   failure=None if success else (failure or 'skill_timeout'),
                   last_phase=skill.rph, left_phase=skill.lph, phase_events=skill.events, final_flags=flags,
                   stir_deg_max=float(np.nanmax(arr['stir_deg'])) if len(arr['stir_deg']) else None,
                   sectors_max=int(arr['sectors'].max()) if len(arr['sectors']) else None,
                   pot_drift_max=float(np.nanmax(arr['pot_drift'])) if len(arr['pot_drift']) else None,
                   spoon_lift_max_m=float(np.max(arr['spoon'][:, 2]) - spoon0[2]) if len(arr['spoon']) else None,
                   left_first_contact_step=first_l, left_contact_lost=lost_l,
                   right_contact_seen=bool((fr >= 0.1).any()),
                   head_r_med_stir=float(np.nanmedian(arr['head_r'][arr['rphase'] == RPH.index('r_stir')])) if (arr['rphase'] == RPH.index('r_stir')).any() else None)
    np.savez_compressed(ep_dir / 'rollout.npz', seed=seed, success=success,
                        first_success_step=-1 if first_success is None else first_success,
                        s0=s0, pot0=pot0, spoon0=spoon0, rphase_names=np.array(RPH), lphase_names=np.array(LPH),
                        params=json.dumps(params), **arr)
    jdump(ep_dir / 'summary.json', summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--seeds', required=True, help='comma list, or @author_t45.json[start:end] (author reset seeds)')
    ap.add_argument('--params', default=None, help='JSON {common:{..}, <hand>:{..}} overriding DEFAULT')
    ap.add_argument('--author', required=True)
    ap.add_argument('--retarget', required=True, help='retarget_t45_{hand}.json')
    ap.add_argument('--max-steps', type=int, default=1200)
    ap.add_argument('--png', type=int, default=0)
    ap.add_argument('--video-stride', type=int, default=0, help='render a main-camera video frame every N steps (2 = 15 fps)')
    ap.add_argument('--sweep', default=None, help='JSON list of param overrides; every seed is run once per variant')
    ap.add_argument('--construction-seed', type=int, default=0, help='env construction seed (author render-inputs)')
    ap.add_argument('--stop-after', type=int, default=0, help='stop once this many successes were collected (0 = run all)')
    a = ap.parse_args()
    params = json.loads(json.dumps(DEFAULT))
    load_author(params, a.author, a.retarget.format(hand=a.hand))
    if a.params:
        over = json.loads(Path(a.params).read_text())
        params.update(over.get('common', {})); params.update(over.get(a.hand, {}))
    if a.seeds.startswith('@'):
        f, _, rng = a.seeds[1:].partition('[')
        rows = json.loads(Path(f).read_text())
        rows = rows['episodes'] if isinstance(rows, dict) else rows
        s, e = (int(x) if x else None for x in rng.rstrip(']').split(':')) if rng else (None, None)
        seeds = [r['reset_seed'] for r in rows[s:e]]
    else:
        seeds = [int(x) for x in a.seeds.split(',')]
    a.out.mkdir(parents=True, exist_ok=True)
    jdump(a.out / 'params.json', params)
    watchdog(900)
    env, wrapped, contract = build_env(a.hand, a.out, construction_seed=a.construction_seed, cameras=a.png > 0)
    job = dict(task='t45_stir_pot', paper_variant=None)
    variants = json.loads(Path(a.sweep).read_text()) if a.sweep else [{}]
    runs = [(v, vi, seed) for vi, v in enumerate(variants) for seed in seeds]
    results = []
    try:
        for i, (var, vi, seed) in enumerate(runs):
            t = time.monotonic()
            pv = json.loads(json.dumps(params)); pv.update(var)
            try:
                r = run_episode(env, wrapped, contract, seed, pv, a.out / f'ep{i:03d}_s{seed}', a.max_steps,
                                png=i < a.png, job=job, video_stride=a.video_stride)
                r['variant'] = vi; r['variant_params'] = var
            except Exception as exc:
                r = dict(seed=seed, success=False, failure=f'error: {exc!r}', last_phase='error', traceback=traceback.format_exc())
                print(r['traceback'], flush=True)
            r['wall_s'] = time.monotonic() - t
            r['index'] = i
            results.append(r)
            with open(a.out / 'results.jsonl', 'a') as fh:
                fh.write(json.dumps({k: v for k, v in r.items() if k != 'traceback'}, default=str) + '\n')
            print('T45 EP', i, json.dumps({k: r.get(k) for k in ('seed', 'variant', 'spoon_lift_max_m', 'success', 'first_success_step', 'failure', 'last_phase',
                  'left_phase', 'stir_deg_max', 'sectors_max', 'pot_drift_max', 'left_contact_lost', 'final_flags', 'wall_s')}, default=str), flush=True)
            if a.stop_after and sum(x['success'] for x in results) >= a.stop_after:
                break
        print(f'T45 DONE {a.hand} {sum(x["success"] for x in results)}/{len(results)}', flush=True)
    finally:
        wrapped.close()


if __name__ == '__main__':
    main()
