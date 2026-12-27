"""Retargeting skill: follow the kinematically retargeted Wuji1 author episode (arm + fingers) with a correction layer,
in PhysX (Isaac Lab), for Wuji2 / Sharpa W02. One author episode = one layout (author construction + reset seed).

Reference (reference.py, per episode): object poses, Wuji1 palm poses and the retargeted target-hand joints q2(t),
phase frames (grasp / move / release) per active side, palm offset X (Wuji1 palm -> target palm).

Control at step k (30 Hz), reference clock tau (frames), r = tau + lead (author commands lead the measured state):
  tool side (closed loop on the LIVE object poses every step):
    approach/grasp (tau < move):  palm = Tool_live * Tool_rec[r]^-1 * Palm_rec[r] * X * corr
    manipulation  (tau >= move):  Tool_des = Goal_live * Goal_rec[r]^-1 * Tool_rec[r]   (tool trajectory in goal frame;
                                  no goal -> tool frame at grasp time), palm = Tool_des * G_act, G_act = commanded palm in
                                  the live tool frame when the grasp completed; optional tool-position feedback
  anchor side (stabilizing hand):  palm = Anchor_live * Anchor_rec[r]^-1 * Palm_rec[r] * X * corr
  idle side: held at the measured t0 state.
  fingers: q2[r] + grip margin (flex joints, scaled by the author closure) + optional extra flex driven by the recorded
  articulation dof (trigger / hinge) + per-phase overrides.
Corrections (params JSON: common / per hand / per episode) are listed in DEFAULT.

Records per episode (rollout.npz): EEF52 action per step, per-substep joint targets written to the drives and measured
joint pos/vel, per-step measured joints, live object poses + articulation dofs, tau/phase, success; results.jsonl line
per episode (seed, success, failure, last_phase, retarget errors, layout error).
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

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from tasks import TASKS  # noqa: E402
from envutil import (T7, pose7, build_env, reset_episode, Objects, palm_world, SubstepRecorder, jdump)  # noqa: E402

FLEX = [0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19]
PHASES = ['approach', 'grasp', 'manip', 'release', 'hold']

DEFAULT = dict(
    lead=5, speed=1.0, hold_steps=90, max_lin=0.015, max_rot_deg=8.0,
    grasp_pre=10,                      # grasp phase starts this many frames before the author closure frame
    # arm corrections
    approach_anchor='t0',                   # live: tool frame every step; t0: tool frame at reset (replays pushes)
    approach_offset_tool=[0.0, 0.0, 0.0],   # palm translation (tool frame) during approach, fades out over the grasp
    grasp_offset_tool=[0.0, 0.0, 0.0],      # palm translation (tool frame) from the grasp phase on (kept in G_act)
    grasp_offset_palm=[0.0, 0.0, 0.0],      # palm translation (palm frame, i.e. along the palm normal / fingers)
    grasp_rot_palm=[0.0, 0.0, 0.0],         # palm rotation tweak (rotvec, palm frame)
    manip_offset_goal=[0.0, 0.0, 0.0],      # tool target translation (goal frame) during manipulation
    manip_mode='tool_in_goal',              # tool_in_goal | palm_in_tool (keep re-anchoring to the tool)
    tool_feedback=0.0, tool_feedback_max=0.03,  # palm += gain * integral(tool_des - tool_live), clipped
    anchor_offset=[0.0, 0.0, 0.0],          # stabilizing palm translation (anchor frame)
    anchor_offset_palm=[0.0, 0.0, 0.0],     # stabilizing palm translation (palm frame)
    # finger corrections (hand20 order)
    grip_margin=0.0,                        # rad added to flex joints while held (x closure ratio)
    grip_margin_vec=None,                   # per-joint (20) margin, overrides grip_margin
    thumb_margin=0.0,                       # extra on thumb j1/j3
    approach_open=0.0,                      # 0..1: open the hand toward 0 during approach
    dof_finger=None,                        # {"joints": [...], "gain": g, "dof": i}: extra flex = g * norm(recorded dof)
    left_grip_margin=0.0,
    wait_close=0,                           # steps to hold the reference clock at `move` (let the grasp settle)
    stop_on_success=True,
)


def rot_step(cur, goal, max_lin, max_rot):
    d = goal[:3, 3] - cur[:3, 3]
    n = np.linalg.norm(d)
    out = np.eye(4)
    out[:3, 3] = cur[:3, 3] + (d if n <= max_lin else d * max_lin / n)
    rc, rg = R.from_matrix(cur[:3, :3]), R.from_matrix(goal[:3, :3])
    rel = (rg * rc.inv()).as_rotvec()
    a = np.linalg.norm(rel)
    if a > max_rot:
        rel *= max_rot / a
    out[:3, :3] = (R.from_rotvec(rel) * rc).as_matrix()
    return out


def tr(v):
    m = np.eye(4)
    m[:3, 3] = v
    return m


def rv(v):
    m = np.eye(4)
    m[:3, :3] = R.from_rotvec(v).as_matrix()
    return m


class Reference:
    def __init__(self, ref_dir, episode):
        self.meta = json.loads((Path(ref_dir) / f'{episode}.json').read_text())
        z = np.load(Path(ref_dir) / f'{episode}.npz')
        self.a = {k: z[k] for k in z.files}
        self.T = self.meta['frames']
        self.X = {s: np.asarray(v) for s, v in self.meta['X'].items()}
        from reference import phases   # phase rule may change after the (expensive) IK build: recompute here
        for side in self.meta['sides']:
            obj = self.a.get(f'{side}_tool', self.a.get(f'{side}_anchor'))
            ph = phases(self.a[f'{side}_q1'], self.a[f'{side}_palm'], obj)
            self.meta[f'{side}_phases'] = {k: v for k, v in ph.items() if k != 'closure'}

    def M(self, key, r):
        return T7(self.a[key][min(int(r), self.T - 1)])


class Controller:
    def __init__(self, env, objs, ref, spec, p, s0):
        self.env, self.objs, self.ref, self.spec, self.p = env, objs, ref, spec, p
        self.s0 = np.asarray(s0, np.float64)
        self.tau = 0.0
        self.cmd = {}
        self.G_act = {}
        self.tool_move_T = {}
        self.tool_t0 = {}
        self.fb = {s: np.zeros(3) for s in spec['sides']}
        self.wait = 0
        self.phase = {s: 'approach' for s in spec['sides']}
        self.events = []
        dof = ref.a.get('art_dof')
        self.dof_norm = None
        if p.get('dof_finger') and dof is not None:
            d = dof[:, 0, int(p['dof_finger'].get('dof', 0))]
            lo, hi = np.percentile(d, 2), np.percentile(d, 98)
            self.dof_norm = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)

    def live(self, side, role):
        name, kind = self.ref.meta[f'{side}_{role}_name'], self.ref.meta[f'{side}_{role}_kind']
        return T7(self.objs.pose(kind, name))

    def side_phase(self, side, tau):
        ph = self.ref.meta[f'{side}_phases']
        if 'tool' not in self.spec['sides'][side]:
            return 'anchor'
        if tau < ph['grasp'] - self.p['grasp_pre']:
            return 'approach'
        if tau < ph['move']:
            return 'grasp'
        if tau < ph['release'] or ph['release'] <= ph['move']:
            return 'manip'
        return 'release'

    def hand_cmd(self, side, r, phase):
        p, a = self.p, self.ref.a
        q = a[f'{side}_q2'][min(int(r), self.ref.T - 1)].copy()
        c = a[f'{side}_closure']
        ratio = float(np.clip((c[min(int(r), len(c) - 1)] - 0.3 * c.max()) / max(0.4 * c.max(), 1e-6), 0, 1))
        if side == 'left' and 'tool' not in self.spec['sides'][side]:
            margin = np.zeros(20)
            margin[FLEX] = p['left_grip_margin']
        elif p.get('grip_margin_vec') is not None:
            margin = np.asarray(p['grip_margin_vec'], float)
        else:
            margin = np.zeros(20)
            margin[FLEX] = p['grip_margin']
            margin[[0, 2]] += p['thumb_margin']
        if phase in ('grasp', 'manip', 'anchor'):
            q += ratio * margin
        if phase == 'approach' and p['approach_open'] > 0:
            q *= (1 - p['approach_open'])
        if self.dof_norm is not None and side == 'right' and phase in ('manip', 'grasp'):
            q[p['dof_finger']['joints']] += p['dof_finger']['gain'] * self.dof_norm[min(int(r), len(self.dof_norm) - 1)]
        return q

    def act(self, step):
        p, ref = self.p, self.ref
        self.objs.refresh()
        a = self.s0.copy()
        r = self.tau + p['lead']
        out_phase = {}
        for si, side in enumerate(('right', 'left')):
            if side not in self.spec['sides']:
                continue
            roles = self.spec['sides'][side]
            palm_live = T7(palm_world(self.env, side))
            if side not in self.cmd:
                self.cmd[side] = palm_live.copy()
            ph = self.side_phase(side, self.tau)
            if ph != self.phase[side]:
                self.events.append((step, side, self.phase[side], ph))
                self.phase[side] = ph
            X = ref.X[side]
            P_rec = ref.M(f'{side}_palm', r)
            if ph == 'anchor':
                A = self.live(side, 'anchor')
                goal = A @ tr(p['anchor_offset']) @ np.linalg.inv(ref.M(f'{side}_anchor', r)) @ P_rec @ X @ tr(p['anchor_offset_palm'])
            elif ph in ('approach', 'grasp') or p['manip_mode'] == 'palm_in_tool':
                Tl = self.live(side, 'tool')
                if ph == 'approach' and p['approach_anchor'] == 't0':
                    if side not in self.tool_t0:
                        self.tool_t0[side] = (Tl, ref.M(f'{side}_tool', 0))
                    Tl = self.tool_t0[side][0] @ np.linalg.inv(self.tool_t0[side][1]) @ ref.M(f'{side}_tool', r)
                gph = ref.meta[f'{side}_phases']['grasp']
                fade = float(np.clip((gph - r) / max(p['grasp_pre'], 1), 0, 1))
                off = fade * np.asarray(p['approach_offset_tool']) + np.asarray(p['grasp_offset_tool'])
                goal = Tl @ tr(off) @ np.linalg.inv(ref.M(f'{side}_tool', r)) @ P_rec @ X @ tr(p['grasp_offset_palm']) @ rv(p['grasp_rot_palm'])
            else:
                Tl = self.live(side, 'tool')
                if side not in self.G_act:
                    self.G_act[side] = np.linalg.inv(Tl) @ self.cmd[side]
                    self.tool_move_T[side] = (Tl, ref.M(f'{side}_tool', ref.meta[f'{side}_phases']['move']))
                if roles.get('goal') is not None:
                    Gl = self.live(side, 'goal')
                    Td = Gl @ tr(p['manip_offset_goal']) @ np.linalg.inv(ref.M(f'{side}_goal', r)) @ ref.M(f'{side}_tool', r)
                else:
                    T0l, T0r = self.tool_move_T[side]
                    Td = T0l @ tr(p['manip_offset_goal']) @ np.linalg.inv(T0r) @ ref.M(f'{side}_tool', r)
                if p['tool_feedback'] > 0:
                    self.fb[side] = np.clip(self.fb[side] + p['tool_feedback'] * (Td[:3, 3] - Tl[:3, 3]),
                                            -p['tool_feedback_max'], p['tool_feedback_max'])
                goal = Td @ self.G_act[side]
                goal[:3, 3] += self.fb[side]
            self.cmd[side] = rot_step(self.cmd[side], goal, p['max_lin'], math.radians(p['max_rot_deg']))
            pose = pose7(self.cmd[side])
            o = si * 26
            a[o:o + 3] = pose[:3]
            a[o + 3:o + 6] = R.from_quat(pose[[4, 5, 6, 3]]).as_rotvec()
            a[o + 6:o + 26] = self.hand_cmd(side, r, ph)
            out_phase[side] = ph
        # reference clock
        mv = ref.meta['right_phases']['move'] if 'right_phases' in ref.meta else None
        if mv is not None and p['wait_close'] > 0 and self.tau < mv <= self.tau + p['speed'] and self.wait < p['wait_close']:
            self.wait += 1
        else:
            self.tau = min(self.tau + p['speed'], ref.T - 1 + p['hold_steps'])
        return a, out_phase


def run_episode(env, wrapped, contract, task, spec, ref, p, ep_dir, png=False, job=None, wall_limit=600.0):
    from handson.eef52 import EEF52Control, live_state
    ep_dir.mkdir(parents=True, exist_ok=True)
    seed = ref.meta['reset_seed']
    reset_episode(task, env, wrapped, contract, seed, ep_dir)
    objs = Objects(env)
    objs.refresh()
    layout_err = {}
    for side, roles in spec['sides'].items():
        for role in roles:
            if roles[role] is None or f'{side}_{role}' not in ref.a:
                continue
            live = objs.pose(ref.meta[f'{side}_{role}_kind'], ref.meta[f'{side}_{role}_name'])
            layout_err[f'{side}_{role}'] = float(np.linalg.norm(live[:3] - ref.a[f'{side}_{role}'][0, :3]))
    s0 = np.asarray(live_state(env)[0], dtype=np.float64)
    ctl = Controller(env, objs, ref, spec, p, s0)
    eef = EEF52Control(env)
    rec = SubstepRecorder(env)
    cols = {k: [] for k in ('action', 'sub_target', 'sub_q', 'sub_qd', 'q', 'qd', 'bodies', 'arts', 'dof', 'tau', 'phase_r',
                            'phase_l', 'palm_r', 'palm_l')}
    first_success, failure, info = None, None, {}
    max_steps = int((ref.T + p['hold_steps']) / max(p['speed'], 1e-3)) + p['wait_close'] + 5
    if png and job is not None:
        from handson.evaluation.cameras import render_probe
        from handson.evaluation.native import capture
    rendered = set()
    t0 = time.monotonic()
    k = -1
    for k in range(max_steps):
        if time.monotonic() - t0 > wall_limit:
            failure = 'wall_timeout'
            break
        try:
            act, phs = ctl.act(k)
            _, _, term, trunc, info = eef.step(act)
            sub = rec.pop()
        except Exception as exc:
            failure = f'error: {exc!r}'[:300]
            break
        snap = objs.refresh()
        cols['action'].append(act.astype(np.float32))
        cols['sub_target'].append(sub['physx_robot_joint_target'].astype(np.float32))
        cols['sub_q'].append(sub['physx_robot_joint_position'].astype(np.float32))
        cols['sub_qd'].append(sub['physx_robot_joint_velocity'].astype(np.float32))
        cols['q'].append(sub['physx_robot_joint_position'][-1].astype(np.float32))
        cols['qd'].append(sub['physx_robot_joint_velocity'][-1].astype(np.float32))
        cols['bodies'].append(np.asarray(snap['physx_task_rigid_body_state'], np.float32)[:, :7])
        if objs.arts:
            cols['arts'].append(np.asarray(snap['physx_task_articulation_root_state'], np.float32)[:, :7])
            d = objs.dof()
            cols['dof'].append(np.asarray(d, np.float32) if d is not None else np.zeros(1, np.float32))
        cols['tau'].append(ctl.tau)
        cols['phase_r'].append(PHASES.index(phs['right']) if phs.get('right') in PHASES else -1)
        cols['phase_l'].append(PHASES.index(phs['left']) if phs.get('left') in PHASES else -1)
        cols['palm_r'].append(palm_world(env, 'right').astype(np.float32))
        cols['palm_l'].append(palm_world(env, 'left').astype(np.float32))
        if png:
            ev = {'grasp_main': phs.get('right') == 'manip', 'mid_main': ctl.tau >= 0.5 * (ref.meta['right_phases']['move'] + ref.T),
                  'success_main': bool(info.get('succeed', False))}
            for name, hit in ev.items():
                if hit and name not in rendered:
                    rendered.add(name)
                    try:
                        render_probe(env, job, ep_dir, k + 1, seed, name.replace('_main', ''), capture)
                    except Exception as exc:
                        print('PNG error', repr(exc), flush=True)
        if info.get('succeed', False) and first_success is None:
            first_success = k + 1
            if p['stop_on_success']:
                break
        if info.get('failed', False) or trunc:
            failure = str(info.get('terminal_reason') or ('failed' if info.get('failed') else 'truncated'))
            break
    else:
        failure = failure or 'reference_end_no_success'
    rec.close()
    if png and job is not None and not (failure or '').startswith('error'):
        try:
            render_probe(env, job, ep_dir, k + 1, seed, 'end', capture)
        except Exception as exc:
            print('PNG error', repr(exc), flush=True)
    arr = {key: np.asarray(v) for key, v in cols.items() if len(v)}
    success = first_success is not None
    tool_track = None
    if 'tool' in spec['sides'].get('right', {}) and len(cols['tau']):
        name, kind = ref.meta['right_tool_name'], ref.meta['right_tool_kind']
        idx = (objs.bodies if kind == 'body' else objs.arts).index(name)
        live_tool = arr['bodies' if kind == 'body' else 'arts'][:, idx, :3]
        mv = ref.meta['right_phases']['move']
        tool_track = dict(lift_max_m=float(live_tool[:, 2].max() - live_tool[0, 2]),
                          author_lift_max_m=float(ref.a['right_tool'][:, 2].max() - ref.a['right_tool'][0, 2]),
                          moved_m=float(np.linalg.norm(live_tool[-1] - live_tool[0])), reached_manip=bool(ctl.tau >= mv))
    last_phase = ctl.phase.get('right', ctl.phase.get('left'))
    summary = dict(episode=ref.meta['episode'], seed=int(seed), construction_seed=ref.meta['construction_seed'],
                   success=success, first_success_step=first_success, steps=k + 1, author_frames=ref.T,
                   failure=None if success else failure, last_phase=last_phase, tau=ctl.tau, phase_events=ctl.events,
                   layout_err_m=layout_err, tool=tool_track,
                   retarget=ref.meta['retarget_check'] and {s: dict(tip_mm=v['held_tip_err_mm_mean'], pinch_mm=v['held_pinch_err_mm_mean'],
                                                                     dir_deg=v['held_dir_err_deg_mean'])
                                                             for s, v in ref.meta['retarget_check'].items()},
                   terminal_info={kk: vv for kk, vv in info.items() if isinstance(vv, (bool, int, float, str))})
    np.savez_compressed(ep_dir / 'rollout.npz', seed=seed, success=success,
                        first_success_step=-1 if first_success is None else first_success, s0=s0,
                        body_names=np.array(objs.bodies), art_names=np.array(objs.arts), phase_names=np.array(PHASES),
                        params=json.dumps(p), **arr)
    jdump(ep_dir / 'summary.json', summary)
    return summary


def load_params(path, hand):
    p = json.loads(json.dumps(DEFAULT))
    per_ep = {}
    if path:
        over = json.loads(Path(path).read_text())
        p.update(over.get('common', {}))
        p.update(over.get(hand, {}))
        per_ep = over.get('episodes', {})
        per_ep_h = over.get(f'episodes_{hand}', {})
        per_ep = {k: {**per_ep.get(k, {}), **per_ep_h.get(k, {})} for k in set(per_ep) | set(per_ep_h)}
    return p, per_ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tid', required=True, choices=list(TASKS))
    ap.add_argument('--hand', required=True, choices=['wuji2', 'sharpa'])
    ap.add_argument('--ref', required=True, type=Path, help='reference dir of this task/hand (reference.py build)')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--episodes', default=None, help='comma list, or [a:b] slice of the reference episodes.json')
    ap.add_argument('--construction-seed', type=int, default=None,
                    help='construct with this seed (default: the first selected episode); episodes with another '
                         'construction seed are run with it too and flagged')
    ap.add_argument('--params', default=None)
    ap.add_argument('--png', type=int, default=0)
    ap.add_argument('--build-dir', type=Path, default=None)
    ap.add_argument('--wall-limit', type=float, default=600.0)
    a = ap.parse_args()
    spec = TASKS[a.tid]
    rows = json.loads((a.ref / 'episodes.json').read_text())
    if a.episodes:
        if a.episodes.startswith('['):
            s, e = (int(x) if x else None for x in a.episodes.strip('[]').split(':'))
            rows = rows[s:e]
        else:
            want = set(a.episodes.split(','))
            rows = [r for r in rows if r['episode'] in want]
    cseed = a.construction_seed if a.construction_seed is not None else rows[0]['construction_seed']
    p, per_ep = load_params(a.params, a.hand)
    a.out.mkdir(parents=True, exist_ok=True)
    jdump(a.out / 'params.json', dict(params=p, episodes=per_ep, construction_seed=cseed, ref=str(a.ref)))
    ws = Path(os.environ.get('WORKSPACE', '/workspace'))
    bdir = a.build_dir or ws / '.cache' / 'crosshand_rt_build' / a.out.name   # fresh per run (trace files are exclusive)
    bdir.mkdir(parents=True, exist_ok=True)
    env, wrapped, contract = build_env(spec['task'], a.hand, bdir, cseed, cameras=a.png > 0)
    job = dict(task=spec['task'], paper_variant=None)
    ok = 0
    try:
        for i, row in enumerate(rows):
            t = time.monotonic()
            pe = dict(p)
            pe.update(per_ep.get(row['episode'], {}))
            try:
                ref = Reference(a.ref, row['episode'])
                r = run_episode(env, wrapped, contract, spec['task'], spec, ref, pe, a.out / f"{row['episode']}_s{row['reset_seed']}",
                                png=i < a.png, job=job, wall_limit=a.wall_limit)
                r['construction_seed_used'] = cseed
            except Exception as exc:
                r = dict(episode=row['episode'], seed=row['reset_seed'], success=False, failure=f'error: {exc!r}'[:300],
                         traceback=traceback.format_exc())
            r['wall_s'] = round(time.monotonic() - t, 1)
            ok += bool(r.get('success'))
            with open(a.out / 'results.jsonl', 'a') as fh:
                fh.write(json.dumps({kk: vv for kk, vv in r.items() if kk not in ('traceback',)}, default=str) + '\n')
            print('RT EP', i, json.dumps({kk: r.get(kk) for kk in ('episode', 'seed', 'success', 'first_success_step', 'failure',
                  'last_phase', 'tau', 'author_frames', 'layout_err_m', 'tool', 'wall_s')}, default=str), flush=True)
            if 'traceback' in r:
                print(r['traceback'], flush=True)
        print(f'RT DONE {a.tid} {a.hand} {ok}/{len(rows)}', flush=True)
    finally:
        wrapped.close()
        if a.build_dir is None:
            import shutil
            shutil.rmtree(bdir, ignore_errors=True)


if __name__ == '__main__':
    main()
