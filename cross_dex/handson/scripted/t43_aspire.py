"""ASPIRE-style closed-loop program for HandsOn t43_squeeze_scissors (PhysX), built from cross_dex.handson/skills.

Reference = one Wuji1 author episode (own layout, or the nearest other author episode for new layouts):
  rt_ref/<hand>/<ep>.npz (cross_dex/handson/retarget_skill/reference.py): author right palm per frame, retargeted hand20 q2(t)
  (target hand), scissors root per frame; X = Wuji1 palm -> target palm offset.
  author_t43_refs.json (t43_refs.py): reset/construction seed, t0 scissors pose + table height, author arm joints,
  hinge, lift frame.

Modes
  diag     replay the author palm path (world, @X) frame by frame on our hand, fingers 'open' (q2[0]) or 'author' (q2(t));
           records palm / arm-joint / scissors-pose differences to the author and the native cut count.
  program  (see Program) same code for every hand, per-hand differences only in params.
Usage: run.sh t43_aspire.py --hand wuji2 --out <dir> --episodes e012201,.. --refs author_t43_refs.json --rtref <dir>/{hand}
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
import t43_guard  # noqa: E402
from common import jdump, SubstepRecorder, pose_T  # noqa: E402
import t43_skill as T43  # noqa: E402
import t43_post as T43P  # noqa: E402
from cross_dex.handson.skills.core import Runner, Obs, Result, T_pose, pose_err  # noqa: E402
from cross_dex.handson.skills import manip as S  # noqa: E402
from cross_dex.handson.skills import articulated as A  # noqa: E402

VERSION = 'v12'
DEFAULT = dict(
    plan_file=None, chain_file=None, paired_cut_max=150, mode='diag', ref_source='self', cond='author', rise_m=0.005, lead=1, max_lin_step=0.05, max_rot_step_deg=20.0, hold_tail=60,
    target_steps=260,
    # program
    feedback=True, slow_app=1.5, slow_grasp=2.0, slow_lift=2.0, pre_m=0.03, lift_extra=5, lift_dz=0.02, lift_hold=5,
    lift_ok_m=0.035, grasp_mode='place', far_m=0.06, pre_open=0.5, clear_m=0.04, place_timeout=150, close_steps=25,
    grasp_off=[0.0, 0.0, 0.0], insert_file=None, retarget_file=None, insert_ep=None, deep_ep=None, deep_file=None, sink_steps=40, sink_live=True, sink_feedback=False, sink_lin=0.004, sink_pinch=0.3, secure_h=0.55, secure_contacts=True, secure_thumb=1.0, jpath_file=None, jpath_slow=3.0, jpath_place='clear', post='sink_cycle', fcut_file=None, servo_file=None, raise_frac=1.0, raise_lin=0.006,
    raise_rot_deg=4.0, raise_stall=15, raise_timeout=200, servo_rate=0.01, servo_s_min=-0.5, servo_s_max=1.0, servo_thumb=0.0,
    servo_hold=4, secure_mode='pinch', secure_press_m=0.0, hook_delta=[0.0, 0.0, 0.4, 0.4, 0.0, 0.0, 0.4, 0.4] + [0.0] * 12, lift_resync=6, insert_press_m=0.0, insert_step=0.001, tip_in_z=-0.002, secure_extra=0.0, secure_cap=1.0, secure_settle=0, lift_m=0.08, lift_steps=40, grip_ramp=0.0, grip_delta=[0.0] * 20, secure_rate=0.03, secure_max=1.0, secure_timeout=40, dq_max=0.03,
    secure_roll_max=0.0, secure_roll_rate=1.0, secure_roll_z=-0.005, secure_roll_wait=15,
    secure_tip_zmax=None, secure_zmax_step=0.0005, secure_zmax_cap=0.008, secure_tip_z=-0.006, secure_tip_x=[0.006, -0.008], secure_tip_steps=20, secure_tip_over=0.010, secure_tip_over_rate=0.0005, secure_tip_hold_z=True, secure_tip_over_min=0.003,
    open_thr=0.56, close_thr=0.17, cut_hold=2, cut_rate=0.03, cut_max_extra=1.0, dq_max_cut=0.05, cut_timeout=400,
    close_delta=[0.0] * 20, open_delta=[0.0] * 20, cut_keep_open=0.0, cut_keep_close=1.0, drop_m=0.015,
)
# hand20 order per finger (thumb..little): mcp flex, mcp abd, pip, dip


def T7(p):
    return pose_T(np.asarray(p, np.float64))


class T43Runner(Runner):
    """Observation with the scissors root F (fixed half), moving half, hinge, cut count and predicate contacts."""

    def obs(self, step):
        poses, h = T43.scissors(self.env)
        palm, tips = {}, {}
        for side in ('right', 'left'):
            robot = self.env._robots[side]
            b = np.asarray(robot.data.body_state_w.detach().cpu().numpy())[0, :, :7].copy()
            if getattr(self.env, '_isaaclab_uses_xyzw', False):
                b[:, 3:] = b[:, [6, 3, 4, 5]]
            names = list(robot.body_names)
            palm[side] = pose_T(b[names.index(f'{side}_palm_link')])
            if side == 'right':     # lowest right-hand body origin (diagnostic: what rests on the table)
                hi = [i for i, n in enumerate(names) if n.startswith('right_') and ('finger' in n or 'palm' in n)]
                j = hi[int(np.argmin(b[hi, 2]))]
                self._low = (float(b[j, 2]), names[j])
            tl = self.cfg.get('_tip_local') if side == 'right' else None
            if tl is not None:      # distal fingertip points (link4 frame offsets from the hand model)
                tips[side] = np.array([pose_T(b[names.index(n)])[:3, :3] @ np.asarray(tl[i]) + b[names.index(n), :3]
                                       for i, n in enumerate(self.tips[side])])
            else:
                tips[side] = np.array([b[names.index(n), :3] for n in self.tips[side]])
        m = dict(getattr(self.env, '_d_last_metrics', None) or {})
        objs = {'F': T7(poses[T43.ROOT])}
        if T43.MOVING in poses:
            objs['moving'] = T7(poses[T43.MOVING])
        force = {'right': float(m.get('fixed_handle_contact_force', 0.0)) + float(m.get('moving_handle_contact_force', 0.0)),
                 'left': 0.0}
        o = Obs(step, objs, palm, tips, force, {})
        o.m, o.h = m, h
        o.cuts, o.phase = int(self.env._d05_cut_count), int(self.env._d05_phase)
        o.link = self.link_forces()
        o.low = getattr(self, '_low', (np.nan, ''))
        return o

    def link_forces(self):
        """Per right-hand link contact force (N) on the fixed and the moving scissors half (privileged, read-only: the
        task's own PhysX contact views, one filter per hand link). Returns (n_links, 2) or None."""
        views = getattr(self.env, '_d_hand_contact_views', {}) or {}
        out = []
        for name in (T43.FIXED, T43.MOVING):     # the task's contact targets (fixed / moving half bodies)
            v = views.get(('right', name))
            if v is None:
                return None
            try:
                mtx = v.get_contact_force_matrix(self.env._sim_dt)
                mtx = np.asarray(mtx.detach().cpu().numpy() if hasattr(mtx, 'detach') else mtx, float)
                out.append(np.linalg.norm(mtx.reshape(-1, mtx.shape[-2], 3), axis=-1).sum(0))
            except Exception:
                return None
        return np.stack(out, 1)


def nearest_episode(refs, ep, avail):
    """Nearest other author episode by scissors start pose (x, y in 8 / 4 cm units, yaw in 25 deg units)."""
    def f(e):
        r = refs[e]
        return np.array([r['xy'][0] / 0.08, r['xy'][1] / 0.04, r['yaw_deg'] / 25.0])
    return min((e for e in avail if e != ep and e in refs), key=lambda e: float(np.linalg.norm(f(e) - f(ep))))


def load_ref(rtref, hand, ep, refs):
    d = Path(rtref.format(hand=hand))
    z = np.load(d / f'{ep}.npz')
    meta = json.loads((d / f'{ep}.json').read_text())
    r = dict(refs[ep])
    r.update(palm=z['right_palm'], q2=z['right_q2'], tool=z['right_tool'], X=np.asarray(meta['X']['right'], float),
             phases=meta.get('right_phases', {}))
    return r


def diag_program(p, ref, ourF0):
    """Author palm path on our hand (@X). cond = '+'-joined options:
      open | author   fingers q2[0] for all frames, or the retargeted author fingers q2(t)
      slowN           N control steps per author frame (palm and fingers interpolated)
      fb              closed-loop palm correction (Runner feedback: goal * meas^-1 * cmd)
      live            path re-anchored to the LIVE scissors frame (author palm-in-scissors(t) on our scissors) until
                      the author scissors start to rise, then the world path moved with the scissors pose at that frame,
                      default: world path moved by our t0 scissors pose relative to the author's (identity, own layout)"""
    opts = p['cond'].split('+')
    slow = next((int(o[4:]) for o in opts if o.startswith('slow')), 1)
    fb, live, author = 'fb' in opts, 'live' in opts, 'author' in opts
    M = ourF0 @ np.linalg.inv(T7(ref['tool'][0]))
    X = ref['X']
    n = len(ref['palm'])
    PW = [M @ T7(ref['palm'][j]) @ X for j in range(n)]
    PF = [np.linalg.inv(T7(ref['tool'][j])) @ T7(ref['palm'][j]) @ X for j in range(n)]
    Q = np.asarray(ref['q2'], float)
    # live anchor until the author scissors start to rise (z0 + rise_m), then frozen (else lifting runs away)
    sz = np.asarray(ref['scissors'], float)[:, 2]
    g = int(np.argmax(sz > sz[0] + p['rise_m'])) if (sz > sz[0] + p['rise_m']).any() else n
    Fg = [M]

    def interp(A, B, w):
        out = np.eye(4); out[:3, 3] = (1 - w) * A[:3, 3] + w * B[:3, 3]
        ra, rb = R.from_matrix(A[:3, :3]), R.from_matrix(B[:3, :3])
        out[:3, :3] = (R.from_rotvec(w * (rb * ra.inv()).as_rotvec()) * ra).as_matrix()
        return out

    def prog(arm):
        obs = yield S.cmd(PW[0], Q[0] if author else Q[0])
        for k in range((n - 1) * slow + p['hold_tail']):
            u = min(k / slow + p['lead'], n - 1)
            j0 = int(math.floor(u)); j1 = min(j0 + 1, n - 1); w = u - j0
            if live and j0 < g:          # live scissors anchor only until the author grasp frame, then frozen
                G = obs.objects['F'] @ interp(PF[j0], PF[j1], w)
                Fg[0] = obs.objects['F'] @ np.linalg.inv(T7(ref['tool'][j0]))
            elif live:
                G = Fg[0] @ interp(T7(ref['palm'][j0]) @ X, T7(ref['palm'][j1]) @ X, w)
            else:
                G = interp(PW[j0], PW[j1], w)
            h = ((1 - w) * Q[j0] + w * Q[j1]) if author else Q[0]
            obs = yield S.cmd(G, h, p['max_lin_step'], math.radians(p['max_rot_step_deg']), fb)
        return Result(True, 'path_end')
    return prog



def offset_T(v):
    m = np.eye(4); m[:3, 3] = v
    return m


def interp_T(A, B, w):
    out = np.eye(4); out[:3, 3] = (1 - w) * A[:3, 3] + w * B[:3, 3]
    ra, rb = R.from_matrix(A[:3, :3]), R.from_matrix(B[:3, :3])
    out[:3, :3] = (R.from_rotvec(w * (rb * ra.inv()).as_rotvec()) * ra).as_matrix()
    return out


class Program:
    """t43 program (right arm), same code for every hand; hand differences only in params.
      approach  author palm path in the LIVE scissors frame (author palm-in-scissors(t) @ X), author fingers q2(t),
                frames 0 .. pre (last frame > pre_m from the author's pre-lift grasp pose), slow_app steps per frame
      grasp     same, frames pre .. rise (author scissors start to rise), slow_grasp steps per frame (contact: slow),
                fingers + ramped grip delta
      secure    hold the grasp pose, squeeze (grip delta grows) until both handles are touched (privileged contacts)
      lift      author palm path rise .. lift + lift_extra frames, world-frozen anchor, + lift_dz; postcondition lifted
      cut       cycle the hinge (privileged) between the author's open / closed finger shapes of its cut window, extra
                close / open deltas grow while the hinge lags; palm held; until 3 native cuts
    Failure modes: approach / grasp: no_contact; secure: timeout; lift: no_lift / slip; cut: dropped / timeout."""

    def __init__(self, p, ref, runner):
        self.p, self.ref, self.runner = p, ref, runner
        self.stage, self.log, self.step = 'start', [], 0
        n = len(ref['palm'])
        X = ref['X']
        self.n = n
        self.PF = [np.linalg.inv(T7(ref['tool'][j])) @ T7(ref['palm'][j]) @ X for j in range(n)]
        self.PW = [T7(ref['palm'][j]) @ X for j in range(n)]
        self.Q = np.asarray(ref['q2'], float)
        sz = np.asarray(ref['tool'], float)[:, 2]
        up = sz > sz[0] + p['rise_m']
        self.rise = int(np.argmax(up)) if up.any() else int(ref['lift'] or n - 1)
        d = [np.linalg.norm(self.PF[t][:3, 3] - self.PF[self.rise][:3, 3]) for t in range(self.rise + 1)]
        self.pre = max([t for t in range(self.rise) if d[t] > p['pre_m']] or [0])
        self.L = min(int(ref['lift'] or self.rise) + p['lift_extra'], n - 1)
        h = np.asarray(ref['hinge'], float)
        cyc = ref.get('cycles') or []
        c0, c1 = (cyc[0][0], cyc[-1][1]) if cyc else (self.L, n - 1)
        w = np.arange(c0, min(c1 + 1, n))
        self.q_open = self.Q[w[int(np.argmax(h[w]))]] if len(w) else self.Q[-1]
        self.q_close = self.Q[w[int(np.argmin(h[w]))]] if len(w) else self.Q[-1]
        self.grip = np.asarray(p['grip_delta'], float)
        def ins_of(d):
            return dict(G=np.asarray(d['G_insert'], float), q_insert=np.asarray(d['q_insert'], float),
                        q_pinch=np.asarray(d['q_pinch'], float), q_open=np.asarray(d['q_open'], float))
        self.ins = ins_of(p['_ins']) if p.get('_ins') else None
        self.deep = ins_of(p['_deep']) if p.get('_deep') else None
        self.note(f'ref pre={self.pre} rise={self.rise} L={self.L} cut={c0}-{c1}')

    def note(self, msg):
        self.log.append((self.step, msg))

    def enter(self, st):
        self.stage = st
        self.note(st)

    def qf(self, u):
        j0 = int(math.floor(u)); j1 = min(j0 + 1, self.n - 1); w = u - j0
        return (1 - w) * self.Q[j0] + w * self.Q[j1]

    def live_pose(self, obs, u):
        j0 = int(math.floor(u)); j1 = min(j0 + 1, self.n - 1)
        return obs.objects['F'] @ interp_T(self.PF[j0], self.PF[j1], u - j0)

    @staticmethod
    def tip_z(obs, i):
        """Fingertip i (0 thumb, 1 index) height in the scissors frame F (m)."""
        Fi = np.linalg.inv(obs.objects['F'])
        return float((Fi[:3, :3] @ obs.tips['right'][i] + Fi[:3, 3])[2])

    def insert_program(self, arm, lin, rot):
        """Author-style ring grasp from the per-hand insertion geometry (t43_insert.py: palm in F, thumb tip into the
        fixed ring, index tip into the moving ring; q_pinch draws them together = closes the scissors, q_open pushes
        the moving ring open). The author approach path (this layout's / nearest episode) is followed while the palm
        is far from the insertion pose, so the arm stays on the author's joint branch."""
        p, ins = self.p, self.ins
        G = ins['G'] @ offset_T(p['grasp_off'])
        far = [np.linalg.norm(self.PF[t][:3, 3] - G[:3, 3]) for t in range(self.rise + 1)]
        u_far = next((t for t in range(self.rise + 1) if far[t] < p['far_m']), 0)
        self.enter('approach')
        jp = json.loads(Path(p['jpath_file']).read_text()) if p['jpath_file'] else {}
        if p['_ep'] in jp:      # layouts listed in the file only (others: the author approach path)
            # joint-space approach (t43_reach.py --paths): palm waypoints (in F) of the straight joint line from the home arm
            # pose to the IK solution of the pre-insert pose, so the arm controller stays on a branch with joint margin
            W = [np.asarray(w, float) for w in jp[p['_ep']]['way']]
            nW = len(W)
            r = yield from A.follow_demo(arm, nW, lambda o, u: o.objects['F'] @ interp_T(W[int(u)], W[min(int(u) + 1, nW - 1)], u - int(u)),
                                         lambda o, u: self.Q[0] + min(1.0, u / (nW - 1)) * (ins['q_insert'] - self.Q[0]),
                                         slow=p['jpath_slow'], lead=1.0, feedback=p['feedback'], lin=lin, rot=rot)
        else:
            r = yield from A.follow_demo(arm, self.n, self.live_pose, lambda o, u: (1 - min(1.0, u / max(u_far, 1))) * self.Q[0]
                                         + min(1.0, u / max(u_far, 1)) * ins['q_insert'], slow=p['slow_app'], lead=p['lead'],
                                         feedback=p['feedback'], lin=lin, rot=rot, u_end=u_far)
        self.enter('place')
        if p['_ep'] in jp and p['jpath_place'] == 'direct':     # the joint path already ends at the insertion pose
            # settle on the insertion pose without the closed-loop palm correction (it runs away when the tips touch)
            r = yield from S.move_palm(arm, lambda o: o.objects['F'] @ G, ins['q_insert'], 0.008, 8.0, p['place_timeout'] // 2,
                                       feedback=False, lin=0.004)
        else:
            r = yield from S.approach_pregrasp(arm, 'F', G, ins['q_insert'], clear_m=p['clear_m'], timeout=p['place_timeout'])
        self.note(f'place ok={r.ok} {r.cause} err={r.data.get("err")}')    # blocked a few mm short: go on (squeeze)
        if p['insert_press_m'] > 0:
            # privileged check that thumb and index tips are through the rings (tip z in F below tip_in_z); else press the
            # palm further along -z of F (scissors normal) in 1 mm steps
            self.enter('insert')
            r = yield from A.press_until(arm, lambda o: o.objects['F'] @ G, lambda o: -o.objects['F'][:3, 2], ins['q_insert'],
                                         lambda o: max(self.tip_z(o, 0), self.tip_z(o, 1)) < p['tip_in_z'],
                                         step=p['insert_step'], max_m=p['insert_press_m'], feedback=p['feedback'])
            off = r.data.get('offset', 0.0)
            G = offset_T([0.0, 0.0, -off]) @ G                 # keep the pressed depth (G is palm-in-F)
            obs = yield S.cmd(arm.cmd, arm.hand)
            Fi = np.linalg.inv(obs.objects['F'])
            tp = [(Fi[:3, :3] @ obs.tips['right'][i] + Fi[:3, 3]) * 1000 for i in (0, 1)]
            self.note(f'insert ok={r.ok} {r.cause} off={off:.3f} thumb={np.round(tp[0]).tolist()} index={np.round(tp[1]).tolist()} h={obs.h:.2f}')
        self.enter('secure')
        # pinch: thumb / index drawn together (closes the scissors); hook: thumb and index distal joints curl under the
        # ring bars (author lifts with the rings hanging on the fingers, hinge still open)
        sd = (ins['q_pinch'] - ins['q_insert']) if p['secure_mode'] == 'pinch' else np.asarray(p['hook_delta'], float)
        sd = sd.copy(); sd[:4] *= p['secure_thumb']      # thumb kept at its insert shape (its closing path lifts the tip out of the ring)
        Gs = offset_T([0.0, 0.0, -p['secure_press_m']]) @ G      # press the palm toward the table while closing (tips stay in rings)
        zs = dict(extra=0.0, roll=0.0)

        def rolled(o, goal, r0=0.0):
            # palm rolled about the index tip (it stands on the table through its ring) so that the thumb tip goes down while it
            # is above secure_roll_z in F: the closing thumb rises over its bar and a press of the palm is blocked by the index
            if not p['secure_roll_max']:
                return goal
            if self.tip_z(o, 0) > p['secure_roll_z']:
                zs['roll'] = min(p['secure_roll_max'], zs['roll'] + p['secure_roll_rate'])
            pi, d = np.asarray(o.tips['right'][1], float), np.asarray(o.tips['right'][0], float) - np.asarray(o.tips['right'][1], float)
            n = np.cross(d, [0.0, 0.0, -1.0]); n = n / max(np.linalg.norm(n), 1e-6)     # + turn about n moves the thumb tip down
            W = np.eye(4); W[:3, :3] = R.from_rotvec(np.radians(zs['roll'] - r0) * n).as_matrix(); W[:3, 3] = pi - W[:3, :3] @ pi
            return W @ goal

        def secure_goal(o):
            # thumb tip not above secure_tip_zmax (ring plane = 0, in F): while it is, the palm goes down a little more per
            # step (a thumb that rides up over the bar loses the ring when the hand lifts)
            if p['secure_tip_zmax'] is not None:
                Fi_ = np.linalg.inv(o.objects['F'])
                z = float((Fi_[:3, :3] @ o.tips['right'][0] + Fi_[:3, 3])[2])
                if z > p['secure_tip_zmax']:
                    zs['extra'] = min(p['secure_zmax_cap'], zs['extra'] + p['secure_zmax_step'])
            return rolled(o, o.objects['F'] @ offset_T([0.0, 0.0, -zs['extra']]) @ Gs)
        held = lambda o: (not p['secure_contacts'] or (bool(o.m.get('fixed_handle_contact'))
                          and bool(o.m.get('moving_handle_contact')))) and o.h <= p['secure_h']
        if p['secure_mode'] == 'tips':
            # thumb / index tips drawn together along straight lines in F at a fixed depth (hand IK per step): the joint
            # blend's tip path arcs upward and the tips ride over the bars (census of failed lifts: tips end 5-7 cm above)
            from cross_dex.handson.skills.hand_ik import HandChain
            chain = HandChain(p['chain_file'].format(hand=p['hand']))
            zt = p['secure_tip_z']
            ends = {0: [p['secure_tip_x'][0], -0.054, zt], 1: [p['secure_tip_x'][1], -0.054, zt]}
            r = yield from A.tip_pinch(arm, lambda o: o.objects['F'] @ Gs, lambda o: o.objects['F'], chain, ends, held,
                                       steps=p['secure_tip_steps'], over_rate=p['secure_tip_over_rate'], over_max=p['secure_tip_over'],
                                       timeout=p['secure_timeout'], dq_max=p['dq_max'], feedback=p['feedback'],
                                       z_fn=(lambda o, k: zt) if p['secure_tip_hold_z'] else None, over_min=p['secure_tip_over_min'])
            hand = np.asarray(r.data['hand'], float)
            self.note(f'secure(tips) ok={r.ok} over={r.data.get("over"):.4f} steps={r.data.get("steps")}')
        else:
            r = yield from A.squeeze_until(arm, secure_goal, ins['q_insert'], sd, held,
                                           rate=p['secure_rate'], max_gain=p['secure_max'],
                                           timeout=p['secure_timeout'], dq_max=p['dq_max'], feedback=p['feedback'])
            g = min(r.data.get('gain', 0.0) + p['secure_extra'], p['secure_cap'])
            self.note(f'secure ok={r.ok} gain={r.data.get("gain"):.2f} -> {g:.2f}' + (f' zpress={zs["extra"] * 1000:.1f}mm' if zs['extra'] else ''))
            hand = ins['q_insert'] + g * sd
        if p['secure_roll_max']:
            r0, C0 = zs['roll'], arm.cmd.copy()
            obs = yield S.cmd(C0, A.rate_limit(arm.hand, hand, p['dq_max']))
            for k in range(p['secure_settle'] + p['secure_roll_wait']):      # as below, the palm keeps rolling; waits for the thumb
                if k >= p['secure_settle'] and self.tip_z(obs, 0) < p['secure_roll_z'] + 0.002:
                    break
                obs = yield S.cmd(rolled(obs, C0, r0), A.rate_limit(arm.hand, hand, p['dq_max']))
            self.note(f'secure roll={zs["roll"]:.0f}deg thumb z={self.tip_z(obs, 0) * 1000:.0f}mm')
        else:
            for _ in range(p['secure_settle']):            # tighten further (pinch force = drive error), palm held
                obs = yield S.cmd(arm.cmd, A.rate_limit(arm.hand, hand, p['dq_max']))
        self.enter('lift')
        for _ in range(p['lift_resync']):       # command back to the measured palm (a blocked press left it below)
            obs = yield S.cmd(obs.palm[arm.side], hand)
        r = yield from S.lift_with_slip_check(arm, 'F', hand, dz=p['lift_m'], steps=p['lift_steps'], follow=0.5, force_min=0.1)
        obs = yield S.cmd(arm.cmd, hand)
        z0 = float(self.F0[2, 3])
        up = float(obs.objects['F'][2, 3] - z0)          # rise from the table (the squeeze may already have lifted it)
        self.note(f'lift ok={r.ok} rise={r.data.get("rise"):.3f} up={up:.3f} f={r.data.get("force"):.2f}')
        if up < p['lift_ok_m']:
            return Result(False, 'no_lift' if up < 0.01 else 'slip', dict(up=up))
        z0 = float(self.F0[2, 3])
        if p['post'] == 'raise_servo':
            return (yield from self.raise_servo(arm, hand, z0))
        if self.deep is not None:
            # deeper ring insertion once the scissors hang in the hand (on the table the deep pose is below the table top):
            # palm and fingers move to the deep insertion pose in the LIVE scissors frame, pinch kept
            self.enter('sink')
            d = self.deep
            obs = yield S.cmd(arm.cmd, hand)
            Fh = obs.objects['F'].copy()
            P0 = np.linalg.inv(Fh) @ obs.palm[arm.side]
            h0 = hand.copy()
            for k in range(p['sink_steps']):
                w = (k + 1) / p['sink_steps']
                Gk = interp_T(P0, d['G'], w)
                obs = yield S.cmd(obs.objects['F'] @ Gk if p['sink_live'] else Fh @ Gk,
                                  (1 - w) * h0 + w * (d['q_insert'] + p['sink_pinch'] * (d['q_pinch'] - d['q_insert'])),
                                  p['sink_lin'], None, p['sink_feedback'])
            for _ in range(5):
                obs = yield S.cmd(arm.cmd, arm.hand)
            ins = d
            hand = np.asarray(arm.hand, float)
            self.note(f'sink rise={obs.objects["F"][2, 3] - z0:.3f} h={obs.h:.2f}')
            if obs.objects['F'][2, 3] - z0 < p['drop_m']:
                return Result(False, 'dropped')
        self.enter('cut')
        hold = arm.cmd.copy()
        r = yield from A.cycle_dof(arm, lambda o: hold, ins['q_open'], hand, lambda o: o.h, p['open_thr'], p['close_thr'],
                                   lambda o: o.cuts, 3, extra_close=ins['q_pinch'] - hand + np.asarray(p['close_delta']),
                                   extra_open=np.asarray(p['open_delta']), rate=p['cut_rate'], max_extra=p['cut_max_extra'],
                                   hold=p['cut_hold'], dq_max=p['dq_max_cut'], timeout=p['cut_timeout'],
                                   guard_fn=lambda o: 'dropped' if o.objects['F'][2, 3] - z0 < p['drop_m'] else '')
        self.note(f'cut {r.ok} {r.cause} half={r.data.get("half")}')
        return r

    def raise_servo(self, arm, hand, z0):
        return (yield from T43P.raise_servo(arm, self.p, self.F0, hand, z0, self.enter, self.note))

    def right(self):
        p = self.p
        arm = self.runner.arms['right']
        lin, rot = p['max_lin_step'], math.radians(p['max_rot_step_deg'])
        if p['grasp_mode'] == 'insert':
            return (yield from self.insert_program(arm, lin, rot))
        if p['grasp_mode'] == 'path':
            self.enter('approach')
            r = yield from A.follow_demo(arm, self.n, self.live_pose, lambda o, u: self.qf(u), slow=p['slow_app'], lead=p['lead'],
                                         feedback=p['feedback'], lin=lin, rot=rot, u_end=self.pre)
            self.enter('grasp')
            span = max(self.rise - self.pre, 1)
            r = yield from A.follow_demo(arm, self.n, self.live_pose,
                                         lambda o, u: self.qf(u) + p['grip_ramp'] * min(1.0, (u - self.pre) / span) * self.grip,
                                         slow=p['slow_grasp'], lead=p['lead'], feedback=p['feedback'], lin=lin, rot=rot,
                                         u0=self.pre, u_end=self.rise)
        else:
            # 'place': author approach path only while the palm is far (> far_m) from the author's grasp pose
            # (frame rise), then above the grasp pose (+clear_m world z) -> descend -> close (author grasp, own frame)
            far = [np.linalg.norm(self.PF[t][:3, 3] - self.PF[self.rise][:3, 3]) for t in range(self.rise + 1)]
            u_far = next((t for t in range(self.rise + 1) if far[t] < p['far_m']), 0)
            self.enter('approach')
            q_pre = (1 - p['pre_open']) * self.Q[self.rise] + p['pre_open'] * self.Q[0]
            r = yield from A.follow_demo(arm, self.n, self.live_pose, lambda o, u: self.qf(u) * (1 - p['pre_open']) + p['pre_open'] * self.Q[0],
                                         slow=p['slow_app'], lead=p['lead'], feedback=p['feedback'], lin=lin, rot=rot, u_end=u_far)
            G = self.PF[self.rise] @ offset_T(p['grasp_off'])
            self.enter('place')
            r = yield from S.approach_pregrasp(arm, 'F', G, q_pre, clear_m=p['clear_m'], timeout=p['place_timeout'])
            self.note(f'place ok={r.ok} {r.cause} err={r.data.get("err")}')
            self.enter('grasp')
            obs = yield S.cmd(arm.cmd, q_pre)
            r = yield from S.close_grasp(arm, obs.objects['F'] @ G, q_pre, self.Q[self.rise], steps=p['close_steps'], settle=3,
                                         force_min=0.0)
        self.enter('secure')
        base = self.qf(self.rise) + p['grip_ramp'] * self.grip
        r = yield from A.squeeze_until(arm, lambda o: self.live_pose(o, self.rise), base, self.grip,
                                       lambda o: bool(o.m.get('fixed_handle_contact')) and bool(o.m.get('moving_handle_contact')),
                                       rate=p['secure_rate'], max_gain=p['secure_max'], timeout=p['secure_timeout'],
                                       dq_max=p['dq_max'], feedback=p['feedback'])
        self.note(f'secure ok={r.ok} gain={r.data.get("gain"):.2f}')
        hand = np.asarray(r.data['hand'], float)
        obs = yield S.cmd(arm.cmd, hand)
        Fl = obs.objects['F'] @ np.linalg.inv(T7(self.ref['tool'][self.rise]))
        z0 = float(self.F0[2, 3])
        extra = hand - self.qf(self.rise)

        def lift_pose(o, u):
            j0 = int(math.floor(u)); j1 = min(j0 + 1, self.n - 1)
            G = Fl @ interp_T(self.PW[j0], self.PW[j1], u - j0)
            G = G.copy(); G[2, 3] += p['lift_dz'] * min(1.0, (u - self.rise) / max(self.L - self.rise, 1))
            return G
        self.enter('lift')
        r = yield from A.follow_demo(arm, self.n, lift_pose, lambda o, u: self.qf(u) + extra, slow=p['slow_lift'],
                                     lead=p['lead'], feedback=p['feedback'], lin=lin, rot=rot, u0=self.rise, u_end=self.L)
        for _ in range(p['lift_hold']):
            obs = yield S.cmd(arm.cmd, arm.hand)
        rise = float(obs.objects['F'][2, 3] - z0)
        self.note(f'lift rise={rise:.3f} fc={obs.m.get("fixed_handle_contact")} mc={obs.m.get("moving_handle_contact")}')
        if rise < p['lift_ok_m']:
            return Result(False, 'no_lift' if rise < 0.01 else 'slip', dict(rise=rise))
        self.enter('cut')
        hold = arm.cmd.copy()
        so = self.q_open + extra * p['cut_keep_open']
        sc = self.q_close + extra * p['cut_keep_close']
        r = yield from A.cycle_dof(arm, lambda o: hold, so, sc, lambda o: o.h, p['open_thr'], p['close_thr'],
                                   lambda o: o.cuts, 3, extra_close=p['close_delta'], extra_open=p['open_delta'],
                                   rate=p['cut_rate'], max_extra=p['cut_max_extra'], hold=p['cut_hold'], dq_max=p['dq_max_cut'],
                                   timeout=p['cut_timeout'],
                                   guard_fn=lambda o: 'dropped' if o.objects['F'][2, 3] - z0 < p['drop_m'] else '')
        self.note(f'cut {r.ok} {r.cause} half={r.data.get("half")}')
        return r


class PairedProgram:
    """Paired-demo skill (t43_pskill.Skill43 with the layout's plan from t43_paired.py) behind the runner's interface."""

    def __init__(self, p, runner, obs, s0):
        import t43_pskill as K
        self.p, self.runner, self.log, self.stage, self.step, self.F0 = p, runner, [], 'start', 0, obs.objects['F'].copy()
        plan = json.loads(Path(p['plan_file'].format(hand=p['hand'], ep=p['_ep'])).read_text())
        self.sk = K.Skill43(plan, p['chain_file'].format(hand=p['hand']), dict(self.st(obs), hand=np.asarray(s0[6:26], float)))
        self.n_cut, self.log = 0, [(0, f'plan J={plan.get("J")} ok_hyps={plan.get("ok_hyps")} N={self.sk.N}')]
        runner.done, runner.last = {'right': None}, {}

    @staticmethod
    def st(obs):
        P = obs.palm['right']
        return dict(obj=T_pose(obs.objects['F']), palm=np.r_[P[:3, 3], R.from_matrix(P[:3, :3]).as_rotvec()], h=obs.h, cuts=obs.cuts, phase=obs.phase)

    def action(self, obs, s0):
        c, n = self.sk.act(self.st(obs))
        if n != self.stage:
            self.stage = n; self.log.append((self.step, f'{n} h={obs.h:.2f} dz={obs.objects["F"][2, 3] - self.F0[2, 3]:.3f}'))
        G = np.eye(4); G[:3, 3] = c[:3]; G[:3, :3] = R.from_rotvec(c[3:6]).as_matrix()
        self.runner.last = {'right': dict(goal=G, hand=c[6:26])}
        a = np.asarray(s0, float).copy(); a[:26] = c
        return a

    def advance(self, obs):
        dz = obs.objects['F'][2, 3] - self.F0[2, 3]
        if self.stage == 'cut':
            self.n_cut += 1
            if dz < 0.012 or self.n_cut > self.p.get('paired_cut_max', 150):
                self.runner.done['right'] = Result(False, 'dropped' if dz < 0.012 else 'timeout')


def run_episode(env, wrapped, contract, p, ref, ep_dir, max_steps):
    from handson.eef52 import EEF52Control, live_state
    ep_dir.mkdir(parents=True, exist_ok=True)
    T43.reset_episode(env, wrapped, contract, ref['reset_seed'], ep_dir)
    s0 = np.asarray(live_state(env)[0], dtype=np.float64)
    runner = T43Runner(env, (), p)
    obs = runner.obs(0)
    F0 = obs.objects['F'].copy()
    program = paired = None
    if p['mode'] == 'paired':
        program = paired = PairedProgram(p, runner, obs, s0)
    elif p['mode'] == 'program':
        program = Program(p, ref, runner)
        program.F0 = F0
        runner.start({'right': program.right()}, obs)
    else:
        prog = diag_program(p, ref, F0)
        runner.start({'right': prog(runner.arms['right'])}, obs)
    failure = None
    ctl = EEF52Control(env)
    rec = SubstepRecorder(env)
    cols = {k: [] for k in ('F', 'h', 'palm', 'goal', 'q', 'cuts', 'lifted', 'fc', 'mc', 'tipsF', 'linkF', 'low_z', 'low_body', 'hand')}
    png_steps = set(p.get('png_steps') or [])
    first_success, k = None, -1
    raw = None
    if p.get('record_raw'):
        from t43_raw import RawRecorder
        raw = RawRecorder(env)
    free = None
    if p.get('free_fingers'):
        from t43_post import free_finger_filter
        free = free_finger_filter(p['free_fingers'])
    for k in range(max_steps):
        a = paired.action(obs, s0) if paired else runner.action(obs, s0)
        if free is not None:
            a = free(a, obs.h, obs.objects['F'][:3, 3])
        if raw:
            raw.frame()
        eobs, _, term, trunc, info = ctl.step(a)
        t43_guard.disarm()
        if raw:
            raw.command(eobs, program.stage if program is not None else '')
        sub = rec.pop()
        obs = runner.obs(k + 1)
        cols['q'].append(np.asarray(sub['physx_robot_joint_position'][-1], np.float32) if sub is not None else np.full((2, 27), np.nan, np.float32))
        cols['F'].append(T_pose(obs.objects['F']).astype(np.float32)); cols['h'].append(obs.h)
        cols['palm'].append(T_pose(obs.palm['right']).astype(np.float32))
        cols['hand'].append(np.asarray(runner.last['right'].get('hand', np.zeros(20)), np.float32)); cols['goal'].append(T_pose(runner.last['right']['goal']).astype(np.float32))
        cols['cuts'].append(obs.cuts); cols['lifted'].append(bool(obs.m.get('fully_lifted', False)))
        cols['fc'].append(bool(obs.m.get('fixed_handle_contact', False))); cols['mc'].append(bool(obs.m.get('moving_handle_contact', False)))
        Fi = np.linalg.inv(obs.objects['F'])
        lf = getattr(obs, 'link', None)
        cols['low_z'].append(obs.low[0]); cols['low_body'].append(obs.low[1])
        cols['linkF'].append(np.zeros((1, 2), np.float32) if lf is None else lf.astype(np.float32))
        cols['tipsF'].append(((Fi[:3, :3] @ obs.tips['right'].T).T + Fi[:3, 3]).astype(np.float32))   # thumb..little tips in F
        if k + 1 in png_steps:
            from handson.evaluation.cameras import render_probe
            from handson.evaluation.native import capture
            render_probe(env, dict(task=T43.TASK, paper_variant=None), ep_dir, k + 1, ref['reset_seed'], 'diag', capture)
        if info.get('succeed', False) and first_success is None:
            first_success = k + 1
            break
        if program is not None:
            program.step = k + 1
        (paired or runner).advance(obs)
        rr = runner.done.get('right')
        if rr is not None:
            if program is not None:
                failure = (rr.cause or 'end') + '@' + program.stage
            break
    rec.close()
    arr = {key: np.asarray(v) for key, v in cols.items()}
    try:
        arr['table_top'] = np.float32(env._current_table_top_z())
        arr['link_names'] = np.array([q.rsplit('/', 1)[-1] for q in env._d_hand_body_paths('right')])
    except Exception:
        pass
    np.savez_compressed(ep_dir / 'rollout.npz', **arr)
    success = first_success is not None
    if raw and success:
        raw.save(ep_dir, dict(success=True, hand_type=p.get('_hand'), reset_seed=int(ref['reset_seed']), episode=p.get('_ep'),
                              construction_seed=p.get('_cs'), skill='t43_aspire ' + str(p.get('version', ''))))
    if program is not None and not success and failure is None:
        failure = 'timeout@' + program.stage
    return dict(success=success, first_success_step=first_success, steps=k + 1, failure=failure,
                in_target=bool(success and first_success <= p['target_steps']), in_budget=bool(success and first_success <= 663),
                cuts=int(arr['cuts'].max()) if len(arr['cuts']) else 0,
                lift_max_m=float(arr['F'][:, 2].max() - F0[2, 3]) if len(arr['F']) else 0.0,
                log=program.log if program is not None else None, src=ref.get('src'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--episodes', required=True)
    ap.add_argument('--refs', required=True); ap.add_argument('--rtref', required=True)
    ap.add_argument('--params', default=None)
    ap.add_argument('--cond', default=None)
    ap.add_argument('--mode', default=None, help='diag | program')
    ap.add_argument('--ref-source', default=None, help='self | nearest')
    ap.add_argument('--max-steps', type=int, default=663)
    ap.add_argument('--png-steps', default='', help='debug: render the cameras at these control steps (cameras on, slow)')
    a = ap.parse_args()
    t43_guard.arm()
    p = json.loads(json.dumps(DEFAULT))
    over = json.loads(Path(a.params).read_text()) if a.params else {}
    p.update(over.get('common', {})); p.update(over.get(a.hand, {}))
    p['hand'] = a.hand
    if a.mode:
        p['mode'] = a.mode
    if a.ref_source:
        p['ref_source'] = a.ref_source
    p['png_steps'] = [int(x) for x in a.png_steps.split(',') if x]
    if a.cond:
        p['cond'] = a.cond          # comma list: every episode is run once per condition
    refs = json.loads(Path(a.refs).read_text())
    if p.get('insert_file'):
        p['_ins'] = json.loads(Path(p['insert_file'].format(hand=a.hand)).read_text())
    if p.get('retarget_file'):     # fingertip offsets in the distal link frame (retarget_grasp.py output)
        p['_tip_local'] = json.loads(Path(p['retarget_file'].format(hand=a.hand)).read_text())['tip_local']
    if p.get('deep_file'):
        p['_deep'] = json.loads(Path(p['deep_file'].format(hand=a.hand)).read_text())
    eps = a.episodes.split(',')
    for ep in eps:
        T43.AUTHOR_T0[str(refs[ep]['reset_seed'])] = dict(scissors_pose=refs[ep]['scissors0'], table_delta_height=refs[ep]['table_delta'])
    a.out.mkdir(parents=True, exist_ok=True)
    jdump(a.out / f'params_{VERSION}.json', {k: v for k, v in p.items() if k not in ('_ins', '_deep', '_tip_local')})
    conds = p['cond']
    cs = int(refs[eps[0]]['construction_seed'])
    env, wrapped, contract = T43.build_env(a.hand, a.out, construction_seed=cs, cameras=bool(p['png_steps']))
    try:
        p0 = dict(p)
        for ep, cond in [(e, c) for e in eps for c in conds.split(',')]:
            t = time.monotonic()
            p.clear(); p.update(json.loads(json.dumps({k: v for k, v in p0.items() if not k.startswith('_')})))
            p.update({k: v for k, v in p0.items() if k.startswith('_')})
            p.update(over.get('episodes', {}).get(ep, {}))     # per-layout values of the collection (recorded in params_ep.jsonl)
            with open(a.out / 'params_ep.jsonl', 'a') as fh:
                fh.write(json.dumps(dict(episode=ep, override=over.get('episodes', {}).get(ep, {}))) + '\n')
            p['cond'] = cond
            try:
                if int(refs[ep]['construction_seed']) != cs:
                    raise RuntimeError(f'construction seed {refs[ep]["construction_seed"]} != process {cs}')
                src = ep
                if p['ref_source'] == 'nearest':     # generalization: nearest other author episode with a reference
                    avail = [e[:-4] for e in os.listdir(Path(a.rtref.format(hand=a.hand))) if e.endswith('.npz')]
                    src = nearest_episode(refs, ep, avail)
                ref = load_ref(a.rtref, a.hand, src, refs)
                ref['src'] = src
                ref['reset_seed'] = refs[ep]['reset_seed']      # our layout = this episode's author layout
                p['_ep'] = ep
                p['_hand'], p['_cs'] = a.hand, cs
                if p.get('insert_ep'):      # per-episode insertion geometry (t43_insert.py --ref, author palm orientation)
                    p['_ins'] = json.loads(Path(p['insert_ep'].format(hand=a.hand, ep=src)).read_text())
                    if p.get('deep_ep'):
                        p['_deep'] = json.loads(Path(p['deep_ep'].format(hand=a.hand, ep=src)).read_text())
                r = run_episode(env, wrapped, contract, p, ref, a.out / f'{ep}_{p["cond"]}', a.max_steps)
            except Exception as exc:
                r = dict(success=False, failure=f'error:{exc!r}'[:300], traceback=traceback.format_exc())
                print(r['traceback'], flush=True)
            r.update(episode=ep, hand=a.hand, cond=cond, version=VERSION, wall_s=round(time.monotonic() - t, 1))
            with open(a.out / 'results.jsonl', 'a') as fh:
                fh.write(json.dumps({k: v for k, v in r.items() if k != 'traceback'}, default=str) + '\n')
            print('T43A EP', json.dumps({k: r.get(k) for k in ('episode', 'src', 'cond', 'success', 'first_success_step', 'cuts', 'failure', 'lift_max_m', 'wall_s')}), flush=True)
        print('T43A DONE', flush=True)
    finally:
        import os
        os._exit(0)


if __name__ == '__main__':
    main()
