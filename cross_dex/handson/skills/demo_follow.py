"""Follow one author demo (commands: palm + hand20, retargeted per hand) on a new object layout, closed loop.

Pick-carry-press tasks with a tool that lies free on the table and a fixed target object (t50: spray bottle, plant).
  reach  demo palm command mapped by the planar move that takes the demo's initial tool pose onto ours (M_s)
  carry  from the demo's lift on, the map blends from M_s to the target-object map M_p, i.e. the tool is taken to the
         demo's aim pose relative to the target WHILE it is lifted, as the author does; the measured in-hand pose
         replaces the demo's, so the TOOL (not the palm) follows the demo path
  wait   the demo clock holds at the last frame before the trigger pull until the task says the spray is aimed; if the
         demo pose is not aimed, the aim is re-planned from the measured tool pose
  press  demo hand commands of the pull, then the index (+ middle) keep curling until success
Demo choice: smallest layout distance (tool heading, tool xy, target xy), optionally only from a per-hand pool of demos
that this hand really succeeded with. Same code for every hand; hand differences are params only.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from .core import pose_T, step_towards, pose_err
from .demo_ref import heading_deg, wrap180

_LIB = {}


def load_lib(path):
    if path not in _LIB:
        z = np.load(path, allow_pickle=False)
        cat = {k: z[k].astype(np.float64) for k in ('palm', 'hand', 'spray', 'trig', 'tcp')}
        X, out = z['X'].astype(float), {}
        for i, ep in enumerate(z['ep']):
            s = slice(int(z['off'][i]), int(z['off'][i + 1]))
            sp, tr = cat['spray'][s], cat['trig'][s]
            n = len(sp)
            pr = np.where(tr >= 0.30)[0]
            press = int(pr[0]) if len(pr) else n - 1
            dn = np.where(sp[:press + 1, 2] <= sp[0, 2] + 0.01)[0]     # the final lift (demos that turn the tool on
            lift = min(int(dn[-1]) + 1, max(press - 2, 1)) if len(dn) else 0       # the table first may tip it up earlier)
            low = np.where(tr[:press + 1] <= 0.05)[0]
            aim = int(low[-1]) if len(low) else max(press - 4, 0)
            out[str(ep)] = dict(ep=str(ep), n=n, palm=cat['palm'][s], hand=cat['hand'][s], spray=sp, trig=tr, tcp=cat['tcp'][s],
                                plant0=z['plant0'][i].astype(float), lift=lift, aim=min(max(aim, lift + 1), press), press=press,
                                yaw=heading_deg(pose_T(sp[0])))
        _LIB[path] = (out, X)
    return _LIB[path]


def layout_dist(e, S0, plant, p):
    dy = abs(wrap180(e['yaw'] - heading_deg(S0))) / p.get('f_sel_yaw_deg', 10.0)
    ds = np.linalg.norm(e['spray'][0][:2] - S0[:2, 3]) / p.get('f_sel_tool_m', 0.04)
    dp = np.linalg.norm(e['plant0'][:2] - plant[:2, 3]) / p.get('f_sel_target_m', 0.06)
    return math.sqrt(dy * dy + ds * ds + dp * dp)


def planar_map(Sa, Sb):
    """World map (rotation about z, translation) that takes pose Sa's position and heading to Sb's."""
    Rz = R.from_euler('z', wrap180(heading_deg(Sb) - heading_deg(Sa)), degrees=True).as_matrix()
    M = np.eye(4); M[:3, :3] = Rz; M[:3, 3] = Sb[:3, 3] - Rz @ Sa[:3, 3]
    return M


def blend_T(A, B, w):
    out = np.eye(4)
    out[:3, 3] = (1 - w) * A[:3, 3] + w * B[:3, 3]
    ra = R.from_matrix(A[:3, :3])
    out[:3, :3] = (R.from_rotvec(w * (R.from_matrix(B[:3, :3]) * ra.inv()).as_rotvec()) * ra).as_matrix()
    return out


class FollowSkill:
    def __init__(self, env_palm_fn, params, spray0_T, plant_T, aim_pose_fn):
        self.p, self.palm_fn, self.aim_pose_fn = params, env_palm_fn, aim_pose_fn
        self.plant_T, self.spray0_T = plant_T, spray0_T
        self.lib, self.X = load_lib(params['f_lib'])
        self.phase, self.t_phase = 'f_reach', 0
        self.events, self.canon_log, self.regrasps = [], [], 0
        self.aim_T = spray0_T.copy()
        self.used = []
        self.choose(spray0_T)
        self.grasp_src = self.e['ep']
        self.palm_cmd = None
        self.idx_open, self.boost, self.hold, self.reaims, self.aim_n = 0.0, 0.0, 0, 0, 0
        self.G = None
        self.S_cmd = None

    # ---- demo choice
    def choose(self, S):
        p = self.p
        me = p.get('_episode')
        if p.get('f_self') and not self.used:
            self.e = self.lib[me]
        else:
            pool = p.get('f_pool')
            if isinstance(pool, str):
                pool = json.loads(Path(pool).read_text())
            ex = set(p.get('f_exclude') or []) | {me} | set(self.used)
            c = sorted((layout_dist(e, S, self.plant_T, p), k) for k, e in self.lib.items()
                       if k not in ex and (pool is None or k in pool))
            k = c[min(int(p.get('f_rank', 0)), len(c) - 1)]
            self.e = self.lib[k[1]]
            self.canon_log.append(dict(demo=k[1], d=round(k[0], 2)))
        self.used.append(self.e['ep'])
        e = self.e
        self.Ms = planar_map(pose_T(e['spray'][0]), S)
        self.Mp = np.eye(4); self.Mp[:3, 3] = self.plant_T[:3, 3] - e['plant0'][:3]
        self.t = 0.0
        self.S_ref = S.copy()

    def set_phase(self, name, step):
        self.events.append((step, self.phase, name))
        self.phase, self.t_phase = name, 0

    def frame_map(self, t):
        e, p = self.e, self.p
        t1 = e['lift'] + p.get('f_blend_frac', 0.7) * max(e['aim'] - e['lift'], 1)
        w = float(np.clip((t - e['lift']) / max(t1 - e['lift'], 1.0), 0, 1))
        w = w * w * (3 - 2 * w)
        return blend_T(self.Ms, self.Mp, w)

    def act(self, step, s_meas, S, m):
        p, e = self.p, self.e
        palm = self.palm_fn()
        if self.palm_cmd is None:
            self.palm_cmd = palm.copy(); self.palm0 = palm.copy()
            self.off0 = palm @ np.linalg.inv(self.frame_map(0) @ pose_T(e['palm'][0]))
        trig, aimed = float(m.get('trigger', 0.0)), bool(m.get('aimed'))
        good = aimed and m.get('hit_fraction', 1.0) >= p.get('press_min_hit', 0.0)
        i = int(min(round(self.t), e['n'] - 1))
        M = self.frame_map(self.t)
        cmd_e, tcp_e = pose_T(e['palm'][i]), pose_T(e['tcp'][i]) @ self.X
        off = np.asarray(p.get('f_palm_off', [0, 0, 0]), float)      # palm shift in the tool frame (per hand)
        Se = pose_T(e['spray'][i])
        goal = M @ cmd_e
        goal[:3, 3] += (M @ Se)[:3, :3] @ off
        expect = M @ tcp_e
        n0 = p.get('f_blend0', 20)
        if self.regrasps == 0 and self.t < n0 and self.phase == 'f_reach':
            goal = blend_T(np.eye(4), self.off0, 1.0 - self.t / n0) @ goal
            expect = goal
        lifted = S[2, 3] - self.S_ref[2, 3]
        adv = 1.0
        ph = self.phase
        if ph == 'f_reach' and i >= e['lift']:
            self.set_phase('f_carry', step); ph = 'f_carry'
        if ph in ('f_carry', 'wait', 'press') and p.get('f_inhand', True) and lifted > 0.01:
            # tool follows the demo tool path: replace the demo's in-hand pose by the measured one (low pass)
            G = np.linalg.inv(S) @ palm
            Ge = np.linalg.inv(Se) @ tcp_e
            D = np.linalg.inv(Ge) @ G                       # identity when the grasp equals the demo's
            self.G = D if self.G is None else blend_T(self.G, D, p.get('f_inhand_a', 0.15))
            goal = M @ Se @ Ge @ self.G @ np.linalg.inv(tcp_e) @ cmd_e
            expect = M @ Se @ Ge @ self.G
            if ph != 'f_carry' and self.S_cmd is not None:
                goal = self.S_cmd @ np.linalg.inv(M @ Se) @ goal
                expect = self.S_cmd @ np.linalg.inv(M @ Se) @ expect
        ki = p.get('f_int', 0.0)
        if ki and ph in ('wait', 'press') and self.G is not None:
            # hold the tool at the demo's pose of this frame: integrate the arm's steady error (bounded)
            self.bi = np.clip(getattr(self, 'bi', np.zeros(3)) + ki * (expect[:3, 3] - palm[:3, 3]), -0.03, 0.03)
            br = getattr(self, 'br', np.zeros(3)) + ki * (R.from_matrix(expect[:3, :3]) * R.from_matrix(palm[:3, :3]).inv()).as_rotvec()
            self.br = br * min(1.0, 0.25 / (np.linalg.norm(br) + 1e-9))
            goal = goal.copy(); goal[:3, 3] += self.bi; goal[:3, :3] = R.from_rotvec(self.br).as_matrix() @ goal[:3, :3]
        err = pose_err(palm, expect)
        self.track = err
        # demo clock waits for the arm (bounded)
        if ph in ('f_reach', 'f_carry') and err[0] > p.get('f_gate_m', 0.03) and self.hold < p.get('f_gate_k', 3):
            self.hold += 1; adv = 0.0
        else:
            self.hold = 0
        h = e['hand'][i].copy()
        clos = np.clip((self.t - (e['lift'] - p.get('f_sq_lead', 20))) / 10.0, 0, 1)
        h = h + clos * np.asarray(p.get('f_squeeze', [0.0] * 20), float)
        if ph == 'f_carry':
            if lifted < 0.01 and i >= e['lift'] + p.get('f_lift_check', 10):
                if self.regrasps < p.get('f_regrasp_max', 2):
                    # empty hand: open, go up, re-plan from the tool pose as it lies now
                    self.regrasps += 1
                    self.set_phase('f_up', step)
                    self.up0 = palm.copy()
                else:
                    self.set_phase('done', step)
            elif i >= e['aim'] or (good and i >= e['aim'] - p.get('f_early', 8) and m.get('armed') and trig < 0.2):
                self.set_phase('wait', step)
                self.S_cmd = None
        elif ph == 'f_up':
            goal = self.up0.copy(); goal[2, 3] += p.get('f_up_m', 0.10) * min(1.0, self.t_phase / 12)
            h = e['hand'][0].copy(); adv = 0.0
            if self.t_phase >= 18 and abs(S[2, 3] - getattr(self, 'z_prev', S[2, 3])) < 5e-4:
                self.choose(S)
                e = self.e
                self.G, self.idx_open = None, 0.0
                # enter the new demo where its palm is nearest to ours, well before its grasp
                last = max(1, e['lift'] - p.get('f_reenter', 35))
                P = np.stack([(self.Ms @ pose_T(x))[:3, 3] for x in e['palm'][:last]])
                self.t = float(np.argmin(np.linalg.norm(P - palm[:3, 3], axis=1)))
                self.off0 = np.eye(4)
                self.set_phase('f_reach', step)
        elif ph == 'wait':
            adv = 0.0
            if good and m.get('armed') and trig <= 0.2:
                self.set_phase('press', step)
            elif self.t_phase >= p.get('f_wait', 6) and not ki:
                # not aimed at the demo's aim pose: re-plan from the measured tool pose
                if self.S_cmd is None or (self.t_phase - 6) % p.get('f_reaim_every', 25) == 0:
                    self.S_goal = self.aim_pose_fn(self.plant_T, self.spray0_T, p, S)
                    self.aim_T = self.S_goal
                    if self.S_cmd is None:
                        self.S_cmd = M @ Se
                    self.reaims += 1
                self.S_cmd = step_towards(self.S_cmd, self.S_goal, p.get('f_aim_lin', 0.008), math.radians(p.get('f_aim_rot', 3.0)))
            if self.t_phase >= p.get('f_wait_max', 90):
                self.set_phase('done', step)
        elif ph == 'press':
            if not aimed and trig < 0.25:
                adv = 0.0
                if self.t_phase > 3:
                    self.set_phase('wait', step); self.S_cmd = None; self.t = float(e['aim'])
            elif i >= min(e['press'] + 2, e['n'] - 1):
                adv = 0.0
                if trig < 0.32:
                    self.boost = min(self.boost + p.get('f_boost', 0.03), p.get('f_boost_max', 0.9))
            elif self.t < e['press'] - 6:
                self.t = float(e['press'] - 6)
            if self.t_phase >= p.get('f_press_max', 60):
                self.set_phase('done', step)
        # premature pull: open the index (+ guard list) while the trigger is further than in the demo and not aimed
        if ph in ('f_reach', 'f_carry', 'wait') and not aimed or ph == 'wait':
            if trig > max(p.get('f_guard_trig', 0.12), min(e['trig'][i] + 0.05, 0.2)):
                self.idx_open = min(self.idx_open + p.get('f_guard_rate', 0.08), p.get('f_guard_max', 0.5))
        elif ph == 'press':
            self.idx_open = max(self.idx_open - 0.05, 0.0)
        for f in p.get('f_guard_fingers', [1]):
            h[4 * f] -= self.idx_open; h[4 * f + 2] -= self.idx_open; h[4 * f + 3] -= self.idx_open
        if ph == 'press':
            for f, g in zip((1, 2), p.get('f_boost_gain', [1.0, 0.5])):
                h[4 * f] += g * self.boost; h[4 * f + 2] += g * self.boost; h[4 * f + 3] += g * self.boost
        self.hand = h
        self.z_prev = S[2, 3]
        self.t = min(self.t + adv * p.get('f_rate', 1.0), e['n'] - 1.0)
        self.palm_cmd = step_towards(self.palm_cmd, goal, p.get('f_lin', 0.03), math.radians(p.get('f_rot', 12.0)))
        self.t_phase += 1
        a = np.asarray(s_meas, dtype=np.float64).copy()
        a[:3] = self.palm_cmd[:3, 3]
        a[3:6] = R.from_matrix(self.palm_cmd[:3, :3]).as_rotvec()
        a[6:26] = h
        return a
