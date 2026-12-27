"""Scripted expert for HandsOn t50_water_plant (PhysX), layout-independent, imitating the released Wuji1 demos.

Author grasp (videos + states, cross_dex/handson/scripted/t50_author.py): the spray bottle lies on its side; the palm comes
down on the upper face of the pink body (palm ~9 cm above the bottle origin), thumb and fingers wrap its sides, the
index finger lies along the head next to the trigger; the bottle is lifted ~16 cm, turned so the nozzle points down
at the plant, then the index finger pulls the trigger.

Every target is expressed in the live spray-bottle frame (PhysX articulation root, same field as the author data) or
in a gravity-aligned plant frame whose +y points from the plant to the bottle's t0 position. Phases:
  approach  palm -> pre-grasp (grasp pose G raised by pre_up_m), hand slightly pre-shaped
  descend   palm -> G (author palm-in-bottle at lift onset, retargeted), hand pre-shape (author q before grasp)
  close     hand -> author grasp joints (+ squeeze); palm held
  lift      bottle (with the measured palm-in-bottle G_act) raised by lift_m
  aim       bottle -> aim pose (author bottle-in-plant-frame pose, rotated so the nozzle ray meets the plant target)
  wait      hold until the env reports the trigger armed and the spray aimed (never press before: missing = failure)
  press     index -> author press joints, ramp; hold until the native success predicate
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
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import common  # noqa: E402
import t50_lever as LV  # noqa: E402
from cross_dex.handson.skills import demo_ref as DR  # noqa: E402
from cross_dex.handson.skills.demo_follow import FollowSkill, load_lib  # noqa: E402
from cross_dex.handson.skills.paired.follow import ObjectFollower, ViaPath  # noqa: E402
from cross_dex.handson.skills.paired import se3 as SE  # noqa: E402
from common import reset_episode, body_world, jdump, pose_T, T_pose, SubstepRecorder  # noqa: E402

TASK = 't50_water_plant'
PHASES = ['approach', 'descend', 'close', 'lift', 'aim', 'wait', 'press', 'done', 'r_up', 'r_down', 'r_sweep', 'r_off', 'r_home', 'a_path',
          'f_reach', 'f_carry', 'f_up']
NOZZLE_LOCAL = np.array([0.0, 0.076, 0.072])
PLANT_TARGET_OFFSET = np.array([0.0, 0.0, 0.08])

DEFAULT = dict(
    G_T=None, aim_in_plant_T=None,
    pre_up_m=0.07, lift_m=0.16,
    aim_down_deg=15.0,
    aim_mode='translate', aim_pitch_deg=25.0, aim_noz_dist_m=0.14,
    aim_max_dist_m=0.20, aim_dz_m=0.0,              # extra downward pitch of the spray axis (beyond pointing at the target point)
    max_lin_step=0.008, max_rot_step_deg=5.0,
    close_steps=15, settle_steps=8, lift_steps=20, press_ramp=12,
    reach_tol_m=0.012, reach_tol_deg=8.0,
    timeouts=dict(approach=70, descend=40, aim=90, wait=40, press=60),
    approach_hand_frac=0.4,
    open_fingers_on_descend=True,    # index..pinky open while the palm comes down on the body (they then wrap the
                                     # +z face, as in the author grasp); thumb pre-shaped down the -z face
    descend_extra_m=0.01,
    thumb_descend=None,              # thumb joints while descending (tip outside the -z face); per hand, from FK
    squeeze=[0.15, 0.0, 0.15, 0.1, 0.15, 0.0, 0.15, 0.1, 0.15, 0.0, 0.15, 0.1, 0.15, 0.0, 0.15, 0.1, 0.15, 0.0, 0.15, 0.1],            # descend target below G (world -z) so the palm settles on the body
    descend_contact_steps=4,         # stop descending after this many steps of hand-body contact with a stalled palm
    press_extra=[0.0] * 20,          # added to the author press joints
    index_release=0.15,              # opened on the index flex joints if the trigger creeps up before aiming
    index_guard=False,               # v5: guard the index from grasp on (close/lift/aim/wait), not only after lift
    index_guard_trig=0.12, index_open0=0.0,
    hand_open=[0.0] * 20,
)
AUTHOR_KEYS = ('q_before_grasp', 'q_grasp', 'q_prepress', 'q_press')


def load_author(params, author_path, retarget_path):
    au = json.loads(Path(author_path).read_text())['aggregate']
    rt = json.loads(Path(retarget_path).read_text())
    X = np.asarray(rt['X_palm_offset'])
    if params.get('G_T') is None:
        params['G_T'] = (np.asarray(au['palm_in_spray_lift']['T']) @ X).tolist()
    if params.get('aim_in_plant_T') is None:
        params['aim_in_plant_T'] = au['spray_in_plantframe_aim']['T']
    q = {k: np.asarray(rt['keyframes'][k]['q']) for k in AUTHOR_KEYS}
    sq = np.asarray(params['squeeze'])
    params['hand_pre'] = q['q_before_grasp'].tolist()
    params['hand_grasp'] = (q['q_grasp'] + sq).tolist()
    params['hand_aim'] = (q['q_prepress'] + sq).tolist()
    params['hand_press'] = (q['q_press'] + sq + np.asarray(params['press_extra'])).tolist()
    params['X_palm_offset'] = X.tolist()
    params['_author_eps'] = [dict(ep=e['episode'], yaw=float(e['spray_yaw0_deg']),
                                  PiS=e[params.get('grasp_pose_key', 'palm_in_spray_lift')],
                                  gf=int(e['grasp_frame']), lf=int(e['lift_frame']), pf=int(e['press_frame']),
                                  plant0=e['plant0'])
                             for e in json.loads(Path(author_path).read_text())['episodes']]
    params['_PiS_ref'] = au['palm_in_spray_lift']['T']
    params['author_source'] = dict(author=str(author_path), retarget=str(retarget_path),
                                   n=json.loads(Path(author_path).read_text())['n'])
    return params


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


def yaw_frame(origin, fwd):
    f = np.asarray(fwd, float).copy(); f[2] = 0; f /= max(np.linalg.norm(f), 1e-9)
    m = np.eye(4); m[:3, 1] = f; m[:3, 2] = [0, 0, 1]; m[:3, 0] = np.cross(f, [0, 0, 1]); m[:3, 3] = origin
    return m


def rot_between(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); s = np.linalg.norm(v); c = float(np.dot(a, b))
    if s < 1e-9:
        return np.eye(3)
    return R.from_rotvec(v / s * math.atan2(s, c)).as_matrix()


def aim_pose(plant_T, spray0_T, p, S_now=None):
    """Bottle pose for spraying. mode 'min_rot' (default): from the lifted bottle pose S_now, the smallest rotation
    that points the spray axis (+z) at the plant target tilted aim_down_deg further down, about the nozzle, then the
    bottle is moved toward the plant until the nozzle is at most aim_max_dist_m (horizontal) from it.
    mode 'author': author bottle-in-plant-frame pose (aggregate), re-pointed the same way."""
    tgt = plant_T[:3, 3] + np.r_[0.0, 0.0, p.get('aim_target_dz', PLANT_TARGET_OFFSET[2])]
    if p.get('aim_mode') == 'translate' and S_now is not None:
        # author motion (e009200 etc.): keep the bottle heading, carry it so the plant lies straight ahead of the
        # nozzle, then pitch the spray axis down by aim_pitch_deg (smallest rotation from the lifted pose)
        h = S_now[:3, 2].copy(); h[2] = 0; h /= max(np.linalg.norm(h), 1e-9)
        if p.get('aim_yaw') == 'clip':
            # v13: author press headings (e009200-e009210) lie in a world yaw band (~15-60 deg) whatever the start
            # heading (they yaw 74-141 deg when the bottle starts pointing away): clip the heading into that band
            lo, hi = p.get('aim_yaw_range', [15.0, 60.0])
            yw = math.degrees(math.atan2(h[1], h[0]))
            yw = min(max(yw, lo), hi) if -120.0 < yw < 180.0 else hi
            h = np.r_[math.cos(math.radians(yw)), math.sin(math.radians(yw)), 0.0]
        if p.get('aim_yaw') == 'face':
            # v8: authors yaw the bottle 74-141 deg on headings away from the plant: face the plant from the
            # current bottle position (horizontal), so the nozzle looks at it
            hp = tgt[:2] - S_now[:2, 3]
            if np.linalg.norm(hp) > 1e-6:
                h = np.r_[hp / np.linalg.norm(hp), 0.0]
        pitch = math.radians(p['aim_pitch_deg'])
        d = h * math.cos(pitch); d[2] = -math.sin(pitch)
        Rn = rot_between(S_now[:3, 2], d) @ S_now[:3, :3]
        noz = tgt - d / max(math.cos(pitch), 1e-6) * p['aim_noz_dist_m']   # horizontal nozzle-target distance
        A = np.eye(4); A[:3, :3] = Rn; A[:3, 3] = noz - Rn @ NOZZLE_LOCAL
        return A
    if p.get('aim_mode', 'min_rot') == 'author' or S_now is None:
        PF = yaw_frame(plant_T[:3, 3], spray0_T[:3, 3] - plant_T[:3, 3])
        A = PF @ np.asarray(p['aim_in_plant_T'], float)
    else:
        A = S_now.copy()
        noz = (A @ np.r_[NOZZLE_LOCAL, 1.0])[:3]
        h = noz[:2] - plant_T[:2, 3]
        dist = np.linalg.norm(h)
        if dist > p['aim_max_dist_m']:
            A[:2, 3] -= h / dist * (dist - p['aim_max_dist_m'])
        A[2, 3] += p.get('aim_dz_m', 0.0)
    for _ in range(3):
        noz = (A @ np.r_[NOZZLE_LOCAL, 1.0])[:3]
        d = tgt - noz
        side = np.cross(d, [0, 0, 1.0])
        if np.linalg.norm(side) > 1e-6:   # rotate d downward (about -side) by aim_down_deg
            d = R.from_rotvec(-side / np.linalg.norm(side) * math.radians(p['aim_down_deg'])).apply(d)
        Rc = rot_between(A[:3, 2], d)
        newR = Rc @ A[:3, :3]
        A2 = np.eye(4); A2[:3, :3] = newR
        A2[:3, 3] = noz - newR @ NOZZLE_LOCAL
        A = A2
    return A


def heading_grasp(params, spray0_T):
    """v8: author grasp from the author episode whose initial bottle heading (spray +z, horizontal) is nearest,
    among episodes whose grasp is the same family as the reference (rotation within grasp_family_deg) and not in
    grasp_exclude (the check layouts). Retarget palm offset X applied as for the reference grasp."""
    yaw = DR.heading_deg(spray0_T)
    Rref = np.asarray(params['_PiS_ref'], float)[:3, :3]
    ex = list(params.get('grasp_exclude', []))
    if params.get('grasp_exclude_self') and params.get('_episode'):
        ex.append(params['_episode'])
    fam = params.get('grasp_family_deg', 35.0)
    d, e = DR.nearest_episode(params['_author_eps'], yaw, exclude=ex,
                              accept=lambda e: DR.rot_angle_deg(Rref, np.asarray(e['PiS'], float)[:3, :3]) <= fam)
    G = np.asarray(e['PiS'], float) @ np.asarray(params['X_palm_offset'], float)
    G[:3, 3] += np.asarray(params.get('G_offset', [0.0, 0.0, 0.0]), float)
    return G, f'{e["ep"]} (heading {yaw:.0f}, d{d:.0f})'


def heading_deg(S):
    return DR.heading_deg(S)


def yaw_about(S, psi_deg):
    """Bottle pose S turned by psi about the world vertical through the bottle origin."""
    Rz = R.from_euler('z', psi_deg, degrees=True).as_matrix()
    out = S.copy(); out[:3, :3] = Rz @ S[:3, :3]
    return out


# v28 heading assist (author e009205/e009208): before the author grasp, the hand rests on the bottle's base end and
# sweeps it sideways on the table, turning the bottle about its head by 85-95 deg, then lifts off and grasps as usual.
SWEEP_D = dict(p=[-0.069, -0.182, -0.002], rv=[-1.3, 0.1, -0.07])   # author wuji1 TCP in the bottle frame at sweep start
SWEEP_CW = dict(p=[-0.114, 0.046, 0.055], rv=[2.65, 0.18, 0.45])     # author e009212 f32: palm on the head end (CW turn)


wrap180 = DR.wrap180


def sweep_needed(yaw, p):
    ab = p.get('sweep_above_deg')
    return yaw < p.get('sweep_below_deg', -60.0) or (ab is not None and yaw > ab)


def sweep_plan(yaw, p):
    """v43: direction and target of the heading sweep. Below the band: turn CCW (+) to sweep_target_deg; above
    it (sweep_above_deg): turn CW (-) to sweep_target_hi_deg; for a bottle pointing back (|heading| ~ 180) the
    shorter way round. Returns (sign, target)."""
    t1 = p.get('sweep_target_deg', 5.0)
    d1 = (t1 - yaw) % 360.0
    if p.get('sweep_above_deg') is None:
        return 1.0, t1
    t2 = p.get('sweep_target_hi_deg', 55.0)
    d2 = (yaw - t2) % 360.0
    return (1.0, t1) if d1 <= d2 else (-1.0, t2)


class Skill:
    def __init__(self, env, params, spray0_T, plant_T):
        # v70: method selection by initial heading bin; each bin overrides params (same structure for every hand)
        params = DR.select_bin(params, heading_deg(spray0_T))
        self.env, self.p = env, params
        self.G = np.asarray(params['G_T'], float).copy()
        self.grasp_src = 'aggregate'
        if params.get('grasp_by_heading') and params.get('_author_eps'):
            self.G, self.grasp_src = heading_grasp(params, spray0_T)
        self.G[:3, 3] += np.asarray(params.get('G_offset', [0.0, 0.0, 0.0]), float)   # bottle-frame shift
        self.G[:3, 3] += np.asarray(params.get('G_offset_add', [0.0, 0.0, 0.0]), float)   # v73: per-bin extra shift
        if params.get('index_align') and params.get('index_tip_palm') is not None:
            # v66: whatever author grasp G is used (per heading), shift the palm so this hand's index tip (palm frame,
            # measured at the press start of good episodes) lands on the same lever point (bottle frame)
            tp = np.r_[np.asarray(params['index_tip_palm'], float), 1.0]
            d = np.asarray(params['index_tip_target_b'], float) - (self.G @ tp)[:3]
            self.G[:3, 3] += d * np.asarray(params.get('index_align_gain', [1.0, 1.0, 1.0]), float)
            self.index_shift = d.round(3).tolist()
        self.G_base = self.G.copy()
        self.apply_G_rot(spray0_T)
        self.phase, self.t_phase = 'approach', 0
        self.palm_cmd = None
        self.hand = np.asarray(params['hand_open'], float)
        self.events = []
        self.press_k = 0
        self.plant_T, self.spray0_T = plant_T, spray0_T
        self.aim_T = aim_pose(plant_T, spray0_T, params)
        self.index_open = float(params.get('index_open0', 0.0))
        self.contact_k = 0
        self.sweep_n, self.canon_log = 0, []
        self.path_rel = None
        band = params.get('path_heading_band')     # v68: author path only outside this heading band
        use_path = band is None or not (band[0] <= heading_deg(spray0_T) <= band[1])
        if params.get('author_path_file') and params.get('_author_eps') and use_path:
            if not params.get('grasp_by_heading'):
                # v67: author approach path of the nearest-heading episode, our own (aggregate) grasp at its end
                _, self.grasp_src = heading_grasp(params, spray0_T)
            # v63: the nearest-heading author episode (its grasp is G) also gives the approach path: its TCP path
            # up to path_back frames before its grasp, in its initial bottle frame, mapped onto our bottle. Same
            # arm and IK, so following the author path keeps the author's elbow branch (replay check: joints
            # within 0.2 rad) where a straight approach lands on the straight-elbow branch
            ep = self.grasp_src.split()[0]
            e = next(x for x in params['_author_eps'] if x['ep'] == ep)
            dat = json.load(open(params['author_path_file']))[ep]
            Se0 = pose_T(np.asarray(dat['spray'][0], float))
            n = max(2, e['gf'] - params.get('path_back', 8))
            self.path_rel = DR.path_in_frame([pose_T(np.asarray(t, float)) for t in dat['tcp'][:n]], Se0)
            if params.get('aim_author_path'):
                # v64: the author's carry too: its TCP path from lift_frame+aim_path_skip to press_frame, in its
                # plant frame, mapped onto our plant
                Pe = pose_T(np.asarray(e['plant0'], float))
                a0 = min(e['lf'] + params.get('aim_path_skip', 0), e['pf'] - 1)
                if params.get('aim_path_mode') == 'bottle':
                    # v71: the author's BOTTLE path (plant frame); our palm goal = that bottle pose @ our own
                    # in-hand grasp (built when the aim starts), so the end pose is the author's aimed bottle pose
                    self.aim_bpath = DR.path_to_world(
                        DR.path_in_frame([pose_T(np.asarray(t, float)) for t in dat['spray'][a0:e['pf'] + 1]], Pe), plant_T)
                else:
                    self.aim_path = [plant_T @ np.linalg.inv(Pe) @ pose_T(np.asarray(t, float))
                                     for t in dat['tcp'][a0:e['pf'] + 1]]
            self.phase = 'a_path'
            self.S_path = None
        if params.get('sweep') and sweep_needed(heading_deg(spray0_T), params):
            self.phase = 'r_up'
            self.sweep_n = 1
            self.canon_log.append(dict(yaw0=round(heading_deg(spray0_T), 1)))

    def guard(self, h, trig, m):
        """v5 index guard: the trigger arms as soon as the bottle is held with the trigger released, so any pull
        before aiming sprays off target (= failure). Open the index (flex joints) while the trigger creeps up."""
        h = np.asarray(h, float).copy()
        if not self.p.get('index_guard'):
            return h
        if trig > self.p['index_guard_trig'] and not m.get('aimed', False):
            self.index_open = min(self.index_open + self.p.get('guard_rate', 0.08), self.p['index_release'])
        fingers = {1}
        if self.p.get('guard_middle'):
            fingers.add(2)
        extra = set(self.p.get('guard_fingers', [])) - {1}       # v20: explicit reactive guard list
        if self.p.get('guard_extra_close_only'):
            # v22: other fingers are guarded only while the hand closes (where they sweep over the trigger tail);
            # their opening is kept afterwards, but a later index-caused creep no longer loosens the grip
            thr = self.p['index_guard_trig'] if self.phase == 'close' else self.p.get('guard_extra_late_trig', 9.0)
            if trig > thr and not m.get('aimed', False):
                self.other_open = min(getattr(self, 'other_open', 0.0) + self.p.get('guard_rate', 0.08), self.p['index_release'])
            for f in extra:
                o = getattr(self, 'other_open', 0.0)
                h[4 * f] -= o; h[4 * f + 2] -= o; h[4 * f + 3] -= o
        else:
            fingers |= extra
        if self.p.get('guard_late'):
            fingers |= set(self.p.get('late_fingers', [1]))     # v18: guard every late-closing finger
        for f in fingers:
            h[4 * f] -= self.index_open; h[4 * f + 2] -= self.index_open; h[4 * f + 3] -= self.index_open
        return h

    def set_phase(self, name, step):
        self.events.append((step, self.phase, name))
        self.phase, self.t_phase = name, 0

    def start_carry(self, S):
        """v110 paired carry: lift and aim are ONE motion of the bottle, from where it lies to the bottle pose at which the
        author pulled the trigger on this layout (plant frame), through two author way-points; closed loop on the bottle."""
        p = self.p
        e = load_lib(p['f_lib'].replace('{hand}', p['_hand']))[0][p.get('_pair') or p['_episode']]
        pl, a, b = self.plant_T[:3, 3] - e['plant0'][:3], e['lift'], max(e['aim'], e['press'] - 12)
        bk = e['spray'][e['press']][:3] - e['plant0'][:3]        # v111: a wider hand needs room beside the plant: whole path moved back
        sh = np.r_[bk[:2] / max(np.linalg.norm(bk[:2]), 1e-6) * p.get('carry_back_m', 0.0), p.get('carry_raise_m', 0.0)]
        at = lambda i: (e['spray'][i][:3] + pl + sh, SE.W2R(e['spray'][i]))  # noqa: E731
        S0 = SE.T7(T_pose(S))
        sp, c0 = math.radians(p.get('carry_spin_deg', 0.0)), self.plant_T[:3, 3]

        def turned(q, f):       # last resort: the author's pouring pose turned about the (round) plant by carry_spin_deg
            Rz = R.from_euler('z', sp * f)
            return c0 + Rz.apply(q[0] - c0), Rz * q[1]
        goal = turned(at(e['press']), 1.0)
        k = [int(round(a + (b - a) * f)) for f in (1 / 3, 2 / 3)]
        if sp:
            if not self.canon_log:
                self.canon_log.append({})
            self.canon_log[0]['spin_deg'] = p['carry_spin_deg']
        sl = p.get('carry_slow', 1.0)
        n = int(max(30, min(80, e['aim'] - a), sl * np.linalg.norm(goal[0] - S0[0]) / .007, sl * (goal[1] * S0[1].inv()).magnitude() / .033))
        self.carry = dict(path=ViaPath([S0] + [turned(at(i), (j + 1) / 3) for j, i in enumerate(k)] + [goal]), n=n + p.get('carry_up_steps', 0), F=ObjectFollower(), goal=goal, z0=float(S0[0][2]))
        self.aim_T = np.eye(4); self.aim_T[:3, :3] = goal[1].as_matrix(); self.aim_T[:3, 3] = goal[0]
        self.grasp_src += f' pair {e["ep"]}'

    def carry_goal(self, S, palm):
        c, ph = self.carry, self.phase
        W_ = (palm[:3, 3], R.from_matrix(palm[:3, :3]))
        O = SE.T7(T_pose(S))
        c['F'].update(SE.mul(SE.inv(O), W_), .2 if ph == 'aim' else .35)
        nu, zu = self.p.get('carry_up_steps', 0), self.p.get('carry_up_m', 0.05)
        u = max(0.0, self.t_phase + 1 - nu) / (c['n'] - nu) if ph == 'aim' else 1.0
        B = c['path'](u)
        if nu and ph == 'aim':            # v111: off the table first (the turn starts nu steps later), then the path's own height
            B = (np.r_[B[0][:2], max(B[0][2], c['z0'] + zu * SE.ease((self.t_phase + 1) / nu))], B[1])
        T = c['F'].palm(B)
        if ph != 'aim' or u > .8:
            T = c['F'].correct(T, W_)
        c['err'] = (float(np.linalg.norm(O[0] - c['goal'][0])), float(np.degrees((O[1] * c['goal'][1].inv()).magnitude())))
        g = np.eye(4); g[:3, :3] = T[1].as_matrix(); g[:3, 3] = T[0]
        return g

    def apply_G_rot(self, S):
        """v40 landing pre-rotation: on negative headings the closing fingers yaw the lying bottle ~26 deg under
        the wuji2 palm (index ends below the lever); land the palm pre-rotated about the bottle x axis (vertical)
        by G_rot_offset (bottle-frame rotvec), only when the measured heading is below G_rot_below_deg."""
        rv = self.p.get('G_rot_offset')
        self.G = self.G_base.copy()
        if rv is not None and heading_deg(S) < self.p.get('G_rot_below_deg', 0.0):
            self.G[:3, :3] = R.from_rotvec(rv).as_matrix() @ self.G_base[:3, :3]
            self.grasp_src = 'G_rot'

    def stage_pose(self, S):
        """v33 staging: a bottle left close to the robot side (x > stage_x_max, e.g. after the sweep) is first
        carried straight out to x = stage_x (same height and orientation); from there the arm reaches the aim
        pose the way it does for the author layouts (otherwise the arm IK drifts and the hand flies off)."""
        xm = self.p.get('stage_x_max')
        if xm is None or S[0, 3] <= xm:
            return None
        st = S.copy(); st[0, 3] = self.p.get('stage_x', -0.2)
        self.events.append((-1, 'stage', 'aim_stage'))
        return st

    def plant_detour(self, S):
        """v32 plant clearance: if the straight carry from the lifted bottle to the aim pose passes the plant closer
        than aim_clear_m (horizontal), go first to the aim pose moved back (away from the plant) and up."""
        c = self.p.get('aim_clear_m')
        if not c:
            return None
        a, b, q = S[:2, 3], self.aim_T[:2, 3], self.plant_T[:2, 3]
        ab = b - a
        t = float(np.clip(np.dot(q - a, ab) / max(np.dot(ab, ab), 1e-9), 0.0, 1.0))
        if np.linalg.norm(a + t * ab - q) >= min(c, np.linalg.norm(b - q) - 0.02):
            return None
        h = b - q; h /= max(np.linalg.norm(h), 1e-9)
        pre = self.aim_T.copy()
        pre[:2, 3] += h * self.p.get('aim_pre_back_m', 0.12)
        pre[2, 3] += self.p.get('aim_pre_up_m', 0.05)
        self.events.append((-1, 'detour', 'aim_pre'))
        return pre

    def near_end_D(self, S, palm):
        """v51 generic end push (CW and CCW alike): contact the bottle end nearer the arm on the side opposite
        the turn, palm orientation = the start palm orientation (reachable), so it works at any heading.
        Turning +a about world z moves the head (+y) toward local -z and the base toward +z; the palm sits on
        the other side of the near end and pushes it round."""
        p = self.p
        yb = S[:3, :3][:, 1]
        ns = 1.0 if float(np.dot(self.palm0[:3, 3] - S[:3, 3], yb)) > 0 else -1.0
        x_c, y_c, z_c = p.get('sweep_near_p', [-0.06, 0.15, 0.06])
        zs = ns * self.sw_s * z_c                     # CCW (+): head side -> +z, base side -> -z; CW mirrored
        pw = S[:3, :3] @ np.r_[x_c, ns * y_c, zs] + S[:3, 3]
        g = np.eye(4)
        g[:3, :3] = R.from_euler('z', p.get('sweep_near_yaw_deg', 0.0), degrees=True).as_matrix() @ self.palm0[:3, :3]
        g[:3, 3] = pw
        self.sw_ns = ns
        return np.linalg.inv(S) @ g

    def sweep_D(self):
        D = np.eye(4)
        if getattr(self, 'sw_Dn', None) is not None:
            return self.sw_Dn
        if getattr(self, 'sw_s', 1.0) < 0:
            # v45 CW turn (author e009211/e009212): the palm pushes the HEAD end (bottle pointing back / to the left)
            D[:3, :3] = R.from_rotvec(self.p.get('sweep_cw_rv', SWEEP_CW['rv'])).as_matrix()
            D[:3, 3] = self.p.get('sweep_cw_p', SWEEP_CW['p'])
        else:
            D[:3, :3] = R.from_rotvec(self.p.get('sweep_rv', SWEEP_D['rv'])).as_matrix()
            D[:3, 3] = self.p.get('sweep_p', SWEEP_D['p'])
        # the arm starts at the author t0 joints, so our palm link sits where the author TCP was: the sweep is an
        # arm-level (palm contact) motion and uses the author pose without the finger-retarget palm offset X
        return D @ np.asarray(self.p['X_palm_offset'], float) if self.p.get('sweep_use_X') else D

    def sweep_step(self, ph, step, S, palm, m, pre):
        """r_up -> r_down -> r_sweep -> r_off. Closed loop on the measured bottle heading."""
        p = self.p
        if ph == 'r_up' and self.t_phase == 0:
            self.sw_s, self.sw_t = sweep_plan(heading_deg(S), p)
            nm = p.get('sweep_near_mode')          # 'cw' -> only CW turns, 'all' -> both
            self.sw_Dn = self.near_end_D(S, palm) if (nm == 'all' or (nm == 'cw' and self.sw_s < 0)) else None
        D = self.sweep_D()
        self.hand = np.asarray(p.get('sweep_hand', pre), float)
        yaw = heading_deg(S)
        if ph == 'r_up':
            g = S @ D; g[2, 3] += p.get('sweep_pre_up_m', 0.02)
            e = pose_err(palm, g)
            if (e[0] < 0.02 and e[1] < 12) or self.t_phase >= 90:
                self.set_phase('r_down', step)
            return g
        if ph == 'r_down':
            g = S @ D; g[2, 3] += p.get('sweep_dz', -0.005)
            e = pose_err(palm, g)
            zh = self.__dict__.setdefault('sw_zh', [])
            zh.append(float(palm[2, 3]))
            blocked = p.get('sweep_down_block') and len(zh) > 8 and abs(zh[-1] - zh[-6]) < 0.001 and e[0] < 0.03
            if (e[0] < 0.01 and e[1] < 10) or self.t_phase >= 40 or m.get('grasp_force', 0) > 0.5 or blocked:
                self.sw_zh = []
                self.sw_R0 = palm[:3, :3].copy()
                self.sw_yaw0 = yaw
                self.sw_S0 = S.copy()
                self.sw_P0 = palm.copy(); self.sw_P0[2, 3] = g[2, 3]
                self.sw_th = 0.0
                self.sw_z = g[2, 3]
                self.set_phase('r_sweep', step)
            return g
        if ph == 'r_sweep':
            # closed loop on the measured heading; sgn = turn direction (v43), u = signed progress so far
            lead = p.get('sweep_lead_deg', 12.0)
            sg = self.sw_s
            u = sg * wrap180(yaw - self.sw_yaw0)
            rem = sg * wrap180(self.sw_t - yaw)
            # ideal arc: the start pose turned about a fixed world pivot (head end at the sweep start) by the
            # measured turn so far + lead, so a bottle that slides along is pushed back onto the arc
            S0 = self.sw_S0
            pvy = p.get('sweep_pivot_y', 0.06) if sg > 0 else p.get('sweep_cw_pivot_y', -0.06)
            if getattr(self, 'sw_Dn', None) is not None:
                pvy = -self.sw_ns * p.get('sweep_near_pivot', 0.06)     # pivot at the far end
            piv = S0[:3, :3] @ np.r_[0.0, pvy, 0.0] + S0[:3, 3]
            Rz = R.from_euler('z', sg * (u + lead), degrees=True).as_matrix()
            Sg = S0.copy(); Sg[:3, :3] = Rz @ S0[:3, :3]; Sg[:3, 3] = Rz @ (S0[:3, 3] - piv) + piv
            g = Sg @ D
            g[2, 3] = self.sw_z
            k = p.get('sweep_rot_follow', 0.3)
            g[:3, :3] = R.from_euler('z', sg * k * u, degrees=True).as_matrix() @ self.sw_R0
            if p.get('sweep_mode') == 'rigid':
                # v36: turn the start palm pose about the bottle origin, ramped, at most `lead` ahead
                self.sw_th = min(getattr(self, 'sw_th', 0.0) + p.get('sweep_rate_deg', 0.6), u + lead)
                th = sg * self.sw_th
                Rz2 = R.from_euler('z', th, degrees=True).as_matrix()
                pv = S0[:3, 3] + S0[:3, :3] @ np.r_[0.0, p.get('sweep_rigid_pivot_y', 0.0), 0.0]
                P0 = self.sw_P0
                g = P0.copy()
                g[:3, 3] = Rz2 @ (P0[:3, 3] - pv) + pv
                g[:3, :3] = R.from_euler('z', k * th, degrees=True).as_matrix() @ P0[:3, :3]
            upb = S[:3, :3].T @ np.r_[0.0, 0.0, 1.0]
            tipped = upb[0] > -0.85 or u < -15.0     # tipped over, or turning the wrong way
            hist = self.__dict__.setdefault('sw_hist', [])
            hist.append(u)
            margin = p.get('sweep_target_deg', 5.0) - p.get('sweep_accept_deg', -10.0)
            stalled = len(hist) > 40 and hist[-1] - hist[-41] < 2.0 and rem <= margin
            ns_k = p.get('sweep_nostall_k')     # v53: lost contact (no turn for k steps) -> lift off and re-place
            stalled = stalled or (ns_k is not None and len(hist) > ns_k and hist[-1] - hist[-1 - ns_k] < 1.5)
            if rem <= 0.0 or self.t_phase >= p.get('sweep_steps', 150) or tipped or stalled:
                self.sw_hist = []
                self.canon_log[-1].update(yaw1=round(yaw, 1), steps=self.t_phase, tipped=bool(tipped), dir=int(sg))
                self.palm_hold = palm.copy()
                self.set_phase('r_off', step)
            return g
        # r_off: lift off straight up, then the normal author grasp on the turned bottle
        g = self.palm_hold.copy()
        bk = p.get('sweep_off_back_m')
        if bk:
            # v54: slide away from the bottle first (fingers must not hook the nozzle and roll it), then lift
            d = self.palm_hold[:3, 3] - S[:3, 3]; d[2] = 0.0; d /= max(np.linalg.norm(d), 1e-6)
            g[:3, 3] += d * bk * min(1.0, (self.t_phase + 1) / 6)
            g[2, 3] += p.get('sweep_up_m', 0.08) * min(1.0, max(0.0, self.t_phase - 3) / 9)
        else:
            g[2, 3] += p.get('sweep_up_m', 0.08) * min(1.0, (self.t_phase + 1) / 12)
        if self.t_phase >= 15:
            self.contact_k = 0
            self.palm_cmd = palm.copy()
            if p.get('G_rot_offset') is not None:
                self.apply_G_rot(S)
            if sweep_needed(yaw, p) and self.sweep_n < p.get('sweep_max', 2):
                self.sweep_n += 1
                self.canon_log.append(dict(yaw0=round(yaw, 1)))
                self.set_phase('r_up', step)
            elif p.get('sweep_home'):
                self.set_phase('r_home', step)
            else:
                self.set_phase('approach', step)
        return g

    def home_step(self, step, palm):
        """v34: after the sweep the 7-dof arm sits on another IK branch (elbow/wrist near their limits) and later
        cannot follow the aim: go back to the t0 palm pose (arm back near its start joints) before the grasp."""
        g = self.palm0.copy(); g[2, 3] += self.p.get('home_up_m', 0.06)
        e = pose_err(palm, g)
        if (e[0] < 0.02 and e[1] < 10) or self.t_phase >= self.p.get('home_steps', 90):
            self.canon_log[-1].update(home_err=[round(e[0], 3), round(e[1], 1)])
            self.set_phase('approach', step)
        return g

    def act(self, step, s_meas, S, m):
        p = self.p
        palm = pose_T(body_world(self.env, 'right', 'right_palm_link'))
        if p.get('replay_tcp_file'):
            # analysis mode: command the author's TCP path frame by frame (arm-following check), fingers held open
            if not hasattr(self, 'replay'):
                self.replay = json.load(open(p['replay_tcp_file']))[p['_episode']]['tcp']
            tp = np.asarray(self.replay[min(step, len(self.replay) - 1)], float)
            a = np.asarray(s_meas, dtype=np.float64).copy()
            a[:3] = tp[:3]
            a[3:6] = R.from_quat(tp[[4, 5, 6, 3]]).as_rotvec()
            a[6:26] = np.asarray(p['hand_pre'], float) * p.get('replay_hand_frac', 0.0)
            self.phase = 'approach'
            return a
        if self.palm_cmd is None:
            self.palm_cmd = palm.copy()
            self.palm0 = palm.copy()
        maxl, maxr = p['max_lin_step'], math.radians(p['max_rot_step_deg'])
        to = p['timeouts']
        ph = self.phase
        goal = self.palm_cmd
        trig = float(m.get('trigger', 0.0))
        pre = np.asarray(p['hand_pre'], float).copy()
        if p['open_fingers_on_descend']:
            pre[4:] = 0.0
        if p.get('thumb_descend') is not None:
            pre[:4] = p['thumb_descend']
        if ph == 'a_path':
            if self.S_path is None:
                self.S_path = S.copy()
            i = min(self.t_phase, len(self.path_rel) - 1)
            goal = self.S_path @ self.path_rel[i]
            self.hand = p['approach_hand_frac'] * pre
            maxl = max(maxl, p.get('path_lin_step', 0.02))
            maxr = max(maxr, math.radians(p.get('path_rot_step_deg', 8.0)))
            if i == len(self.path_rel) - 1 and (pose_err(palm, goal)[0] < 0.02 or
                                                self.t_phase >= len(self.path_rel) + p.get('path_settle', 10)):
                self.set_phase('descend', step)
        elif ph == 'approach':
            goal = S @ self.G
            goal[2, 3] += p['pre_up_m']
            self.hand = p['approach_hand_frac'] * pre
            e = pose_err(palm, goal)
            if (e[0] < p['reach_tol_m'] * 1.5 and e[1] < p['reach_tol_deg'] * 1.5) or self.t_phase >= to['approach']:
                self.set_phase('descend', step)
        elif ph == 'descend':
            goal = S @ self.G
            goal[2, 3] -= p['descend_extra_m']
            self.hand = pre
            moved = np.linalg.norm(palm[:3, 3] - getattr(self, 'palm_prev', palm)[:3, 3])
            self.contact_k = self.contact_k + 1 if (m.get('grasp_force', 0) > 0.3 and moved < 0.002) else 0
            e = pose_err(palm, goal)
            contact_ok = self.contact_k >= p['descend_contact_steps'] and \
                e[0] < p.get('descend_contact_max_err_m', 1.0)    # v22: a fingertip touching the top is not a landing
            if (e[0] < p['reach_tol_m'] * p.get('descend_tol_scale', 0.6) and e[1] < p['reach_tol_deg']) or self.t_phase >= to['descend'] \
                    or contact_ok:
                self.S_close = S.copy()
                self.palm_close = palm.copy()
                self.palm_cmd = palm.copy()
                self.set_phase('close', step)
        elif ph == 'close':
            goal = self.palm_close
            if p.get('close_follow'):
                # v29: keep the landed palm pose in the bottle frame while the fingers close (the closing fingers
                # yaw/push the lying bottle; a world-fixed palm then ends up rotated on it and the index misses the lever)
                goal = S @ np.linalg.inv(self.S_close) @ self.palm_close
            a = min(1.0, (self.t_phase + 1) / p['close_steps'])
            hg = (1 - a) * pre + a * np.asarray(p['hand_grasp'])
            if p.get('close_index_late'):
                for f in p.get('late_fingers', [1]):   # v13: index (v15: + middle) stay open in the close, close in lift
                    hg[4 * f:4 * f + 4] = pre[4 * f:4 * f + 4]
            self.hand = self.guard(hg, trig, m)
            self.gf_k = getattr(self, 'gf_k', 0) + 1 if m.get('grasp_force', 0) > p.get('settle_force', 0.5) else 0
            settled = p.get('settle_early') and self.t_phase >= p['close_steps'] and self.gf_k >= 3
            if self.t_phase >= p['close_steps'] + p['settle_steps'] or settled:
                eg = pose_err(np.linalg.inv(S) @ palm, self.G)
                # v41 yaw-drift regrasp (privileged bottle pose): the closing fingers turned the lying bottle under
                # the palm by d about its vertical (x) axis -> open, back off, land again pre-rotated by -d
                L0 = np.linalg.inv(self.S_close) @ self.palm_close
                L1 = np.linalg.inv(S) @ palm
                dR = R.from_matrix(L1[:3, :3] @ L0[:3, :3].T).as_rotvec()
                d = float(dR[0])
                ytol = p.get('regrasp_yaw_deg')
                if ytol and abs(math.degrees(d)) > ytol and getattr(self, 'yaw_regrasps', 0) < p.get('regrasp_yaw_max', 1):
                    self.yaw_regrasps = getattr(self, 'yaw_regrasps', 0) + 1
                    self.G = self.G.copy()
                    self.G[:3, :3] = R.from_rotvec([-d * p.get('regrasp_yaw_gain', 1.0), 0, 0]).as_matrix() @ self.G[:3, :3]
                    self.canon_log.append(dict(yaw_regrasp_deg=round(math.degrees(d), 1)))
                    self.contact_k = 0
                    self.index_open = float(p.get('index_open0', 0.0))
                    self.set_phase('approach', step)
                elif p.get('regrasp_tol_m') and eg[0] > p['regrasp_tol_m'] and getattr(self, 'regrasps', 0) < p.get('regrasp_max', 1):
                    # v8 landing check: palm far from the author grasp in the bottle frame -> open, re-approach
                    self.regrasps = getattr(self, 'regrasps', 0) + 1
                    self.contact_k = 0
                    self.set_phase('approach', step)
                else:
                    self.G_act = np.linalg.inv(S) @ palm
                    self.S_lift0 = S.copy()
                    self.Scmd = S.copy()
                    if p.get('paired_carry'):
                        self.start_carry(S)
                    self.set_phase('aim' if p.get('paired_carry') else 'lift', step)
        elif ph == 'r_home':
            goal = self.home_step(step, palm)
            self.hand = pre
        elif ph in ('r_up', 'r_down', 'r_sweep', 'r_off'):
            goal = self.sweep_step(ph, step, S, palm, m, pre)
        elif ph == 'lift':
            Sg = self.S_lift0.copy(); Sg[2, 3] += p['lift_m'] * min(1.0, (self.t_phase + 1) / p['lift_steps'])
            self.Scmd = Sg
            goal = Sg @ self.G_act
            ha = np.asarray(p['hand_aim'], float).copy()
            if p.get('close_index_late'):
                b = min(1.0, (self.t_phase + 1) / p['lift_steps'])
                for f in p.get('late_fingers', [1]):
                    sl = slice(4 * f, 4 * f + 4)
                    ha[sl] = (1 - b) * pre[sl] + b * ha[sl]
            self.hand = self.guard(ha, trig, m)
            if self.t_phase >= p['lift_steps'] + 3:
                self.aim_T = aim_pose(self.plant_T, self.spray0_T, p, S_now=S)
                self.aim_pre = self.plant_detour(S)
                self.aim_stage = self.stage_pose(S)
                self.Scmd = S.copy()
                self.set_phase('aim', step)
        elif ph in ('aim', 'wait', 'press') and getattr(self, 'carry', None) is not None:
            c = self.carry
            goal = self.carry_goal(S, palm)
            maxl, maxr = max(maxl, p.get('path_lin_step', 0.02)), max(maxr, math.radians(p.get('path_rot_step_deg', 8.0)))
            ha = np.asarray(p['hand_aim'], float).copy()
            if ph != 'press':
                b = min(1.0, (self.t_phase + 1) / p['lift_steps']) if ph == 'aim' and p.get('close_index_late') else 1.0
                sl = slice(4, 8)
                ha[sl] = (1 - b) * pre[sl] + b * ha[sl]
                self.hand = self.guard(ha, trig, m)
            good = m.get('aimed') and m.get('hit_fraction', 1.0) >= p.get('press_min_hit', 0.0)
            near = c['err'][0] < p.get('carry_tol_m', .02) and c['err'][1] < p.get('carry_tol_deg', 8.0)
            if ph == 'aim' and self.t_phase + 1 >= .9 * c['n']:
                self.set_phase('wait', step)
            hf = m.get('hit_fraction', 0.0) if m.get('aimed') else 0.0
            if near and p.get('hit_relax') and hf >= (0.1 if self.t_phase >= 20 else 0.2 if self.t_phase >= 6 else 0.4 if self.t_phase >= 2 else 1.0):
                good = True         # v114: at the author's aim pose the water may hit with a part of the cone only (threshold 1/9)
            if p.get('hit_relax') and self.t_phase >= 20 and hf >= 0.3:
                good = True         # the arm cannot take our grasp all the way to the author's pose: water from where it stands
            if ph == 'wait' and m.get('armed') and good and trig <= 0.2 and (near or self.t_phase >= p.get('carry_wait', 15)):
                self.hold_hand = np.asarray(self.hand, float).copy()   # v113: press starts from the guarded (opened) hand that holds
                self.set_phase('press', step)                          # now; jumping back to hand_aim snapped the bottle out
            elif ph == 'wait' and self.t_phase >= p.get('carry_wait_max', 90):
                self.set_phase('done', step)
            elif ph == 'press':
                self.press_k += 1
                a = min(1.0, self.press_k / p['press_ramp'])
                if not m.get('aimed', False) and trig < 0.28:
                    a = 0.0; self.press_k = 0
                self.hand = (1 - a) * self.hold_hand + a * np.asarray(p['hand_press'])
                if p.get('press_boost') and a >= 1.0 and trig < 0.32:
                    self.boost = min(getattr(self, 'boost', 0.0) + p['press_boost'], p.get('press_boost_max', 0.6))
                if getattr(self, 'boost', 0.0) and a >= 1.0:
                    self.hand = self.hand.copy()
                    for f in (1, 2):
                        self.hand[4 * f] += self.boost; self.hand[4 * f + 2] += self.boost; self.hand[4 * f + 3] += self.boost
                if a == 0.0:
                    self.hand = self.hold_hand.copy()
                if self.t_phase >= to['press']:
                    self.set_phase('done', step)
        elif ph in ('aim', 'wait', 'press'):
            if ph == 'aim' and getattr(self, 'aim_bpath', None) is not None:
                self.aim_path = [B @ self.G_act for B in self.aim_bpath]
                self.aim_bpath = None
            apath = getattr(self, 'aim_path', None) if ph == 'aim' else None
            if apath is None and (ph == 'aim' or (p.get('press_while_moving') and getattr(self, 'aim_moving', False))):
                gate = p.get('aim_track_gate')      # v10: advance the bottle command only while the arm keeps up
                eg = pose_err(palm, self.Scmd @ self.G_act)
                self.gate_k = getattr(self, 'gate_k', 0) + 1
                if not gate or (eg[0] < gate[0] and eg[1] < gate[1]) or self.gate_k >= p.get('gate_patience', 10**6):
                    # v25: a steady tracking offset (sharpa ~3 cm) must not stall the aim: advance anyway after
                    # gate_patience held steps
                    self.gate_k = 0
                    tgt = self.aim_T
                    if getattr(self, 'aim_pre', None) is not None:
                        tgt = self.aim_pre
                    if getattr(self, 'aim_stage', None) is not None:
                        tgt = self.aim_stage
                    # v50: own speed for the carry (author palm p95 1.0-1.6 cm/step)
                    self.Scmd = step_towards(self.Scmd, tgt, p.get('aim_lin_step', maxl),
                                             math.radians(p.get('aim_rot_step_deg', p['max_rot_step_deg'])))
                    if tgt is not self.aim_T and pose_err(self.Scmd, tgt)[0] < 1e-3:
                        if tgt is getattr(self, 'aim_stage', None):
                            self.aim_stage = None
                        else:
                            self.aim_pre = None
            goal = self.Scmd @ self.G_act
            if apath is not None:
                ia = min(self.t_phase, len(apath) - 1)
                goal = apath[ia]
                maxl = max(maxl, p.get('path_lin_step', 0.02))
                maxr = max(maxr, math.radians(p.get('path_rot_step_deg', 8.0)))
            esc = p.get('aim_escape_m')
            if esc and ph == 'aim' and apath is None:
                # v39 arm-escape guard (robot state): the palm leaving its command means the arm IK slid onto
                # another branch near a joint limit; stop there and re-plan the aim from the bottle's actual pose
                # with the heading at the other end of the author band
                self.esc_k = getattr(self, 'esc_k', 0) + 1 if pose_err(palm, goal)[0] > esc else 0
                if self.esc_k >= 5 and getattr(self, 'escapes', 0) < 1:
                    self.escapes = getattr(self, 'escapes', 0) + 1
                    p2 = dict(p); lo, hi = p.get('aim_yaw_range', [15.0, 60.0]); p2['aim_yaw_range'] = [hi, hi]
                    self.aim_T = aim_pose(self.plant_T, self.spray0_T, p2, S_now=S)
                    self.aim_stage = self.aim_pre = None
                    self.Scmd = S.copy()
                    self.esc_k = 0
                    self.events.append((step, 'aim', 'escape_replan'))
                    goal = self.Scmd @ self.G_act
            if ph != 'press' and p.get('index_guard'):
                self.hand = self.guard(np.asarray(p['hand_aim'], float), trig, m)
            elif ph != 'press':
                # keep the index off the trigger until aimed: open it a bit if the trigger creeps up
                if trig > 0.18:
                    self.index_open = min(self.index_open + 0.05, p['index_release'])
                h = np.asarray(p['hand_aim'], float).copy()
                h[4] -= self.index_open; h[6] -= self.index_open; h[7] -= self.index_open
                self.hand = h
            if ph == 'aim':
                e = pose_err(self.Scmd, self.aim_T)
                ae = p.get('aim_early')   # v44: [m, deg] -> leave the aim as soon as the water ray is on the plant
                early = ae and m.get('aimed') and m.get('hit_fraction', 1.0) >= p.get('press_min_hit', 0.0) and \
                    trig <= 0.2 and e[0] < ae[0] and e[1] < ae[1] and getattr(self, 'aim_pre', None) is None and \
                    getattr(self, 'aim_stage', None) is None
                # v47: the command reached the aim pose and the palm has stopped (steady tracking offset): no
                # need to wait for the aim timeout
                ph_hist = self.__dict__.setdefault('aim_palm_hist', [])
                ph_hist.append(palm[:3, 3].copy())
                still = p.get('aim_still_exit') and e[0] < 1e-3 and e[1] < 0.5 and len(ph_hist) > 8 and \
                    np.linalg.norm(ph_hist[-1] - ph_hist[-9]) < p.get('aim_still_m', 0.002)
                # v52: the water ray is already on the plant on the way: press while the carry goes on
                hk = p.get('aim_early_hit')
                self.hit_k = getattr(self, 'hit_k', 0) + 1 if (hk is not None and m.get('aimed') and
                                                              m.get('hit_fraction', 0.0) >= hk and trig <= 0.2) else 0
                on_way = hk is not None and self.hit_k >= p.get('aim_early_k', 3) and \
                    getattr(self, 'aim_pre', None) is None and getattr(self, 'aim_stage', None) is None
                if on_way and p.get('press_while_moving'):
                    self.aim_moving = True
                if apath is not None:
                    done_p = ia == len(apath) - 1 and (pose_err(palm, goal)[0] < 0.02 or
                                                      self.t_phase >= len(apath) + p.get('path_settle', 10))
                    early = still = on_way = False
                    e = (1.0, 180.0)
                    if done_p or (m.get('aimed') and ia >= len(apath) - p.get('aim_path_early', 0)):
                        self.Scmd = S.copy()
                        if p.get('aim_path_mode') != 'bottle':
                            self.G_act = np.linalg.inv(S) @ goal
                        self.aim_path = None
                        self.set_phase('wait', step)
                elif (e[0] < 1e-3 and e[1] < 0.5 and pose_err(palm, goal)[0] < p['reach_tol_m']) or self.t_phase >= to['aim'] or early or still or on_way:
                    self.aim_palm_hist = []
                    self.set_phase('wait', step)
            elif ph == 'wait':
                good = m.get('aimed') and m.get('hit_fraction', 1.0) >= p.get('press_min_hit', 0.0)   # v25 aim margin
                if (m.get('armed') and good and trig <= 0.2) or \
                        (self.t_phase >= to['wait'] and (m.get('aimed') or not p.get('press_only_aimed'))):
                    self.set_phase('press', step)
                elif self.t_phase >= to['wait'] and getattr(self, 'reaims', 0) < p.get('reaim_max', 1):
                    # v24: never press unaimed (an unaimed pull is a failure): re-plan the aim from where the bottle is
                    self.reaims = getattr(self, 'reaims', 0) + 1
                    p2 = dict(p); p2['aim_noz_dist_m'] = p['aim_noz_dist_m'] * p.get('reaim_dist_scale', 0.8)
                    self.aim_T = aim_pose(self.plant_T, self.spray0_T, p2, S_now=S)
                    self.Scmd = S.copy()
                    self.set_phase('aim', step)
            else:
                self.press_k += 1
                a = min(1.0, self.press_k / p['press_ramp'])
                if not m.get('aimed', False) and (trig < 0.25 or p.get('release_unaimed')):
                    a = 0.0; self.press_k = 0      # lost aim before spraying: do not press (v25: release always)
                self.hand = (1 - a) * np.asarray(p['hand_aim']) + a * np.asarray(p['hand_press'])
                if p.get('press_boost') and a >= 1.0 and trig < 0.30 and m.get('aimed', False):
                    # v27: trigger short of the spray threshold while aimed -> keep curling index+middle (flex joints)
                    self.boost = min(getattr(self, 'boost', 0.0) + p['press_boost'], p.get('press_boost_max', 0.6))
                if getattr(self, 'boost', 0.0) and a >= 1.0:
                    self.hand = self.hand.copy()
                    for f in (1, 2):
                        self.hand[4 * f] += self.boost; self.hand[4 * f + 2] += self.boost; self.hand[4 * f + 3] += self.boost
                if a == 0.0 and p.get('index_guard'):
                    self.hand = self.guard(np.asarray(p['hand_aim'], float), trig, m)
                if self.t_phase >= to['press']:
                    self.set_phase('done', step)
        ki = p.get('track_integral', 0.0)
        if ki and self.phase in ('approach', 'descend'):
            # v26: steady arm tracking offset (reach-limited wrist) -> integrate the position error into the command
            self.i_err = np.clip(getattr(self, 'i_err', np.zeros(3)) + ki * (goal[:3, 3] - palm[:3, 3]),
                                 -p.get('track_integral_max_m', 0.03), p.get('track_integral_max_m', 0.03))
            goal = goal.copy(); goal[:3, 3] += self.i_err
        elif ki and self.phase == 'close':
            pass                                    # keep the command where the palm landed
        if self.phase in ('aim', 'wait', 'press') and p.get('aim_lin_step'):
            maxl = max(maxl, p['aim_lin_step'])
            maxr = max(maxr, math.radians(p.get('aim_rot_step_deg', p['max_rot_step_deg'])))
        self.palm_cmd = step_towards(self.palm_cmd, goal, maxl, maxr)
        self.palm_prev = palm
        self.t_phase += 1
        pose = T_pose(self.palm_cmd)
        a = np.asarray(s_meas, dtype=np.float64).copy()   # left arm/hand: measured t0 state
        a[:3] = pose[:3]
        a[3:6] = R.from_quat(pose[[4, 5, 6, 3]]).as_rotvec()
        a[6:26] = self.hand
        return a


class ReplayActions:
    """Replay of recorded EEF52 actions; the last action is held for replay_tail steps. Open loop (dataset check), or with replay_follow = k: closed loop
    about the recording (new finger commands of natural_fix.py): the palm command is shifted so that the bottle follows its recorded path while the hand
    carries it, and so that the hand keeps its place on the bottle while it stands still; the index pushes on until the trigger is where it was."""
    def __init__(self, params, row, spray0_T):
        z = np.load(row['actions'])
        self.a = z['action'].astype(np.float64)
        self.tail = params.get('replay_tail', 15)
        self.phase, self.events, self.grasp_src, self.canon_log, self.aim_T = 'approach', [], row['episode'], [], spray0_T
        self.k, self.kp = params.get('replay_follow', 0.0), params.get('replay_press', 0.0)
        self.dmax = params.get('replay_press_max', .5)
        if self.k:
            self.obj, self.trig, self.C, self.d = [pose_T(x) for x in z['obj']], z['trig'], np.eye(4), 0.0
            self.pull = LV.pull_start(self.trig)
            self.ix = {x: z['ix_' + x] for x in ('p', 'local', 'pos', 'rot', 'joint', 'axis', 'lo', 'hi')} if 'ix_p' in z.files and params.get('replay_track') else None
            f = int(z['ix_finger']) if 'ix_finger' in z.files else 1        # finger on the trigger (1 index, 2 middle)
            self.j0, self.fs = 4 * f, slice(6 + 4 * f, 10 + 4 * f)
            self.wide = float(z['ix_wide']) if 'ix_wide' in z.files else -.002      # what the plan lacks of 8 mm of fingertip over the lever edge
            self.lift = int(np.argmax(z['obj'][:, 2] > z['obj'][0, 2] + .008)); self.b, self.y = 0., None
            self.ix0 = self.lift if params.get('replay_track') == 'hold' else max(self.lift, self.pull - 18)      # hold: the finger waits in front of the lever
            p = z['obj'][:, :3]
            v = np.linalg.norm(np.diff(p, axis=0, prepend=p[:1]), axis=1)
            self.moving = np.array([v[max(0, i - 2):i + 3].max() > 1e-3 for i in range(len(p))]) | (p[:, 2] > p[0, 2] + .008)

    def point(self, q):
        x, Rm, p = self.ix, np.eye(3), np.zeros(3)
        for pos, rot, j, ax in zip(x['pos'], x['rot'], x['joint'], x['axis']):
            p = p + Rm @ pos; Rm = Rm @ rot
            if j >= 0:
                Rm = Rm @ R.from_rotvec(ax * q[j - self.j0]).as_matrix()
        return p + Rm @ x['local']

    def index_ik(self, tgt, q0):
        """index joints (4) that bring the pressing point to tgt (palm frame), near the planned ones"""
        x, q = self.ix, q0.copy()
        lo, hi = np.maximum(x['lo'], [-.25, -9, -.05, -.05]) + .01, x['hi'] - .01
        for _ in range(12):
            Rm, p, J, O = np.eye(3), np.zeros(3), [], []
            for pos, rot, j, ax in zip(x['pos'], x['rot'], x['joint'], x['axis']):
                p = p + Rm @ pos; Rm = Rm @ rot
                if j >= 0:
                    J.append(Rm @ ax); O.append(p); Rm = Rm @ R.from_rotvec(ax * q[j - self.j0]).as_matrix()
            e = p + Rm @ x['local']
            n = len(J)
            Jm = np.array([np.cross(a, e - o) for a, o in zip(J, O)]).T
            w = .012 * np.array([1, 1, 1, 1.])[:n]
            q[:n] = np.clip(q[:n] + np.clip(np.linalg.solve(Jm.T @ Jm + np.diag(w ** 2), Jm.T @ (tgt - e) + w ** 2 * (q0[:n] - q[:n])), -.3, .3), lo[:n], hi[:n])
        return q

    def act(self, step, s_meas, S, m):
        if step >= len(self.a) + self.tail:
            self.phase = 'done'
        i = min(step, len(self.a) - 1)
        a = self.a[i].copy()
        if not self.k:
            return a
        E = self.obj[i] @ np.linalg.inv(S)
        want, g = (E @ self.C, self.k) if self.moving[i] else (np.linalg.inv(E), .3)      # carry: bring the bottle back to its path; standing: go where it is
        D = want @ np.linalg.inv(self.C)
        rv = R.from_matrix(D[:3, :3]).as_rotvec() * g
        P = a[:3] @ self.C[:3, :3].T + self.C[:3, 3]                                     # turn about the palm, so that rotations do not swing it
        t = ((D[:3, :3] @ P + D[:3, 3]) - P) * g
        t *= min(1., .006 / (np.linalg.norm(t) + 1e-9)); rv *= min(1., .03 / (np.linalg.norm(rv) + 1e-9))
        X = np.eye(4); X[:3, :3] = R.from_rotvec(rv).as_matrix(); X[:3, 3] = P + t - X[:3, :3] @ P
        self.C = X @ self.C
        a[:3] = self.C[:3, :3] @ a[:3] + self.C[:3, 3]
        a[3:6] = (R.from_matrix(self.C[:3, :3]) * R.from_rotvec(a[3:6])).as_rotvec()
        now = float(m.get('trigger', 0.0))
        if i >= self.pull:
            self.d = float(np.clip(self.d + self.kp * (max(self.trig[i], .1) + .03 - now), -.3, self.dmax))
        else:                       # before the pull: give way when the trigger is further in than in the recording
            self.d = float(np.clip(self.d + (-.8 * (now - self.trig[i] - .03) if now > self.trig[i] + .03 else .02 if self.d < 0 else 0.), -.4, 0.))
        if self.ix is not None and i >= self.ix0:          # the pressing point follows its planned path in the frame of the bottle as it is now
            self.b = min(1., self.b + .2)
            Pn = self.palm_fn()
            Rp, pp = Pn[:3, :3], Pn[:3, 3]
            f = S[:3, :3].T @ (Rp @ self.point(a[self.fs]) + pp - S[:3, 3])        # planned finger on the real hand, bottle frame
            y = float(np.clip(f[1], LV.Y_MIN, LV.Y_MAX))     # any place along the lever will do
            if self.ix0 < self.pull - 8:                     # chosen while waiting, kept during the pull
                y = float(np.clip(y, .012, .038))
                self.y = y if self.y is None else self.y if i >= self.pull - 5 else .8 * self.y + .2 * y
                y = self.y
            th = min(self.trig[min(i, len(self.trig) - 1)], .45) + .05 + .3 * self.d if i >= self.pull else 0.
            p = LV.front(y, th) + [0, 0, float(np.interp(i, [self.pull - 5, self.pull], [LV.HOVER, 0.]))]
            p[0] = max(f[0], self.ix['p'][i][0] + self.wide)        # far enough over the lever
            t = Rp.T @ (S[:3, :3] @ p + S[:3, 3] - pp)
            a[self.fs] += self.b * (self.index_ik(t, a[self.fs].copy()) - a[self.fs])
        else:
            lo = np.minimum(a[self.fs], [-.15, -9, -.08, -.08])         # giving way does not bend the finger backwards
            a[[self.fs.start, self.fs.start + 2, self.fs.start + 3]] += np.array([1., .7, .5]) * self.d
            a[self.fs] = np.maximum(a[self.fs], lo)
        return a


class PairedSkill:
    """t50_paired.py (demo of the same layout + tuned parameters) served by a MuJoCo python; closed loop on the live state."""
    proc = None

    def __init__(self, params, row, spray0_T, plant0, hand):
        import subprocess
        d = Path(params['paired_dir'])
        self.did = int(row['episode'][1:])
        rd = params.get('paired_round')
        if rd is None:           # best tuned candidate not listed in paired_skip ({episode: [rounds already failed]})
            skip = (params.get('paired_skip') or {}).get(row['episode'], [])
            c = [json.loads(f.read_text()) for f in sorted(d.glob(f'{self.did}_r*.json'))]
            c = [x for x in c if x['round'] not in skip]
            if not c:
                raise RuntimeError(f'no tuned parameters for {row["episode"]}')
            rd = min(c, key=lambda x: (-min(x['good']), sum(x['J'])))['round']
        self.table_z, self.plant0, self.hand = float(row['table_full'][2]), plant0, hand
        if PairedSkill.proc is None or PairedSkill.proc.poll() is not None:
            env = dict(PATH='/usr/bin:/bin', HOME=os.environ.get('TMPDIR', '/tmp'), OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
            PairedSkill.proc = subprocess.Popen([params['paired_python'], '-W', 'ignore', str(Path(__file__).with_name('t50_paired.py')), 'serve',
                                                 '--hand', hand, '--out', str(d)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        self.phase, self.events, self.grasp_src = 'start', [], f'paired r{rd}'
        self.canon_log, self.aim_T, self.round, self.started = [dict(round=rd)], spray0_T, rd, False
        self.info = json.loads((d / f'{self.did}_r{rd}.json').read_text())
        self.canon_log[0].update(turn=self.info.get('turn_only'), spin_deg=self.info.get('spin_deg', 0.0))
        self.then = None

    def call(self, **k):
        PairedSkill.proc.stdin.write(json.dumps(k, default=lambda x: np.asarray(x).tolist()) + '\n')
        PairedSkill.proc.stdin.flush()
        o = json.loads(PairedSkill.proc.stdout.readline())
        if 'error' in o:
            raise RuntimeError(o['error'])
        return o

    def act(self, step, s_meas, S, m):
        if self.then is not None:       # turned bottle: the v74 grasp + paired carry takes over (back to the t0 palm pose first)
            a = self.then.act(step, s_meas, S, m)
            self.phase, self.aim_T = self.then.phase, self.then.aim_T
            return a
        if getattr(self, 'palm0', None) is None:
            self.palm0 = pose_T(self.palm_fn())
        o7 = T_pose(S)
        palm = pose_T(self.palm_fn())
        st = dict(obj=o7, plant=self.plant0, palm=np.r_[palm[:3, 3], R.from_matrix(palm[:3, :3]).as_rotvec()], hand=s_meas[6:26],
                  trig=max(0.0, float(m.get('trigger', 0.0))), table_z=self.table_z)
        if not self.started:
            self.call(op='start', did=self.did, round=self.round, st=st)
            self.started = True
        o = self.call(op='act', st=st)
        if o['stage'] != self.phase:
            self.events.append((step, self.phase, o['stage']))
            self.phase = o['stage']
        self.aim_T = pose_T(np.asarray(o['goal']))
        if o['last'] and self.info.get('turn_only'):
            self.then = self.next_skill(S)
            self.then.events, self.then.palm0, self.then.palm_cmd = self.events, self.palm0, pose_T(self.palm_fn())
            self.then.canon_log = self.canon_log
            self.then.set_phase('r_home', step)
            self.phase = 'r_home'
        elif o['last']:
            self.phase = 'done'
        a = np.asarray(s_meas, dtype=np.float64).copy()
        a[:26] = o['cmd']
        return a


class Recorder(SubstepRecorder):
    """t50's packaged (older) trace has no latest_substep_fields: read a native snapshot after every substep."""
    FIELDS = SubstepRecorder.FIELDS + ('physx_task_articulation_root_state', 'physx_task_articulation_dof_position',
                                       'physx_task_rigid_body_state')

    def _cb(self, index, count):
        snap = self.env._physx_ground_truth_trace.snapshot()
        self.rows.append({k: np.asarray(snap[k]).copy() for k in self.FIELDS if k in snap})


class RawRecorder:
    """One raw episode with the information of the public PhysX set: frame t = measured state BEFORE action t, action t = the
    controller command after step t. Format of evodex skills/rec50.py (input of scripted/t50_to_lerobot.py)."""
    KEYS = ['physx_control_step', 'physx_robot_joint_position', 'physx_robot_joint_valid', 'physx_robot_joint_velocity', 'physx_robot_root_state',
            'physx_robot_root_valid', 'physx_sim_time', 'physx_task_articulation_dof_position', 'physx_task_articulation_dof_valid',
            'physx_task_articulation_dof_velocity', 'physx_task_articulation_root_state', 'physx_task_articulation_root_valid',
            'physx_task_rigid_body_state', 'physx_task_rigid_body_valid', 'physx_tcp_state', 'physx_tcp_valid']
    BODY = ['/World/Task/link_2/link_2', '/World/Task/plant/plant', '/World/Task/table/table']
    PROPRIO = ('tcp_pose', 'gripper_pose', 'spray_ori_pose', 'plant_ori_pose', 'table_delta_height')

    def __init__(self, env):
        self.env, self.F, self.C, self.stage = env, [], [], []
        self.obs = env._compute_observation()

    def frame(self):
        s = self.env._physx_ground_truth_trace.snapshot()
        o = {k: np.asarray(s[k]).copy() for k in self.KEYS}
        for k, a in (('physx_task_rigid_body_state', 'physx_task_articulation_root_state'), ('physx_task_rigid_body_valid', 'physx_task_articulation_root_valid')):
            if len(o[k]) == 2:      # the public set also lists the bottle first among the rigid bodies (same values)
                o[k] = np.concatenate([o[a][:1], o[k]])
        o['state'] = np.concatenate([np.asarray(self.obs['state'][k], float).reshape(-1) for k in self.PROPRIO])
        assert o['state'].shape == (42,) and o['physx_task_rigid_body_state'].shape == (3, 13)
        self.F.append(o)

    def command(self, obs, stage):
        self.obs = obs
        s = self.env._physx_ground_truth_trace.snapshot()
        self.C.append([np.asarray(s[k]).copy() for k in ('physx_command_tcp_pose', 'physx_command_hand', 'physx_pose_commanded')])
        self.stage.append(stage)

    def save(self, ep_dir, meta):
        n = len(self.C)
        c = [np.stack([x[i] for x in self.C]) for i in range(3)]
        np.savez_compressed(ep_dir / 'raw.npz', command_tcp_pose=c[0], command_hand=c[1], pose_commanded=c[2], stage=np.array(self.stage),
                            **{k: np.stack([f[k] for f in self.F[:n]]) for k in self.F[0]})
        env = self.env
        jn = {s: list(env._robots[s].joint_names) for s in ('right', 'left')}
        order = {s: [jn[s][i] for i in env._hand_joint_ids[s]] for s in jn}
        jdump(ep_dir / 'raw.json', dict(meta, frames=n, task=TASK, robot_joint_names=jn, hand_control_order=order, rigid_body_names=self.BODY,
              rigid_body_sources=['physx_tensor_view'] * 3, articulation_names=[self.BODY[0]], articulation_dof_names={self.BODY[0]: ['joint_0']},
              control_dt=float(env._control_dt), physics_dt=float(env._physics_dt), n_substeps=int(env._n_substeps), environment_class=type(env).__module__))


_ORIGIN_FN = {}


def reset_episode_t50(env, wrapped, contract, seed, ep_out):
    """common.reset_episode, re-entrant: task_contracts.initialize swaps the origin module's
    _contact_penetration_summary for a compiled copy (no source), so a second initialize in the same process fails
    at inspect.getsource. Restore the packaged original before every reset (behaviour per episode unchanged)."""
    import importlib
    from handson.evaluation import task_contracts
    impl = json.loads((Path(task_contracts.__file__).with_name('origin_implementations.json')).read_text()).get(TASK)
    mod = importlib.import_module(impl['module']) if impl else None
    if mod is not None:
        if 'fn' not in _ORIGIN_FN:
            _ORIGIN_FN['fn'] = mod._contact_penetration_summary
        mod._contact_penetration_summary = _ORIGIN_FN['fn']
    return reset_episode(env, wrapped, contract, seed, ep_out)


def env_metrics(env):
    m = {}
    try:
        am = env._c04_spray_aim_metrics()
        m.update(aimed=bool(am['aimed']), hit_fraction=float(am['water_hit_fraction']), fwd_z=float(am['spray_forward_z']))
    except Exception:
        m['aimed'] = False
    r = env._physics_dof_position('joint_0')
    m['trigger'] = float(r[0]) if r else float('nan')
    m['armed'] = bool(env._c04_trigger_armed)
    m['grasp_force'] = float(env._c04_grasp_contact_force())
    m['trigger_force'] = float(env._c04_trigger_contact_force())
    m['phase_env'] = str(env._c04_trigger_phase)
    m['emitting'] = bool(env._c04_water_emitting)
    return m


def apply_author_layout(env, row):
    """Write the author's recorded t0 spray/plant/table states (and trigger) into the live scene after the seeded
    reset. Needed because the task's layout sampler rejects candidates against the live robot body points, which
    differ by hand and by the previous episode's end pose, so the same reset seed can give another layout."""
    trace = env._physx_ground_truth_trace
    schema = trace.schema()
    phys = schema['physx']
    snap = {k: np.asarray(v).copy() for k, v in trace.snapshot().items()}
    rb = snap['physx_task_rigid_body_state']
    for i, n in enumerate(phys.get('rigid_body_names', [])):
        for key, val in (('plant/plant', row['plant_full']), ('table/table', row['table_full']), ('link_2/link_2', row['spray_full'])):
            if n.endswith(key):
                rb[i, :len(val)] = val
    for i, n in enumerate(phys.get('articulation_names', [])):
        if n.endswith('link_2/link_2'):
            snap['physx_task_articulation_root_state'][i, :13] = row['spray_full']
            snap['physx_task_articulation_dof_position'][i, 0] = row['trigger0']
            if 'physx_task_articulation_dof_velocity' in snap:
                snap['physx_task_articulation_dof_velocity'][i, 0] = 0.0
    if row.get('robot_q') is not None:       # replay check: recorded first-frame robot joints too
        snap['physx_robot_joint_position'][:] = np.asarray(row['robot_q'])
        snap['physx_robot_joint_velocity'][:] = np.asarray(row['robot_qd'])
        for k in ('physx_robot_joint_target', 'physx_robot_joint_target_valid'):
            snap.pop(k, None)
    counts = trace.restore(snap, schema, sync=True)
    after = trace.snapshot()
    err = {}
    for i, n in enumerate(phys.get('rigid_body_names', [])):
        for key, val in (('plant/plant', row['plant_full']), ('table/table', row['table_full'])):
            if n.endswith(key):
                err[key] = float(np.linalg.norm(np.asarray(after['physx_task_rigid_body_state'])[i, :3] - np.asarray(val[:3])))
    for i, n in enumerate(phys.get('articulation_names', [])):
        if n.endswith('link_2/link_2'):
            err['spray'] = float(np.linalg.norm(np.asarray(after['physx_task_articulation_root_state'])[i, :3] - np.asarray(row['spray_full'][:3])))
    env._refresh_object_poses()
    return dict(restore_counts={k: int(v) for k, v in counts.items()}, restore_pos_err_m=err)


def spray_geometry(env, spray_T):
    """Bounds of every geometry prim under the spray-bottle root, in the bottle (articulation root) frame."""
    from pxr import Usd, UsdGeom
    out = {}
    inv = np.linalg.inv(spray_T)
    root = env._stage.GetPrimAtPath('/World/Task/link_2')
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                     UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide])
    for q in Usd.PrimRange(root):
        if not q.IsA(UsdGeom.Gprim):
            continue
        bb = cache.ComputeWorldBound(q)
        rng = bb.GetRange()
        if rng.IsEmpty():
            continue
        lo, hi = np.asarray(rng.GetMin()), np.asarray(rng.GetMax())
        M = np.asarray(bb.GetMatrix()).T
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        corners = (M[:3, :3] @ corners.T).T + M[:3, 3]
        loc = (inv[:3, :3] @ corners.T).T + inv[:3, 3]
        out[str(q.GetPath())] = dict(type=q.GetTypeName(), purpose=str(UsdGeom.Imageable(q).ComputePurpose()),
                                     lo=loc.min(0).round(4).tolist(), hi=loc.max(0).round(4).tolist())
    return out


# skill phase at whose start the frame for the same author reference event (reference/ref_<event>_main.png) is taken
REF_EVENT = {'descend': 'approach', 'close': 'grasp', 'aim': 'lift', 'wait': 'aim', 'press': 'press'}
TIP_BODIES = [f'right_finger{f}_link4' for f in range(1, 6)]


def run_episode(env, wrapped, contract, seed, params, ep_dir, max_steps, png=False, job=None, layout=None, png_events=None,
                video_every=0):
    from handson.eef52 import EEF52Control, live_state
    ep_dir.mkdir(parents=True, exist_ok=True)
    reset_episode_t50(env, wrapped, contract, seed, ep_dir)
    trace = env._physx_ground_truth_trace
    schema = trace.schema()['physx']
    ia = [i for i, n in enumerate(schema.get('articulation_names', [])) if n.endswith('link_2/link_2')][0]
    bodies = list(schema.get('rigid_body_names', []))
    ip = [i for i, n in enumerate(bodies) if n.endswith('plant/plant')][0]
    seeded = trace.snapshot()
    seeded_spray = np.asarray(seeded['physx_task_articulation_root_state'])[ia, :7].astype(np.float64).copy()
    seeded_plant = np.asarray(seeded['physx_task_rigid_body_state'])[ip, :7].astype(np.float64).copy()
    layout_info = apply_author_layout(env, layout) if layout is not None else None
    snap0 = {k: np.asarray(v).copy() for k, v in trace.snapshot().items()}
    np.savez_compressed(ep_dir / 't0_state.npz', **snap0)
    s0 = np.asarray(live_state(env)[0], dtype=np.float64)
    spray0 = snap0['physx_task_articulation_root_state'][ia, :7].astype(np.float64)
    plant0 = snap0['physx_task_rigid_body_state'][ip, :7].astype(np.float64)
    env._refresh_object_poses()
    role_spray0 = np.asarray(env._pose_for_role('target'), dtype=np.float64)
    geometry = spray_geometry(env, pose_T(spray0)) if not (ep_dir.parent / 'geometry.json').exists() else None
    if geometry:
        jdump(ep_dir.parent / 'geometry.json', geometry)
    params = dict(params, _episode=(layout or {}).get('episode'))
    pb = DR.select_bin(params, heading_deg(pose_T(spray0)))
    if pb.get('method') == 'replay':
        skill = ReplayActions(pb, layout, pose_T(spray0))
        skill.palm_fn = lambda: pose_T(body_world(env, 'right', 'right_palm_link'))
    elif pb.get('method') == 'paired':
        skill = PairedSkill(pb, layout, pose_T(spray0), plant0, params['_hand'])
        skill.palm_fn = lambda: body_world(env, 'right', 'right_palm_link')
        skill.next_skill = lambda S: Skill(env, dict(params['_then'], _episode=params['_episode'], sweep=False), S, pose_T(plant0))
    elif pb.get('method') == 'follow':       # v100: follow the nearest author demo (commands), same code for all hands
        pb['f_lib'] = pb['f_lib'].replace('{hand}', params['_hand'])
        skill = FollowSkill(lambda: pose_T(body_world(env, 'right', 'right_palm_link')), pb, pose_T(spray0), pose_T(plant0),
                            lambda pl, s0T, p, S: aim_pose(pl, s0T, p, S_now=S))
    else:
        skill = Skill(env, params, pose_T(spray0), pose_T(plant0))
    ctl = EEF52Control(env)
    rec = Recorder(env)
    cols = {k: [] for k in ('action', 'sub_target', 'sub_q', 'sub_qd', 'q', 'qd', 'spray', 'plant', 'trigger', 'aimed',
                            'armed', 'grasp_force', 'trigger_force', 'emitting', 'hit_fraction', 'phase', 'stage', 'palm', 'tips')}
    first_success, info, failure = None, {}, None
    if (png or video_every) and job is not None:
        from handson.evaluation.cameras import render_probe
        from handson.evaluation.native import capture
    rendered = set()
    S = pose_T(spray0)
    m = env_metrics(env)
    k = -1
    raw = RawRecorder(env) if params.get('record_raw') else None
    for k in range(max_steps):
        a = skill.act(k, s0, S, m)
        if raw:
            raw.frame()
        obs, _, term, trunc, info = ctl.step(a)
        if raw:
            raw.command(obs, skill.phase)
        sub = rec.pop()
        m = env_metrics(env)
        spray = sub['physx_task_articulation_root_state'][-1][ia, :7].astype(np.float64)
        S = pose_T(spray)
        cols['action'].append(a.astype(np.float32))
        cols['sub_target'].append(sub['physx_robot_joint_target'].astype(np.float32))
        cols['sub_q'].append(sub['physx_robot_joint_position'].astype(np.float32))
        cols['sub_qd'].append(sub['physx_robot_joint_velocity'].astype(np.float32))
        cols['q'].append(sub['physx_robot_joint_position'][-1].astype(np.float32))
        cols['qd'].append(sub['physx_robot_joint_velocity'][-1].astype(np.float32))
        cols['spray'].append(spray.astype(np.float32))
        cols['plant'].append(sub['physx_task_rigid_body_state'][-1][ip, :7].astype(np.float32))
        for key in ('trigger', 'aimed', 'armed', 'grasp_force', 'trigger_force', 'emitting', 'hit_fraction'):
            cols[key].append(m.get(key, np.nan))
        cols['phase'].append(PHASES.index(skill.phase) if skill.phase in PHASES else -1)
        cols['stage'].append(skill.phase)
        cols['palm'].append(body_world(env, 'right', 'right_palm_link').astype(np.float32))
        cols['tips'].append(np.stack([body_world(env, 'right', b) for b in TIP_BODIES]).astype(np.float32))
        if video_every and job is not None and k % video_every == 0:
            # comparison video: main (front) camera only, downscaled JPEG every video_every steps
            from PIL import Image
            imgs = render_probe(env, job, ep_dir, k + 1, seed, 'video', capture, save_png=False)
            vd = ep_dir / 'video_frames'; vd.mkdir(parents=True, exist_ok=True)
            im = Image.fromarray(imgs['main']); im.thumbnail((640, 640))
            im.save(vd / f'f{k:04d}.jpg', quality=85)
        ev = REF_EVENT.get(skill.phase)
        if png and ev and ev not in rendered and (png_events is None or ev in png_events):
            rendered.add(ev)
            render_probe(env, job, ep_dir, k + 1, seed, ev, capture)
        if info.get('succeed', False) and first_success is None:
            first_success = k + 1
            break
        if info.get('failed', False) or trunc or skill.phase == 'done':
            failure = info.get('terminal_reason') or ('skill_timeout' if skill.phase == 'done' else 'truncated')
            if info.get('failed', False) and not info.get('terminal_reason'):
                failure = 'sprayed_off_target'
            break
    rec.close()
    if png and job is not None and (png_events is None or 'end' in png_events):
        render_probe(env, job, ep_dir, k + 1, seed, 'end', capture)
    arr = {key: np.asarray(v) for key, v in cols.items()}
    success = first_success is not None
    n = len(arr['spray'])
    summary = dict(
        seed=int(seed), success=success, first_success_step=first_success, steps=k + 1,
        failure=None if success else (failure or 'skill_timeout'), last_phase=skill.phase, phase_events=skill.events, grasp_src=skill.grasp_src, canon=skill.canon_log, regrasps=getattr(skill, 'regrasps', 0),
        spray0=spray0.tolist(), plant0=plant0.tolist(), role_spray0=role_spray0.tolist(),
        seeded_spray0=seeded_spray.tolist(), seeded_plant0=seeded_plant.tolist(), author_layout=layout_info,
        author_episode=(layout or {}).get('episode'),
        spray_lift_max_m=float(arr['spray'][:, 2].max() - spray0[2]) if n else None,
        max_trigger=float(np.nanmax(arr['trigger'])) if n else None,
        max_grasp_force=float(np.nanmax(arr['grasp_force'])) if n else None,
        ever_armed=bool(np.any(arr['armed'])) if n else False, ever_aimed=bool(np.any(arr['aimed'])) if n else False,
        ever_emitting=bool(np.any(arr['emitting'])) if n else False,
        aim_err=list(pose_err(pose_T(arr['spray'][-1].astype(np.float64)), skill.aim_T)) if n else None)
    np.savez_compressed(ep_dir / 'rollout.npz', seed=seed, success=success,
                        first_success_step=-1 if first_success is None else first_success,
                        s0=s0, spray0=spray0, plant0=plant0, phase_names=np.array(PHASES), aim_T=skill.aim_T,
                        params=json.dumps({k: v for k, v in params.items() if not k.startswith('_')}), **arr)
    jdump(ep_dir / 'summary.json', summary)
    if raw and success:
        c0 = (skill.canon_log or [{}])[0]
        raw.save(ep_dir, dict(success=True, hand_type=params['_hand'], episode=(layout or {}).get('episode'), reset_seed=int(seed),
                              construction_seed=(layout or {}).get('construction_seed'), skill=f"t50 {params.get('version', '')} {params.get('method', 'v74 grasp + paired carry')}",
                              paired_round=c0.get('round'), spin_deg=c0.get('spin_deg', 0.0), turn=c0.get('turn')))
    return summary


def run_queue(a, env, wrapped, contract, params, rows_by, job):
    """Collection: take the most promising tuned candidate (main part good in >= 3 of 8 hypotheses) of a layout without a
    success; <queue>/claim/<ep>_r<k> keeps parallel processes apart, <queue>/ok/<ep> marks a layout as done."""
    q = a.queue
    (q / 'ok').mkdir(exist_ok=True); (q / 'claim').mkdir(exist_ok=True)
    n = ok = 0
    t_idle = time.monotonic()
    while time.monotonic() - t_idle < a.queue_idle_min * 60 and not (q / 'STOP').exists():
        c = []
        for f in q.glob('*_r*.json'):
            d = json.loads(f.read_text())
            if d['id'] in rows_by and (d['good'][-1] >= 3 or d.get('turn_only') and max(d['J']) < 15) and not (q / 'ok' / str(d['id'])).exists() and not (q / 'claim' / f.stem).exists():
                c.append((d['round'] // 10 % 4, 0, -d['good'][-1], sum(d['J']), d['id'], d['round'], f.stem))
            elif d['id'] in rows_by and d.get('turn_only') and not (q / 'ok' / str(d['id'])).exists():
                # the same turn, then the grasp + carry with other settings (then_list)
                for v in range(1, len(params.get('_thens') or [])):
                    if not (q / 'claim' / f'{f.stem}.v{v}').exists():
                        c.append((d['round'] // 10 % 4, v, -d['good'][-1], sum(d['J']), d['id'], d['round'], f'{f.stem}.v{v}'))
        got = None
        for x in sorted(c):
            try:
                os.close(os.open(q / 'claim' / x[6], os.O_CREAT | os.O_EXCL)); got = x
                break
            except FileExistsError:
                continue
        if got is None:
            time.sleep(10)
            continue
        did, rd, var = got[4], got[5], got[1]
        row = rows_by[did]
        t = time.monotonic()
        try:
            r = run_episode(env, wrapped, contract, row['reset_seed'], dict(params, paired_round=rd, _then=(params.get('_thens') or [None])[var]), a.out / f'ep{n:03d}_{did}_r{rd}v{var}', a.max_steps, layout=row)
        except Exception as exc:
            r = dict(seed=row['reset_seed'], success=False, failure=f'error: {exc!r}', last_phase='error', author_episode=row['episode'])
            print(traceback.format_exc(), flush=True)
        n += 1; ok += bool(r['success'])
        r.update(wall_s=time.monotonic() - t, round=rd, hyps=-got[2], J=got[3], then=var)
        if r['success']:
            (q / 'ok' / str(did)).write_text(str(a.out / f'ep{n - 1:03d}_{did}_r{rd}v{var}'))
        with open(a.out / 'results.jsonl', 'a') as fh:
            fh.write(json.dumps(r, default=str) + '\n')
        print('T50 Q', n, did, f'r{rd}v{var}', 'OK' if r['success'] else r['failure'], r.get('steps'), f'total ok {ok}', flush=True)
        t_idle = time.monotonic()
    print(f'T50 DONE {a.hand} {ok}/{n}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--seeds', required=True, help='comma list of reset seeds, or @layouts.json[start:end]')
    ap.add_argument('--params', default=None, help='JSON {"common": {...}, "<hand>": {...}} overriding DEFAULT')
    ap.add_argument('--max-steps', type=int, default=320)
    ap.add_argument('--png', type=int, default=0, help='render phase PNGs for the first N episodes (enables cameras)')
    ap.add_argument('--author', required=True, help='author_t50.json')
    ap.add_argument('--retarget', required=True, help='retarget_{hand}.json')
    ap.add_argument('--variants', default=None, help='JSON list of param overrides; every seed runs every variant')
    ap.add_argument('--video-every', type=int, default=0, help='save a front-camera JPEG every N steps (0 = off)')
    ap.add_argument('--png-events', default=None, help='comma list of events to render (default: all)')
    ap.add_argument('--layout', default='author', choices=['author', 'seed'],
                    help='author: seeded reset, then the author t0 object states are written (exact author layout)')
    ap.add_argument('--queue', type=Path, default=None, help='paired_dir: run tuned candidates as t50_paired.py tune writes them')
    ap.add_argument('--queue-idle-min', type=float, default=25)
    ap.add_argument('--stop-after-success', type=int, default=0, help='stop once this many successes (collection)')
    a = ap.parse_args()
    params = json.loads(json.dumps(DEFAULT))
    if a.params:
        over = json.loads(Path(a.params).read_text())
        params.update(over.get('common', {}))
        params.update(over.get(a.hand, {}))
    params['_hand'] = a.hand
    if params.get('then_list'):         # parameter files of the skill that follows a turn_only candidate; tried in this order
        params['_thens'] = []
        for t in params['then_list']:
            tp, over = json.loads(json.dumps(DEFAULT)), json.loads(Path(t['file']).read_text())
            tp.update(over.get('common', {})); tp.update(over.get(a.hand, {})); tp.update(t.get('set', {})); tp['_hand'] = a.hand
            params['_thens'].append(load_author(tp, a.author, a.retarget.format(hand=a.hand)))
    params_raw = json.loads(json.dumps(params))
    load_author(params, a.author, a.retarget.format(hand=a.hand))
    variants = [None]
    if a.variants:
        variants = json.loads(Path(a.variants).read_text())   # list of {"name":..., "common": {...}, "<hand>": {...}}

    def variant_params(v):
        if v is None:
            return params
        pv = json.loads(json.dumps(params_raw))
        pv.update(v.get('common', {})); pv.update(v.get(a.hand, {}))
        return load_author(pv, a.author, a.retarget.format(hand=a.hand))
    if a.seeds.startswith('@'):
        f, _, rng = a.seeds[1:].partition('[')
        rows = json.loads(Path(f).read_text())
        s, e = (int(x) if x else None for x in rng.rstrip(']').split(':')) if rng else (None, None)
        rows = rows[s:e]
        seeds = [r['reset_seed'] for r in rows]
    else:
        seeds = [int(x) for x in a.seeds.split(',')]
        rows = [None] * len(seeds)
    if a.layout == 'seed':
        rows = [None] * len(seeds)
    a.out.mkdir(parents=True, exist_ok=True)
    jdump(a.out / 'params.json', {k: v for k, v in params.items() if not k.startswith('_')})
    common.TASK = TASK
    kit_gpu = os.environ.get('CROSSHAND_KIT_GPU')
    if kit_gpu is not None and os.environ.get('CROSSHAND_GPU') is not None:
        # servers whose Vulkan/EGL device order differs from CUDA order: Kit renderer index given separately
        from isaaclab.app import AppLauncher
        orig_create = AppLauncher._create_app

        def create_app(app, *ar, **kw):
            app._sim_app_config['active_gpu'] = int(kit_gpu)
            app._sim_app_config['physics_gpu'] = 0
            app._sim_app_config['multi_gpu'] = False
            return orig_create(app, *ar, **kw)
        common.pin_gpu = lambda env_cls: setattr(AppLauncher, '_create_app', create_app)
    if a.queue:
        rows_by = {int(r['episode'][1:]): r for r in rows}
    env, wrapped, contract = common.build_env(a.hand, a.out, cameras=a.png > 0 or a.video_every > 0)
    job = dict(task=TASK, paper_variant=None)
    # drive gains of the live articulations, input of cross_dex/handson/skills/paired (MuJoCo model of the same control loop)
    for side in ('right', 'left'):
        d, g = env._robots[side].data, lambda t: np.asarray(t[0].cpu().numpy(), float).tolist()
        cols_ = zip(d.joint_names, g(d.joint_stiffness), g(d.joint_damping), g(d.joint_armature), g(d.joint_effort_limits))
        jdump(a.out / f'drives_{a.hand}_{side}.json', {n: dict(kp=p, kv=v, armature=r, effort=e) for n, p, v, r, e in cols_})
    ok = 0
    results = []
    try:
        if a.queue:
            return run_queue(a, env, wrapped, contract, params, rows_by, job)
        jobs = [(j, v) for v in range(len(variants)) for j in range(len(seeds))]
        for i, (j, vi) in enumerate(jobs):
            seed, v = seeds[j], variants[vi]
            t = time.monotonic()
            try:
                vtag = '' if v is None else f"_v{vi:02d}"
                r = run_episode(env, wrapped, contract, seed, variant_params(v), a.out / f'ep{i:03d}_s{seed}{vtag}', a.max_steps,
                                png=i < a.png, job=job, layout=rows[j],
                                png_events=set(a.png_events.split(',')) if a.png_events else None,
                                video_every=a.video_every)
            except Exception as exc:
                r = dict(seed=seed, success=False, failure=f'error: {exc!r}', last_phase='error', traceback=traceback.format_exc())
                print(r['traceback'], flush=True)
            r['wall_s'] = time.monotonic() - t
            if v is not None:
                r['variant'] = v.get('name', vi)
            results.append(r)
            ok += bool(r['success'])
            with open(a.out / 'results.jsonl', 'a') as fh:
                fh.write(json.dumps({k: v for k, v in r.items() if k != 'traceback'}, default=str) + '\n')
            print('T50 EP', i, json.dumps({k: r.get(k) for k in ('seed', 'success', 'first_success_step', 'failure',
                  'last_phase', 'phase_events', 'spray_lift_max_m', 'max_trigger', 'max_grasp_force', 'ever_armed',
                  'ever_aimed', 'aim_err', 'grasp_src', 'regrasps', 'variant', 'wall_s')}, default=str), flush=True)
            if len(results) >= 3 and all('RecordingOriginStability' in str(x.get('failure')) for x in results[-3:]):
                print('T50 ABORT: three resets in a row failed (GPU memory ran out?)', flush=True)
                break
            if a.stop_after_success and ok >= a.stop_after_success:
                break
        print(f'T50 DONE {a.hand} {ok}/{len(results)}', flush=True)
    finally:
        import shutil
        shutil.rmtree(a.out / 'scene-cache', ignore_errors=True)   # ~0.3 GB per run, rebuilt on every start
        wrapped.close()


if __name__ == '__main__':
    main()
