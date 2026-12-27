"""ASPIRE-style closed-loop program for HandsOn t37_scrub_bottle (PhysX, bimanual), built from cross_dex.handson/skills.

Program (same code and order for every hand; hand differences only in params):
  left : the author's left palm path in the LIVE bottle frame (fingers = retargeted author q2) up to the author's
         hold frame -> hold with contact-force regulation (privileged left-bottle force) until the right hand has
         released the brush -> the author's left release path (bottle frame).
  right: grasp   = author approach + spin-into-hand grasp: palm path in the brush's START frame (the author fingers drag
                   and turn the brush), control slowed by grasp_slow, fingers = retargeted author q2 + grip margin;
                   then the author lift frames in the LIVE brush frame. Postcondition: brush lifted >= lift_ok with
                   contact; on failure re-grasp at the author's grasp-time pose in the live brush frame (retries).
         carry   = author brush path in the LIVE bottle frame (lift -> scrub start), palm = brush setpoint * measured
                   palm-in-brush (in-hand slip corrected); drop check.
         scrub   = author brush path in the bottle frame over the scrub frames, radial press servo on the privileged
                   scrub contact force, slowed by scrub_slow; band progress read from the task metrics.
         release = author palm path in the bottle frame from the scrub end (fingers open as in the demo), then away.
Reference = this layout's author episode (or the nearest-start author episode without re-grip / excluding itself).
Usage: run.sh t37_aspire.py --hand wuji2 --out <dir> --seeds a,b --episodes e005904,e005924 --rtref <rt_ref/t37/{hand}>
"""
import argparse
import copy
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE.parent / 'retarget_skill'))
from envutil import build_env, reset_episode, Objects, SubstepRecorder, jdump, T7  # noqa: E402
from cross_dex.handson.skills.core import Runner, Obs, Result, T_pose, pose_err  # noqa: E402
from cross_dex.handson.skills import manip as S  # noqa: E402
from cross_dex.handson.skills import articulated as AR  # noqa: E402

VERSION = 'b46'
TASK = 't37_scrub_bottle'
BRISTLE = np.array([-0.088, 0.0, 0.0])          # bristle point, brush frame (task predicate)
BOTTLE_R = 0.0347
BANDS = (0.060, 0.125, 0.190)
FLEX = np.array([0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19])   # hand20: per finger flex, abd, pip, dip

DEFAULT = dict(
    max_lin_step=0.010, max_rot_step_deg=6.0,
    ref_source='own_good',          # own | own_good (own unless the author re-gripped) | nearest_good | nearest_excl
    near_xy_m=0.02, near_yaw_deg=8.0,
    ref_pool=None,                  # list of demos known to work for this hand: use the nearest of them (pool mode)
    q_back_deg=None, q_back_len=0.09,   # hand shape (left hand): flexion joints may bend backwards at most this far (deg); finger length
    ref_align=False,                # pool mode: the left hand follows this layout's own author demo, and the pooled
                                    # right-hand path is turned about the bottle axis (body of revolution) so the bristle
                                    # meets the bottle at the azimuth the author used on this layout
    # right grasp
    app_slow=1.0, grasp_slow=1.0, grasp_pre=15,     # author frames before the closure frame where the grasp part starts
    grasp_mode='author',                            # author: retargeted author palm path + fingers | cik: paired-demo contact
                                                    # IK (t37_cik.py): palm-in-brush + finger q that put the same fingers on
                                                    # the author's brush points; approach -> descend -> close -> lift with the
                                                    # palm = brush setpoint * measured palm-in-brush
    paired_python=None, paired_dir=None, paired_th=None,  # paired_th: overrides of the tuned parameters             # grasp_mode 'paired': t37_paired.py serve (MuJoCo python, tuned dir)
    cik=None, cik_pre_m=0.05, cik_close_steps=None, cik_margin=0.25, cik_desc_steps=20,
    grasp_frame='start',                            # start: sweep + lift in the brush START frame | live: re-anchor at closure
    app_feedback=True, grasp_feedback=False,
    finger_lag=0.0,                                 # author frames the fingers trail the palm command (arm tracking lag)
    settle_lead=-1,                                 # >=0: before closing, servo the palm onto the author pose of frame
    settle_tipz=None, settle_tipz_fingers=[2, 3], settle_dz_min=-0.04, settle_gain=0.3,   # settle: lower/raise the
                                                    # palm (world z) until these fingers' distal links sit at this height
                                                    # above the brush axis (brush frame z, privileged); None = off
    settle_tol_m=0.006, settle_tol_deg=5.0, settle_timeout=40,   #   close - settle_lead (measured, feedback)
    grip_margin=0.10, grip_vec=None,                # rad on flex joints, ramped in over the closure
    grasp_yaw=0.0,                                  # deg about the vertical: + lays the handle more along the hand (author at the stroke: palm z . brush axis -0.8, Sharpa's grip -0.36: the arm could not reach the side opposite the bracing hand)
    grasp_off=[0.0, 0.0, 0.0],                      # palm translation in the palm frame during the grasp
    grasp_dz=0.0, retry_dz=-0.01,                   # world z offset of the grasp path (and per re-try)
    lift_extra=10,                                  # author frames after the lift frame followed in the live brush frame
    lift_ok=0.03, retries=0,
    # carry / scrub
    carry_slow=1.0, scrub_slow=1.5, path_lin=0.012, path_rot_deg=6.0, grasp_lin=0.03, grasp_rot_deg=15.0,
    press_m=0.004, press_step=0.0008, press_max=0.02, scrub_f_min=0.2,
    band_guard=True, band_guard_m=0.02,
    path_mode='vertical',                           # vertical | tangent (sideways around the bottle)
    path_min=0.095, path_amp=0.012, path_period=16, path_timeout=80,   # after all bands: small up/down strokes inside
                                                                        # the top band until the scrub path is long enough
    rel_place=False, rel_place_lead=0, rel_place_steps=40, rel_place_lin=0.008,   # release: move the brush to the
                                                    # author's brush pose at r_release (bottle frame) so it drops like the author's
    rel_out_m=0.06, rel_out_step=0.004, rel_open_steps=15,   # right release: radial pull-off distance/speed, open steps
    release_mode='out',                             # out: pull the brush radially off the bottle, open, up | author
    finish_up_m=0.06, finish_vz=0.003,             # after the author scrub: if bands are missing, keep pressing and rise
                                                    # along the bottle axis up to finish_up_m (bottle frame) until all bands
    reach_yaw=False, reach_r=0.047, reach_max_deg=45.0, reach_rate_deg=1.0,   # scrub: turn the palm about the world
                                                    # vertical (through the palm) so the bristles swing onto the bottle
                                                    # (radius reach_r, measured grip) when the arm cannot translate there
    scrub_lin=0.012,                                # palm speed limit (m/step) while the bristles are near/on the bottle
    scrub_slip_rate=3.0, scrub_pace=None,           # scrub_pace: stroke speed factor while the brush turns faster than
                                                    # scrub_slip_rate in the hand (None = constant author-rate stroke)                            # deg per 5 steps
    lag_max=None, lag_step=0.003,                  # scrub: wait for the bristle point when it falls behind the hand (m, bottle axis)
    scrub_f_cap=4.0, scrub_slip_deg=10.0, press_min=-0.01,   # back off above the force cap or when the brush starts to
                                                             # turn in the hand (palm-in-brush rotation since the scrub start)
    touch_press=None, touch_step=0.0002, touch_steps=30,   # first bristle-bottle contact in the scrub: drop the press to
                                                    # touch_press and grow it by touch_step for touch_steps steps (soft landing)
    drop_m=0.04,
    scrub_mode='author',                            # author: author brush path + radial press | servo: bristle point servo
                                                    # on the bottle surface (privileged geometry), bands bottom -> top
    sv_r0=0.052, sv_rmin=0.036, sv_rmax=0.065, sv_dr=0.0006, sv_fmin=0.3, sv_fmax=6.0,
    sv_z0=0.045, sv_z1=0.205, sv_vz=0.003, sv_gain=0.3, sv_step=0.006, sv_timeout=200, sv_wind=0.04,
    sv_orient='author',                             # author: author palm orientation at the matched bristle height | hold
    track='palm_bristle',                           # brush: brush path, palm = setpoint * measured palm-in-brush |
                                                    # palm_bristle: author palm path in the bottle frame + bristle-point correction
    corr_gain=0.15, corr_max=0.06,
    secure_check='official',                        # official: task safe-grasp flag | hand: same geometry with this hand's own
                                                    # fingertip points (diagnostic; the official flag decides success)
    secure_ff='pre',                                # per-finger squeeze (privileged per-link brush contact forces):
                                                    # pre = at the closure end (brush on the table) | spin = at the author's
                                                    # lift frame (after the spin, before rising) | post = after the lift | off
    ff_dir=None, ff_dir_max=0.25,   # {finger '1'..'5': joint direction that brings its pad to the handle axis (from the hand
                                    # model Jacobian at the author's grip pose)}; without it the flexion joints are raised
    ff_min=1.0, ff_need=2, ff_rate=0.02, ff_max=0.5, ff_timeout=40,   # N per finger; opposing fingers needed besides the thumb
    press_test_f=5.0,                               # hold test: press force (N) of the press-and-climb part (0: skip)
    scrub_rot_deg=None,                             # palm turn limit (deg/step) while scrubbing with the force grasp (path_rot_deg moves the bristles 2 cm a step)
    pio_adapt=0.04,                                 # force grasp: share of the measured grip taken over per step while the brush touches nothing
    wait_pace=0.2, side_cost=0.0,                   # stroke speed without contact (share); cost (deg) of pushing the bottle away from the left hand
    lay_soft=0,                                     # > 0: lower the brush until it rests, then ease the grip over this many steps before opening
    lay_v=0.009, lay_rot_deg=3.5, left_early=False, # laying the brush down: m and deg per step; left_early: the left hand leaves as soon as the brush is clear of the bottle (author: hands leave together)
    stroke_pool=None,                               # author strokes to choose from per layout (arm reach, clearance, not tip first), with the own one if it is not replaced
    own_first=None,                                 # cost up to which the author's stroke of the same layout is taken without comparing
    stroke_use=None,                                # {stroke: layouts already done with it}: adds 1 cost each, spreads the strokes
    stroke_side=None,                               # replace own strokes whose signed end-on value is above this (> 0: tip first, turns the brush in the hand; < 0: rubs with the side of the bristles)
    stroke_end=0.7, stroke_low=0.08, stroke_ref='e005977',          # only_sweep: own strokes with the handle end lower than this above the sink floor are replaced by this author stroke (bottle frame)
    rel_nf=4.0, rel_gap=0.045,                      # force grasp, release: finger force (N) while the brush leaves the bottle, clearance at which it is let go
    roll_gap=0.015,                                 # own-layout path: wanted clearance of the right hand to bottle and left hand (m)
    touch_seek=0,                                   # > 0: the path waits up to this many steps in a row for the brush to touch (bands count in the air, the way does not: e005993), reach grows while it does not touch, rubbing at the middle of the top band
    touch_in=0.0010,                                # least step towards the bottle while not touching (m): 1 mm per step hit with 3 N
    err_hard=0.0,                                   # extra cost per mm the arm misses the planned palm place by, beyond 4 mm (28 of 45 stuck runs had been planned 5..42 mm out of reach)
    margin_from=0.12,                               # arm joint margin (rad) below which margin_hard counts
    margin_hard=0.0,                                # choice of the side: extra cost per rad of arm joint margin below 0.12 (Sharpa took the side opposite the bracing hand with the arm at its limit and hovered beside the bottle)
    side_from=0.3,                                  # brush to left hand round the bottle: free from acos(-side_from) on (0.3: 107 deg, 0.5: 120 deg), below it side_cost per unit: with less than 90 deg nothing holds the bottle against the brush (Sharpa 1 of ~20)
    tilt_wait=0.0,                                  # stroke: stop and ease off while the brush is tilted in the hand by more than this (deg)
    low_amp=0.012, low_period=40,                   # low_rub: half width of the strokes round the bottle (m), steps per stroke
    low_rub=0.0,                                    # way (m) made at the lowest band before the brush climbs
    top_way=0.0, top_steps=0, top_wait=150,         # rubbing in the top band (m, steps; touching or closer than 0.5 mm) before leaving, at most top_wait steps for it; 10 % of the author demos: 3 steps, 20.5 mm
    left_gap=0.0,                                   # m kept between brush and left hand while rubbing, hopping and leaving: the left index finger held the brush back while the palm rose, it was levered out of the fingers (4 of 5 flung ones)
    left_round=False,                               # left_gap: round the bottle first, always the same way (outward and in again it stood in front of the finger for 90 steps)
    top_hold=0.0,                                   # gain of the height in the top band (m per m and step), 0.15: with full steps the palm swung +-15 mm there (arm lag) and the brush touched below the band edge
    hop=0.0,                                        # m of way: with this much made and two bands touched, off the bottle, up to this hop_z, and touch the top band there (22 of 22 looked-at Sharpa drops came after the way was made)
    hop_z=0.178,
    band_cross=False,                               # band edges are crossed off the bottle, then touched again; middle of the top band lower (0.176), up while leaving
    band_gap=0.0,                                   # with band_hold: after a band edge at once this far above it (m), 0.014: dips of 1..3 mm right after the edge were order violations
    way_clear=0.02,                                 # wanted clearance of the brush on its way round the bottle (m)
    band_hold=False,                                # stroke: height only goes up, no band is left before it was touched
    touch_far=0.03,                                 # gap (m) below which the way in is paced by the gap: at 3 cm the palm already came in with 5 mm per step
    touch_brake=0.25,                               # way in: step towards the bottle = this share of the gap. 0.25 is too late for the arm's ~8 steps of lag: 8..10 mm further in after the first touch (Sharpa)
    touch_back=0.005,                               # largest step off the bottle against too much contact force (m)
    touch_d=0.0,                                    # damping, N per (m per step) of palm speed towards the bottle: the palm answers ~8 steps late, without it the force ran up to 5 N, then the brush bounced off
    touch_f=0.5, touch_k=600.0,                     # force grasp, scrub: wanted contact force (N) and N per m of give
    only_sweep=False,                               # own-layout path: only the author's stroke from the lowest to the top band (sweep)
    record_raw=False,                               # raw.npz / raw.json of a success (t37_raw.py)
    fh_settle=20, force_hold=None,                                # {par of t37_force.py}: after the lift the finger command comes from the measured brush pose (object-level
                                                    # impedance grasp, MuJoCo kinematics in a server process); None: fixed command
    hold_test=False,                                # diagnostic: after the lift hold still / translate only / rotate only (60 steps each), log the in-hand rotation, stop
    transit_lin=0.0, transit_steps=160, transit_out=0.04,   # entry_guard: slow move to the scrub start first (pool reference: the brush may start far from the bottle)
    entry_guard=False, entry_z=(0.040, 0.075), entry_r=0.082, entry_steps=80, entry_rel=0.0015,   # author-path scrub: bring the measured bristle point
                                                    # to the lowest band's height at a clear radius before the first touch (band order)
    wrap_dir=(1.0, 0.0, 1.0, 1.0),                   # joints moved by the wrap (flex, abd, pip, dip); (1,0,0,0): the finger swings onto the handle from its base joint, not curled further
    wrap_to=5,
    wrap_spread=0.0,                                # wrap: abduction (rad) of the little finger away from the ring finger
    little_q=None, little_max=0.7,                  # wrap: joints (deg) the little finger starts from, then its base closes by at most little_max (rad) until it feels the handle
    wrap_little=0.0,                                # wrap: the little finger goes with this share of the ring finger's way
    wrap=0.0, wrap_rate=0.02, wrap_f=1.5, wrap_steps=40, wrap_from=3,   # guarded wrap after the lift: fingers wrap_from..5 that carry no force close until they do (no extra squeeze on loaded fingers)
    hold_sq=0.0, hold_sq_steps=10, hold_sq_deg=None, hold_sq_w=None, hold_sq_allf=False,   # hold_sq_w: per-finger scale [thumb..f5]
                                                      # hold_sq_deg: closed loop, stop squeezing (keep the last
                                                    # grip) once the brush has turned this much in the palm since the lift
    face_align=False, face_tol_deg=10.0, face_rate_deg=1.5, face_max_deg=60.0, face_timeout=40,   # before the scrub:
                                                    # roll the palm about the brush axis until the bottle sits on the same
                                                    # side of the brush (bristle face) as in the author scrub; kept during the scrub                  # after the lift: + rad on the flex joints of the fingers touching the brush
    grip_settle=False,                              # settle straight onto (live brush) @ G* (grip_file), then shift the rest
                                                    # of the path by the same translation
    grip_file=None, grip_adapt_m=0.0, grip_adapt_frames=30, grip_adapt_axes=[1.0, 1.0, 1.0],
    # t47-style grip prediction (privileged brush pose): at close - grip_adapt_frames predict the palm-in-brush at the
    # closure (live palm-in-brush + the author's remaining change) and shift the rest of the path (brush frame) toward
    # the per-hand grip G* (grip_file: {"G": 4x4 palm-in-brush at the closure end, from a successful episode})
    grip_shift_bx=0.0, grip_shift_frames=30,        # shift the grasp along the brush axis (brush-start frame, m, + = handle end)
    carry_slow0=1.0, carry_ramp=0,                  # slower carry for its first carry_ramp author frames
    secure=False, secure_delta=0.35, secure_rate=0.03, secure_timeout=30,   # after the lift: squeeze until the task's
                                                                         # safe-grasp geometry holds (privileged)
    # release
    release_extra=40,
    # left
    left_slow=1.0, left_press=0.003, left_fmin=0.15, left_fmax=25.0, left_step=0.0005, left_max=0.012,
    left_after=20,
    rel_spread=0.0,                                 # release: abduction (rad) of the fingers away from each other at the middle of the opening
    rel_thumb_first=False,
    left_upright=False, left_up_min=0.9997, left_up_step=0.0005, left_up_max=0.03,   # before opening: back the palm
                                                    # off slowly (privileged bottle tilt + contact force) until the bottle
                                                    # stands upright on its own, so it does not snap and keep rocking
    left_sync=False,                                # left release starts with the right release (author: both hands let go together)
    left_pool=None,                                 # demos to borrow from: braces that held the bottle with this hand in our own runs
    left_miss=None,                                 # layouts whose own brace never touched the bottle with this hand in an earlier try: borrowed too
    left_calm_m=0.03, left_calm_steps=90,           # left_calm: how far (m) and how long it may lean in
    left_calm=False,                                # release: a rocking bottle is steadied with the left palm first
    left_soft=False,                                # release: the left palm gives way to the push of its opening fingers and leaves only an untouched, still bottle
    left_borrow=None,                               # author brace higher than this (m, palm above the bottle's foot): the left hand of a similar author demo that braces the body
    left_zmax=None,                                 # highest left palm above the bottle's foot at the hold (m)
    left_hold_up=None,                              # hold: back the left palm off while the bottle tilts below this up-alignment
                                                    # (privileged bottle pose) so the bottle is held upright from the start
    left_open_adapt=False, left_open_min=15, left_open_w=0.4,   # open: advance the opening only while the bottle is
                                                    # still (privileged velocity, angular <= left_open_w rad/s); >= min steps
    left_open_steps=15, left_back_m=0.0,            # left release: open over these steps after first backing the palm off
                                                    # radially by left_back_m (fingers stay closed), slow                                  # steps after the right release before the left lets go
    # episode
    tail_steps=60,
)


def T(p):
    return T7(p)


def interp(A, B, w):
    out = np.eye(4); out[:3, 3] = (1 - w) * A[:3, 3] + w * B[:3, 3]
    out[:3, :3] = Slerp([0, 1], R.from_matrix([A[:3, :3], B[:3, :3]]))([w]).as_matrix()[0]
    return out


def at(seq, u):
    n = len(seq); u = min(max(u, 0.0), n - 1.0)
    j0 = int(math.floor(u)); j1 = min(j0 + 1, n - 1)
    return interp(seq[j0], seq[j1], u - j0)


def qat(Q, u):
    n = len(Q); u = min(max(u, 0.0), n - 1.0)
    j0 = int(math.floor(u)); j1 = min(j0 + 1, n - 1); w = u - j0
    return (1 - w) * Q[j0] + w * Q[j1]


def bristle_in_bottle(B, Br):
    return (np.linalg.inv(B) @ Br @ np.r_[BRISTLE, 1.0])[:3]


class Ref:
    """One author episode of rt_ref/t37/<hand> (reference.py build): palms, brush (tool), bottle (goal/anchor), q2."""

    def __init__(self, d, ep):
        z = np.load(Path(d) / f'{ep}.npz'); m = json.loads((Path(d) / f'{ep}.json').read_text())
        X = m['X'] if isinstance(m['X'], dict) else json.loads(m['X'].replace("'", '"'))
        self.ep, self.n = ep, int(m['frames'])
        self.X = {s: np.asarray(X[s], float) for s in ('right', 'left')}
        self.palm = {s: [T(x) for x in z[f'{s}_palm']] for s in ('right', 'left')}
        self.q2 = {s: np.asarray(z[f'{s}_q2'], float) for s in ('right', 'left')}
        self.brush = [T(x) for x in z['right_tool']]
        self.bottle = [T(x) for x in z['right_goal']]
        n = self.n
        cr = np.asarray(z['right_closure'], float)
        bz = np.array([b[2, 3] for b in self.brush])
        up = bz > bz[0] + 0.02
        self.lift = int(np.argmax(up)) if up.any() else n // 3
        closed = np.where(cr >= 0.6 * cr.max())[0]
        self.close = int(closed[closed <= self.lift][0]) if len(closed[closed <= self.lift]) else max(self.lift - 10, 0)
        held = np.where(cr >= 0.5 * cr.max())[0]
        self.r_release = int(held[-1]) if len(held) else n - 1
        # scrub frames: bristle on the bottle surface (radial error <= 0.035) inside a band
        on = []
        for t in range(n):
            p = bristle_in_bottle(self.bottle[t], self.brush[t])
            if abs(math.hypot(p[0], p[1]) - BOTTLE_R) <= 0.035 and any(abs(p[2] - c) <= 0.035 for c in BANDS):
                on.append(t)
        on = [t for t in on if t > self.lift]
        self.s0 = on[0] if on else min(self.lift + 30, n - 1)
        self.s1 = on[-1] if on else min(self.s0 + 40, n - 1)
        cl = np.asarray(z['left_closure'], float)
        # left hold frame: the left palm has stopped moving in the bottle frame (author brace settled)
        # left hold frame: the left palm first comes within 1 cm of its closest approach to the bottle axis (before s1)
        lp = np.array([(np.linalg.inv(self.bottle[t]) @ self.palm['left'][t])[:3, 3] for t in range(n)])
        rad = np.hypot(lp[:, 0], lp[:, 1])
        rmin = rad[:self.s1 + 1].min()
        self.l_hold = int(np.argmax(rad[:self.s1 + 1] <= rmin + 0.01))
        self.l_release = max(self.r_release, self.s1)
        self.cl = cl
        self.brush0 = self.brush[0]

    def summary(self):
        return dict(ep=self.ep, n=self.n, close=self.close, lift=self.lift, s0=self.s0, s1=self.s1, r_release=self.r_release,
                    l_hold=self.l_hold)


def start_key(Br0, B0):
    """Layout key: brush start position relative to the bottle (xy) and brush heading."""
    rel = Br0[:3, 3] - B0[:3, 3]
    return np.array([rel[0], rel[1], math.degrees(math.atan2(Br0[1, 0], Br0[0, 0]))])


class T37Runner(Runner):
    """Obs with live task objects (PhysX trace, same frames as the author states) and the task metrics (privileged)."""

    def __init__(self, env, objs, names, cfg, tip_offsets=None):
        super().__init__(env, (), cfg)
        self.objs, self.on = objs, names
        self.tip_offsets = tip_offsets           # {tip_name: (body, local offset)} of this hand (right), for diagnostics
        # per-link right-hand/brush contact (privileged, read-only: the task's own contact view, per filter body)
        self.view = env._hs005_contact_views.get('right_brush')
        paths = env._hs005_hand_body_paths('right')
        self.link_names = [q.rsplit('/', 1)[-1] for q in paths]
        self.link_finger = np.array([0 if 'palm' in n else int(n.split('finger')[1][0]) for n in self.link_names])

    def action(self, obs, s0):
        """force grasp running (Program.fh): it gives the right finger command of every step, whatever the skill part asks for"""
        g = getattr(self, 'prog', None); c = self.last.get('right')
        if g is not None and getattr(g, 'fh', None) is not None and c is not None and self.done.get('right') is None:
            self.last['right'] = dict(c, hand=g.held_hand(obs, c['hand']))
        for side, off in (('right', 6), ('left', 32)):      # no finger command further than 0.5 rad a step (first step: thumb jumped 52 deg from the reset pose)
            c = self.last.get(side)
            if c is not None and self.done.get(side) is None:
                h0 = getattr(self, 'hand0', {}).get(side, np.asarray(s0, float)[off:off + 20]); h = h0 + np.clip(np.asarray(c['hand'], float) - h0, -0.5, 0.5)
                self.last[side] = dict(c, hand=h); self.hand0 = dict(getattr(self, 'hand0', {}), **{side: h})
        return super().action(obs, s0)

    def link_forces(self):
        if self.view is None:
            return np.zeros(len(self.link_names))
        try:
            mtx = self.view.get_contact_force_matrix(self.env._sim_dt)
            mtx = np.asarray(mtx.detach().cpu().numpy() if hasattr(mtx, 'detach') else mtx, float)
            return np.linalg.norm(mtx.reshape(-1, mtx.shape[-2], 3), axis=-1).sum(0)
        except Exception:
            return np.zeros(len(self.link_names))

    def hand_safe(self):
        """The task's safe-grasp geometry evaluated at this hand's own fingertip points (privileged, diagnostic)."""
        if not self.tip_offsets:
            return False, 9.0
        robot = self.env._robots['right']
        names = list(robot.body_names)
        b = np.asarray(robot.data.body_state_w.detach().cpu().numpy())[0, :, :7].copy()
        if getattr(self.env, '_isaaclab_uses_xyzw', False):
            b[:, 3:] = b[:, [6, 3, 4, 5]]
        tips = {k: (T(b[names.index(body)]) @ np.r_[np.asarray(off, float), 1.0])[:3] for k, (body, off) in self.tip_offsets.items()}
        M = self.env._current_body_matrix('hs005_brush')
        if M is None:
            return False, 9.0
        ok, _, err, _ = type(self.env)._hs005_safe_brush_grasp_geometry(np.asarray(M, float).reshape(4, 4), tips)
        return bool(ok), float(min(err, 9.0))

    def obs(self, step):
        snap = self.objs.refresh()
        bodies = self.objs.bodies
        st = np.asarray(snap['physx_task_rigid_body_state'])
        objects = {k: T(st[bodies.index(n), :7].astype(np.float64)) for k, n in self.on.items()}
        palm, tips = {}, {}
        for side in ('right', 'left'):
            robot = self.env._robots[side]
            b = np.asarray(robot.data.body_state_w.detach().cpu().numpy())[0, :, :7].copy()
            if getattr(self.env, '_isaaclab_uses_xyzw', False):
                b[:, 3:] = b[:, [6, 3, 4, 5]]
            names = list(robot.body_names)
            palm[side] = T(b[names.index(f'{side}_palm_link')])
            tips[side] = np.array([b[names.index(n), :3] for n in self.tips[side]])
        m = self.env._hs005_metrics()
        force = {'right': float(m['hs005_right_contact_force']), 'left': float(m['hs005_left_contact_force'])}
        o = Obs(step, objects, palm, tips, force, {})
        o.m = m
        o.safe_hand, o.gerr_hand = (self.hand_safe() if self.tip_offsets else (False, 9.0))
        lf = self.link_forces()
        o.lf = lf
        if getattr(self, 'first_contact', None) is None and lf.size and lf.max() > 0.5:
            j = np.argsort(-lf)[:3]
            self.first_contact = (int(step), [(self.link_names[i], round(float(lf[i]), 1)) for i in j if lf[i] > 0.1])
        o.ff = np.array([lf[self.link_finger == k].sum() for k in range(6)])   # palm, finger1 (thumb) .. finger5
        return o


def follow_paced(arm, n_frames, pose_fn, hand_fn, pace_fn, slow=1.0, lead=1.0, lin=None, rot=None, stop_fn=None, u0=0.0, u_end=None,
                 max_steps=400):
    """AR.follow_demo with a variable rate: the demo frame advances by pace_fn(obs)/slow per step (pace < 1 slows the
    stroke while the brush is turning in the hand)."""
    from cross_dex.handson.skills.manip import cmd
    u_end = n_frames - 1 if u_end is None else min(u_end, n_frames - 1)
    obs = yield cmd(arm.cmd, arm.hand)
    u, k = float(u0), 0
    while True:
        if stop_fn is not None and stop_fn(obs, u):
            return Result(True, 'stop', dict(u=u, steps=k))
        if u >= u_end or k >= max_steps:
            return Result(True, 'end', dict(u=u, steps=k))
        uc = min(u + lead, n_frames - 1)
        obs = yield cmd(pose_fn(obs, uc), hand_fn(obs, uc), lin, rot, 'pos')
        u = min(u + float(pace_fn(obs)) / slow, u_end); k += 1


class Program:
    proc = None
    episode = None

    def __init__(self, p, runner, ref, hand):
        self.p, self.runner, self.ref, self.hand = p, runner, ref, hand
        self.stage = {'right': 'start', 'left': 'start'}
        self.log = []
        self.step = 0
        self.right_released = None
        self.flags = {}
        self.psi = np.eye(4); self.lost_at = None; self.lift_off = np.zeros(3); self.bp = np.zeros(3); self.bp_step = -1

    def enter(self, side, name, note=''):
        self.stage[side] = name
        self.log.append((self.step, side, name + (' ' + note if note else '')))

    def grip(self, u):
        """Retargeted author fingers + grip margin ramped in over the author closure."""
        p, ref = self.p, self.ref
        if p['grasp_mode'] == 'cik' and getattr(self, 'cik_q', None) is not None and u <= ref.r_release:
            q = self.cik_q.copy()
            sq = getattr(self, 'squeeze', None)
            return q + (sq if sq is not None else 0)
        q = qat(ref.q2['right'], u)
        g0 = max(ref.close - p['grasp_pre'], 0)
        w = min(1.0, max(0.0, (u - g0) / max(ref.close - g0, 1)))
        if u > ref.r_release:
            w = 0.0
        sq = getattr(self, 'squeeze', None)
        if sq is not None and u <= ref.r_release:
            q = q + sq
        if p['grip_vec'] is not None:
            return q + w * np.asarray(p['grip_vec'], float)
        add = np.zeros(20); add[FLEX] = p['grip_margin']
        return q + w * add

    def cik_grasp(self, arm, g0, lin, rot):
        """Paired-demo grasp: palm to brush * P (contact IK palm-in-brush), standoff above it with the author's open
        fingers, descend, then close to the contact-IK finger q + cik_margin on the flex joints over the author's
        closing time (g0 -> close)."""
        p, ref = self.p, self.ref
        P = np.asarray(p['cik']['P'], float).reshape(4, 4)
        qc = np.asarray(p['cik']['q'], float)
        add = np.zeros(20); add[FLEX] = p['cik_margin']
        self.cik_q = None
        qo = ref.q2['right'][g0]
        self.enter('right', 'grasp', 'cik')
        up = np.eye(4); up[2, 3] = p['cik_pre_m']
        r = yield from S.move_palm(arm, lambda o: up @ o.objects['brush'] @ P, qo, 0.01, 8.0, 80, feedback='pos', lin=lin, rot=rot)
        self.log.append((self.step, 'right', f'cik pre ok={r.ok} err={np.round(r.data.get("err", (0, 0)), 3).tolist()}'))
        o = yield S.cmd(arm.cmd, qo)
        G = o.objects['brush'] @ P
        n = p['cik_desc_steps']
        G0 = arm.cmd.copy()
        for i in range(n):
            w = (i + 1) / n; w = w * w * (3 - 2 * w)
            Gi = G.copy(); Gi[:3, 3] = G0[:3, 3] + (G[:3, 3] - G0[:3, 3]) * w
            o = yield S.cmd(Gi, qo, lin, rot, 'pos')
        for _ in range(5):
            o = yield S.cmd(G, qo, lin, rot, 'pos')
        e = pose_err(o.palm['right'], o.objects['brush'] @ P)
        self.log.append((self.step, 'right', f'cik at err={np.round(e, 3).tolist()}'))
        nc = p['cik_close_steps'] or max(ref.close - g0, 5)
        for i in range(nc):
            w = (i + 1) / nc
            o = yield S.cmd(G, qo + (qc + add - qo) * w, lin, rot, 'pos')
        self.cik_q = qc + add
        for _ in range(3):
            o = yield S.cmd(G, self.cik_q, lin, rot, 'pos')
        self.log.append((self.step, 'right', f'cik closed ff={np.round(o.ff, 1).tolist()}'))
        return o

    def ff_squeeze(self, arm, u):
        """Per-finger squeeze at the current palm command: raise the flex joints of only the fingers whose measured
        brush contact force is below ff_min, until the thumb and ff_need opposing fingers load the handle."""
        p = self.p
        self.enter('right', 'ff_squeeze')
        hold = arm.cmd.copy()
        base = np.asarray(self.grip(u), float)
        add = np.zeros(20)
        kf = np.zeros(6)
        obs = yield S.cmd(hold, base + add)
        k = 0
        for k in range(p['ff_timeout']):
            ff = obs.ff
            ok = ff[1] >= p['ff_min'] and int((ff[2:] >= p['ff_min']).sum()) >= p['ff_need']
            if ok:
                break
            for f in range(1, 6):
                if ff[f] < p['ff_min']:
                    j = 4 * (f - 1)
                    fd = (p['ff_dir'] or {}).get(str(f))
                    if fd is not None:          # this hand's own closing direction of the finger (4 joints, unit vector)
                        kf[f] = min(kf[f] + p['ff_rate'], p['ff_dir_max'])
                        add[j:j + 4] = kf[f] * np.asarray(fd, float)
                        continue
                    for jj in (j, j + 2, j + 3):
                        add[jj] = min(add[jj] + p['ff_rate'], p['ff_max'])
            obs = yield S.cmd(hold, base + add)
        self.squeeze = (getattr(self, 'squeeze', None) if getattr(self, 'squeeze', None) is not None else 0) + add
        self.log.append((self.step, 'right', f'ff_squeeze k={k} ff={np.round(obs.ff, 1).tolist()} add={np.round(add[[0, 4, 8, 12, 16]], 2).tolist()} dev={float(np.abs(add).max()):.2f}'))
        return obs

    def scrub_servo(self, arm, dropped):
        """Bristle point servo on the bottle surface (bottle frame): azimuth fixed at the arrival azimuth, height swept
        from sv_z0 up to sv_z1 (bands in order), radius regulated on the measured brush/bottle contact force. Palm
        orientation held; palm position corrected by the bristle error (measured)."""
        p = self.p
        o = yield S.cmd(arm.cmd, arm.hand)
        Bi = np.linalg.inv(o.objects['bottle'])
        b0 = (Bi @ o.objects['brush'] @ np.r_[BRISTLE, 1.0])[:3]
        phi = math.atan2(b0[1], b0[0])
        rt, zt = p['sv_r0'], max(min(b0[2], p['sv_z0']), 0.02)
        R0 = arm.cmd[:3, :3].copy()
        hand = arm.hand
        # palm orientation: the author's (bottle frame) at the frame whose bristle height is nearest the target height
        ref, X = self.ref, self.ref.X['right']
        ts = list(range(max(ref.lift, ref.s0 - 15), min(ref.n, ref.s1 + 15)))
        az = np.array([bristle_in_bottle(ref.bottle[t], ref.brush[t])[2] for t in ts])
        PR = [(np.linalg.inv(ref.bottle[t]) @ ref.palm['right'][t] @ X)[:3, :3] for t in ts]
        k = 0
        for k in range(p['sv_timeout']):
            f = float(o.m['hs005_scrub_contact_force'])
            if f < p['sv_fmin']:
                rt = max(rt - p['sv_dr'], p['sv_rmin'])
            elif f > p['sv_fmax']:
                rt = min(rt + p['sv_dr'], p['sv_rmax'])
            if f >= p['sv_fmin'] or zt < p['sv_z0']:
                zt = min(zt + p['sv_vz'], p['sv_z1'] + 0.01)
            B = o.objects['bottle']
            tgt = (B @ np.r_[rt * math.cos(phi), rt * math.sin(phi), zt, 1.0])[:3]
            meas = (o.objects['brush'] @ np.r_[BRISTLE, 1.0])[:3]
            d = p['sv_gain'] * (tgt - meas)
            n = np.linalg.norm(d)
            if n > p['sv_step']:
                d *= p['sv_step'] / n
            # integrate on the command (a goal relative to the measured palm would sit inside the tracking lag),
            # windup limited to sv_wind from the measured palm
            c = arm.cmd[:3, 3] + d
            w = c - o.palm['right'][:3, 3]
            if np.linalg.norm(w) > p['sv_wind']:
                c = o.palm['right'][:3, 3] + w * p['sv_wind'] / np.linalg.norm(w)
            Rg = R0 if p['sv_orient'] == 'hold' else B[:3, :3] @ PR[int(np.argmin(np.abs(az - zt)))]
            G = np.eye(4); G[:3, :3] = Rg; G[:3, 3] = c
            o = yield S.cmd(G, hand, 0.012, None, False)
            if dropped(o, 0.0):
                return Result(False, 'stop')
            if zt >= p['sv_z1'] and int(o.m['hs005_order_progress']) >= 3:
                break
        self.log.append((self.step, 'right', f'scrub_servo k={k} rt={rt:.3f} zt={zt:.3f} phi={math.degrees(phi):.0f}'))
        return Result(True, 'done')

    # ------------------------------------------------------------------ right
    def fh_start(self):
        """server of the force grasp (t37_force.py): one process per episode"""
        import subprocess
        p = self.p
        env = dict(PATH='/usr/bin:/bin', HOME=os.environ.get('TMPDIR', '/tmp'), OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
        self.fh = subprocess.Popen([p.get('paired_python') or os.environ.get('WORKSPACE', '/workspace') + '/envs/dexverse/opfa/bin/python', '-W', 'ignore',
                                    str(Path(__file__).with_name('t37_force.py')), 'serve', '--hand', self.hand], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        self.fh_ix = list(range(7)), [7 + 5 * k + f for f in range(5) for k in range(4)]     # Isaac order (joint k of all fingers after each other) -> skill order
        self.fh_call(op='start', par=p['force_hold']); self.fh_info = []

    def fh_call(self, **k):
        self.fh.stdin.write(json.dumps(k, default=lambda x: np.asarray(x).tolist()) + '\n'); self.fh.stdin.flush()
        r = json.loads(self.fh.stdout.readline())
        if 'error' in r:
            raise RuntimeError('force_hold ' + r['error'])
        return r

    def fh_stop(self):
        if getattr(self, 'fh', None) is not None:
            self.fh.kill(); self.fh = None

    def hand_balls(self, o):
        """{side: (points (world), radii)}: finger links, their middles, palm"""
        env = self.runner.env; P = {}
        for side in ('right', 'left'):
            rb = env._robots[side]; n = list(rb.body_names); b = np.asarray(rb.data.body_state_w.detach().cpu().numpy())[0, :, :3]; v = []
            for f in range(1, 6):
                L = [b[n.index(f'{side}_finger{f}_link{k}')] for k in range(1, 5)] + [o.tips[side][f - 1]]
                v += [(x, 0.011) for x in L] + [(0.5 * (x + y), 0.011) for x, y in zip(L, L[1:])]
            k1 = [b[n.index(f'{side}_finger{f}_link1')] for f in range(2, 6)]; pc = o.palm[side][:3, 3]
            v += [(pc + w * (x - pc), 0.025) for x in k1 for w in (0.0, 0.5)]
            P[side] = (np.array([x for x, _ in v]), np.array([r for _, r in v]))
        return P

    def off_left(self, o, G, step=0.005):
        """palm goal moved away from the left hand where the brush comes nearer to it than left_gap: round the bottle if the hand is beside the brush, outward if it is above or below"""
        m = self.p['left_gap']
        if m <= 0:
            return G
        Y, rY = self.hand_balls(o)['left']; W = o.objects['brush']; L = (Y - W[:3, 3]) @ W[:3, :3]; a = np.clip(L[:, 0], -0.094, 0.19); C = W[:3, 3] + a[:, None] * W[:3, 0]; D = C - Y; n = np.linalg.norm(D, axis=1); c = n - rY - 0.0135; k = int(c.argmin())
        self.flags['left_min'] = min(self.flags.get('left_min', 9.0), float(c[k]))
        if c[k] >= 2.0 * m:
            self.flags['left_s'] = 0.0
        if c[k] >= m:
            return G
        B = o.objects['bottle']; u = B[:3, 2]; r = C[k] - B[:3, 3]; r = r - u * (r @ u); r /= max(np.linalg.norm(r), 1e-6); t = np.cross(u, r); d = D[k] / max(n[k], 1e-6); w = t * float(d @ t) + r * max(0.0, float(d @ r)); q = float(np.linalg.norm(w))
        w = w / q if q > 0.5 else 0.5 * t * (1.0 if d @ t >= 0 else -1.0) + 0.87 * r
        if self.p['left_round']:
            s_ = self.flags.get('left_s', 0.0)
            if not s_:
                h = o.palm['left'][:3, 3] - B[:3, 3]; h = h - u * (h @ u); h /= max(np.linalg.norm(h), 1e-6); a_ = float(d @ t)
                s_ = self.flags['left_s'] = float(np.sign(a_)) if abs(a_) > 0.3 else (1.0 if float(np.cross(h, r) @ u) >= 0 else -1.0)
            w = s_ * t + 0.35 * r * (1.0 if float(d @ r) > 0 and c[k] < 0.5 * m else 0.0); w = w / np.linalg.norm(w)
        v = min(m - float(c[k]) + (0.002 if self.p['left_round'] else 0.0), step); G = G.copy(); P = o.palm['right'][:3, 3]; e = G[:3, 3] - P; e = e - w * min(float(e @ w), 0.0)      # nothing towards the hand, v away from it
        if c[k] < 0.3 * m:                          # nearly touching: not along the finger either
            e = e * 0.3
        G[:3, 3] = P + e + w * v; self.flags['left_n'] = self.flags.get('left_n', 0) + 1
        return G

    def lay_place(self, o):
        """where to lay the brush down: flat at the place it was picked up (its yaw +-50 deg, either way round), with the roll in the hand and the way there
        that the arm can do, clear of the bottle and both hands. -> (way of palm poses, text) or None"""
        B = o.objects['bottle']; Bi = np.linalg.inv(B); P = self.hand_balls(o); pio = np.linalg.inv(o.objects['brush']) @ o.palm['right']; Pi = np.linalg.inv(o.palm['right'])
        X = P['right'][0] @ Pi[:3, :3].T + Pi[:3, 3]; rX = P['right'][1]; Y, rY = P['left']; W0 = self.brush_start; ax = np.linspace(-0.094, 0.19, 30)[:, None] * np.array([1.0, 0.0, 0.0]); cand = []

        def far(A, r=0.0):                                    # clearance of world points to the bottle
            q = A @ Bi[:3, :3].T + Bi[:3, 3]; return float((np.hypot(np.maximum(np.hypot(q[:, 0], q[:, 1]) - BOTTLE_R, 0.0), np.maximum(q[:, 2] - 0.236, 0.0)) - r).min())
        for yaw in [a + d for a in (0, 180) for d in range(-50, 51, 10)]:
            for roll in range(0, 360, 15):
                W = np.eye(4); W[:3, :3] = R.from_euler('z', yaw, degrees=True).as_matrix() @ W0[:3, :3] @ R.from_euler('x', roll, degrees=True).as_matrix()
                W[:3, 3] = W0[:3, 3] + W0[:3, 0] * 0.048 - W[:3, 0] * 0.048 + np.array([0.0, 0.0, 0.018])      # turned about the middle of the brush
                bb = far(ax @ W[:3, :3].T + W[:3, 3]) - 0.0135; G = W @ pio; Z = X @ G[:3, :3].T + G[:3, 3]; low = float((Z[:, 2] - rX).min() - (B[2, 3])); hb = far(Z, rX)
                hl = float((np.linalg.norm(Z[:, None] - Y[None], axis=2) - rX[:, None] - rY[None]).min()); yo = yaw - 180 if yaw > 90 else yaw
                cand.append([0.3 * abs(yo) + 0.1 * math.degrees(R.from_matrix(o.palm['right'][:3, :3].T @ G[:3, :3]).magnitude()) + 2000.0 * (max(0.0, 0.06 - bb) + max(0.0, 0.01 - hb) + max(0.0, 0.01 - hl) + max(0.0, 0.004 - low)), yaw, roll, G, bb, low])
        cand.sort(key=lambda c: c[0]); cand = cand[:120]; q = np.asarray(self.runner.env._robots['right'].data.joint_pos.detach().cpu().numpy(), float)[0][self.fh_ix[0]]
        for c in cand:
            up_ = c[3].copy(); up_[2, 3] += 0.10; c.append(self.around(B, o.palm['right'], up_, pio, 0.16) + [c[3]])
        for c, h in zip(cand, self.fh_call(op='reach', arm=q, ways=[c[6] for c in cand])['reach']):
            c.append(h); c[0] += 3.0 * h[0] + 2.0 * h[1] + 150.0 * max(0.0, 0.2 - h[2])
        c = min(cand, key=lambda c: c[0]); return c[6], f'lay yaw {c[1]} roll {c[2]} brush-bottle {1e3 * c[4]:.0f} mm low {1e3 * c[5]:.0f} mm arm {c[7]} cost {c[0]:.0f}'

    def around(self, B, P0, P1, pio, rmin, n=10):
        """palm poses from P0 to P1: orientation in one turn, the grip point of the brush in cylinder coordinates of the bottle, not nearer than rmin to its axis"""
        gp = np.array([0.045, 0.0, 0.0]); Bi = np.linalg.inv(B); iv = np.linalg.inv(pio); g0 = (iv @ np.r_[gp, 1.0])[:3]      # grip point: brush frame, palm frame below
        a = (Bi @ P0 @ iv @ np.r_[gp, 1.0])[:3]; b = (Bi @ P1 @ iv @ np.r_[gp, 1.0])[:3]; ra, rb = math.hypot(a[0], a[1]), math.hypot(b[0], b[1]); ta, tb = math.atan2(a[1], a[0]), math.atan2(b[1], b[0]); dt = (tb - ta + math.pi) % (2 * math.pi) - math.pi
        dv = R.from_matrix(P1[:3, :3] @ P0[:3, :3].T).as_rotvec(); out = []
        for k in range(1, n + 1):
            u = k / n; Rk = R.from_rotvec(dv * u).as_matrix() @ P0[:3, :3]
            if rmin <= 0:
                p = a + (b - a) * u
            else:
                r = ra + (rb - ra) * u; r = max(r, min(rmin, max(ra, rb) + 1.0) * math.sin(math.pi * min(max(u, 0.0), 1.0)) ** 0.5 if 0 < u < 1 else r); t = ta + dt * u; p = np.array([r * math.cos(t), r * math.sin(t), a[2] + (b[2] - a[2]) * u])
            G = np.eye(4); G[:3, :3] = Rk; G[:3, 3] = (B @ np.r_[p, 1.0])[:3] - Rk @ g0
            out.append(G)
        return out

    def choose_side(self, o, BB, pio):
        """choose_one over the strokes of the pool (ref.alts; none: only the given one). The cheapest stroke is written into BB"""
        alts = getattr(self.ref, 'alts', None)
        if not alts:
            return self.choose_one(o, BB, pio)
        best = None; keep, ref = self.p.get('_stroke'), self.ref; p_first = self.p['own_first']; use = self.p['stroke_use'] or {}
        for ep, B_, palm, tip in alts:
            BB[:] = B_; ref.own_palm_b = palm; self.p['_stroke'] = ep; roll = self.choose_one(o, BB, pio); c = self.side_c + 80.0 * max(0.0, tip + 0.3) + (0.0 if ep == self.episode else 1.0 * use.get(ep, 0))
            if best is None or c < best[0]:
                best = (c, ep, B_, palm, roll, self.psi, self.way)
            if p_first is not None and ep == self.episode and c <= p_first:      # the author's own stroke of this layout goes first where the arm can do it
                best = (c, ep, B_, palm, roll, self.psi, self.way); break
        self.p['_stroke'] = keep; BB[:] = best[2]; ref.own_palm_b = best[3]; self.psi, self.way = best[5], best[6]
        self.log.append((self.step, 'right', f'own_roll stroke {best[1]} of {len(alts)} roll {best[4]:.0f} cost {best[0]:.0f}'))
        return best[4]

    def choose_one(self, o, BB, pio):
        """Where round the bottle and with which roll of the hand about the brush the stroke is done: the bottle is round, so both are free. Cheapest of
        palm orientation against the author's (arm reach), turn from the present hand, turn round the bottle against the author's stroke, and missing
        clearance: brush to left hand, right hand to bottle and left hand (links as balls, privileged poses). e005942: the brush ran into the left thumb
        on its way up; e005977 Wuji2: the middle finger's base pushed the bottle over. Sets self.psi, returns the roll (deg)"""
        p, ref, env = self.p, self.ref, self.runner.env; B = o.objects['bottle']
        P = self.hand_balls(o)
        X, rX = P['right']; Pi = np.linalg.inv(o.palm['right']); X = X @ Pi[:3, :3].T + Pi[:3, 3]; Bi = np.linalg.inv(B); Y = P['left'][0] @ Bi[:3, :3].T + Bi[:3, 3]; rY = P['left'][1]
        W = [at(BB, t) for t in np.linspace(ref.s0, ref.s0 + 0.75 * (ref.s1 - ref.s0), 6)]           # bottle frame; it ends in the top band
        lp = (Bi @ o.palm['left'])[:3, 3]; laz = math.atan2(lp[1], lp[0]); bm = bristle_in_bottle(np.eye(4), at(BB, getattr(ref, 'own_mid', ref.s0))); baz = math.atan2(bm[1], bm[0])
        want = ref.own_palm_b[:3, :3]; now = (Bi @ o.palm['right'])[:3, :3]; ang = lambda a, b: math.degrees(R.from_matrix(a.T @ b).magnitude()); Gm = at(BB, getattr(ref, 'own_mid', ref.s0)); cand = []  # noqa: E731
        lead, side_ = at(BB, max(ref.s0 - 12, 0)), at(BB, max(ref.s0 - 6, 0)); ax = np.linspace(-0.094, 0.19, 30)[:, None] * np.array([1.0, 0.0, 0.0])
        own = p.get('_stroke') in (None, self.episode)          # another layout's stroke may be done anywhere round this bottle
        for psi in range(-90, 91, 10) if own else range(-170, 181, 10):
            Rz = np.eye(4); Rz[:3, :3] = R.from_euler('z', psi, degrees=True).as_matrix(); bl = 1.0
            for G in [lead, side_] + W:
                A = ax @ (Rz @ G)[:3, :3].T + (Rz @ G)[:3, 3]; bl = min(bl, float((np.linalg.norm(A[:, None] - Y[None], axis=2) - rY[None]).min()) - 0.0135)
            for d in np.arange(-180.0, 180.0, 10.0):
                Rr = np.eye(4); Rr[:3, :3] = R.from_euler('x', d, degrees=True).as_matrix(); M = (Rz @ Gm @ Rr @ pio)[:3, :3]
                cand.append([0.3 * ang(want, M) + 0.2 * ang(now, M) + (0.2 * abs(psi) if own else 0.0) + p['side_cost'] * max(0.0, p['side_from'] + math.cos(baz + math.radians(psi) - laz)) + 3000.0 * max(0.0, p['roll_gap'] - bl), psi, d, bl, 1.0, ang(want, M), Rz, Rr, None])
        cand.sort(key=lambda c: c[0]); cand = cand[:400]
        for c in cand:
            g = 1.0
            for G in W:
                Q_ = c[6] @ G @ c[7] @ pio; Z = X @ Q_[:3, :3].T + Q_[:3, 3]; r = np.hypot(Z[:, 0], Z[:, 1])
                g = min(g, float((np.hypot(np.maximum(r - BOTTLE_R, 0.0), np.maximum(Z[:, 2] - 0.236, 0.0)) - rX).min()), float((np.linalg.norm(Z[:, None] - Y[None], axis=2) - rX[:, None] - rY[None]).min()))
            c[4] = g; c[0] += 3000.0 * max(0.0, p['roll_gap'] - g)
            P1 = B @ c[6] @ lead @ c[7] @ pio; w_, c_way = -1.0, None      # way to the start of the stroke: straight, or in an arc round the bottle at 16 / 22 cm
            for rm in (0.0, 0.16, 0.22) if p['way_clear'] <= 0.02 else (0.0, 0.16, 0.20, 0.24, 0.28):
                way = self.around(B, o.palm['right'], P1, pio, rm); g_ = 1.0
                for Pk in way:
                    Wk = Bi @ Pk @ np.linalg.inv(pio); A = ax @ Wk[:3, :3].T + Wk[:3, 3]
                    g_ = min(g_, float((np.hypot(np.maximum(np.hypot(A[:, 0], A[:, 1]) - BOTTLE_R, 0.0), np.maximum(A[:, 2] - 0.236, 0.0))).min()) - 0.0135, float((np.linalg.norm(A[:, None] - Y[None], axis=2) - rY[None]).min()) - 0.0135)
                    if g_ < w_:
                        break
                if g_ > w_ + 0.002:
                    w_, c_way = g_, way
                if w_ > p['way_clear']:
                    break
            c.append(c_way); c.append(w_)
            c[0] += 3000.0 * max(0.0, 0.02 - w_) + (600.0 * max(0.0, p['way_clear'] - max(w_, 0.02)) if p['way_clear'] > 0.02 else 0.0)
        q = np.asarray(env._robots['right'].data.joint_pos.detach().cpu().numpy(), float)[0][self.fh_ix[0]]
        full = lambda h: 3.0 * h[0] + 2.0 * h[1] + 150.0 * max(0.0, 0.3 - h[2]) + p['margin_hard'] * max(0.0, p['margin_from'] - h[2]) + p['err_hard'] * max(0.0, h[0] - 4.0)  # noqa: E731  what the arm cannot do counts most
        for c, h in zip(cand, self.fh_call(op='reach', arm=q, ways=[c[9] + [B @ c[6] @ G @ c[7] @ pio for G in (W[0], W[-1])] for c in cand])['reach']):
            c[8] = h
        cand.sort(key=lambda c: c[0] + full(c[8])); cand = cand[:30]
        for c, h in zip(cand, self.fh_call(op='reach', arm=q, ways=[c[9] + [B @ c[6] @ G @ c[7] @ pio for G in [side_] + W] for c in cand])['reach']):
            c[8] = h; c[0] += full(h)
        best = min(cand, key=lambda c: c[0]); first = min((c for c in cand if c[1] == 0), key=lambda c: c[0], default=best)
        self.way = best[9]; self.side_c = float(best[0])
        self.psi = np.eye(4); self.psi[:3, :3] = R.from_euler('z', best[1], degrees=True).as_matrix()
        f_ = lambda b: 'round %d roll %d brush-left %.0f mm hand %.0f mm palm_err %.0f arm %s way %.0f mm cost %.0f' % (b[1], b[2], 1e3 * b[3], 1e3 * b[4], b[5], b[8], 1e3 * b[10], b[0])  # noqa: E731
        self.log.append((self.step, 'right', 'own_roll ' + f_(best) + ' | without turning round: ' + f_(first)))
        return float(best[2])

    def light_touch(self, o, G):
        """palm goal of the path with its part along the bottle radius replaced: from the measured palm in by a share of the measured gap, or, in contact,
        by the missing force (admittance). The path radius plus press steps hit the bottle with 2..8 N at every touch"""
        p = self.p; g, r = self.brush_gap(o, True); f = float(o.m['hs005_scrub_contact_force']); P = o.palm['right']
        self.f_lp = 0.5 * getattr(self, 'f_lp', 0.0) + 0.5 * f
        if getattr(self, 'v_step', None) != self.step:      # once per step (the goal is asked for twice)
            rp_ = float((P[:3, 3] - o.objects['bottle'][:3, 3]) @ r); v_ = float(np.clip(getattr(self, 'rp0', rp_) - rp_, -0.006, 0.006)); self.rp0 = rp_; self.v_in = 0.5 * getattr(self, 'v_in', 0.0) + 0.5 * v_; self.v_step = self.step      # speed of the palm towards the bottle (m per step)
        if g > p['touch_far']:
            return G
        d = float(np.clip((p['touch_f'] - self.f_lp - p['touch_d'] * self.v_in) / p['touch_k'], -p['touch_back'], 0.0012)) if f > 1e-6 else float(np.clip(p['touch_brake'] * g, p['touch_in'], 0.0025))
        if p['touch_seek']:
            self.seek_d = min(getattr(self, 'seek_d', 0.0) + 0.0003, 0.006) if f <= 1e-6 else 0.7 * getattr(self, 'seek_d', 0.0); d += self.seek_d if f <= 1e-6 else 0.0
        along = float((P[:3, 3] - G[:3, 3]) @ r); G = G.copy(); G[:3, 3] += r * (float(np.clip(along, -0.05, 0.05)) - d); return G

    def brush_gap(self, o, radial=False):
        """measured clearance between the brush (bristles, ferrule) and the bottle body (m, < 0: pressed in)"""
        B, W = o.objects['bottle'], o.objects['brush']; a, u, b, v = B[:3, 3], B[:3, 2], W[:3, 3], W[:3, 0]; c = float(u @ v); d = b - a
        t = float(np.clip(((d @ u) * c - d @ v) / max(1 - c * c, 1e-6), -0.093, 0.013)); r = b + t * v - a
        r = r - u * (r @ u); n = float(np.linalg.norm(r)); e = r / max(n, 1e-6)
        g = n - BOTTLE_R - 0.0135 * math.sqrt(max(0.0, 1.0 - float(e @ v) ** 2))      # flat end: pointing at the bottle the brush touches with its end face
        return (g, e) if radial else g

    def bottle_push(self, o, mu=0.6):
        """force of the bottle on the brush and its point (world, privileged): measured normal force along the bottle radius at the nearest point of
        the two axes + sliding friction against the motion of that point of the brush; smoothed. None while they do not touch"""
        f = float(o.m['hs005_scrub_contact_force']); B, W = o.objects['bottle'], o.objects['brush']; w0 = getattr(self, 'fh_w0', None); self.fh_w0 = W.copy()
        a, u, b, v = B[:3, 3], B[:3, 2], W[:3, 3], W[:3, 0]; c = float(u @ v); d = b - a
        t = float(np.clip(((d @ u) * c - d @ v) / max(1 - c * c, 1e-6), -0.093, 0.013))      # along the brush: bristles and ferrule
        p = b + t * v; r = p - a; r = r - u * (r @ u); r = r / max(np.linalg.norm(r), 1e-6)
        F = f * r
        if w0 is not None and f > 1e-6:
            s = p - (w0 @ np.r_[t, 0, 0, 1.0])[:3]; s = s - r * (s @ r); F = F - mu * f * s / max(np.linalg.norm(s), 1e-3)
        g = getattr(self, 'fh_push', np.zeros(3)); self.fh_push = 0.5 * g + 0.5 * F
        return None if np.linalg.norm(self.fh_push) < 1e-3 else np.r_[self.fh_push, p - 0.0135 * r]

    def held_hand(self, o, hand):
        """finger command of this step: the force grasp if it runs, else the given fixed command"""
        if getattr(self, 'fh', None) is None:
            return hand
        q = np.asarray(self.runner.env._robots['right'].data.joint_pos.detach().cpu().numpy(), float)[0]
        ext = self.bottle_push(o)
        r = self.fh_call(op='act', arm=q[self.fh_ix[0]], q=q[self.fh_ix[1]], brush=T_pose(o.objects['brush']), cmd=np.asarray(self.runner.arms['right'].hand, float), ext=ext, nf=self.flags.get('fh_nf'))
        self.fh_info.append((self.step, r['info']))
        if r['info'].get('lost'):                      # brush gone: let go of the squeeze at once and open
            if self.lost_at is None:
                self.lost_at = (self.step, q[self.fh_ix[1]].copy())
            w = min(1.0, (self.step - self.lost_at[0]) / 12.0); return self.lost_at[1] + (np.asarray(self.ref.q2['right'][-1], float) - self.lost_at[1]) * w
        self.lost_at = None
        if self.step % 20 == 0 or r['info'].get('lost'):
            self.log.append((self.step, 'right', 'fh ' + json.dumps(r['info']) + f' ff {np.round(o.ff, 1).tolist()}'))
        return np.asarray(r['cmd'], float)

    def hold_tests(self, arm):
        """Grasp test after the lift, hand command frozen: still / translate 10 cm / rotate 50 deg (60 steps each, in-hand rotation
        of the brush), then the situation in which the brush is actually lost: the bristle point is pressed on the bottle side
        (first band) up to press_test_f N and the palm is raised 5 cm with the press kept."""
        p = self.p
        self.enter('right', 'hold_test')
        hq = np.asarray(arm.hand, float); P0 = arm.cmd.copy(); o = yield S.cmd(P0, hq)

        def turn(a_, b_):
            return float(np.degrees(R.from_matrix(a_[:3, :3].T @ b_[:3, :3]).magnitude()))

        def shifted(G, d):
            G = G.copy(); G[:3, 3] += d; return G
        out = {}
        if p['force_hold'] is not None:
            self.fh_start()
            for _ in range(30):
                o = yield S.cmd(P0, hq, 0.006, math.radians(3.0), 'pos')
        away = (o.objects['brush'][:3, 3] - o.objects['bottle'][:3, 3]) * np.array([1.0, 1.0, 0.0])    # clear of the bottle and the left hand
        tdir = 0.08 * away / max(np.linalg.norm(away), 1e-6) + np.array([0.0, 0.0, 0.06])
        for name, mk in (('still', lambda w: P0), ('translate', lambda w: shifted(P0, tdir * w)),
                         ('rotate', lambda w: np.block([[R.from_euler('y', 50.0 * w, degrees=True).as_matrix() @ P0[:3, :3], P0[:3, 3][:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))):
            a0 = np.linalg.inv(o.objects['brush']) @ o.palm['right']; mx = 0.0
            for i in range(60):
                w = math.sin(math.pi * (i + 1) / 60)          # out and back
                o = yield S.cmd(mk(w), hq, 0.006, math.radians(3.0), 'pos')
                mx = max(mx, turn(a0, np.linalg.inv(o.objects['brush']) @ o.palm['right']))
            out[name] = [round(mx, 1), round(turn(a0, np.linalg.inv(o.objects['brush']) @ o.palm['right']), 1), np.round(o.ff, 1).tolist(), round(float(o.force['right']), 1)]
        if p['press_test_f'] and float(o.force['right']) > 0.05:
            # 4th version (12-25): the side of the bottle and the height are fixed at the start. The palm (measured, orientation kept) goes
            # only along that radius, so the bristles cannot walk round the bottle or up it while the command winds up (3rd version: 0.9 N).
            rel = lambda q_: np.linalg.inv(q_.objects['brush']) @ q_.palm['right']  # noqa: E731
            a0 = rel(o); mx = 0.0; fmax = 0.0; fm = p['press_test_f']
            B = o.objects['bottle'].copy(); up = B[:3, 2]
            # brush where the author's is at the start of the scrub (a pose the arm reaches; the pose after the lift is not one: the arm
            # slid up along its limit), carried there on the author's path 4 cm outside of it
            ref = self.ref; t0 = min(ref.lift + p['lift_extra'], ref.s0); pib = np.linalg.inv(o.objects['brush']) @ o.palm['right']

            def place(t):
                W = B @ np.linalg.inv(ref.bottle[t]) @ ref.brush[t]; bp = (W @ np.r_[BRISTLE, 1.0])[:3]
                rr = bp - B[:3, 3]; h = float(rr @ up); rr = rr - up * h; r_ = float(np.linalg.norm(rr)); e_ = rr / r_
                hz = BANDS[0] - h if t == ref.s0 else 0.0
                return shifted(W, e_ * max(BOTTLE_R + 0.035 - r_, 0.0) + up * hz) @ pib, e_
            k = 0
            for t in range(t0, ref.s0 + 1):
                S0, er = place(t)
                for _ in range(3 if t < ref.s0 else 100):
                    o = yield S.cmd(S0, hq, 0.008, math.radians(3.0), 'pos'); k += 1
                    mx = max(mx, turn(a0, rel(o)))
                    if t == ref.s0 and np.linalg.norm(o.palm['right'][:3, 3] - S0[:3, 3]) < 0.004:
                        break
            at_err = [round(1e3 * float(np.linalg.norm(o.palm['right'][:3, 3] - S0[:3, 3])), 1), round(turn(S0, o.palm['right']), 1), round(mx, 1)]
            a0 = rel(o); mx = 0.0
            d = 0.0; ser = [[], []]; held = 0.0; dc = None; lost = False

            def note(q_, f_, w_, k_):
                nonlocal mx, fmax, held, lost
                x_ = turn(a0, rel(q_)); mx = max(mx, x_); fmax = max(fmax, f_)
                lost = lost or float(q_.force['right']) < 0.05 or x_ > 60.0
                if not lost:
                    held = max(held, f_)
                if k_ % 5 == 4 or lost:                       # [press N, in-hand turn deg, commanded press depth after the contact mm, palm error mm]
                    ser[w_].append([round(f_, 1), round(x_, 1), round(1e3 * (d - (dc or d)), 1), round(1e3 * float(np.linalg.norm(q_.palm['right'][:3, 3] - self._tgt)), 1)])
            for k in range(130):                              # press: 2 mm a step to the contact, then 0.5 mm a step
                f = float(o.m['hs005_scrub_contact_force'])
                if f > 1e-6 and dc is None:
                    dc = d
                if f >= fm or lost or (dc is not None and d - dc > 0.045):
                    break
                d += 0.0005 if dc is not None else 0.002
                self._tgt = shifted(S0, -er * d)[:3, 3]; o = yield S.cmd(shifted(S0, -er * d), hq, 0.008, math.radians(3.0), 'pos')
                note(o, float(o.m['hs005_scrub_contact_force']), 0, k)
            reach = [k, round(fmax, 1), round(mx, 1)]
            for i in range(50):                               # raise 5 cm at the press depth reached (backed off only above the asked force)
                if lost:
                    break
                if float(o.m['hs005_scrub_contact_force']) > fm:
                    d -= 0.0005
                self._tgt = shifted(S0, -er * d + up * 0.001 * (i + 1))[:3, 3]; o = yield S.cmd(shifted(S0, -er * d + up * 0.001 * (i + 1)), hq, 0.008, math.radians(3.0), 'pos')
                note(o, float(o.m['hs005_scrub_contact_force']), 1, i)
            out['press_climb'] = [round(mx, 1), round(turn(a0, rel(o)), 1), np.round(o.ff, 1).tolist(), round(float(o.force['right']), 1),
                                  dict(at_err_mm_deg_turn=at_err, reach=reach, held_f=round(held, 1), lost=lost, press=ser[0], climb=ser[1], prog=int(o.m['hs005_order_progress']))]
        self.log.append((self.step, 'right', f'hold_test {json.dumps(out)}'))
        return out

    def right_paired(self):
        """t37_paired.py (author demo of the SAME layout + MuJoCo-tuned parameters) served by a MuJoCo python; closed
        loop on the live brush / bottle / palm."""
        import subprocess
        p, arm = self.p, self.runner.arms['right']
        if Program.proc is None or Program.proc.poll() is not None:
            env = dict(PATH='/usr/bin:/bin', HOME=os.environ.get('TMPDIR', '/tmp'), OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
            Program.proc = subprocess.Popen([p['paired_python'], '-W', 'ignore', str(Path(__file__).with_name('t37_paired.py')), 'serve',
                                             '--hand', self.hand, '--eps', '0', '--out', p['paired_dir'].format(hand=self.hand)],
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)

        def call(**k):
            Program.proc.stdin.write(json.dumps(k, default=lambda x: np.asarray(x).tolist()) + '\n'); Program.proc.stdin.flush()
            o = json.loads(Program.proc.stdout.readline())
            if 'error' in o:
                raise RuntimeError(o['error'])
            return o

        robot = self.runner.env._robots['right']
        ja = [list(robot.joint_names).index(f'joint{k}_right') for k in range(1, 8)]

        def st(o):
            P = o.palm['right']
            return dict(obj=T_pose(o.objects['brush']), bottle=T_pose(o.objects['bottle']),
                        palm=np.r_[P[:3, 3], R.from_matrix(P[:3, :3]).as_rotvec()], hand=np.asarray(arm.hand, float),
                        ff=np.asarray(o.ff, float), fs=float(o.m['hs005_scrub_contact_force']),
                        arm=np.asarray(robot.data.joint_pos.detach().cpu().numpy(), float)[0, ja])
        o = yield S.cmd(arm.cmd, arm.hand)
        self.z_brush0 = float(o.objects['brush'][2, 3]); z_start = [None]
        r = call(op='start', ep=int(self.episode[1:]), st=st(o), th=p.get('paired_th') or {})
        self.log.append((self.step, 'right', f'paired start n={r["n"]}'))
        names = {'approach': 'approach', 'reach': 'grasp', 'close': 'grasp', 'carry': 'lift', 'scrub': 'scrub', 'open': 'release',
                 'retreat': 'away'}
        while True:
            r = call(op='act', st=st(o))
            nm = names.get(r['stage'], r['stage'])
            if nm != self.stage['right']:
                self.enter('right', nm, r['stage'])
                if nm == 'release':
                    self.flags['rel_start'] = self.step
                if nm == 'away':
                    self.flags['released'] = True; self.right_released = self.step
            if p['hold_test'] and r['stage'] in ('carry', 'scrub'):
                if z_start[0] is None:
                    z_start[0] = (self.step, float(o.objects['brush'][2, 3]))
                if float(o.objects['brush'][2, 3]) - self.z_brush0 > 0.04 or self.step - z_start[0][0] > 60 or r['stage'] == 'scrub':
                    self.log.append((self.step, 'right', f'lift rise={float(o.objects["brush"][2, 3]) - self.z_brush0:.3f} ff={np.round(o.ff, 1).tolist()}'))
                    yield from self.hold_tests(arm)
                    return Result(False, 'hold_test')
            c = np.asarray(r['cmd'], float)
            if r.get('dbg') and self.step % 10 == 0:
                self.log.append((self.step, 'right', 'pd ' + r['dbg'] + ' fs %.2f ff %s' % (float(o.m['hs005_scrub_contact_force']), np.round(o.ff, 1).tolist())))
            G = np.eye(4); G[:3, :3] = R.from_rotvec(c[3:6]).as_matrix(); G[:3, 3] = c[:3]
            o = yield S.cmd(G, c[6:26])
            if r['last']:
                break
        g = o.palm['right'].copy()
        while True:
            o = yield S.cmd(g, arm.hand)

    def paired_proc(self):
        import subprocess
        p = self.p
        if Program.proc is None or Program.proc.poll() is not None:
            env = dict(PATH='/usr/bin:/bin', HOME=os.environ.get('TMPDIR', '/tmp'), OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
            Program.proc = subprocess.Popen([p['paired_python'], '-W', 'ignore', str(Path(__file__).with_name('t37_paired.py')), 'serve',
                                             '--hand', self.hand, '--eps', '0', '--out', p['paired_dir'].format(hand=self.hand)],
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)

        def call(**k):
            Program.proc.stdin.write(json.dumps(k, default=lambda x: np.asarray(x).tolist()) + '\n'); Program.proc.stdin.flush()
            o = json.loads(Program.proc.stdout.readline())
            if 'error' in o:
                raise RuntimeError(o['error'])
            return o
        return call

    def paired_st(self, o, arm):
        P = o.palm['right']
        d = dict(obj=T_pose(o.objects['brush']), bottle=T_pose(o.objects['bottle']),
                 palm=np.r_[P[:3, 3], R.from_matrix(P[:3, :3]).as_rotvec()], hand=np.asarray(arm.hand, float))
        if self.p.get('paired_fb', True):     # contact feedback for the scrub: finger forces, brush-bottle force, arm joints
            robot = self.runner.env._robots['right']
            ja = [list(robot.joint_names).index(f'joint{k}_right') for k in range(1, 8)]
            d.update(ff=np.asarray(o.ff, float), fs=float(o.m['hs005_scrub_contact_force']),
                     arm=np.asarray(robot.data.joint_pos.detach().cpu().numpy(), float)[0, ja])
        return d

    def scrub_paired(self, arm, lin, rot, stop_fn):
        """hybrid: our grasp / lift / carry, then the paired-demo scrub (author brush-in-bottle path of the SAME layout,
        closed loop on the measured brush-in-palm) with our own grip command."""
        ref, call = self.ref, self.paired_proc()
        o = yield S.cmd(arm.cmd, arm.hand)
        r = call(op='start', ep=int(self.episode[1:]), st=self.paired_st(o, arm), th=self.p.get('paired_th') or {}, stage='scrub')
        ns, j = max(1, r['ns']), 0
        while True:
            r = call(op='act', st=self.paired_st(o, arm))
            if r['stage'] != 'scrub':
                break
            c = np.asarray(r['cmd'], float); u = ref.s0 + (ref.s1 - ref.s0) * min(1.0, j / ns); j += 1
            if r.get('dbg') and self.step % 10 == 0:
                self.log.append((self.step, 'right', 'pd ' + r['dbg'] + ' fs %.2f ff %s' % (float(o.m['hs005_scrub_contact_force']), np.round(o.ff, 1).tolist())))
            G = np.eye(4); G[:3, :3] = R.from_rotvec(c[3:6]).as_matrix(); G[:3, 3] = c[:3]
            o = yield S.cmd(G, self.grip(u), self.p['scrub_lin'], rot, 'pos')
            if stop_fn(o, u):
                return Result(False, 'stop')
        return Result(True, 'done')

    def right(self):
        if self.p['grasp_mode'] == 'paired':
            r = yield from self.right_paired()
            return r
        p, ref, arm = self.p, self.ref, self.runner.arms['right']
        X = ref.X['right']
        lin, rot = p['path_lin'], math.radians(p['path_rot_deg'])
        obs = yield S.cmd(arm.cmd, ref.q2['right'][0])
        F0 = obs.objects['brush'] @ np.linalg.inv(ref.brush0)        # author brush-start frame -> ours
        self.brush_start = obs.objects['brush'].copy()
        off = np.eye(4); off[:3, 3] = p['grasp_off']
        dz = [p['grasp_dz']]

        def zdz(G):
            G = G.copy(); G[2, 3] += dz[0]; return G
        g0 = max(ref.close - p['grasp_pre'], 0)
        PS = [F0 @ ref.palm['right'][t] @ X for t in range(ref.n)]   # palm path in our brush's start frame
        Tb = np.eye(4)
        if p['grasp_yaw']:                          # the hand turned about the vertical through the grip point of the brush
            gp = np.array([0.045, 0.0, 0.0]); Tb[:3, :3] = R.from_rotvec(self.brush_start[:3, :3].T @ np.array([0.0, 0.0, math.radians(p['grasp_yaw'])])).as_matrix(); Tb[:3, 3] = gp - Tb[:3, :3] @ gp
            Tw = self.brush_start @ Tb @ np.linalg.inv(self.brush_start); PS = [Tw @ G for G in PS]
        if p['grip_shift_bx']:
            ax = obs.objects['brush'][:3, 0]
            for t in range(ref.n):
                w = min(1.0, max(0.0, (t - (ref.close - p['grip_shift_frames'])) / p['grip_shift_frames']))
                if t > ref.lift + p['lift_extra']:
                    w = 1.0
                PS[t] = PS[t].copy(); PS[t][:3, 3] += w * p['grip_shift_bx'] * ax
        self.enter('right', 'approach')
        k0 = max(ref.close - p['grip_adapt_frames'], 1) if (p['grip_adapt_m'] > 0 and p['_grip'] is not None) else g0
        k0a = min(k0, g0)
        r = yield from AR.follow_demo(arm, ref.n, lambda o, u: zdz(at(PS, u) @ off), lambda o, u: self.grip(u), slow=p['app_slow'],
                                      lead=1, feedback='pos' if p['app_feedback'] else False, lin=lin, rot=rot, u_end=k0a)
        if k0a < g0 or (p['grip_adapt_m'] > 0 and p['_grip'] is not None):
            o = yield S.cmd(arm.cmd, arm.hand)
            if p['grip_adapt_m'] > 0 and p['_grip'] is not None:
                Bi = np.linalg.inv(o.objects['brush'])
                live = (Bi @ o.palm['right'])[:3, 3]
                pin = lambda t: (Bi @ zdz(PS[t] @ off))[:3, 3]
                pred = live + (pin(ref.close) - pin(k0a))
                dv = (np.asarray(p['_grip']['G'], float)[:3, 3] - pred) * np.asarray(p['grip_adapt_axes'], float)
                if np.linalg.norm(dv) > p['grip_adapt_m']:
                    dv *= p['grip_adapt_m'] / np.linalg.norm(dv)
                dw = o.objects['brush'][:3, :3] @ dv
                nf = max(ref.close - k0a, 1)
                for t in range(k0a, ref.n):
                    w = min(1.0, (t - k0a + 1) / nf)
                    PS[t] = PS[t].copy(); PS[t][:3, 3] += w * dw
                self.log.append((self.step, 'right', f'grip_adapt pred={np.round(pred * 100, 1).tolist()} shift_cm={np.round(dv * 100, 1).tolist()}'))
            if k0a < g0:
                r = yield from AR.follow_demo(arm, ref.n, lambda o, u: zdz(at(PS, u) @ off), lambda o, u: self.grip(u), slow=p['app_slow'],
                                              lead=1, feedback='pos' if p['app_feedback'] else False, lin=lin, rot=rot, u0=k0a, u_end=g0)
        glin, grot = p['grasp_lin'], math.radians(p['grasp_rot_deg'])
        gfb = 'pos' if p['grasp_feedback'] else False
        lag = p['finger_lag']
        if p['grasp_mode'] == 'cik':
            obs = yield from self.cik_grasp(arm, g0, lin, rot)
        else:
            self.enter('right', 'grasp')
            glin, grot = p['grasp_lin'], math.radians(p['grasp_rot_deg'])
            gfb = 'pos' if p['grasp_feedback'] else False
            lag = p['finger_lag']
            gs = ref.close if p['settle_lead'] < 0 else max(ref.close - p['settle_lead'], g0)
            r = yield from AR.follow_demo(arm, ref.n, lambda o, u: zdz(at(PS, u) @ off), lambda o, u: self.grip(u - lag), slow=p['grasp_slow'],
                                          lead=1, feedback=gfb, lin=glin, rot=grot, u0=g0, u_end=gs)
            if p['settle_lead'] >= 0:
                self.enter('right', 'settle')
                if p['grip_settle'] and p['_grip'] is not None:
                    Gs = np.asarray(p['_grip']['G'], float)
                    o = yield S.cmd(arm.cmd, arm.hand)
                    tgt = o.objects['brush'] @ Gs
                    dw = tgt[:3, 3] - zdz(PS[ref.close] @ off)[:3, 3]
                    for t in range(int(gs), ref.n):
                        PS[t] = PS[t].copy(); PS[t][:3, 3] += dw
                    self.log.append((self.step, 'right', f'grip_settle shift_cm={np.round(dw * 100, 1).tolist()}'))
                    r = yield from S.move_palm(arm, lambda o: zdz(at(PS, gs) @ off), self.grip(gs - lag), p['settle_tol_m'], p['settle_tol_deg'],
                                               p['settle_timeout'], feedback='pos', lin=0.004)
                else:
                    r = yield from S.move_palm(arm, lambda o: zdz(at(PS, gs) @ off), self.grip(gs - lag), p['settle_tol_m'], p['settle_tol_deg'],
                                               p['settle_timeout'], feedback='pos', lin=0.004)
                self.log.append((self.step, 'right', f'settle ok={r.ok} err={np.round(r.data.get("err", (0, 0)), 3).tolist()}'))
                if p['settle_tipz'] is not None:
                    fi = [f - 1 for f in p['settle_tipz_fingers']]
                    o = yield S.cmd(arm.cmd, arm.hand)
                    tz = None
                    for i in range(p['settle_timeout']):
                        Bi = np.linalg.inv(o.objects['brush'])
                        tz = float(np.mean([(Bi @ np.r_[o.tips['right'][j], 1.0])[2] for j in fi]))
                        e = tz - p['settle_tipz']
                        if abs(e) < 0.003 or (e > 0 and o.ff[0] > 1.0):
                            break
                        dz[0] = float(np.clip(dz[0] - p['settle_gain'] * e, p['settle_dz_min'], 0.02))
                        o = yield S.cmd(zdz(at(PS, gs) @ off), self.grip(gs - lag), 0.004, None, 'pos')
                    self.log.append((self.step, 'right', f'settle_tipz tz={tz:.3f} dz={dz[0]:.3f} ff={np.round(o.ff, 1).tolist()}'))
                r = yield from AR.follow_demo(arm, ref.n, lambda o, u: zdz(at(PS, u) @ off), lambda o, u: self.grip(u - lag),
                                              slow=p['grasp_slow'], lead=1, feedback=gfb, lin=glin, rot=grot, u0=gs, u_end=ref.close)
        if p['secure_ff'] == 'pre':
            obs = yield from self.ff_squeeze(arm, ref.close - lag)
        # lift: author frames in the LIVE brush frame (palm-in-brush of the author at each frame)
        PB = [Tb @ np.linalg.inv(ref.brush[t]) @ ref.palm['right'][t] @ X for t in range(ref.n)]
        BW = ref.brush
        Fl = [None]

        def lift_pose(o, u):
            if p['grasp_mode'] == 'cik':
                # object-pose target: author brush motion re-anchored at the closure frame; palm keeps the measured
                # palm-in-brush (an in-hand turn of the brush is compensated by the palm)
                if Fl[0] is None:
                    Fl[0] = o.objects['brush'] @ np.linalg.inv(BW[ref.close])
                return Fl[0] @ at(BW, u) @ (np.linalg.inv(o.objects['brush']) @ o.palm['right'])
            # brush follows the author's brush motion re-anchored at the closure frame, palm = brush * author palm-in-brush
            if p['force_hold'] is not None:              # bristles against the bottle (brush lying towards it): away from it while rising (e005985: jammed at 5 N)
                g_, r_ = self.brush_gap(o, True)
                if g_ < 0.012 and self.step != getattr(self, 'lift_step', -1):
                    self.lift_off = self.lift_off + r_ * 0.003 * (1.0 if g_ > 0.004 else 2.0)
                self.lift_step = self.step
            if p['grasp_frame'] == 'start':
                G_ = zdz(at(PS, u) @ off).copy(); G_[:3, 3] += self.lift_off; return G_
            if Fl[0] is None:
                Fl[0] = o.objects['brush'] @ np.linalg.inv(BW[ref.close])
            return Fl[0] @ at(BW, u) @ at(PB, u) @ off
        z0 = float(obs.objects['brush'][2, 3])
        tries = 0
        while True:
            self.enter('right', 'lift', f'try={tries}')
            u_end = min(ref.lift + p['lift_extra'], ref.n - 1)
            u_a = ref.close
            if p['secure_ff'] == 'spin' and tries == 0 and ref.lift > ref.close:
                r = yield from AR.follow_demo(arm, ref.n, lift_pose, lambda o, u: self.grip(u - lag), slow=p['grasp_slow'], lead=1,
                                              feedback=gfb, lin=glin, rot=grot, u0=ref.close, u_end=ref.lift)
                yield from self.ff_squeeze(arm, ref.lift - lag)
                u_a = ref.lift
            r = yield from AR.follow_demo(arm, ref.n, lift_pose, lambda o, u: self.grip(u - lag), slow=p['grasp_slow'], lead=1,
                                          feedback=gfb, lin=glin, rot=grot, u0=u_a, u_end=u_end)
            obs = yield S.cmd(arm.cmd, arm.hand)
            for _ in range(5):
                obs = yield S.cmd(arm.cmd, arm.hand)
            rise = float(obs.objects['brush'][2, 3] - z0)
            f = float(obs.force['right'])
            self.log.append((self.step, 'right', f'lift rise={rise:.3f} f={f:.2f} safe={obs.m["hs005_right_safe_grasp_seen"]}'))
            if rise >= (0.006 if p['force_hold'] is not None and f > 5.0 else p['lift_ok']) and f > 0.05:      # force grasp: held, the rest of the lift comes before the carry
                break
            if tries >= p['retries']:
                return Result(False, f'no_lift rise={rise:.3f} f={f:.2f}')
            tries += 1
            # re-grasp: open, rise, then the author's pre-closure approach in the LIVE brush frame, close again
            self.enter('right', 'regrasp')
            yield from S.release(arm, ref.q2['right'][g0], up_m=0.06, steps=20)
            obs = yield S.cmd(arm.cmd, ref.q2['right'][g0])
            # sweep again from the author pre-closure frame with the path re-anchored at the brush's current pose, lower
            F1 = obs.objects['brush'] @ np.linalg.inv(ref.brush0)
            PS[:] = [F1 @ ref.palm['right'][t] @ X for t in range(ref.n)]
            dz[0] += p['retry_dz']
            ga = max(g0 - 10, 0)
            G = zdz(at(PS, ga) @ off); G[2, 3] += 0.04
            r = yield from S.move_palm(arm, lambda o: G, ref.q2['right'][ga], 0.02, 12.0, 80)
            r = yield from AR.follow_demo(arm, ref.n, lambda o, u: zdz(at(PS, u) @ off), lambda o, u: self.grip(u), slow=p['grasp_slow'],
                                          lead=1, lin=glin, rot=grot, u0=ga, u_end=ref.close)
            Fl[0] = None
            z0 = min(z0, float(obs.objects['brush'][2, 3]))
        self.flags['lift_pib'] = np.linalg.inv(obs.objects['brush']) @ obs.palm['right']
        if p['hold_sq'] > 0:
            add = np.zeros(20)
            for f in range(1, 6):
                if obs.ff[f] > 0.5 or (p['hold_sq_allf'] and f > 1):
                    j = 4 * (f - 1); add[[j, j + 2, j + 3]] = p['hold_sq'] * (p['hold_sq_w'][f - 1] if p['hold_sq_w'] else 1.0)
            base = np.asarray(arm.hand, float); hold = arm.cmd.copy()
            pib0 = self.flags['lift_pib']; w_last = 0.0
            for i in range(p['hold_sq_steps']):
                w = (i + 1) / p['hold_sq_steps']
                obs = yield S.cmd(hold, base + add * w)
                if p['hold_sq_deg'] is not None:
                    pib = np.linalg.inv(obs.objects['brush']) @ obs.palm['right']
                    turn = float(np.degrees(R.from_matrix(pib0[:3, :3].T @ pib[:3, :3]).magnitude()))
                    if turn > p['hold_sq_deg']:
                        obs = yield S.cmd(hold, base + add * w_last)
                        self.log.append((self.step, 'right', f'hold_sq stop turn={turn:.1f} w={w_last:.2f}'))
                        w = w_last
                        break
                w_last = w
            add = add * w_last if p['hold_sq_deg'] is not None else add
            self.squeeze = (self.squeeze if getattr(self, 'squeeze', None) is not None else 0) + add
            self.log.append((self.step, 'right', f'hold_sq ff={np.round(obs.ff, 1).tolist()}'))
        if p['wrap'] > 0:
            add = np.zeros(20); base = np.asarray(arm.hand, float); hold = arm.cmd.copy()
            if p['little_q'] is not None:                       # the little finger comes straight and closes from its base only: curled, it passed under the handle (Sharpa, 14..16 mm short)
                q_ = np.asarray(self.runner.env._robots['right'].data.joint_pos.detach().cpu().numpy(), float)[0][self.fh_ix[1]] if getattr(self, 'fh_ix', None) is not None else base; a0 = np.asarray(q_[16:20], float) - base[16:20]; a1 = np.radians(p['little_q']) - base[16:20]
                for i in range(12):
                    add[16:20] = a0 + (a1 - a0) * (i + 1) / 12; obs = yield S.cmd(hold, base + add)
                lb = 0.0
                for i in range(60):
                    if obs.ff[5] >= p['wrap_f'] or lb > p['little_max']:
                        break
                    lb += 0.02; add[16] = a1[0] + lb; obs = yield S.cmd(hold, base + add)
                self.log.append((self.step, 'right', f'little n={i} base {np.degrees(base[16] + add[16]):.0f} deg force {obs.ff[5]:.1f} N'))
            for i in range(p['wrap_steps']):
                moved = False
                for f in range(p['wrap_from'], p['wrap_to'] + 1):
                    j = 4 * (f - 1)
                    if obs.ff[f] < p['wrap_f'] and add[j] < p['wrap']:
                        add[j:j + 4] += p['wrap_rate'] * np.asarray(p['wrap_dir'], float); moved = True
                if not moved:
                    break
                if p['wrap_spread']:
                    add[17] = min(p['wrap_spread'], add[17] + 0.015)              # the little finger makes room for the ring finger
                if p['wrap_little']:
                    add[16:20] = p['wrap_little'] * add[12:16]      # the ring finger curled into the little finger that stood still (4..5 mm, Wuji2)
                obs = yield S.cmd(hold, base + add)
            self.squeeze = (self.squeeze if getattr(self, 'squeeze', None) is not None else 0) + add
            self.log.append((self.step, 'right', f'wrap n={i} add={np.round(add[[8, 12, 16]], 2).tolist()} ff={np.round(obs.ff, 1).tolist()}'))
        if p['secure_ff'] == 'post':
            obs = yield from self.ff_squeeze(arm, ref.lift + p['lift_extra'])
        if p['secure'] and not obs.m['hs005_right_safe_grasp_seen']:
            self.enter('right', 'secure')
            delta = np.zeros(20); delta[FLEX] = p['secure_delta']
            hold_pose = arm.cmd.copy()
            done = (lambda o: bool(o.m['hs005_right_safe_grasp_now'])) if p['secure_check'] == 'official' else \
                (lambda o: bool(o.safe_hand and o.force['right'] > 0.05))
            r = yield from AR.squeeze_until(arm, lambda o: hold_pose, arm.hand, delta, done,
                                            rate=p['secure_rate'], timeout=p['secure_timeout'], hold=1)
            self.squeeze = np.asarray(r.data['hand'], float) - np.asarray(self.grip(ref.lift + p['lift_extra']), float)
            obs = yield S.cmd(arm.cmd, r.data['hand'])
            self.log.append((self.step, 'right', f'secure ok={r.ok} gain={r.data["gain"]:.2f} err={self.runner.env._hs005_right_grasp_surface_error:.3f} '
                                                 f'tips={self.runner.env._hs005_right_grasp_tip_count}'))
        # carry + scrub: author brush path in the live bottle frame, palm = setpoint * measured palm-in-brush
        BB = [np.linalg.inv(ref.bottle[t]) @ ref.brush[t] for t in range(ref.n)]
        pio0 = np.linalg.inv(obs.objects['brush']) @ obs.palm['right']
        press = [0.0]

        def brush_goal(o, u, scrub):
            G = o.objects['bottle'] @ self.psi @ at(BB, u)
            if scrub:
                bp = (G @ np.r_[BRISTLE, 1.0])[:3]
                d = o.objects['bottle'][:3, 3] - bp; d[2] = 0.0; d /= max(np.linalg.norm(d), 1e-6)
                G = G.copy(); G[:3, 3] += d * press[0]
                G[:3, 3] += o.objects['bottle'][:3, 2] * band_cap(o, G)
            return G

        def band_cap(o, G):
            # order guard (privileged task geometry): the bristle may not reach a band above the next one in order
            if not p['band_guard']:
                return 0.0
            k = int(o.m['hs005_order_progress'])
            if k >= 3:
                return 0.0
            zb = bristle_in_bottle(o.objects['bottle'], G)[2]
            ceil = BANDS[k] + p['band_guard_m']
            return min(0.0, ceil - zb)

        PBt = [np.linalg.inv(ref.bottle[t]) @ ref.palm['right'][t] @ X for t in range(ref.n)]
        corr = np.zeros(3)
        yaw = [0.0]
        roll = [0.0]

        def face_ang(Bw, Bo):
            # angle (about the brush x axis, brush frame) of the direction bristle point -> bottle axis
            bp = Bw @ np.r_[BRISTLE, 1.0]
            ax = Bo[:3, 2]; v = Bo[:3, 3] - bp[:3]; v = v - ax * (v @ ax)
            vb = Bw[:3, :3].T @ v
            return math.degrees(math.atan2(vb[2], vb[1]))
        ang_ref = float(np.degrees(np.angle(np.mean([np.exp(1j * np.radians(face_ang(ref.brush[t], ref.bottle[t])))
                                                             for t in range(ref.s0, ref.s1 + 1)]))))
        self.flags['face_ref'] = ang_ref

        def face_err(o):
            e = face_ang(o.objects['brush'], o.objects['bottle']) - ang_ref
            return (e + 180.0) % 360.0 - 180.0

        def face_update(o):
            e = face_err(o)
            if abs(e) > 2.0:
                roll[0] = float(np.clip(roll[0] + np.clip(e, -p['face_rate_deg'], p['face_rate_deg']), -p['face_max_deg'], p['face_max_deg']))
            return e

        def apply_roll(o, G):
            if not p['face_align'] or roll[0] == 0.0:
                return G
            Bw = o.objects['brush']
            Rr = R.from_rotvec(Bw[:3, 0] * math.radians(roll[0])).as_matrix()
            c = Bw[:3, 3]
            G = G.copy(); G[:3, :3] = Rr @ G[:3, :3]; G[:3, 3] = c + Rr @ (G[:3, 3] - c)
            return G

        def palm_goal(o, u, scrub):
            if p['track'] == 'brush':
                # force grasp: the palm goal uses the grip the fingers hold on to, not the measured one. With the measured one the palm turned after
                # every turn of the brush in the hand, pushed the bristles harder and the turn ran away (12-25: 3 of 3 lost at 0.5..2.7 N)
                if getattr(self, 'fh', None) is not None:
                    if pio_f[0] is None:
                        pio_f[0] = pio0.copy()
                    if self.pio_step != self.step and float(o.m['hs005_scrub_contact_force']) < 1e-6 and float(o.force['right']) > 0.05:
                        pm = np.linalg.inv(o.objects['brush']) @ o.palm['right']; w_ = p['pio_adapt']; g_ = pio_f[0].copy()
                        g_[:3, 3] += w_ * (pm[:3, 3] - g_[:3, 3]); dr_ = R.from_matrix(pm[:3, :3] @ g_[:3, :3].T).as_rotvec(); g_[:3, :3] = R.from_rotvec(w_ * dr_).as_matrix() @ g_[:3, :3]; pio_f[0] = g_
                    self.pio_step = self.step
                    pio = pio_f[0]
                else:
                    pio = np.linalg.inv(o.objects['brush']) @ o.palm['right']
                Gb = brush_goal(o, u, scrub)
                if getattr(ref, 'own_palm_b', None) is not None:
                    if own_roll[0] is None:
                        own_roll[0] = self.choose_side(o, BB, pio)
                    Rr = np.eye(4); Rr[:3, :3] = R.from_euler('x', own_roll[0], degrees=True).as_matrix()
                    Gb = Gb @ Rr
                if scrub and getattr(self, 'fh', None) is not None:
                    # bristle point back on its way (height and round the bottle): the brush has turned a little in the hand since the grip was taken as reference,
                    # the bristles went past the bottle and its neck touched, which is no band (e005993)
                    r_ = self.brush_gap(o, True)[1]; e_ = ((Gb @ np.r_[BRISTLE, 1.0]) - (o.objects['brush'] @ np.r_[BRISTLE, 1.0]))[:3]; e_ = e_ - r_ * float(e_ @ r_)
                    if self.bp_step != self.step:
                        self.bp = np.clip(self.bp + 0.06 * e_, -0.05, 0.05); self.bp_step = self.step
                    G = (Gb @ pio).copy(); G[:3, 3] += self.bp
                    return self.light_touch(o, G)
                G = Gb @ pio
                if getattr(self, 'fh', None) is not None and u >= ref.s0 - 5:     # last bit of the way in: already with the light touch (at carry speed it hit with 4 N, e005993)
                    return self.light_touch(o, G)
                if getattr(self, 'fh', None) is not None and u < ref.s0 - 5:      # carry: round the bottle, not through it (e005985: swept over)
                    g_, r_ = self.brush_gap(o, True)
                    if g_ < 0.035:
                        in_ = float((G[:3, 3] - o.palm['right'][:3, 3]) @ r_); G = G.copy(); G[:3, 3] += r_ * (max(0.0, -in_) + 0.4 * (0.035 - g_))
                return G
            G = (o.objects['bottle'] @ at(PBt, u)).copy()
            Gb = brush_goal(o, u, scrub)
            if scrub:
                G[:3, 3] += o.objects['bottle'][:3, 2] * band_cap(o, o.objects['bottle'] @ at(BB, u))
            bd = (Gb @ np.r_[BRISTLE, 1.0])[:3]
            bm = (o.objects['brush'] @ np.r_[BRISTLE, 1.0])[:3]
            corr[:] += p['corr_gain'] * (bd - bm)
            n = np.linalg.norm(corr)
            if n > p['corr_max']:
                corr[:] *= p['corr_max'] / n
            G[:3, 3] += corr
            if scrub and p['reach_yaw']:
                pib = np.linalg.inv(o.objects['brush']) @ o.palm['right']
                Bi = np.linalg.inv(o.objects['bottle'])
                def rad(th):
                    Rz = R.from_euler('z', th, degrees=True).as_matrix()
                    Gt = G.copy(); Gt[:3, :3] = Rz @ G[:3, :3]
                    Gt = apply_roll(o, Gt)            # the bristle face roll is part of the reach
                    bw = Gt @ np.linalg.inv(pib) @ np.r_[BRISTLE, 1.0]
                    bb = Bi @ bw
                    return abs(math.hypot(bb[0], bb[1]) - (p['reach_r'] - press[0]))
                ths = np.arange(-p['reach_max_deg'], p['reach_max_deg'] + 0.1, 2.5)
                best = float(ths[int(np.argmin([rad(t) for t in ths]))])
                yaw[0] += float(np.clip(best - yaw[0], -p['reach_rate_deg'], p['reach_rate_deg']))
                G = G.copy(); G[:3, :3] = R.from_euler('z', yaw[0], degrees=True).as_matrix() @ G[:3, :3]
            G = apply_roll(o, G)
            if scrub and ent['on']:
                B = o.objects['bottle']; bb = bristle_in_bottle(B, o.objects['brush'])
                G = G.copy(); G[:3, 3] += B[:3, :3] @ (np.r_[bb[0], bb[1], 0.0] / max(math.hypot(bb[0], bb[1]), 1e-6)) * ent['er'] + B[:3, 2] * ent['ez']
            if scrub and lagz[0] != 0.0:
                G = G.copy(); G[:3, 3] += o.objects['bottle'][:3, 2] * lagz[0]
            return G

        pio_f = [None]; self.pio_step = -1
        ent = dict(on=False, er=0.0, ez=0.0)
        lagz = [0.0]; lag0 = [None]
        own_roll = [None]

        def lag_update(o):
            # the bristles stick to the bottle by friction while the hand climbs: the brush tip falls behind and the brush is
            # levered out of the hand. Height of the palm above the bristle point along the bottle axis, against its value when
            # the scrub started; above lag_max the hand waits (goal lowered) and the press is released until the tip follows
            B = o.objects['bottle']; ax = B[:3, 2]
            h = float((o.palm['right'][:3, 3] - (o.objects['brush'] @ np.r_[BRISTLE, 1.0])[:3]) @ ax)
            if lag0[0] is None:
                lag0[0] = h
            lag = h - lag0[0]
            self.flags['lag_max'] = max(self.flags.get('lag_max', 0.0), lag)
            if lag > p['lag_max']:
                lagz[0] = max(lagz[0] - max(p['lag_step'], lag - p['lag_max']), -0.15)      # hold the hand where the tip can follow
                press[0] = max(press[0] - p['press_step'] * 2, p['press_min'])
                self.flags['lag_wait'] = self.flags.get('lag_wait', 0) + 1
            elif lagz[0] < 0.0 and lag < 0.5 * p['lag_max']:
                lagz[0] = min(0.0, lagz[0] + 0.5 * p['lag_step'])

        def ent_update(o, hold_r):
            bb = bristle_in_bottle(o.objects['bottle'], o.objects['brush']); r = math.hypot(bb[0], bb[1]); z = float(bb[2])
            zd = float(np.clip(z, *p['entry_z']))
            ent['ez'] = float(np.clip(ent['ez'] + 0.25 * (zd - z), -0.08, 0.08))
            if hold_r:
                ent['er'] = float(np.clip(ent['er'] + 0.25 * (max(r, p['entry_r']) - r), 0.0, 0.08))
            return abs(zd - z), r

        def dropped(o, u):
            pio = np.linalg.inv(o.objects['brush']) @ o.palm['right']
            if np.linalg.norm(pio[:3, 3] - pio0[:3, 3]) > p['drop_m'] and o.force['right'] < 0.05:
                self.flags['drop_u'] = u
                return True
            return False
        if p['hold_test']:
            yield from self.hold_tests(arm)
            return Result(False, 'hold_test')
        if p['force_hold'] is not None:
            self.fh_start(); hold = arm.cmd.copy()
            for _ in range(p['fh_settle']):
                if self.brush_gap(obs) < 0.015:         # lifted against the bottle: clear of it first (Wuji2 e005965 was pressed to 8.6 N while settling)
                    e_ = obs.objects['brush'][:3, :3] @ np.array([-0.05, 0.0, 0.0]) + obs.objects['brush'][:3, 3] - obs.objects['bottle'][:3, 3]; e_[2] = 0.0
                    hold = hold.copy(); hold[:3, 3] += 0.003 * e_ / max(np.linalg.norm(e_), 1e-6)
                obs = yield S.cmd(hold, arm.hand)
            if p['only_sweep']:                       # up first: the turn to the stroke needs room above the sink floor (e005965: handle on the floor)
                for _ in range(34):
                    hi, g_ = float(obs.objects['brush'][2, 3] - obs.objects['bottle'][2, 3]), self.brush_gap(obs)
                    if hi > 0.13 and g_ > 0.07:
                        break
                    e_ = (obs.objects['brush'] @ np.r_[0.045, 0, 0, 1.0])[:3] - obs.objects['bottle'][:3, 3]; e_[2] = 0.0; e_ /= max(np.linalg.norm(e_), 1e-6)
                    hold = hold.copy(); hold[2, 3] += 0.006 if hi <= 0.13 else 0.0; hold[:3, 3] += e_ * (0.005 if g_ <= 0.07 else 0.0); obs = yield S.cmd(hold, arm.hand, 0.010, None, 'pos')      # and back from the bottle: lifted pointing at it, the brush swept into it while turning (e005993)
            pio0 = np.linalg.inv(obs.objects['brush']) @ obs.palm['right']
        self.enter('right', 'carry')
        u_c0 = min(ref.lift + p['lift_extra'], ref.s0)
        u_c1 = min(u_c0 + p['carry_ramp'], ref.s0)
        if p['only_sweep'] and p['force_hold'] is not None and getattr(ref, 'own_palm_b', None) is not None:
            own_roll[0] = self.choose_side(obs, BB, pio0)       # and there on the way that was checked for the arm: turn and translation together
            Rr = np.eye(4); Rr[:3, :3] = R.from_euler('x', own_roll[0], degrees=True).as_matrix(); lead = max(ref.s0 - 12, 0)
            P0 = obs.palm['right'].copy(); P1 = obs.objects['bottle'] @ self.psi @ at(BB, lead) @ Rr @ pio0; n_ = 0
            for Pk in self.way:
                dv = R.from_matrix(Pk[:3, :3] @ P0[:3, :3].T).as_rotvec(); m_ = int(max(1, math.ceil(max(np.linalg.norm(Pk[:3, 3] - P0[:3, 3]) / 0.007, np.linalg.norm(dv) / math.radians(2.5)))))
                for k in range(1, m_ + 1):
                    w = k / m_; Gk = np.eye(4); Gk[:3, :3] = R.from_rotvec(dv * w).as_matrix() @ P0[:3, :3]; Gk[:3, 3] = P0[:3, 3] + (Pk[:3, 3] - P0[:3, 3]) * w; n_ += 1
                    obs = yield S.cmd(Gk, arm.hand, 0.014, math.radians(5.0), 'pos')
                    if dropped(obs, lead):
                        return Result(False, 'dropped@carry')
                P0 = Pk
            for _ in range(12):
                obs = yield S.cmd(P1, arm.hand, 0.010, math.radians(4.0), 'pos')
            self.log.append((self.step, 'right', f'at_start n={n_} err_mm={1e3 * np.linalg.norm(obs.palm["right"][:3, 3] - P1[:3, 3]):.0f} deg={math.degrees(R.from_matrix(P1[:3, :3].T @ obs.palm["right"][:3, :3]).magnitude()):.0f}'))
            u_c0 = u_c1 = lead
        r = Result(True, '')
        if u_c1 > u_c0:
            r = yield from AR.follow_demo(arm, ref.n, lambda o, u: palm_goal(o, u, False), lambda o, u: self.grip(u),
                                          slow=p['carry_slow0'], lead=1, feedback='pos', lin=lin, rot=rot, stop_fn=dropped,
                                          u0=u_c0, u_end=u_c1)
        if r.cause != 'stop':
            r = yield from AR.follow_demo(arm, ref.n, lambda o, u: palm_goal(o, u, False), lambda o, u: self.grip(u),
                                          slow=p['carry_slow'], lead=1, feedback='pos', lin=lin, rot=rot, stop_fn=dropped,
                                          u0=u_c1, u_end=ref.s0)
        if r.cause == 'stop':
            return Result(False, 'dropped@carry')

        pis = [None]

        tb = [0, 0.0, None, 0]                          # rubbed in the top band: steps, way (m), last point there, steps spent waiting for it

        def top_done(o):
            B_ = o.objects['bottle']; q_ = B_[:3, :3].T @ ((o.objects['brush'] @ np.r_[BRISTLE, 1.0])[:3] - B_[:3, 3])
            if tb[3] != self.step:                      # once per step
                tb[3] = self.step
                if 0.1575 < q_[2] < 0.225 and (float(o.m['hs005_scrub_contact_force']) > 1e-6 or self.brush_gap(o) < 0.0005):
                    tb[0] += 1; tb[1] += float(np.linalg.norm(q_ - tb[2])) if tb[2] is not None else 0.0; tb[2] = q_
                else:
                    tb[2] = None
                self.flags['top_n'] = self.flags.get('top_n', 0) + int(int(o.m['hs005_order_progress']) >= 3 and float(o.m['hs005_path_length']) >= p['path_min'])
            return (tb[0] >= p['top_steps'] and tb[1] >= p['top_way']) or self.flags['top_n'] > p['top_wait']

        def scrub_stop(o, u):
            f = float(o.m['hs005_scrub_contact_force']); td = top_done(o)
            pib = np.linalg.inv(o.objects['brush']) @ o.palm['right']
            if pis[0] is None:
                pis[0] = pib
            slip = float(np.degrees(R.from_matrix(pis[0][:3, :3].T @ pib[:3, :3]).magnitude()))
            hist = self.flags.setdefault('slip_hist', [])
            hist.append(pib)
            # turning in the hand NOW: rotation over the last 5 steps (absolute slip that has stopped does not block pressing)
            rate = float(np.degrees(R.from_matrix(hist[-6][:3, :3].T @ pib[:3, :3]).magnitude())) if len(hist) > 5 else 0.0
            self.flags['slip_rate'] = rate
            if p['touch_press'] is not None and f > p['scrub_f_min'] and 'touch_k' not in self.flags:
                self.flags['touch_k'] = len(hist)
                press[0] = min(press[0], p['touch_press'])
            soft = 'touch_k' in self.flags and len(hist) - self.flags['touch_k'] < p['touch_steps']
            if getattr(self, 'fh', None) is not None:
                press[0] = 0.0                         # the radius is set by light_touch
            elif soft and not (f > p['scrub_f_cap'] or rate > p['scrub_slip_rate']):
                press[0] = min(press[0] + p['touch_step'], p['press_max'])
            elif f > p['scrub_f_cap'] or rate > p['scrub_slip_rate']:
                # held firmly the brush no longer gives way: back off in proportion to the force (a light bottle leans at 1..2 N)
                k_ = float(np.clip(f / p['scrub_f_cap'], 1.0, 4.0)) if getattr(self, 'fh', None) is not None else 1.0
                press[0] = max(press[0] - p['press_step'] * 2 * k_, p['press_min'])
                self.flags['backoff'] = self.flags.get('backoff', 0) + 1
            elif f < p['scrub_f_min']:
                press[0] = min(press[0] + p['press_step'], p['press_max'])
            elif press[0] > p['press_m']:
                press[0] -= p['press_step'] * 0.5
            self.flags['slip_max'] = max(self.flags.get('slip_max', 0.0), slip)
            if p['lag_max'] is not None:
                lag_update(o)
            if ent['on']:
                if int(o.m['hs005_order_progress']) == 0:
                    ez_err, _ = ent_update(o, False)
                    if ez_err < 0.010:
                        ent['er'] = max(0.0, ent['er'] - p['entry_rel'])
                    else:
                        press[0] = p['press_min']
                else:
                    ent['er'] = max(0.0, ent['er'] - p['entry_rel']); ent['ez'] *= 0.96
            if p['face_align']:
                self.flags['face_err_max'] = max(self.flags.get('face_err_max', 0.0), abs(face_update(o)))
            if getattr(self, 'fh', None) is not None and int(o.m['hs005_order_progress']) >= 3 and float(o.m['hs005_path_length']) >= p['path_min'] and td:
                return True                            # all bands and the path length are there: off the bottle now (further up is the left hand)
            return dropped(o, u)
        if p['face_align']:
            self.enter('right', 'face')
            o = yield S.cmd(arm.cmd, arm.hand)
            e = face_err(o); e0 = e
            for i in range(p['face_timeout']):
                if o.force['right'] < 0.05:         # brush no longer in the hand: do not chase it
                    break
                e = face_update(o)
                if abs(e) < p['face_tol_deg']:
                    break
                o = yield S.cmd(palm_goal(o, ref.s0, False), self.grip(ref.s0), lin, rot, 'pos')
            self.log.append((self.step, 'right', f'face err0={e0:.0f} err={e:.0f} roll={roll[0]:.0f} ref={ang_ref:.0f}'))
        self.enter('right', 'scrub')
        press[0] = p['press_m']
        if p['scrub_rot_deg'] is not None and p['force_hold'] is not None:
            rot = math.radians(p['scrub_rot_deg'])
        if p['entry_guard'] and p['scrub_mode'] == 'author':
            ent['on'] = True
            o = yield S.cmd(arm.cmd, arm.hand)
            if p['transit_lin'] > 0:
                ent['er'] = p['transit_out']
                for i in range(p['transit_steps']):
                    G = palm_goal(o, ref.s0, True)
                    if np.linalg.norm(G[:3, 3] - o.palm['right'][:3, 3]) < 0.015 or dropped(o, ref.s0):
                        break
                    o = yield S.cmd(G, self.grip(ref.s0), p['transit_lin'], rot, 'pos')
                self.log.append((self.step, 'right', f'transit n={i}'))
            for i in range(p['entry_steps']):
                ez_err, r_ = ent_update(o, True)
                if i > 3 and ez_err < 0.008 and r_ > p['entry_r'] - 0.006:
                    break
                o = yield S.cmd(palm_goal(o, ref.s0, True), self.grip(ref.s0), lin, rot, 'pos')
            self.log.append((self.step, 'right', f'entry n={i} er={ent["er"]:.3f} ez={ent["ez"]:.3f} zerr={ez_err:.3f} r={r_:.3f}'))
        if p['scrub_mode'] == 'servo':
            r = yield from self.scrub_servo(arm, dropped)
        elif p['scrub_mode'] == 'paired':
            r = yield from self.scrub_paired(arm, lin, rot, scrub_stop)
        else:
          if p['force_hold'] is not None:             # the path waits for the hand: no catching up at full speed into the bottle
              def pace(o):
                  if int(o.m['hs005_order_progress']) >= 3:
                      return 0.0
                  G_ = palm_goal(o, self.u_now, True); e_ = float(np.linalg.norm(G_[:3, 3] - o.palm['right'][:3, 3])); a_ = float(R.from_matrix(G_[:3, :3].T @ o.palm['right'][:3, :3]).magnitude())
                  v_ = float(np.clip(1.5 - max(e_ / 0.015, a_ / math.radians(6.0)), 0.0, 1.0))
                  if low_rub(o) or 0 < tw[0] <= 25 or hopping(o):
                      return 0.0
                  if p['band_hold'] and air[0] < 150:
                      Bo = o.objects['bottle']; z_ = float(((o.objects['brush'] @ np.r_[BRISTLE, 1.0])[:3] - Bo[:3, 3]) @ Bo[:3, 2])
                      if z_ > ((0.086, 0.150, 9.0) if not p['band_cross'] else (0.086, 0.150, 0.190))[min(int(o.m['hs005_order_progress']), 2)] - 0.010:
                          air[0] += 1; return 0.0
                  if p['touch_seek']:
                      air[0] = 0 if float(o.m['hs005_scrub_contact_force']) > 1e-6 else air[0] + 1
                      if 0 < air[0] <= p['touch_seek']:
                          return 0.0
                  # the way only counts while the brush and the left hand touch the bottle: go on slowly until they do (e005972: three bands, 2.8 cm)
                  return v_ if u0_ > self.u_now - 3.0 or (float(o.m['hs005_scrub_contact_force']) > 1e-6 and float(o.force['left']) > 1e-6) else p['wait_pace'] * v_

              osc = [0]; air = [0]; topz = [0.0]; zm = [0.0]

              lr = [0]; tw = [0]
              low_rub = lambda o: p['low_rub'] > 0 and int(o.m['hs005_order_progress']) == 1 and float(o.m['hs005_path_length']) < p['low_rub'] and lr[0] < 160  # noqa: E731

              hp = [0, 0]                                      # steps of the hop, 1 = high enough
              hopping = lambda o: p['hop'] > 0 and hp[0] < 150 and int(o.m['hs005_order_progress']) == 2 and float(o.m['hs005_path_length']) >= p['hop']  # noqa: E731

              def goal_u(o, u):
                  return self.off_left(o, goal_v(o, u))

              def goal_v(o, u):
                  self.u_now = u; G_ = palm_goal(o, u, True)
                  if hopping(o):
                      if hp[0] == 0:
                          self.log.append((self.step, 'right', f"hop from way {float(o.m['hs005_path_length']):.3f}"))
                      hp[0] += 1; Bo = o.objects['bottle']; z_ = float(((o.objects['brush'] @ np.r_[BRISTLE, 1.0])[:3] - Bo[:3, 3]) @ Bo[:3, 2]); g_, r_ = self.brush_gap(o, True)[:2]; G_ = G_.copy()
                      hp[1] = int(hp[1] or z_ > p['hop_z'] - 0.003); lift = float(np.clip(p['hop_z'] - z_, -0.006, 0.010)) if not (p['top_hold'] > 0 and hp[1]) else float(np.clip(p['top_hold'] * (p['hop_z'] - z_), -0.0015, 0.004))
                      if not hp[1]:
                          G_[:3, 3] = o.palm['right'][:3, 3] + r_ * float(np.clip(0.012 - g_, -0.004, 0.006)) + Bo[:3, 2] * (lift if g_ > 0.002 else 0.002)
                      else:
                          G_[:3, 3] = o.palm['right'][:3, 3] - r_ * 0.004 + Bo[:3, 2] * lift
                      return G_
                  if p['band_hold'] and int(o.m['hs005_order_progress']) < 3:
                      # the bristles never come down again (they swung 5..30 mm back below a band boundary while touching: order violation, 7 runs) and do not
                      # leave a band before it was touched (2 runs went past the middle band in the air)
                      Bo = o.objects['bottle']; z_ = float(((o.objects['brush'] @ np.r_[BRISTLE, 1.0])[:3] - Bo[:3, 3]) @ Bo[:3, 2]); lim = ((0.086, 0.150, 0.215) if not p['band_cross'] else (0.086, 0.150, 0.195))[int(o.m['hs005_order_progress'])]; pz = float(o.palm['right'][2, 3]); G_ = G_.copy()
                      if int(o.m['hs005_order_progress']) >= 1:
                          zm[0] = min(max(zm[0], z_, (0.0, 0.0, 0.0925)[int(o.m['hs005_order_progress'])] + p['band_gap']), lim); G_[2, 3] = max(G_[2, 3], pz + zm[0] - z_)
                      if z_ > lim - 0.010:
                          G_[2, 3] = min(G_[2, 3], pz + lim - z_)
                  if low_rub(o):                                  # round the bottle at the lowest band until enough way is made: sinking is no order violation there
                      Bo = o.objects['bottle']; z_ = float(((o.objects['brush'] @ np.r_[BRISTLE, 1.0])[:3] - Bo[:3, 3]) @ Bo[:3, 2]); lr[0] += 1; e_ = self.brush_gap(o, True)[1]; G_ = G_.copy()
                      G_[:3, 3] += np.cross(Bo[:3, 2], e_) * p['low_amp'] * math.sin(2 * math.pi * lr[0] / p['low_period']); G_[2, 3] = float(o.palm['right'][2, 3]) + float(np.clip(0.062 - z_, -0.004, 0.004))
                  if p['band_cross'] and int(o.m['hs005_order_progress']) in (1, 2):
                      # a band edge is crossed off the bottle: without contact the judge does not look at the order
                      Bo = o.objects['bottle']; z_ = float(((o.objects['brush'] @ np.r_[BRISTLE, 1.0])[:3] - Bo[:3, 3]) @ Bo[:3, 2]); ed = (0.0, 0.0925, 0.1575)[int(o.m['hs005_order_progress'])]
                      if ed - 0.009 < z_ < ed + 0.010:
                          r_ = self.brush_gap(o, True)[1]; P_ = o.palm['right'][:3, 3]; G_ = G_.copy(); G_[:3, 3] += r_ * (float((P_ - G_[:3, 3]) @ r_) + 0.006)
                          G_[2, 3] = P_[2] + (ed - 0.005 - z_ if z_ < ed and float(o.m['hs005_scrub_contact_force']) > 1e-6 else 0.010)
                  if int(o.m['hs005_order_progress']) >= 3:       # top band reached, way still short: rub round the bottle at this height
                      if p['band_gap'] > 0:           # stay in the top band: 1.4 cm above its lower edge, not above its upper one
                          Bo = o.objects['bottle']; z_ = float(((o.objects['brush'] @ np.r_[BRISTLE, 1.0])[:3] - Bo[:3, 3]) @ Bo[:3, 2]); pz = float(o.palm['right'][2, 3]); topg = (pz + 0.1575 + p['band_gap'] - z_, pz + (0.186 if p['band_cross'] else 0.200) - z_)
                      if p['touch_seek']:
                          Bo = o.objects['bottle']; z_ = float(((o.objects['brush'] @ np.r_[BRISTLE, 1.0])[:3] - Bo[:3, 3]) @ Bo[:3, 2]); topz[0] += float(np.clip((0.176 if p['band_cross'] else 0.183) - z_, -0.001, 0.0015)); topz[0] = float(np.clip(topz[0], 0.0, 0.035))
                          G_ = G_.copy(); G_[:3, 3] += Bo[:3, 2] * topz[0]
                          if z_ < (0.169 if p['band_cross'] else 0.172) or (float(o.m['hs005_scrub_contact_force']) <= 1e-6 and self.brush_gap(o) > 0.001):
                              osc[0] -= 1
                      osc[0] += 1; e_ = self.brush_gap(o, True)[1]; G_ = G_.copy(); G_[:3, 3] += np.cross(o.objects['bottle'][:3, 2], e_) * 0.018 * math.sin(2 * math.pi * osc[0] / 36)
                      if p['band_gap'] > 0:
                          G_ = G_.copy(); G_[2, 3] = min(max(G_[2, 3], topg[0]), topg[1])
                      if p['top_hold'] > 0:
                          G_[2, 3] = float(o.palm['right'][2, 3]) + float(np.clip(p['top_hold'] * (p['hop_z'] - z_), -0.0015, 0.004))
                  if p['tilt_wait'] > 0:                          # bristles held by friction while the palm goes on: the brush was levered out of the fingers. Stand still, a little off the bottle, until the hand has it back
                      t_ = float((self.fh_info[-1][1] if self.fh_info else {}).get('turn', 0.0) or 0.0); tw[0] = tw[0] + 1 if t_ > p['tilt_wait'] else 0
                      if 0 < tw[0] <= 25:
                          G_ = G_.copy(); G_[:3, 3] = o.palm['right'][:3, 3] + self.brush_gap(o, True)[1] * 0.0025
                  return G_
              self.u_now = ref.s0; u0_ = float(ref.s0)
              r = yield from follow_paced(arm, ref.n, goal_u, lambda o, u: self.grip(u), pace, slow=p['scrub_slow'], lin=p['scrub_lin'], rot=rot,
                                          stop_fn=scrub_stop, u0=ref.s0, u_end=ref.s1)
          elif p['scrub_pace'] is not None:
              pace = lambda o: p['scrub_pace'] if self.flags.get('slip_rate', 0.0) > p['scrub_slip_rate'] else 1.0
              r = yield from follow_paced(arm, ref.n, lambda o, u: palm_goal(o, u, True), lambda o, u: self.grip(u), pace,
                                          slow=p['scrub_slow'], lin=p['scrub_lin'], rot=rot, stop_fn=scrub_stop, u0=ref.s0, u_end=ref.s1)
          else:
            r = yield from AR.follow_demo(arm, ref.n, lambda o, u: palm_goal(o, u, True), lambda o, u: self.grip(u),
                                      slow=p['scrub_slow'], lead=1, feedback='pos', lin=p['scrub_lin'], rot=rot, stop_fn=scrub_stop,
                                      u0=ref.s0, u_end=ref.s1)
        if r.cause != 'stop' and p['finish_up_m'] > 0:
            o = yield S.cmd(arm.cmd, arm.hand)
            up = 0.0
            while int(o.m['hs005_order_progress']) < 3 and up < p['finish_up_m']:
                up += p['finish_vz']
                G = palm_goal(o, ref.s1, True).copy(); G[:3, 3] += o.objects['bottle'][:3, 2] * up
                o = yield S.cmd(G, self.grip(ref.s1), p['scrub_lin'], rot, 'pos')
                if scrub_stop(o, ref.s1):
                    r = Result(False, 'stop'); break
            self.log.append((self.step, 'right', f'scrub_finish up={up:.3f} prog={o.m["hs005_order_progress"]}'))
            j = 0
            while r.cause != 'stop' and int(o.m['hs005_order_progress']) >= 3 and (float(o.m['hs005_path_length']) < p['path_min'] or not top_done(o)) \
                    and j < p['path_timeout']:
                j += 1
                G = palm_goal(o, ref.s1, True).copy()
                if p['path_mode'] == 'tangent':     # sideways strokes around the bottle: stays inside the top band
                    ax = o.objects['bottle'][:3, 2]
                    rr = (o.objects['brush'] @ np.r_[BRISTLE, 1.0])[:3] - o.objects['bottle'][:3, 3]; rr -= ax * (rr @ ax)
                    tg = np.cross(ax, rr / max(np.linalg.norm(rr), 1e-6))
                    G[:3, 3] += ax * up + tg * p['path_amp'] * math.sin(2 * math.pi * j / p['path_period'])
                else:
                    dzs = -p['path_amp'] * (1 - math.cos(2 * math.pi * j / p['path_period'])) / 2
                    G[:3, 3] += o.objects['bottle'][:3, 2] * (up + dzs)
                o = yield S.cmd(G, self.grip(ref.s1), p['scrub_lin'], rot, 'pos')
                if scrub_stop(o, ref.s1):
                    r = Result(False, 'stop')
            self.log.append((self.step, 'right', f'scrub_path j={j} path={o.m["hs005_path_length"]:.3f}'))
        obs = yield S.cmd(arm.cmd, arm.hand)
        self.log.append((self.step, 'right', f'scrub prog={obs.m["hs005_order_progress"]} path={obs.m["hs005_path_length"]:.3f} '
                                             f'viol={obs.m["hs005_order_violation"]} press={press[0]:.3f} backoff={self.flags.get("backoff", 0)} lag={self.flags.get("lag_max", 0.0):.3f}/{self.flags.get("lag_wait", 0)} '
                                             f'slip_max={self.flags.get("slip_max", 0):.0f} face_err_max={self.flags.get("face_err_max", 0):.0f} roll={roll[0]:.0f} top={tb[0]} steps {1e3 * tb[1]:.0f} mm left={1e3 * self.flags.get("left_min", 0.0):.0f} mm/{self.flags.get("left_n", 0)}'))
        done_scrub = int(obs.m['hs005_order_progress']) >= 3 and float(obs.m['hs005_path_length']) > 0.08
        if r.cause == 'stop' and not done_scrub:
            return Result(False, 'dropped@scrub')
        # release: author palm path in the bottle frame from the scrub end, fingers as in the demo (they open)
        PBt = [np.linalg.inv(ref.bottle[t]) @ ref.palm['right'][t] @ X for t in range(ref.n)]
        self.enter('right', 'release')
        self.flags['rel_start'] = self.step
        u_end = min(ref.r_release + p['release_extra'], ref.n - 1)
        if p['release_mode'] == 'out':
            o = yield S.cmd(arm.cmd, arm.hand)
            out = o.objects['brush'][:3, 3] - o.objects['bottle'][:3, 3]; out[2] = 0.0; out /= max(np.linalg.norm(out), 1e-6)
            G = arm.cmd.copy(); h = arm.hand
            for i in range(int(round((p['rel_out_m'] if getattr(self, 'fh', None) is None else 0.24) / p['rel_out_step']))):   # off the bottle, still holding
                if getattr(self, 'fh', None) is not None:          # lighter while it leaves the bottle (pulled out with 40 N it was flicked away), away from the nearest point of the bottle
                    self.flags['fh_nf'] = p['rel_nf']; g_ = self.brush_gap(o); out = o.objects['brush'][:3, 3] + o.objects['brush'][:3, 0] * 0.045 - o.objects['bottle'][:3, 3]; out[2] = 0.0; out /= max(np.linalg.norm(out), 1e-6)      # along the line bottle - grip
                    if g_ > p['rel_gap']:
                        break
                G = G.copy(); G[:3, 3] += out * p['rel_out_step']; G[2, 3] += 0.003 if p['band_cross'] and i < 8 else 0.0      # up while leaving: sank below the band edge still touching
                if p['left_gap'] > 0:
                    G = self.off_left(o, G)
                o = yield S.cmd(G, h, p['rel_out_step'] * 1.5, rot, False)
            if getattr(self, 'fh', None) is not None and float(o.force['right']) > 0.05:      # laid down where it was picked up. Dropped on its end it fell over and rolled against the bottle, or left the sink
                self.flags['fh_nf'] = None
                if p['left_early']:
                    self.flags['rel_clear'] = self.step
                way, txt = self.lay_place(o); P0 = o.palm['right'].copy(); n_ = 0
                for kk, Pk in enumerate(way):
                    v_ = p['lay_v'] if kk < len(way) - 1 else 0.6 * p['lay_v']; dv = R.from_matrix(Pk[:3, :3] @ P0[:3, :3].T).as_rotvec(); m_ = int(max(1, math.ceil(max(np.linalg.norm(Pk[:3, 3] - P0[:3, 3]) / v_, np.linalg.norm(dv) / math.radians(p['lay_rot_deg'])))))
                    for k in range(1, m_ + 1):
                        w_ = k / m_; Gk = np.eye(4); Gk[:3, :3] = R.from_rotvec(dv * w_).as_matrix() @ P0[:3, :3]; Gk[:3, 3] = P0[:3, 3] + (Pk[:3, 3] - P0[:3, 3]) * w_; n_ += 1
                        o = yield S.cmd(Gk, h, max(0.016, 1.6 * p['lay_v']), math.radians(max(6.0, 1.6 * p['lay_rot_deg'])), 'pos')
                        if float(o.force['right']) < 0.05:
                            break
                    P0 = Pk
                    if float(o.force['right']) < 0.05:
                        break
                for _ in range(6):
                    o = yield S.cmd(way[-1], h, 0.008, math.radians(4.0), 'pos')
                if p['lay_soft']:                     # down until the brush rests, then the grip eases: let go 14 mm up with loaded fingers it rolled 19 cm to the bottle (Wuji2 e005993)
                    Gd = way[-1].copy(); hs_ = [float(o.objects['brush'][2, 3])]
                    for k in range(16):
                        if hs_[-1] - self.brush_start[2, 3] < 0.004 or (k > 6 and hs_[-5] - hs_[-1] < 0.0008):
                            break
                        Gd[2, 3] -= 0.0012; o = yield S.cmd(Gd, h, 0.008, math.radians(4.0), 'pos'); hs_.append(float(o.objects['brush'][2, 3]))
                    for k in range(p['lay_soft']):
                        self.flags['fh_nf'] = 4.0 - 3.0 * (k + 1) / p['lay_soft']; o = yield S.cmd(arm.cmd, h, 0.008, math.radians(4.0), False)
                G = arm.cmd.copy(); self.log.append((self.step, 'right', f'{txt} n={n_} height_mm={1e3 * (o.objects["brush"][2, 3] - self.brush_start[2, 3]):.0f} held={float(o.force["right"]) > 0.05}'))
            if p['rel_place']:                       # carry the brush to the author's drop pose (bottle frame) before opening
                tr = min(ref.r_release + p['rel_place_lead'], ref.n - 1)
                Bt = np.linalg.inv(ref.bottle[tr]) @ ref.brush[tr]
                for i in range(p['rel_place_steps']):
                    pib = np.linalg.inv(o.objects['brush']) @ o.palm['right']
                    G = o.objects['bottle'] @ Bt @ pib
                    o = yield S.cmd(G, h, p['rel_place_lin'], math.radians(4.0), 'pos')
                    e = np.linalg.norm((o.objects['bottle'] @ Bt)[:3, 3] - o.objects['brush'][:3, 3])
                    if e < 0.02:
                        break
                G = arm.cmd.copy()
                self.log.append((self.step, 'right', f'place err={e:.3f}'))
            qo = ref.q2['right'][-1]
            n = p['rel_open_steps']
            if getattr(self, 'fh', None) is not None:    # open from the joints as they are: from the squeezing command the fingers closed through each other (13 mm)
                h = np.asarray(self.runner.env._robots['right'].data.joint_pos.detach().cpu().numpy(), float)[0][self.fh_ix[1]]
            else:
                h = np.asarray(arm.hand, float).copy()
            self.fh_stop()
            self.flags['rel_clear'] = self.step      # brush pulled off the bottle: the left hand may let go now (left_sync 'clear')
            for i in range(n):                      # open
                w = np.full(len(h), (i + 1) / n)
                if p['rel_thumb_first']:            # thumb leaves first, then the fingers: they do not cross while opening
                    w[:] = np.clip(2.0 * (i + 1) / n - 1.0, 0.0, 1.0); w[:4] = np.clip(2.0 * (i + 1) / n, 0.0, 1.0)
                hq = h + (qo - h) * w
                if p['rel_spread']:                 # fingers apart while they open: index and middle met (6..8 mm, Wuji2)
                    b_ = p['rel_spread'] * math.sin(math.pi * min(1.0, (i + 1) / n)) ** 0.5; hq = hq.copy(); hq[[5, 9, 13, 17]] += np.array([-1.0, -0.2, 0.2, 1.0]) * b_
                o = yield S.cmd(G, hq, lin, rot, False)
        else:
          r = yield from AR.follow_demo(arm, ref.n, lambda o, u: o.objects['bottle'] @ at(PBt, u),
                                      lambda o, u: qat(ref.q2['right'], u), slow=1.0, lead=1, lin=lin, rot=rot,
                                      u0=ref.s1, u_end=u_end)
        self.flags['released'] = True
        self.right_released = self.step
        self.enter('right', 'away')
        obs = yield S.cmd(arm.cmd, ref.q2['right'][-1])
        g = obs.palm['right'].copy(); g[2, 3] += 0.08
        while True:
            obs = yield S.cmd(g, ref.q2['right'][-1])

    # ------------------------------------------------------------------ left
    def left(self):
        p, ref, arm = self.p, getattr(self.ref, 'left_ref', None) or self.ref, self.runner.arms['left']
        X = ref.X['left']
        lin, rot = p['path_lin'], math.radians(p['path_rot_deg'])
        PL = [np.linalg.inv(ref.bottle[t]) @ ref.palm['left'][t] @ X for t in range(ref.n)]
        if p.get('_left') not in (None, self.episode):
            self.log.append((self.step, 'left', f'brace of {p["_left"]}'))
        if p['left_zmax'] is not None and PL[ref.l_hold][2, 3] > p['left_zmax']:      # the author holds some bottles at the cap: our fingers close over it on nothing (19 of 98 tries, none a success)
            dz_ = PL[ref.l_hold][2, 3] - p['left_zmax']
            for t in range(ref.n):
                PL[t] = PL[t].copy(); PL[t][2, 3] -= dz_ * min(1.0, t / max(0.6 * ref.l_hold, 1.0))
            self.log.append((self.step, 'left', f'lowered {1e3 * dz_:.0f} mm'))
        obs = yield S.cmd(arm.cmd, ref.q2['left'][0])
        self.enter('left', 'brace'); Bs = obs.objects['bottle'].copy()      # the bottle as it stands at the start: a frame that leans with the bottle led the hand after it (e005989)
        r = yield from AR.follow_demo(arm, ref.n, lambda o, u: (Bs if p['force_hold'] is not None else o.objects['bottle']) @ at(PL, u),
                                      lambda o, u: qat(ref.q2['left'], u), slow=p['left_slow'], lead=1, feedback='pos',
                                      lin=lin, rot=rot, u_end=ref.l_hold)
        obs = yield S.cmd(arm.cmd, arm.hand)
        hold_q = ref.q2['left'][ref.l_hold]
        H = (Bs if p['force_hold'] is not None else obs.objects['bottle']) @ PL[ref.l_hold]
        out = H[:3, 3] - obs.objects['bottle'][:3, 3]; out[2] = 0; out /= max(np.linalg.norm(out), 1e-6)
        extra = p['left_press']
        self.enter('left', 'hold')
        def hold_done():
            if p['left_sync'] == 'clear':            # author order (69/78 demos): the brush is clear of the bottle before the left hand leaves
                return 'rel_clear' in self.flags or self.right_released is not None
            if p['left_sync']:
                return 'rel_start' in self.flags
            return self.right_released is not None and self.step - self.right_released >= p['left_after']
        while not hold_done():
            f = obs.force['left']
            if p['left_hold_up'] is not None and self.stage['right'] != 'scrub' and float(obs.m['hs005_bottle_up_alignment']) < p['left_hold_up'] and extra > -p['left_max']:
                extra -= 4.0 * p['left_step']
            elif f < p['left_fmin'] and extra < p['left_max']:
                extra += p['left_step'] * (3.0 if p['force_hold'] is not None and f <= 1e-6 else 1.0)      # off the bottle nothing of the scrub counts
            elif f > p['left_fmax'] and extra > -p['left_max']:
                extra -= p['left_step']
            G = H.copy(); G[:3, 3] -= out * extra
            obs = yield S.cmd(G, hold_q)
        self.enter('left', 'release')
        if p['left_calm']:                          # a bottle that rocks on its foot does not stop by itself: the left palm leans on it until it stands still, then lets go
            G = arm.cmd.copy(); h = np.asarray(arm.hand, float); in_ = 0.0; k_ = still_ = 0; w_ = lambda: float(np.linalg.norm(np.asarray(self.runner.env._physics_body_velocity('hs005_bottle'))[3:]))  # noqa: E731
            if w_() > 0.1:
                while k_ < p['left_calm_steps'] and still_ < 12:
                    k_ += 1; fl_ = float(obs.force['left']); still_ = still_ + 1 if w_() < 0.05 and fl_ > 0.05 else 0
                    if fl_ < 0.5 and in_ < p['left_calm_m'] and still_ == 0:
                        G = G.copy(); G[:3, 3] -= out * (0.0008 if fl_ > 1e-6 or p['left_calm_m'] <= 0.03 else 0.0015); in_ += (0.0008 if fl_ > 1e-6 or p['left_calm_m'] <= 0.03 else 0.0015)
                    obs = yield S.cmd(G, h, 0.003, None, False)
                self.log.append((self.step, 'left', f'calm steps={k_} in={1e3 * in_:.0f} mm w={w_():.2f}'))
        if p['release_mode'] == 'out':
            G = arm.cmd.copy(); h = np.asarray(arm.hand, float); qo = ref.q2['left'][-1]
            nb = 20
            for i in range(nb if p['left_back_m'] > 0 else 0):     # loosen: back off radially, fingers unchanged
                G = G.copy(); G[:3, 3] += out * p['left_back_m'] / nb
                obs = yield S.cmd(G, h, 0.003, None, False)
            if p['left_upright']:
                moved = 0.0
                while moved < p['left_up_max']:
                    if float(obs.m['hs005_bottle_up_alignment']) >= p['left_up_min'] and obs.force['left'] < 0.05:
                        break
                    G = G.copy(); G[:3, 3] += out * p['left_up_step']; moved += p['left_up_step']
                    obs = yield S.cmd(G, h, 0.002, None, False)
                for _ in range(10):
                    obs = yield S.cmd(G, h, 0.002, None, False)
                self.log.append((self.step, 'left', f'upright moved={moved:.3f} up={float(obs.m["hs005_bottle_up_alignment"]):.5f} f={obs.force["left"]:.2f}'))
            n = p['left_open_steps']
            if p['left_open_adapt']:
                env = self.runner.env
                w, i, k = 0.0, 0, 0
                while w < 1.0 and k < 4 * n:        # open while the bottle stays still, pause while it moves
                    v = env._physics_body_velocity('hs005_bottle')
                    still = v is not None and float(np.linalg.norm(np.asarray(v)[3:])) <= p['left_open_w']
                    if p['left_soft'] and float(obs.force['left']) > 0.3 and k < 80:      # the opening fingers push (3 N): give way first
                        G = G.copy(); G[:3, 3] += out * 0.0012; still = False
                    if still:
                        w = min(1.0, w + 1.0 / p['left_open_min'])
                    obs = yield S.cmd(G, h + (qo - h) * w); k += 1
                for _ in range(40 if p['left_soft'] else 0):      # and leave a bottle that stands still, not touched: let go while tilted by half a degree it rocked for ever (9 runs)
                    v = env._physics_body_velocity('hs005_bottle')
                    if float(obs.force['left']) <= 1e-6 and v is not None and float(np.linalg.norm(np.asarray(v)[3:])) < 0.03:
                        break
                    if float(obs.force['left']) > 1e-6:
                        G = G.copy(); G[:3, 3] += out * 0.0012
                    obs = yield S.cmd(G, qo, 0.003, None, False); k += 1
                self.log.append((self.step, 'left', f'open_adapt steps={k}'))
            else:
                for i in range(n):                      # open in place, then away
                    obs = yield S.cmd(G, h + (qo - h) * (i + 1) / n)
        else:
            u0 = float(ref.l_release)
            r = yield from AR.follow_demo(arm, ref.n, lambda o, u: o.objects['bottle'] @ at(PL, u),
                                          lambda o, u: qat(ref.q2['left'], u), slow=1.0, lead=1, lin=lin, rot=rot, u0=u0)
        obs = yield S.cmd(arm.cmd, arm.hand)
        g = obs.palm['left'].copy(); g[:3, 3] += out * 0.06; g[2, 3] += 0.05
        while True:
            obs = yield S.cmd(g, ref.q2['left'][-1])


def phys_summary(arr, Br0, runner):
    """Stage reach from physical quantities, independent of the task's grasp flag."""
    out = dict(first_contact=getattr(runner, 'first_contact', None))
    if not len(arr['brush']):
        return out
    bz = arr['brush'][:, 2] - Br0[2, 3]
    up = np.where(bz > 0.02)[0]
    out['lift_cm'] = round(float(bz.max()) * 100, 1)
    out['lifted_steps'] = int(len(up))
    if len(up):
        Tb = [T(x.astype(np.float64)) for x in arr['brush']]; Tp = [T(x.astype(np.float64)) for x in arr['palm_r']]
        pib = [np.linalg.inv(Tb[i]) @ Tp[i] for i in up]
        d = [float(np.linalg.norm(q[:3, 3] - pib[0][:3, 3])) for q in pib]
        rr = [float(np.degrees(R.from_matrix(pib[0][:3, :3].T @ q[:3, :3]).magnitude())) for q in pib]
        out['slip_cm_max'] = round(max(d) * 100, 1)
        out['slip_deg_max'] = round(max(rr), 0)
        ff = arr['ff'][up[0]]
        out['ff_at_lift'] = np.round(ff, 1).tolist()
        tb = arr['tips_b'][up[0]]
        out['tips_bx_at_lift'] = [round(float(tb[f - 1, 0]) * 100, 1) if ff[f] > 0.5 else None for f in range(1, 6)]   # cm, COM ~ +5.5
    ffa = arr['ff']
    out['thumb_f_max'] = round(float(ffa[:, 1].max()), 1)
    out['opp_fingers_max'] = int(((ffa[:, 2:] > 1.0).sum(1)).max())
    held = (bz > 0.02) & (ffa[:, 1] > 0.5) & ((ffa[:, 2:] > 0.5).sum(1) >= 1)
    out['held_steps'] = int(held.sum())
    if held.any():                       # official safe-grasp flag while physically holding (read only)
        out['judge_true_frac'] = round(float(arr['safe_now'][held].mean()), 2)
        out['judge_err_med_mm'] = round(float(np.median(arr['gerr'][held])) * 1000, 1)
    sc = arr['f_scrub'] > 0.2
    out['disp_scrub_max_cm'] = round(float(arr['disp'][sc].max()) * 100, 1) if sc.any() else None
    out['left_f_scrub_med'] = round(float(np.median(arr['f_l'][sc])), 1) if sc.any() else None
    out['scrub_f_max'] = round(float(arr['f_scrub'].max()), 1)
    out['scrub_steps'] = int((arr['f_scrub'] > 0.2).sum())
    out['bands'] = int(arr['progress'].max())
    out['path_cm'] = round(float(arr['path'].max()) * 100, 1)
    return out


def _face_ang(Bw, Bo):
    bp = Bw @ np.r_[BRISTLE, 1.0]
    ax = Bo[:3, 2]; v = Bo[:3, 3] - bp[:3]; v = v - ax * (v @ ax)
    vb = Bw[:3, :3].T @ v
    return math.degrees(math.atan2(vb[2], vb[1]))


def similarity(arr, ref, log):
    """Distance to the author demo: grip (palm in the brush frame at the closure), scrub pose (bristle-face angle about
    the brush axis, brush-axis tilt to the bottle axis), stage order, length, and the non-author extra steps."""
    out = {}
    X = ref.X['right']
    Pa = np.linalg.inv(ref.brush[ref.close]) @ ref.palm['right'][ref.close] @ X
    kg = next((e[0] for e in log if e[1] == 'right' and str(e[2]).startswith('lift try=0')), None)
    if kg is not None and kg - 1 < len(arr['brush']):
        k = kg - 1
        Po = np.linalg.inv(T(arr['brush'][k])) @ T(arr['palm_r'][k])
        out['grip_dpos_cm'] = round(float(np.linalg.norm(Po[:3, 3] - Pa[:3, 3])) * 100, 1)
        out['grip_drot_deg'] = round(float(np.degrees(R.from_matrix(Pa[:3, :3].T @ Po[:3, :3]).magnitude())), 1)
    ts = range(ref.s0, ref.s1 + 1)
    fa = np.array([_face_ang(ref.brush[t], ref.bottle[t]) for t in ts])
    ta = np.array([np.degrees(np.arccos(min(1.0, abs(ref.brush[t][:3, 0] @ ref.bottle[t][:3, 2])))) for t in ts])
    ks = np.where(arr['f_scrub'] > 0.05)[0] if len(arr['f_scrub']) else []
    if len(ks):
        fo = np.array([_face_ang(T(arr['brush'][k]), T(arr['bottle'][k])) for k in ks])
        to = np.array([np.degrees(np.arccos(min(1.0, abs(T(arr['brush'][k])[:3, 0] @ T(arr['bottle'][k])[:3, 2])))) for k in ks])
        d = (fo - np.median(fa) + 180) % 360 - 180
        out['scrub_face_err_med_deg'] = round(float(np.median(np.abs(d))), 1)
        out['scrub_tilt_deg'] = [round(float(np.median(to)), 1), round(float(np.median(ta)), 1)]   # ours, author
        out['scrub_steps'] = [int(len(ks)), int(len(ts))]
    order = []
    for e in log:
        if e[1] == 'right':
            st = str(e[2]).split(' ')[0]
            if st in ('approach', 'grasp', 'settle', 'ff_squeeze', 'lift', 'hold_sq', 'secure', 'carry', 'face', 'scrub',
                      'scrub_finish', 'scrub_path', 'release', 'away', 'regrasp') and st not in order:
                order.append(st)
    out['order_right'] = order
    out['extra'] = [x for x in order if x in ('settle', 'ff_squeeze', 'hold_sq', 'secure', 'face', 'scrub_finish', 'scrub_path', 'regrasp')]
    out['author_frames'] = int(ref.n)
    return out


def run_episode(env, wrapped, contract, seed, p, ref, hand, names, ep_dir, max_steps, target_steps, png_steps=()):
    from handson.eef52 import EEF52Control, live_state
    ep_dir.mkdir(parents=True, exist_ok=True)
    reset_episode(TASK, env, wrapped, contract, seed, ep_dir)
    if SHADOW[0] is not None:
        SHADOW[0].reset()
    s0 = np.asarray(live_state(env)[0], dtype=np.float64)
    objs = Objects(env)
    runner = T37Runner(env, objs, names, p, p.get('_tip_offsets'))
    prog = Program(p, runner, ref, hand)
    prog.episode = ep_dir.name.split('_')[0]; runner.prog = prog
    obs = runner.obs(0)
    B0, Br0 = obs.objects['bottle'].copy(), obs.objects['brush'].copy()
    runner.start({'right': prog.right(), 'left': prog.left()}, obs)
    ctl = EEF52Control(env)
    rec = SubstepRecorder(env)
    cols = {k: [] for k in ('action', 'sub_target', 'sub_q', 'sub_qd', 'bottle', 'brush', 'palm_r', 'palm_l', 'f_l', 'f_r', 'f_scrub',
                            'band', 'progress', 'path', 'safe', 'stage', 'violation', 'disp', 'up', 'gerr', 'gtips', 'safe_now',
                            'safe_hand', 'gerr_hand', 'ff', 'brush_z', 'tips_b', 'calm')}
    first_success, failure, k = None, None, -1
    conds = dict(coverage_complete=False, release_seen=False, left_clear=False, right_clear=False, contacts_released=False,
                 stability_steps_max=0)
    raw = None
    if p.get('record_raw'):
        from t37_raw import RawRecorder
        raw = RawRecorder(env)
    warned = len(getattr(env, '_isaac_warnings', []))
    for k in range(max_steps):
        a = runner.action(obs, s0)
        if raw:
            raw.frame()
        eobs, _, term, trunc, info = ctl.step(a)
        if raw:
            raw.command(eobs, prog.stage['right'], prog.stage['left'], env)
        if any('arm IK failed' in str(x) for x in getattr(env, '_isaac_warnings', [])[warned:]):
            failure = 'invalid:arm_ik'                  # GPU too full for the arm's IK: the arm stands still, not a try of the skill
            print('T37A INVALID arm IK failed', k, flush=True)
            break
        HEARTBEAT[0] = time.monotonic()
        sub = rec.pop()
        obs = runner.obs(k + 1)
        m = obs.m
        cols['action'].append(a.astype(np.float32))
        if sub is not None:
            cols['sub_target'].append(sub['physx_robot_joint_target'].astype(np.float32))
            cols['sub_q'].append(sub['physx_robot_joint_position'].astype(np.float32))
            cols['sub_qd'].append(sub['physx_robot_joint_velocity'].astype(np.float32))
        cols['bottle'].append(T_pose(obs.objects['bottle']).astype(np.float32)); cols['brush'].append(T_pose(obs.objects['brush']).astype(np.float32))
        cols['palm_r'].append(T_pose(obs.palm['right']).astype(np.float32)); cols['palm_l'].append(T_pose(obs.palm['left']).astype(np.float32))
        cols['f_l'].append(obs.force['left']); cols['f_r'].append(obs.force['right']); cols['f_scrub'].append(float(m['hs005_scrub_contact_force']))
        cols['band'].append(int(m['hs005_current_band'])); cols['progress'].append(int(m['hs005_order_progress']))
        cols['path'].append(float(m['hs005_path_length'])); cols['safe'].append(bool(m['hs005_right_safe_grasp_seen']))
        cols['stage'].append(int(m['hs005_stage_index'])); cols['violation'].append(bool(m['hs005_order_violation']))
        cols['disp'].append(float(m['hs005_bottle_displacement'])); cols['up'].append(float(m['hs005_bottle_up_alignment']))
        cols['gerr'].append(float(min(env._hs005_right_grasp_surface_error, 9.0))); cols['gtips'].append(int(env._hs005_right_grasp_tip_count))
        cols['safe_now'].append(bool(m['hs005_right_safe_grasp_now']))
        cols['safe_hand'].append(bool(obs.safe_hand and obs.force['right'] > 0.05)); cols['gerr_hand'].append(obs.gerr_hand)
        for c in ('coverage_complete', 'release_seen', 'left_clear', 'right_clear', 'contacts_released'):
            conds[c] = conds[c] or bool(m.get('hs005_' + c, False))
        conds['stability_steps_max'] = max(conds['stability_steps_max'], int(m.get('hs005_stability_steps', 0)))
        vb, vr = env._physics_body_velocity('hs005_bottle'), env._physics_body_velocity('hs005_brush')      # what the task's stability counter sees (last substep)
        cols['calm'].append([float(np.linalg.norm(np.asarray(v)[i])) if v is not None else -1.0 for v in (vb, vr) for i in (slice(0, 3), slice(3, 6))] + [float(m.get('hs005_stability_steps', 0)), float(m.get('hs005_release_seen', False))])
        cols['ff'].append(obs.ff.copy()); cols['brush_z'].append(float(obs.objects['brush'][2, 3]))
        Bi = np.linalg.inv(obs.objects['brush'])
        cols['tips_b'].append((Bi[:3, :3] @ obs.tips['right'].T + Bi[:3, 3:4]).T.astype(np.float32))
        if info.get('succeed', False):
            first_success = k + 1
            break
        if info.get('failed', False) or trunc:
            failure = 'env:' + str(info.get('terminal_reason') or info.get('truncated_reason') or 'truncated')
            print('T37A ENVSTOP', k, json.dumps({kk: (vv if isinstance(vv, (bool, str, int, float)) else str(vv)[:80])
                                              for kk, vv in info.items() if not isinstance(vv, (np.ndarray, list, tuple, dict)) or kk.endswith('reason')},
                                             default=str)[:3000], flush=True)
            break
        brush_fell = obs.objects['brush'][2, 3] < Br0[2, 3] - 0.15 and prog.stage['right'] not in ('release', 'away')
        if brush_fell or obs.objects['bottle'][2, 3] < B0[2, 3] - 0.15:
            failure = 'object_fell:' + ('brush' if obs.objects['brush'][2, 3] < Br0[2, 3] - 0.15 else 'bottle')
            break
        if prog.right_released is not None and k - prog.right_released > 40 and int(m['hs005_order_progress']) < 3:
            failure = 'incomplete_scrub'          # the brush is put away with bands missing: it cannot succeed any more
            break
        if float(m['hs005_bottle_up_alignment']) < 0.6:
            failure = 'bottle_down@' + prog.stage['right']
            break
        if getattr(prog, 'fh', None) is not None and prog.stage['right'] in ('carry', 'scrub'):      # no way forward for 90 steps: arm limit or something in the way
            un = (prog.stage['right'], round(float(getattr(prog, 'u_now', 0.0)), 1), int(m['hs005_order_progress']), round(float(m['hs005_path_length']), 2))
            if un != getattr(prog, 'u_seen', (None,))[0]:
                prog.u_seen = (un, k)
            elif k - prog.u_seen[1] > (200 if un[0] == 'carry' else 90) and not (un[2] >= 3 and float(m['hs005_path_length']) > 0.0802):
                failure = 'stuck@' + prog.stage['right']
                break
        prog.step = k + 1
        if k + 1 in png_steps:      # debug: camera views at chosen steps (cameras on)
            from handson.evaluation.cameras import render_probe
            from handson.evaluation.native import capture
            render_probe(env, dict(task=TASK, paper_variant=None), ep_dir, k + 1, seed, 'dbg', capture)
        runner.advance(obs)
        rr = runner.done.get('right')
        if rr is not None and not rr.ok:
            failure = rr.cause
            break
    rec.close()
    arr = {key: np.asarray(v) for key, v in cols.items()}
    success = first_success is not None
    if raw and success:
        raw.save(ep_dir, dict(success=True, hand_type=hand, reset_seed=int(seed), episode=prog.episode, grasp_ref=ref.ep, stroke=p.get('_stroke'), judge=p.get('_judge'), steps=k + 1,
                              params={x: v for x, v in p.items() if not x.startswith('_')}))
    if not success and failure is None:
        failure = f'timeout@{prog.stage["right"]}'
    br = arr['brush']
    summary = dict(seed=int(seed), version=VERSION, ref=ref.ep, ref_info=ref.summary(), success=success, first_success_step=first_success,
                   steps=k + 1, in_target=bool(success and first_success <= target_steps), in_budget=bool(success and first_success <= max_steps),
                   failure=None if success else failure, mode=None if success else failure.split(' ')[0],
                   stage_right=prog.stage['right'], stage_left=prog.stage['left'], log=prog.log,
                   brush_lift_max=float(br[:, 2].max() - Br0[2, 3]) if len(br) else None,
                   progress_max=int(arr['progress'].max()) if len(arr['progress']) else 0,
                   path_max=float(arr['path'].max()) if len(arr['path']) else 0.0,
                   safe_seen=bool(arr['safe'].any()) if len(arr['safe']) else False,
                   gerr_min=float(arr['gerr'].min()) if len(arr['gerr']) else None,
                   safe_hand_seen=bool(arr['safe_hand'].any()) if len(arr['safe_hand']) else False,
                   gerr_hand_min=float(arr['gerr_hand'].min()) if len(arr['gerr_hand']) else None,
                   stage_max=int(arr['stage'].max()) if len(arr['stage']) else 0,
                   violation=bool(arr['violation'].any()) if len(arr['violation']) else False,
                   disp_max=float(arr['disp'].max()) if len(arr['disp']) else 0.0,
                   left_contact=bool((arr['f_l'] > 0.05).any()) if len(arr['f_l']) else False,
                   phys=phys_summary(arr, Br0, runner),
                   conds=dict(conds, order_violation=bool(obs.m['hs005_order_violation']), path=round(float(obs.m['hs005_path_length']), 3),
                              progress=int(obs.m['hs005_order_progress']), safe_seen=bool(obs.m['hs005_right_safe_grasp_seen']),
                              disp_final=round(float(obs.m['hs005_bottle_displacement']), 3),
                              stability_required=int(obs.m.get('hs005_stability_required_steps', 0))),
                   judge=p.get('_judge', 'original'),
                   sim=similarity(arr, ref, prog.log),
                   **(SHADOW[0].summary(success) if SHADOW[0] is not None else dict(orig_success=success)),
                   final_metrics={kk: vv for kk, vv in obs.m.items() if isinstance(vv, (bool, int, float))})
    np.savez_compressed(ep_dir / 'rollout.npz', seed=seed, success=success, s0=s0, params=json.dumps(p, default=str), **arr)
    jdump(ep_dir / 'summary.json', summary)
    return summary


HEARTBEAT = [time.monotonic()]
SHADOW = [None]


def watchdog(limit_s):
    import os
    import threading

    def loop():
        while True:
            time.sleep(10)
            if time.monotonic() - HEARTBEAT[0] > limit_s:
                print(f'T37A WATCHDOG no progress for {limit_s}s, exiting', flush=True)
                os._exit(3)
    threading.Thread(target=loop, daemon=True).start()


def no_back(ref, deg, length):
    """Hand shape of the bracing (left) hand: no flexion joint (mcp, pip, dip; thumb mcp, ip) of the retargeted author pose bends
    backwards by more than deg (the author's own range, natural.py 'hyper'). Straightening the mcp joints brings the fingertips
    forward by about length * sin(angle); the palm is moved back by that much along its facing direction (palm -> bottle axis at
    the hold frame), so that the fingers meet the bottle where they did before."""
    r_ = getattr(ref, 'left_ref', None) or ref
    q = r_.q2['left']; lim = -math.radians(deg)
    P = r_.palm['left'][r_.l_hold]; B = r_.bottle[r_.l_hold]
    n = B[:3, 3] - P[:3, 3]; n = n - B[:3, 2] * (n @ B[:3, 2]); n /= max(np.linalg.norm(n), 1e-9)
    n_p = P[:3, :3].T @ n
    for t in range(len(q)):
        d = float(np.mean([max(0.0, lim - q[t, 4 * f]) for f in range(1, 5)]))
        r_.palm['left'][t] = r_.palm['left'][t].copy(); r_.palm['left'][t][:3, 3] -= r_.palm['left'][t][:3, :3] @ n_p * length * math.sin(d)
    ix = [2, 3] + [4 * f + k for f in range(1, 5) for k in (0, 2, 3)]
    q[:, ix] = np.maximum(q[:, ix], lim)


def left_hold(r):
    """(height of the left palm above the bottle's foot, its direction round the bottle in the world (rad), bottle xy, bottle yaw) at the author's brace"""
    t = r.l_hold; G = r.palm['left'][t] @ r.X['left']; B = r.bottle[t]; d = G[:3, 3] - B[:3, 3]
    return float((np.linalg.inv(B) @ G)[2, 3]), math.atan2(d[1], d[0]), r.bottle[0][:2, 3].copy(), math.atan2(r.bottle[0][1, 0], r.bottle[0][0, 0])


def borrow_left(rtref, own, eps, lo=0.105, hi=0.150):
    """the author braces some bottles at the cap, where our hands close on nothing; lowered, that pose runs into the body. -> (left hand of the author demo with a
    brace on the body whose bottle place and side are nearest, its episode); its bottle frames are turned to ours, the bottle is round"""
    z, a, xy, yaw = left_hold(own); best = None
    for e in eps:
        r = Ref(rtref, e); z_, a_, xy_, yaw_ = left_hold(r)
        if lo <= z_ <= hi:
            c = float(np.linalg.norm(xy - xy_)) / 0.02 + abs((math.degrees(a - a_) + 180) % 360 - 180) / 15.0
            if best is None or c < best[0]:
                best = (c, r, e, yaw_)
    T_ = np.eye(4); T_[:3, :3] = R.from_euler('z', yaw - best[3]).as_matrix(); best[1].bottle = [B @ T_ for B in best[1].bottle]
    return best[1], best[2]


def sweep(own):
    """author frames (a, b) of the stroke that counts: from the last time the bristles are at the lowest band to the top band. The first frame near the
    bottle is often still the regrip on the sink floor (e005977: frames 111-143, handle 1 cm above the floor, our handle end then hit the sink wall)"""
    v = np.array([bristle_in_bottle(own.bottle[t], own.brush[t]) for t in range(own.n)]); r = np.hypot(v[:, 0], v[:, 1]); z = v[:, 2]
    ok = [t for t in range(own.lift + 1, own.n) if r[t] < 0.075 and z[t] >= BANDS[2] - 0.03]
    b = ok[0] if ok else max(range(own.lift + 1, own.n), key=lambda t: z[t] if r[t] < 0.08 else -1.0)
    lo = [t for t in range(own.lift + 1, b) if z[t] <= 0.055 and r[t] < 0.08]
    a = lo[-1] if lo else min(range(own.lift + 1, max(b, own.lift + 2)), key=lambda t: z[t])
    while b + 1 < own.n and r[b + 1] < 0.075 and z[b + 1] >= z[b] and z[b + 1] < BANDS[2] + 0.015:      # not past the bottle's shoulder
        b += 1
    return a, b


def low_handle(own):
    """lowest height (m) of the handle end above the bottle's foot during the author's stroke"""
    a, b = sweep(own); return min(float((own.brush[t] @ np.r_[0.19, 0, 0, 1.0])[2] - own.bottle[t][2, 3]) for t in range(a, max(b, a + 1)))


def end_on(own, signed=False):
    """how much the brush points at the bottle during the author's stroke (0: lies along it, 1: pokes it with its end)"""
    a, b = sweep(own); v = []
    for t in range(a, max(b, a + 1)):
        x = bristle_in_bottle(own.bottle[t], own.brush[t]); ax = own.bottle[t][:3, :3].T @ own.brush[t][:3, 0]; v.append((float if signed else abs)(float(ax[:2] @ x[:2])) / max(math.hypot(x[0], x[1]), 1e-6))
    return float(np.median(v))


def compose(pool, own, extra, only_sweep=False, left=None):
    """Pool mode, own path: the grasp and the lift are the pooled demo's; from the carry on the targets are what the author did
    on THIS layout (brush path relative to the bottle, left hand). The hand-in-brush relation is the measured one
    (track='brush'); the free roll about the brush axis is chosen when the carry starts so that the palm is closest to the
    author's own palm at the first scrub frame (own_palm_b), i.e. the arm works where the author's arm did."""
    left = left or own
    if only_sweep:                                          # carry straight to 5 cm beside the start of the stroke, then in
        a, b = sweep(own); own = copy.copy(own); lead = 12; B, W = own.bottle[a], own.brush[a]; e = bristle_in_bottle(B, W); e = B[:3, :3] @ (np.r_[e[0], e[1], 0.0] / max(math.hypot(e[0], e[1]), 1e-6))
        pre = []
        for k in range(lead):
            G = W.copy(); G[:3, 3] += e * 0.05 * min(1.0, (lead - k) / (lead / 2)) + np.array([0.0, 0.0, 0.05]) * max(0.0, 1.0 - k / (lead / 2)); pre.append(G)      # beside and above, down beside the bottle, then in (slanting in it touched the second band first, e005988)
        q = own.palm['right'][a]
        own.brush = pre + own.brush[a:]; own.bottle = [B] * lead + own.bottle[a:]; own.palm = dict(own.palm, right=[q] * lead + own.palm['right'][a:])
        own.n = len(own.brush); own.s0, own.s1, own.r_release = lead, lead + b - a, max(lead + own.r_release - a, lead + b - a + 1); own.lift = -extra
    L = min(pool.lift + extra, pool.n - 2); t0 = min(own.lift + extra, own.s0); m = own.n - t0
    Hp = np.linalg.inv(pool.brush[L]) @ pool.palm['right'][L]
    L += 1                                                  # the lift follows the pooled frames up to and including this one
    pool.brush = pool.brush[:L] + [own.brush[t0 + k] for k in range(m)]
    pool.bottle = pool.bottle[:L] + [own.bottle[t0 + k] for k in range(m)]
    pool.palm['right'] = pool.palm['right'][:L] + [own.brush[t0 + k] @ Hp for k in range(m)]
    qh, qo = pool.q2['right'][L].copy(), pool.q2['right'][-1].copy()
    kr = max(own.r_release, own.s1) - t0
    pool.q2['right'] = np.vstack([pool.q2['right'][:L]] + [(qh + (qo - qh) * float(np.clip((k - kr) / 10.0, 0.0, 1.0)))[None] for k in range(m)])
    pool.n = L + m
    pool.s0, pool.s1, pool.r_release = L + own.s0 - t0, L + own.s1 - t0, L + kr
    mid = (own.s0 + own.s1) // 2 if only_sweep else own.s0          # e005965: at the start of the stroke the author's hand was still at the floor
    pool.own_palm_b = np.linalg.inv(own.bottle[mid]) @ own.palm['right'][mid] @ own.X['right']; pool.own_mid = L + mid - t0
    pool.left_ref = left


def scrub_az(ref):
    """Circular mean azimuth (bottle frame, rad) of the bristle point over the author's scrub frames."""
    v = [bristle_in_bottle(ref.bottle[t], ref.brush[t]) for t in range(ref.s0, ref.s1 + 1)]
    return float(np.angle(np.mean([complex(x[0], x[1]) / max(abs(complex(x[0], x[1])), 1e-9) for x in v])))


def pick_ref(p, rtref, ep, keys, good):
    """Reference episode for layout ep: own / own unless re-gripped / nearest start (brush rel. bottle + heading)."""
    src = p['ref_source']
    if p.get('ref_pool'):
        pool = [e for e in p['ref_pool'] if e in keys and (src != 'nearest_excl' or e != ep)]
        if pool:
            k0p = keys[ep]
            return min(pool, key=lambda e: math.hypot(keys[e][0] - k0p[0], keys[e][1] - k0p[1]) / p['near_xy_m']
                       + abs((keys[e][2] - k0p[2] + 180) % 360 - 180) / p['near_yaw_deg'])
    if src == 'own' or (src == 'own_good' and ep in good):
        return ep
    k0 = keys[ep]

    def cost(e):
        k = keys[e]
        dy = abs((k[2] - k0[2] + 180) % 360 - 180)
        return math.hypot(k[0] - k0[0], k[1] - k0[1]) / p['near_xy_m'] + dy / p['near_yaw_deg']
    cand = [e for e in keys if e != ep and e in good]          # never a demo where the author re-gripped
    return min(cand, key=cost)


def gpu_linalg_ready(tries=60, wait_s=5.0):
    """The env's arm IK inverts a matrix on the GPU; when the GPU is nearly full the first call (cuSolver / cuBLAS handle) fails, the
    env then holds the arm still and the episode looks like a failed skill (black1 12-25: 3 runs). Make those handles before the
    episode, wait for memory if needed; same solver, no change of the env."""
    import torch
    for i in range(tries):
        try:
            J = torch.rand(1, 6, 7, device='cuda:0'); torch.inverse(J @ J.transpose(1, 2) + torch.eye(6, device='cuda:0')); torch.bmm(J, J.transpose(1, 2))
            print(f'T37A gpu linalg ready (try {i})', flush=True); return
        except Exception as exc:
            print(f'T37A gpu linalg wait: {str(exc)[:80]}', flush=True); time.sleep(wait_s)
    print('T37A gpu linalg NOT ready: stop', flush=True); __import__('os')._exit(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--seeds', required=True); ap.add_argument('--episodes', required=True)
    ap.add_argument('--rtref', required=True, help='rt_ref/t37/{hand} (reference.py build)')
    ap.add_argument('--stats', required=True, help='author_attempts.json (t37_attempts.py): single-attempt grasps = good refs')
    ap.add_argument('--params', default=None, help='JSON {common:{..}, <hand>:{..}} overriding DEFAULT')
    ap.add_argument('--construction-seed', type=int, default=673163827)
    ap.add_argument('--max-steps', type=int, default=777)
    ap.add_argument('--target-steps', type=int, default=278)
    ap.add_argument('--tips', default='', help='t37_retarget_{hand}.json: this hand\'s own fingertip points (diagnostic safe grasp)')
    ap.add_argument('--predicate-tips', default='', help='t37_retarget_{hand}.json: judge with this hand\'s own fingertip points '
                    '(t37_predicate.install; success = this judge, success_orig = Wuji1-constant judge beside it)')
    ap.add_argument('--png-steps', default='', help='debug: render camera views at these steps (first episode only)')
    ap.add_argument('--variants', default=None, help='JSON list of {name, common:{..}, <hand>:{..}}: each runs all episodes into <out>/<name>')
    a = ap.parse_args()
    p = json.loads(json.dumps(DEFAULT))
    if a.params:
        over = json.loads(Path(a.params).read_text())
        p.update(over.get('common', {})); p.update(over.get(a.hand, {}))
    rtref = Path(a.rtref.format(hand=a.hand))
    p['_grip'] = json.loads(Path(p['grip_file'].format(hand=a.hand)).read_text()) if p.get('grip_file') else None
    if a.tips:
        p['_tip_offsets'] = json.loads(Path(a.tips.format(hand=a.hand)).read_text())['right']['predicate_tip_offsets']
    good = {e for e, r in json.loads(Path(a.stats).read_text()).items() if r['attempts'] == 1}
    keys = {}
    for f in sorted(rtref.glob('e*.npz')):
        z = np.load(f)
        keys[f.stem] = start_key(T(z['right_tool'][0]), T(z['right_goal'][0]))
    seeds = [int(x) for x in a.seeds.split(',')]
    eps = a.episodes.split(',')
    a.out.mkdir(parents=True, exist_ok=True)
    variants = json.loads(Path(a.variants).read_text()) if a.variants else [dict(name='')]
    watchdog(600)
    m0 = json.loads((rtref / f'{eps[0]}.json').read_text())
    names = {'bottle': m0['right_goal_name'], 'brush': m0['right_tool_name']}
    ws = Path(__import__('os').environ.get('WORKSPACE', '/workspace'))
    bdir = ws / '.cache' / 'crosshand_t37a_build' / f'{a.out.parent.name}_{a.out.name}'
    bdir.mkdir(parents=True, exist_ok=True)
    png_steps = {int(x) for x in a.png_steps.split(',') if x}
    import t37_predicate
    tipinfo = t37_predicate.install(a.hand, a.predicate_tips) if a.predicate_tips else None
    print('T37A predicate tips:', 'hand' if tipinfo else 'original', flush=True)
    env, wrapped, contract = build_env(TASK, a.hand, bdir, a.construction_seed, cameras=bool(png_steps))
    gpu_linalg_ready()
    SHADOW[0] = t37_predicate.attach_shadow(env) if tipinfo else None
    p['_judge'] = 'hand_tips' if tipinfo else 'original'
    try:
      for var in variants:
        pv = json.loads(json.dumps(p)); pv.update(var.get('common', {})); pv.update(var.get(a.hand, {}))
        pv['_grip'] = json.loads(Path(pv['grip_file'].format(hand=a.hand)).read_text()) if pv.get('grip_file') else None
        out = a.out / var['name'] if var['name'] else a.out
        out.mkdir(parents=True, exist_ok=True)
        jdump(out / f'params_{VERSION}.json', pv)
        for seed, ep in zip(seeds, eps):
            t = time.monotonic()
            try:
                src = pick_ref(pv, rtref, ep, keys, good)
                ref = Ref(rtref, src)
                if pv.get('ref_align') == 'path' and (src != ep or pv['only_sweep']):
                    own = Ref(rtref, ep); stroke = own
                    if pv['only_sweep'] and pv['stroke_low'] and (low_handle(own) < pv['stroke_low'] or end_on(own) > pv['stroke_end'] or (pv['stroke_side'] is not None and end_on(own, True) > pv['stroke_side'])) and ep != pv['stroke_ref']:
                        stroke = Ref(rtref, pv['stroke_ref'])      # the author's brush lay almost flat: our longer reach over it ends at the sink floor / wall; or it poked the bottle with the brush end: held only by friction along the handle
                    print(f'T37A stroke of {stroke.ep}, own handle end {low_handle(own):.3f} m above the floor, end-on {end_on(own):.2f}', flush=True)
                    compose(ref, stroke, int(pv['lift_extra']), pv['only_sweep'], own)
                    pv['_stroke'] = stroke.ep; pv['_left'] = ep
                    if pv['left_borrow'] is not None and (left_hold(own)[0] > pv['left_borrow'] or ep in (pv['left_miss'] or ())):
                        ref.left_ref, pv['_left'] = borrow_left(rtref, own, [e for e in pv['left_pool'] if e in keys] if pv['left_pool'] else sorted(keys), hi=0.160 if pv['left_pool'] else 0.150)
                        print(f'T37A left hand of {pv["_left"]}: own brace {1e3 * left_hold(own)[0]:.0f} mm up', flush=True)
                    if pv['stroke_pool'] and pv['only_sweep']:
                        ref.alts = []
                        for e_ in dict.fromkeys(([ep] if stroke is own else []) + list(pv['stroke_pool'])):
                            r_, st_ = Ref(rtref, src), Ref(rtref, e_); tip_ = end_on(st_, True); compose(r_, st_, int(pv['lift_extra']), True, own)
                            f_ = lambda t: r_.s0 + (t - ref.s0) * (r_.s1 - r_.s0) / max(ref.s1 - ref.s0, 1) if ref.s0 < t <= ref.s1 else (t if t <= ref.s0 else r_.s1 + t - ref.s1)  # noqa: E731
                            B_ = [np.linalg.inv(r_.bottle[t]) @ r_.brush[t] for t in range(r_.n)]; ref.alts.append((e_, [at(B_, min(f_(t), r_.n - 1)) for t in range(ref.n)], r_.own_palm_b, tip_))
                    print(f'T37A ref_align path {ep}<-{src} lift={ref.lift} s0={ref.s0} s1={ref.s1} n={ref.n}', flush=True)
                elif pv.get('ref_align') and src != ep:
                    own = Ref(rtref, ep)
                    daz = scrub_az(own) - scrub_az(ref) + math.radians(pv.get('ref_align_off') or 0.0)   # per-layout: within +-15 deg of the author's azimuth for arm reach
                    Rz = np.eye(4); Rz[:3, :3] = R.from_euler('z', -daz).as_matrix()
                    ref.bottle = [B @ Rz for B in ref.bottle]
                    ref.left_ref = own
                    print(f'T37A ref_align {ep}<-{src} daz={math.degrees(daz):.1f}', flush=True)
                if pv.get('q_back_deg') is not None:
                    no_back(ref, pv['q_back_deg'], pv.get('q_back_len') or 0.09)
                r = run_episode(env, wrapped, contract, seed, pv, ref, a.hand, names, out / f'{ep}_{seed}', a.max_steps, a.target_steps,
                                png_steps=png_steps if ep == eps[0] else ())
            except Exception as exc:
                r = dict(seed=seed, version=VERSION, success=False, failure=f'error:{exc!r}'[:300], mode='error', traceback=traceback.format_exc())
                print(r['traceback'], flush=True)
            r['arm_ik_errors'] = [str(x)[:120] for x in getattr(env, '_isaac_warnings', []) if 'arm IK failed' in str(x)]   # not empty: the arm stood still, episode not valid
            r['episode'] = ep; r['hand'] = a.hand; r['wall_s'] = round(time.monotonic() - t, 1); r['variant'] = var['name']
            with open(out / 'results.jsonl', 'a') as fh:
                fh.write(json.dumps({k: v for k, v in r.items() if k != 'traceback'}, default=str) + '\n')
            print('T37A EP', json.dumps({k: r.get(k) for k in ('variant', 'episode', 'ref', 'success', 'orig_success', 'first_success_step', 'failure', 'stage_right',
                                                             'brush_lift_max', 'progress_max', 'path_max', 'disp_max', 'wall_s')}, default=str), flush=True)
      print('T37A PROC DONE', flush=True)
    finally:
        import os
        import shutil
        shutil.rmtree(bdir, ignore_errors=True)
        os._exit(0)


if __name__ == '__main__':
    main()
