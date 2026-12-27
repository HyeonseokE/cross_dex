"""Hand-agnostic skills for demo path streaming and in-hand articulated tools (scissors, tongs, triggers).

Generators like the rest of the library: `res = yield from skill(arm, ...)`, each yield = one command (manip.cmd).
Finger motions are rate limited (contact motions slow): the commanded hand moves at most dq_max rad per step.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

from .core import Result
from .manip import cmd


def rate_limit(cur, target, dq_max):
    cur = np.asarray(cur, float); target = np.asarray(target, float)
    return cur + np.clip(target - cur, -dq_max, dq_max)


def follow_demo(arm, n_frames, pose_fn, hand_fn, slow=1.0, lead=1.0, feedback=False, lin=None, rot=None, stop_fn=None,
                u0=0.0, u_end=None):
    """Stream a demonstrated palm path frame by frame.
    pose_fn(obs, u) -> 4x4 world palm goal at fractional demo frame u; hand_fn(obs, u) -> hand20.
    `slow` control steps per demo frame, commands lead the step by `lead` frames. Streams u0 .. u_end (default the last
    frame); stop_fn(obs, u) -> True ends early with ok. Returns Result(ok, data=dict(u=last frame, steps=k))."""
    u_end = n_frames - 1 if u_end is None else min(u_end, n_frames - 1)
    obs = yield cmd(arm.cmd, arm.hand)
    k, u = 0, u0
    while True:
        u = min(u0 + k / slow, u_end)
        if stop_fn is not None and stop_fn(obs, u):
            return Result(True, 'stop', dict(u=u, steps=k))
        if u >= u_end:
            return Result(True, 'end', dict(u=u, steps=k))
        uc = min(u + lead, n_frames - 1)
        obs = yield cmd(pose_fn(obs, uc), hand_fn(obs, uc), lin, rot, feedback)
        k += 1


def squeeze_until(arm, goal_fn, hand_base, delta, done_fn, rate=0.02, max_gain=1.0, timeout=60, hold=3, dq_max=0.03,
                  feedback=False):
    """Hold the palm at goal_fn(obs) and close the hand along hand_base + gain*delta (gain grows by `rate` per step up to
    max_gain) until done_fn(obs) holds for `hold` steps. Returns the hand shape reached (data['hand'], data['gain'])."""
    hand_base = np.asarray(hand_base, float); delta = np.asarray(delta, float)
    obs = yield cmd(arm.cmd, arm.hand)
    gain, ok_n, hand = 0.0, 0, np.asarray(arm.hand, float)
    for t in range(timeout):
        if done_fn(obs):
            ok_n += 1
            if ok_n >= hold:
                return Result(True, data=dict(hand=hand.tolist(), gain=gain, steps=t))
        else:
            ok_n = 0
            gain = min(max_gain, gain + rate)
        hand = rate_limit(hand, hand_base + gain * delta, dq_max)
        obs = yield cmd(goal_fn(obs), hand, feedback=feedback)
    return Result(False, 'timeout', dict(hand=hand.tolist(), gain=gain))


def cycle_dof(arm, goal_fn, shape_open, shape_close, dof_fn, open_thr, close_thr, count_fn, n_cycles,
              extra_close=None, extra_open=None, rate=0.02, max_extra=1.0, hold=3, dq_max=0.04, timeout=400,
              feedback=False, guard_fn=None):
    """Open/close an articulated tool held in the hand until count_fn(obs) >= n_cycles.
    Close: fingers -> shape_close (+ growing extra_close while dof_fn(obs) stays > close_thr) until dof <= close_thr for
    `hold` steps; open: -> shape_open (+ growing extra_open) until dof >= open_thr for `hold` steps. The extra gain resets
    every half cycle. guard_fn(obs) -> cause string ends with a failure (e.g. the tool dropped).
    Returns Result(ok, data=dict(cycles, steps, half=list of (step, 'open'|'close', extra gain reached)))."""
    so, sc = np.asarray(shape_open, float), np.asarray(shape_close, float)
    ec = np.zeros_like(sc) if extra_close is None else np.asarray(extra_close, float)
    eo = np.zeros_like(so) if extra_open is None else np.asarray(extra_open, float)
    obs = yield cmd(arm.cmd, arm.hand)
    hand = np.asarray(arm.hand, float)
    target, gain, ok_n, half = 'close', 0.0, 0, []
    for t in range(timeout):
        if count_fn(obs) >= n_cycles:
            return Result(True, data=dict(cycles=count_fn(obs), steps=t, half=half))
        if guard_fn is not None:
            cause = guard_fn(obs)
            if cause:
                return Result(False, cause, dict(cycles=count_fn(obs), steps=t, half=half))
        d = dof_fn(obs)
        reached = d <= close_thr if target == 'close' else d >= open_thr
        ok_n = ok_n + 1 if reached else 0
        if ok_n >= hold:
            half.append((t, target, round(gain, 3)))
            target, gain, ok_n = ('open' if target == 'close' else 'close'), 0.0, 0
        elif not reached:
            gain = min(max_extra, gain + rate)
        goal_hand = sc + gain * ec if target == 'close' else so + gain * eo
        hand = rate_limit(hand, goal_hand, dq_max)
        obs = yield cmd(goal_fn(obs), hand, feedback=feedback)
    return Result(False, 'timeout', dict(cycles=count_fn(obs), half=half))


def press_until(arm, goal_fn, dir_fn, hand, done_fn, step=0.001, max_m=0.02, settle=2, feedback=False, stall_m=0.0005,
                stall_steps=8):
    """Move the palm from goal_fn(obs) along the unit world direction dir_fn(obs) by growing offsets (step per command,
    up to max_m) until done_fn(obs) holds for `settle` steps (e.g. fingertips through a ring). Stops 'blocked' when the
    measured palm does not advance by stall_m for stall_steps steps, 'max' at max_m. Returns data['offset'] reached."""
    import numpy as _np
    obs = yield cmd(arm.cmd, hand)
    off, ok_n, still, last = 0.0, 0, 0, obs.palm[arm.side][:3, 3].copy()
    while True:
        if done_fn(obs):
            ok_n += 1
            if ok_n >= settle:
                return Result(True, data=dict(offset=off))
        else:
            ok_n = 0
        cur = obs.palm[arm.side][:3, 3]
        still = still + 1 if _np.linalg.norm(cur - last) < stall_m else 0
        last = cur.copy()
        if still >= stall_steps:
            return Result(False, 'blocked', dict(offset=off))
        if off >= max_m:
            return Result(False, 'max', dict(offset=off))
        off = min(max_m, off + step)
        g = goal_fn(obs).copy()
        g[:3, 3] += off * _np.asarray(dir_fn(obs), float)
        obs = yield cmd(g, hand, feedback=feedback)


def carry_to(arm, obj_fn, target_T, G_rel, hand, lin=0.006, rot_deg=4.0, tol_m=0.012, stall_steps=15, stall_m=0.002,
             timeout=200, feedback=False, start_T=None, acc_steps=0, peak=1.9):
    """Carry a held object to a world pose: the commanded object frame steps toward target_T (lin m / rot_deg per step)
    and the palm goal is that frame @ G_rel (palm in the object frame at the start). Ends ok when the command is at the
    target and the measured palm is within tol_m ('reached'), or when the command is there but the palm has stopped
    moving (< stall_m over stall_steps: a joint limit) -> ok, cause 'stalled', hold = measured palm. data['hold'] is the
    palm pose to keep for the next skill. start_T: commanded object frame to start from (default: measured).
    acc_steps > 0: soft start and stop, the linear step grows over acc_steps to peak * lin and falls again before the target
    (rot_deg stays as given: a fast turn swings the object in the hand)."""
    from .core import step_towards, pose_err
    obs = yield cmd(arm.cmd, hand)
    Fc = np.asarray(obj_fn(obs) if start_T is None else start_T, float).copy()
    hist = []
    goal = Fc @ G_rel
    for t in range(timeout):
        v = lin
        if acc_steps:
            left = float(np.linalg.norm(target_T[:3, 3] - Fc[:3, 3])); vm = lin * peak
            v = max(0.2 * lin, vm * min(1.0, (t + 1) / acc_steps, np.sqrt(2 * left / (vm * acc_steps))))
        Fc = step_towards(Fc, target_T, v, np.radians(rot_deg))
        goal = Fc @ G_rel
        obs = yield cmd(goal, hand, feedback=feedback)
        e = pose_err(Fc, target_T)
        if e[0] < 1e-3 and e[1] < 0.5:
            palm = obs.palm[arm.side]
            if pose_err(palm, goal)[0] < tol_m:
                return Result(True, 'reached', dict(hold=goal, steps=t))
            hist.append(palm[:3, 3].copy())
            if len(hist) > stall_steps and np.linalg.norm(hist[-1] - hist[-1 - stall_steps]) < stall_m:
                return Result(True, 'stalled', dict(hold=palm.copy(), steps=t))
    return Result(False, 'timeout', dict(hold=goal, steps=timeout))


def servo_cycle(arm, goal_fn, shape_close, shape_open, dof_fn, open_thr, close_thr, count_fn, n_cycles, rate=0.01,
                s_min=-0.5, s_max=1.0, mask=None, hold=4, timeout=600, feedback=False, guard_fn=None,
                stall_boost=0.0, s_max_cap=1.6, brake_lead=0.0, s0=0.0, dead_rate=None, dead_band=0.03):
    """Open/close an articulated tool by blending the fingers between a closed (s=0) and an open (s=1) shape,
    extrapolated to [s_min, s_max]: s moves `rate` per step toward the current target until dof_fn(obs) passes the
    threshold for `hold` steps, then the target flips (starts with 'open'). mask (20,) scales the blend per joint
    (0 = joint kept at the closed shape, e.g. the thumb hooked in its ring). Small s_max = narrow opening (the hinge
    stays under the finger instead of falling open). stall_boost: while the target is not reached and s sits at its
    limit, the limit grows by stall_boost per step (up to s_max_cap; reset each half cycle) - integral action for a
    hinge stuck just short of the threshold. brake_lead: stop moving s once the dof, extrapolated brake_lead steps
    ahead with its current velocity, passes the threshold (lets a fast-falling hinge arrive without overshoot).
    Returns Result(ok, data=dict(cycles, steps, half))."""
    sc, so = np.asarray(shape_close, float), np.asarray(shape_open, float)
    m = np.ones_like(sc) if mask is None else np.asarray(mask, float)
    obs = yield cmd(arm.cmd, arm.hand)
    s, target, ok_n, half = float(s0), 'open', 0, []     # s0: start of the blend (skip the dead band below the opening)
    lo, hi, d_prev, d_half = s_min, s_max, None, None
    for t in range(timeout):
        if count_fn(obs) >= n_cycles:
            return Result(True, data=dict(cycles=count_fn(obs), steps=t, half=half))
        if guard_fn is not None:
            cause = guard_fn(obs)
            if cause:
                return Result(False, cause, dict(cycles=count_fn(obs), steps=t, half=half))
        d = dof_fn(obs)
        if d_half is None:
            d_half = d
        # dead band: until the dof has moved dead_band from where this half cycle began, s moves at dead_rate
        r_now = dead_rate if (dead_rate and abs(d - d_half) < dead_band) else rate
        v = 0.0 if d_prev is None else d - d_prev
        d_prev = d
        reached = d >= open_thr if target == 'open' else d <= close_thr
        ok_n = ok_n + 1 if reached else 0
        coming = brake_lead > 0 and ((target == 'open' and d + brake_lead * v >= open_thr) or
                                     (target == 'close' and d + brake_lead * v <= close_thr))
        if not reached and not coming:
            if target == 'open':
                if s >= hi - 1e-9 and stall_boost > 0:
                    hi = min(s_max_cap, hi + stall_boost)
                s = min(hi, s + r_now)
            else:
                if s <= lo + 1e-9 and stall_boost > 0:
                    lo = max(-s_max_cap, lo - stall_boost)
                s = max(lo, s - r_now)
        if ok_n >= hold:
            half.append((t, target, round(s, 3)))
            target, ok_n = ('close' if target == 'open' else 'open'), 0
            lo, hi, d_half = s_min, s_max, d
        obs = yield cmd(goal_fn(obs), sc + s * m * (so - sc), feedback=feedback)
    return Result(False, 'timeout', dict(cycles=count_fn(obs), half=half))


def ff_cycle(arm, goal_fn, shapes_fn, dof_fn, open_thr, close_thr, count_fn, n_cycles, ramp_open=4, ramp_close=4,
             s_open=1.0, s_close=0.0, gain=0.1, extra_max=0.6, hold=1, dwell_open=0, dwell_close=0, timeout=300,
             guard_fn=None, stall=0, contact_fn=None, boost=0.0, boost_max=0.45):
    """Feedforward open/close of an articulated tool at demonstration speed: the hand target ramps in ramp_open /
    ramp_close steps to the open / closed shape and waits there; the dof is only read to decide when to flip (threshold
    passed for `hold` steps and at least dwell_open / dwell_close steps in the half cycle: a closed dwell re-seats the
    tool in the fingers) and, when the ramp has ended without passing
    it, to enlarge the amplitude by `gain` per step (up to extra_max). shapes_fn(obs) -> (shape_open, shape_close), read
    at the start of every half cycle. stall > 0: a half cycle that has not passed its threshold `stall` steps after its
    ramp flips anyway (the next stroke re-seats a jammed tool; the task's own counter decides what counts). s_open / s_close: position of the two targets on the close(0)-open(1) line.
    contact_fn(obs) -> bool (optional, privileged): a threshold passed without it does not count as reached.
    boost > 0: a half cycle ended by `stall` makes every later stroke in that direction larger by `boost` (up to boost_max):
    the strokes keep the size that was found, only the easy grasps stay at the small one.
    Returns Result(ok, data=dict(cycles, steps, half=[(step, target, extra)]))."""
    obs = yield cmd(arm.cmd, arm.hand)
    target, k, ok_n, extra, half = 'open', 0, 0, 0.0, []
    add = dict(open=0.0, close=0.0)
    start = np.asarray(arm.hand, float).copy()
    so, sc = shapes_fn(obs)
    for t in range(timeout):
        if count_fn(obs) >= n_cycles:
            return Result(True, data=dict(cycles=count_fn(obs), steps=t, half=half))
        cause = guard_fn(obs) if guard_fn is not None else ''
        if cause:
            return Result(False, cause, dict(cycles=count_fn(obs), steps=t, half=half))
        d = dof_fn(obs)
        reached = d >= open_thr if target == 'open' else d <= close_thr
        if contact_fn is not None:     # the threshold only counts while the tool is pressed from both sides (the amplitude
            reached = reached and bool(contact_fn(obs))     # keeps growing until then; `stall` still ends the half cycle)
        ok_n = ok_n + 1 if reached else 0
        if ok_n >= hold and k >= (dwell_open if target == 'open' else dwell_close):
            half.append((t, target, round(extra, 2)))
            target, k, ok_n, extra = ('close' if target == 'open' else 'open'), 0, 0, 0.0
            start = np.asarray(arm.hand, float).copy()
            so, sc = shapes_fn(obs)
        elif stall > 0 and k >= (ramp_open if target == 'open' else ramp_close) + stall and not reached:
            half.append((t, target + '!', round(extra, 2)))
            add[target] = min(boost_max, add[target] + boost)
            target, k, ok_n, extra, reached = ('close' if target == 'open' else 'open'), 0, 0, 0.0, False
            start = np.asarray(arm.hand, float).copy()
            so, sc = shapes_fn(obs)
        ramp = ramp_open if target == 'open' else ramp_close
        if k >= ramp and not reached:
            extra = min(extra_max, extra + gain)
        s = s_open + extra + add['open'] if target == 'open' else s_close - extra - add['close']
        goal = sc + s * (so - sc)
        k += 1
        obs = yield cmd(goal_fn(obs), start + min(1.0, k / max(ramp, 1)) * (goal - start))
    return Result(False, 'timeout', dict(cycles=count_fn(obs), half=half))


def carry_path(arm, obj_fn, poses, G_rel, hand, steps, follow=0.2, max_slip_m=0.025, start_T=None):
    """Carry a held object along object poses (list of 4x4, e.g. the way-points and goal pose of the paired demo) in
    `steps` steps with ease-out timing; between poses: linear position, slerp. Closed loop on the object: the palm goal is
    the object target @ the measured palm-in-object pose, low-pass `follow` per step and at most max_slip_m away from
    G_rel (a lost object must not drag the hand away). data['hold'] = last palm goal. Ends when the path has been
    commanded (no settling: the next skill starts while the arm arrives)."""
    obs = yield cmd(arm.cmd, hand)
    P = [np.asarray(obj_fn(obs) if start_T is None else start_T, float).copy()] + [np.asarray(x, float) for x in poses]
    L = np.array([0.02 + np.linalg.norm(b[:3, 3] - a[:3, 3]) + 0.1 * (R.from_matrix(a[:3, :3].T @ b[:3, :3])).magnitude()
                  for a, b in zip(P[:-1], P[1:])])
    c = np.r_[0, np.cumsum(L)] / L.sum()
    G0 = np.asarray(G_rel, float); G = G0.copy(); goal = arm.cmd.copy()
    for k in range(int(steps)):
        u = (k + 1) / steps; u = 0.5 * u + 0.5 * u * (2 - u)
        i = min(int(np.searchsorted(c, u, side='right') - 1), len(L) - 1)
        w = min(1.0, (u - c[i]) / (c[i + 1] - c[i]))
        B = np.eye(4); B[:3, 3] = (1 - w) * P[i][:3, 3] + w * P[i + 1][:3, 3]
        B[:3, :3] = P[i][:3, :3] @ R.from_rotvec(w * R.from_matrix(P[i][:3, :3].T @ P[i + 1][:3, :3]).as_rotvec()).as_matrix()
        M = np.linalg.inv(obj_fn(obs)) @ obs.palm[arm.side]
        d = M[:3, 3] - G0[:3, 3]; n = np.linalg.norm(d); d = d * min(1.0, max_slip_m / max(n, 1e-9))
        r = R.from_matrix(G0[:3, :3].T @ M[:3, :3]).as_rotvec(); m = np.linalg.norm(r); r = r * min(1.0, 0.4 / max(m, 1e-9))
        tR = G0[:3, :3] @ R.from_rotvec(r).as_matrix()
        G[:3, 3] += follow * (G0[:3, 3] + d - G[:3, 3])
        G[:3, :3] = G[:3, :3] @ R.from_rotvec(follow * R.from_matrix(G[:3, :3].T @ tR).as_rotvec()).as_matrix()
        goal = B @ G
        obs = yield cmd(goal, hand)
    return Result(True, 'path', dict(hold=goal, steps=int(steps)))


def tip_pinch(arm, goal_fn, frame_fn, chain, ends, done_fn, steps=20, over_rate=0.0005, over_max=0.010, timeout=60, hold=3,
              w_q=0.004, dq_max=0.06, feedback=False, z_fn=None, over_min=0.0):
    """Close fingers on a tool by moving their tips along straight lines in the tool frame (hand IK every step at the
    measured palm), e.g. thumb and index drawn together through the two rings of scissors at a fixed depth, instead of a
    joint-space blend whose tip path arcs out of the rings.
    frame_fn(obs) -> 4x4 tool frame in world; chain: hand_ik.HandChain; ends {finger index: xyz in the tool frame}; the
    start points are the model tips at the first step. After `steps` the targets keep moving past the end points along
    the same lines (over_rate m per step up to over_max: squeeze force = drive error) until done_fn(obs) holds for `hold`
    steps (and the lines have been travelled, plus over_min). z_fn(obs, k) (optional) overrides the tool-frame z of every target (depth schedule).
    Returns Result(ok, data=dict(hand, over, steps, tips=last targets in the tool frame))."""
    obs = yield cmd(arm.cmd, arm.hand)
    hand = np.asarray(arm.hand, float).copy()
    Gi = np.linalg.inv(frame_fn(obs)) @ obs.palm[arm.side]            # palm in the tool frame
    tp = chain.tips(hand)
    start = {i: Gi[:3, :3] @ tp[i] + Gi[:3, 3] for i in ends}
    ends = {i: np.asarray(e, float) for i, e in ends.items()}
    over, ok_n, tg = 0.0, 0, {}
    for t in range(timeout):
        a = min(1.0, (t + 1) / steps)
        if done_fn(obs) and a >= 1.0 and over >= over_min - 1e-9:
            ok_n += 1
            if ok_n >= hold:
                return Result(True, data=dict(hand=hand.tolist(), over=over, steps=t, tips={i: v.tolist() for i, v in tg.items()}))
        else:
            ok_n = 0
        if a >= 1.0 and ok_n == 0:
            over = min(over_max, over + over_rate)
        Pi = np.linalg.inv(obs.palm[arm.side]) @ frame_fn(obs)        # tool frame in the palm
        sol = {}
        for i, e in ends.items():
            d = e - start[i]
            x = start[i] + a * d + over * d / max(np.linalg.norm(d), 1e-9)
            if z_fn is not None:
                x[2] = z_fn(obs, t)
            tg[i] = x
            sol[i] = Pi[:3, :3] @ x + Pi[:3, 3]
        hand = rate_limit(hand, chain.solve(sol, hand, w_q), dq_max)
        obs = yield cmd(goal_fn(obs), hand, feedback=feedback)
    return Result(False, 'timeout', dict(hand=hand.tolist(), over=over, steps=timeout, tips={i: v.tolist() for i, v in tg.items()}))
