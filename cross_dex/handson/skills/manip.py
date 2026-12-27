"""Closed-loop manipulation skills (generators). Conventions: `obj` is an object name in Obs.objects, poses are 4x4 world,
`palm_in_obj` is a palm pose in the object frame, hand shapes are hand20 arrays (thumb..little x joint1..4)."""
import math

import numpy as np

from .core import Result, pose_err, step_towards


def cmd(goal, hand, lin=None, rot=None, feedback=False):
    d = dict(goal=goal, hand=np.asarray(hand, float), feedback=feedback)
    if lin is not None:
        d['lin'] = lin
    if rot is not None:
        d['rot'] = rot
    return d


def move_palm(arm, goal_fn, hand, tol_m=0.012, tol_deg=10.0, timeout=120, feedback=False, lin=None, rot=None):
    """Servo the palm to goal_fn(obs) until the MEASURED palm is within tolerance. Fails with 'timeout' (reports error)."""
    obs = yield cmd(arm.cmd, hand, lin, rot)
    for t in range(timeout):
        g = goal_fn(obs)
        e = pose_err(obs.palm[arm.side], g)
        if e[0] < tol_m and e[1] < tol_deg:
            return Result(True, data=dict(err=e, steps=t))
        obs = yield cmd(g, hand, lin, rot, feedback)
    return Result(False, 'timeout', dict(err=e))


def hold(arm, goal, hand, steps):
    obs = None
    for _ in range(steps):
        obs = yield cmd(goal, hand)
    return Result(True, data=dict(obs=obs))


def approach_pregrasp(arm, obj, palm_in_obj, hand_pre, clear_m=0.06, timeout=150):
    """Above the grasp pose (world +z clear_m, same orientation), then descend onto it. Object pose re-read every step."""
    def above(o):
        g = o.objects[obj] @ palm_in_obj
        g = g.copy(); g[2, 3] += clear_m
        return g
    r = yield from move_palm(arm, above, hand_pre, 0.015, 12.0, timeout)
    if not r.ok:
        return Result(False, 'approach_' + r.cause, r.data)
    r = yield from move_palm(arm, lambda o: o.objects[obj] @ palm_in_obj, hand_pre, 0.008, 8.0, timeout // 2, feedback=True, lin=0.004)
    return Result(r.ok, '' if r.ok else 'descend_' + r.cause, r.data)


def close_grasp(arm, goal, hand_from, hand_to, steps=15, settle=10, force_min=0.5):
    """Interpolate the hand from hand_from to hand_to at a fixed palm goal; postcondition: contact force >= force_min."""
    obs = None
    for k in range(steps + settle):
        a = min(1.0, (k + 1) / steps)
        obs = yield cmd(goal, (1 - a) * np.asarray(hand_from) + a * np.asarray(hand_to), feedback=False)
    f = obs.force[arm.side]
    return Result(f >= force_min, '' if f >= force_min else 'no_contact', dict(force=f))


def lift_with_slip_check(arm, obj, hand, dz=0.05, steps=25, follow=0.6, force_min=0.1):
    """Raise the palm by dz (world z); postcondition: object rose >= follow*dz and contact kept. Returns the measured
    palm-in-object transform (in-hand pose) for carrying."""
    obs = yield cmd(arm.cmd, hand)
    z0 = obs.objects[obj][2, 3]
    start = arm.cmd.copy()
    for k in range(steps + 8):
        g = start.copy(); g[2, 3] += dz * min(1.0, (k + 1) / steps)
        obs = yield cmd(g, hand)
    rise = obs.objects[obj][2, 3] - z0
    ok = rise >= follow * dz and obs.force[arm.side] >= force_min
    data = dict(rise=float(rise), force=obs.force[arm.side], palm_in_obj=np.linalg.inv(obs.objects[obj]) @ obs.palm[arm.side])
    return Result(ok, '' if ok else ('slip' if rise > 0.01 else 'no_lift'), data)


def release(arm, hand_open, up_m=0.06, steps=20):
    obs = yield cmd(arm.cmd, hand_open)
    g = obs.palm[arm.side].copy(); g[2, 3] += up_m
    for _ in range(steps):
        obs = yield cmd(g, hand_open)
    return Result(True)


def in_hand(obs, arm, obj, ref_palm_in_obj, tol_m=0.03):
    cur = np.linalg.inv(obs.objects[obj]) @ obs.palm[arm.side]
    return np.linalg.norm(cur[:3, 3] - ref_palm_in_obj[:3, 3]) < tol_m


def carry_object(arm, obj, goal_obj_fn, hand, palm_in_obj, tol_m=0.01, tol_deg=6.0, timeout=150, lin=None, rot=None,
                 obj_lin=0.008, obj_rot=math.radians(4), drop_tol_m=0.03, drop_force=None):
    """Move the grasped object to goal_obj_fn(obs) (4x4). A moving object setpoint steps toward the goal; the palm goal is
    setpoint * (measured palm-in-object), so in-hand slip is corrected. Fails with 'dropped' when the in-hand pose moves
    > drop_tol_m from palm_in_obj (and, if drop_force is given, the contact force is below it: an object that only pivots
    in a firm grip is still held), 'timeout' otherwise."""
    obs = yield cmd(arm.cmd, hand)
    sp = obs.objects[obj].copy()
    for t in range(timeout):
        if not in_hand(obs, arm, obj, palm_in_obj, drop_tol_m) and (drop_force is None or float(obs.force[arm.side]) < drop_force):
            return Result(False, 'dropped', dict(steps=t))
        goal = goal_obj_fn(obs)
        sp = step_towards(sp, goal, obj_lin, obj_rot)
        e = pose_err(obs.objects[obj], goal)
        if e[0] < tol_m and e[1] < tol_deg:
            return Result(True, data=dict(err=e, steps=t))
        pio = np.linalg.inv(obs.objects[obj]) @ obs.palm[arm.side]
        obs = yield cmd(sp @ pio, hand, lin, rot, feedback=True)
    return Result(False, 'timeout', dict(err=e))


def stir_circle(arm, obj, tool_local, center_fn, R_tool, radius, dz, hand, palm_in_obj, deg_per_step=3.0, total_deg=800.0,
                direction=-1.0, until_fn=None, lin=0.02, drop_tol_m=0.03, drop_force=None, yield_force=None, yield_dz=0.04, yield_fn=None):
    """Move the tool point (object frame) around a horizontal circle (center_fn(obs) + dz) with a fixed object
    orientation R_tool, closed loop on the measured tool point. Stops after total_deg or when until_fn(obs) is true."""
    obs = yield cmd(arm.cmd, hand)
    c = center_fn(obs)
    tp = (obs.objects[obj] @ np.r_[tool_local, 1.0])[:3]
    theta = math.atan2(tp[1] - c[1], tp[0] - c[0])
    done, extra, n = 0.0, 0.0, 0
    while done < total_deg and n < 4 * total_deg / deg_per_step:
        n += 1
        if until_fn is not None and until_fn(obs):
            return Result(True, data=dict(deg=done))
        if not in_hand(obs, arm, obj, palm_in_obj, drop_tol_m) and (drop_force is None or float(obs.force[arm.side]) < drop_force):
            return Result(False, 'dropped', dict(deg=done))
        f = float(obs.force[arm.side])
        jam = (yield_force is not None and f > yield_force) or (yield_fn is not None and yield_fn(obs))
        if jam:                                           # jammed against the container: rise a little, pause the sweep
            extra = min(extra + 0.004, yield_dz)
        else:
            extra = max(extra - 0.001, 0.0)
            theta += direction * math.radians(deg_per_step); done += deg_per_step
        c = center_fn(obs)
        target = c + np.array([radius * math.cos(theta), radius * math.sin(theta), dz + extra])
        G = np.eye(4); G[:3, :3] = R_tool; G[:3, 3] = target - R_tool @ tool_local
        pio = np.linalg.inv(obs.objects[obj]) @ obs.palm[arm.side]
        obs = yield cmd(G @ pio, hand, lin, None, feedback=True)
    return Result(True, data=dict(deg=done))


def brace(arm, obj, palm_in_obj, hand_pre, hand_hold, out_m=0.05, push_m=0.006, force_min=0.3, push_step=0.001,
          max_push=0.02, timeout=150, approach_up=0.0, soft_step=0.0, touch_jump=0.0):
    """Lay the palm against an object (support hand): approach from out_m outside (horizontally away from the object
    axis), place at palm_in_obj pushed push_m inward, then push further in push_step increments until the contact force
    >= force_min. Returns the world hold pose (fixed afterwards, never chases object drift)."""
    def placed(o, extra):
        P = o.objects[obj]
        g = (P @ palm_in_obj).copy()
        out = g[:3, 3] - P[:3, 3]; out[2] = 0; out /= max(np.linalg.norm(out), 1e-6)
        g[:3, 3] += out * extra
        return g, out
    if approach_up > 0:      # come in from above the outside pose: no grazing touch on the way (a touch that breaks counts)
        def high(o):
            g = placed(o, out_m)[0].copy(); g[2, 3] += approach_up
            return g
        r = yield from move_palm(arm, high, hand_pre, 0.02, 15.0, timeout)
    r = yield from move_palm(arm, lambda o: placed(o, out_m)[0], hand_pre, 0.02, 15.0, timeout)
    if soft_step > 0:        # creep in (soft_step per step, hand already in the hold shape) until the first touch, no bounce
        obs = yield cmd(arm.cmd, hand_pre)
        g0 = placed(obs, out_m)[0]
        for _ in range(25):                   # settle at the outside pose with the hold hand shape
            obs = yield cmd(g0, hand_hold, lin=0.002)
        ext = out_m
        while ext > -push_m - max_push and obs.force[arm.side] < force_min:
            if touch_jump > 0 and obs.force[arm.side] > 0.05:   # first touch: press in at once (no bounce-off)
                ext -= touch_jump
                obs = yield cmd(placed(obs, ext)[0], hand_hold)
                break
            ext -= soft_step
            obs = yield cmd(placed(obs, ext)[0], hand_hold, lin=soft_step)
        g, out = placed(obs, ext - push_m)        # then press push_m further and settle
        for _ in range(10):
            obs = yield cmd(g, hand_hold)
        pushed = 0.0
        while obs.force[arm.side] < force_min and pushed < max_push:
            pushed += push_step
            g = g.copy(); g[:3, 3] -= out * push_step
            for _ in range(3):
                obs = yield cmd(g, hand_hold)
        ok = obs.force[arm.side] >= force_min
        return Result(ok, '' if ok else 'no_contact', dict(hold=g, out=out, force=obs.force[arm.side], pushed=out_m - ext))
    r = yield from move_palm(arm, lambda o: placed(o, -push_m)[0], hand_hold, 0.012, 10.0, timeout // 2)
    obs = yield cmd(arm.cmd, hand_hold)
    g, out = placed(obs, -push_m)
    pushed = 0.0
    while obs.force[arm.side] < force_min and pushed < max_push:
        pushed += push_step
        g = g.copy(); g[:3, 3] -= out * push_step
        for _ in range(3):
            obs = yield cmd(g, hand_hold)
    ok = obs.force[arm.side] >= force_min
    return Result(ok, '' if ok else 'no_contact', dict(hold=g, out=out, force=obs.force[arm.side], pushed=pushed))


def hold_brace(arm, hold_pose, out, hand_hold, force_min=0.15, force_max=30.0, step=0.0005, max_extra=0.01):
    """Keep a support contact forever: nudge inward while force < force_min, outward while > force_max."""
    g = hold_pose.copy(); extra = 0.0
    while True:
        obs = yield cmd(g, hand_hold)
        f = obs.force[arm.side]
        if f < force_min and extra < max_extra:
            extra += step; g = g.copy(); g[:3, 3] -= out * step
        elif f > force_max and extra > -max_extra:
            extra -= step; g = g.copy(); g[:3, 3] += out * step


def release_gentle(arm, hand_from, hand_open, up_m=0.08, steps=30):
    """Open the hand gradually while raising the palm straight up (no snap-open that kicks a resting object)."""
    obs = yield cmd(arm.cmd, hand_from)
    g0 = obs.palm[arm.side].copy()
    for k in range(steps):
        a = (k + 1) / steps
        g = g0.copy(); g[2, 3] += up_m * a
        obs = yield cmd(g, (1 - a) * np.asarray(hand_from) + a * np.asarray(hand_open))
    return Result(True)
