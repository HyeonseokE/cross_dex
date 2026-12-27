"""Assist skills (hand-agnostic): change an object's pose before the main grasp.

tip_press   - drive one fingertip (measured) onto a point of an object and push down; e.g. press a spoon's bowl tip so
              its handle end rises (lever), report the rise of a watched object point.
drag_object - press down on the object with the palm/fingers and drag it horizontally (e.g. make a handle overhang the
              table edge); report the object's displacement.
All poses are re-read every step (closed loop on measured fingertips / object)."""
import numpy as np

from .core import Result
from .manip import cmd


def _pt(T, p):
    return (T @ np.r_[np.asarray(p, float), 1.0])[:3]


def palm_for_tip(obs, side, finger, R_palm, target):
    """Palm pose (orientation R_palm) that puts fingertip `finger` at `target`, using the measured tip offset in the
    palm frame (current finger shape). Absolute goal -> no integration / windup."""
    P = obs.palm[side]
    tip_in_palm = P[:3, :3].T @ (obs.tips[side][finger] - P[:3, 3])
    g = np.eye(4); g[:3, :3] = R_palm; g[:3, 3] = np.asarray(target, float) - R_palm @ tip_in_palm
    return g


def tip_press(arm, obj, point_local, finger, hand_shape, R_palm, hover=0.03, depth=0.012, step=0.0015, gain=0.6,
              max_corr=0.01, hover_timeout=160, hold_steps=15, watch_local=(0.0, 0.0, 0.09), up_axis=None, force_stop=25.0):
    """Fingertip `finger` (0 thumb .. 4 little) to point_local (object frame) + hover, then down by `depth` below the
    point's initial height in `step` increments. Palm orientation R_palm (world). Returns rise of the watched point."""
    hand_shape = np.asarray(hand_shape, float)
    obs = yield cmd(arm.cmd, hand_shape)
    w0 = _pt(obs.objects[obj], watch_local)
    p0 = _pt(obs.objects[obj], point_local)

    def servo(obs, target):
        e = target - obs.tips[arm.side][finger]
        c = e * gain
        n = np.linalg.norm(c)
        if n > max_corr:
            c = c * max_corr / n
        g = np.eye(4); g[:3, :3] = R_palm; g[:3, 3] = arm.cmd[:3, 3] + c        # integrate on the command (removes tracking offset)
        return g, float(np.linalg.norm(e))
    err = 1.0
    for t in range(hover_timeout):
        tgt = _pt(obs.objects[obj], point_local) + np.array([0.0, 0.0, hover])
        g, err = servo(obs, tgt)
        if err < 0.006 and t > 5:
            break
        obs = yield cmd(g, hand_shape, lin=0.01)
    hover_err = err
    z_top = p0[2]
    rise_max, tip_min = 0.0, 9.0
    d = -hover
    f_max = 0.0
    while d < depth and float(obs.force[arm.side]) < force_stop:
        d += step
        tgt = _pt(obs.objects[obj], point_local); tgt[2] = z_top - d
        g, err = servo(obs, tgt)
        obs = yield cmd(g, hand_shape, lin=0.01)
        rise_max = max(rise_max, _pt(obs.objects[obj], watch_local)[2] - w0[2])
        tip_min = min(tip_min, obs.tips[arm.side][finger][2] - z_top)
        f_max = max(f_max, float(obs.force[arm.side]))
    for _ in range(hold_steps):
        obs = yield cmd(g, hand_shape, lin=0.01)
        rise_max = max(rise_max, _pt(obs.objects[obj], watch_local)[2] - w0[2])
    rise = float(_pt(obs.objects[obj], watch_local)[2] - w0[2])
    return Result(rise > 0.01, '' if rise > 0.01 else 'no_rise',
                  dict(rise=rise, rise_max=float(rise_max), f_max=f_max, hover_err=hover_err, tip_min_rel=float(tip_min),
                       force=float(obs.force[arm.side]), palm=g))


def drag_object(arm, obj, palm_in_obj, hand_shape, direction_world, distance, press_force=1.5, press_max=0.04,
                step=0.004, timeout=300):
    """Put the palm at palm_in_obj (object frame), lower until the object contact force > press_force, then move the
    palm horizontally along direction_world by `distance`. Returns the object displacement (world xy) achieved."""
    hand_shape = np.asarray(hand_shape, float)
    obs = yield cmd(arm.cmd, hand_shape)
    o0 = obs.objects[obj][:3, 3].copy()
    goal = obs.objects[obj] @ np.asarray(palm_in_obj, float)
    above = goal.copy(); above[2, 3] += 0.05
    for _ in range(150):
        if np.linalg.norm(obs.palm[arm.side][:3, 3] - above[:3, 3]) < 0.015:
            break
        obs = yield cmd(above, hand_shape, feedback='pos')
    g = above.copy()
    lowered = 0.0
    while lowered < 0.05 + press_max and float(obs.force[arm.side]) < press_force:
        g = g.copy(); g[2, 3] -= 0.002; lowered += 0.002
        obs = yield cmd(g, hand_shape, lin=0.004)
    f_press = float(obs.force[arm.side])
    u = np.asarray(direction_world, float); u[2] = 0; u /= np.linalg.norm(u)
    moved = 0.0
    while moved < distance:
        g = g.copy(); g[:3, 3] += u * step; moved += step
        obs = yield cmd(g, hand_shape, lin=step * 1.5)
    for _ in range(5):
        obs = yield cmd(g, hand_shape)
    disp = obs.objects[obj][:3, 3] - o0
    along = float(disp @ u)
    return Result(along > 0.5 * distance, '' if along > 0.5 * distance else 'slipped',
                  dict(along=along, disp=disp.tolist(), f_press=f_press, lowered=lowered, palm=g))


def tip_push(arm, obj, point_local, finger, hand_shape, R_palm, direction_fn, distance, f_target=2.0, hover=0.03,
             step=0.003, gain=0.3, max_corr=0.005, hover_timeout=200, press_max=0.06, stop_fn=None):
    """Put fingertip `finger` on point_local (object frame), press until the object contact force >= f_target, then move
    the palm horizontally along direction_fn(obs) (world, re-evaluated every step) for `distance`, regulating the press
    force (lower 1 mm if f < f_target, raise 1 mm if f > 4 f_target). stop_fn(obs) -> True ends early (goal reached).
    Used to rotate a flat object about its far end (push near one end) or to slide it (push near its centre)."""
    hand_shape = np.asarray(hand_shape, float)
    obs = yield cmd(arm.cmd, hand_shape)
    err = 1.0
    for t in range(hover_timeout):
        tgt = _pt(obs.objects[obj], point_local) + np.array([0.0, 0.0, hover])
        err = float(np.linalg.norm(tgt - obs.tips[arm.side][finger]))
        if err < 0.008 and t > 5:
            break
        goal = palm_for_tip(obs, arm.side, finger, R_palm, tgt)
        obs = yield cmd(goal, hand_shape, lin=0.01, feedback='pos')
    hover_err = err
    goal = palm_for_tip(obs, arm.side, finger, R_palm, _pt(obs.objects[obj], point_local) + np.array([0.0, 0.0, hover]))
    lowered = 0.0
    while lowered < hover + press_max and float(obs.force[arm.side]) < f_target:
        tgt = _pt(obs.objects[obj], point_local)
        e = tgt - obs.tips[arm.side][finger]; e[2] = 0.0
        goal = goal.copy(); goal[:3, 3] += np.clip(e * gain, -0.003, 0.003); goal[2, 3] -= 0.0015; lowered += 0.0015
        obs = yield cmd(goal, hand_shape, lin=0.006)
    f_press = float(obs.force[arm.side])
    if f_press < 0.3:
        return Result(False, 'no_contact', dict(hover_err=hover_err, lowered=lowered,
                      tip_rel=(obs.tips[arm.side][finger] - _pt(obs.objects[obj], point_local)).tolist(),
                      palm_err=float(np.linalg.norm(obs.palm[arm.side][:3, 3] - goal[:3, 3]))))
    o0 = obs.objects[obj].copy()
    moved, fs = 0.0, []
    while moved < distance:
        if stop_fn is not None and stop_fn(obs):
            break
        u = np.asarray(direction_fn(obs), float); u[2] = 0.0; u /= max(np.linalg.norm(u), 1e-9)
        f = float(obs.force[arm.side]); fs.append(f)
        dz = -0.001 if f < f_target else (0.001 if f > 4 * f_target else 0.0)
        goal = goal.copy(); goal[:3, 3] += u * step; goal[2, 3] += dz; moved += step
        obs = yield cmd(goal, hand_shape, lin=step * 2)
    disp = obs.objects[obj][:3, 3] - o0[:3, 3]
    a0 = np.arctan2(o0[1, 2], o0[0, 2]); a1 = np.arctan2(obs.objects[obj][1, 2], obs.objects[obj][0, 2])
    yaw = float(np.degrees((a1 - a0 + np.pi) % (2 * np.pi) - np.pi))     # heading change of the object's z axis
    return Result(True, '', dict(hover_err=hover_err, f_press=f_press, f_mean=float(np.mean(fs)) if fs else 0.0,
                                 moved=moved, disp=disp.tolist(), yaw_deg=yaw, palm=goal))


def finger_down_orientation(obs, side, finger, R_ref, tilt_deg=65.0):
    """Palm orientation close to R_ref whose fingertip direction (palm -> tip `finger`, measured shape) points
    tilt_deg below the horizontal (keeps the finger's heading)."""
    from .core import align
    P = obs.palm[side]
    d_palm = P[:3, :3].T @ (obs.tips[side][finger] - P[:3, 3])
    d = R_ref @ d_palm
    h = d.copy(); h[2] = 0.0
    if np.linalg.norm(h) < 1e-6:
        h = np.array([1.0, 0.0, 0.0])
    h /= np.linalg.norm(h)
    t = np.radians(tilt_deg)
    want = h * np.cos(t) - np.array([0.0, 0.0, 1.0]) * np.sin(t)
    return align(d, want) @ R_ref


def paddle_orientation(obs, side, push_dir, tilt_deg=80.0, fingers=(1, 4), mid=2):
    """Palm orientation for pushing with the flat (open) hand as a paddle: the fingers point down (tilt_deg below the
    horizontal, leaning along push_dir) and the finger plane faces push_dir, so the object meets a wide wall and cannot
    spin off a single fingertip. Uses the MEASURED tips of the current (flat) shape: plane = (tip[fingers[0]] - tip[fingers[1]],
    palm -> tip[mid])."""
    P = obs.palm[side]
    tip = lambda f: P[:3, :3].T @ (obs.tips[side][f] - P[:3, 3])
    a = tip(mid); a /= np.linalg.norm(a)                        # finger direction (palm frame)
    w = tip(fingers[0]) - tip(fingers[1]); w -= (w @ a) * a; w /= np.linalg.norm(w)   # across the fingers
    n = np.cross(a, w)                                          # plane normal
    u = np.asarray(push_dir, float); u[2] = 0.0; u /= np.linalg.norm(u)
    t = np.radians(tilt_deg)
    A = u * np.cos(t) - np.array([0.0, 0.0, 1.0]) * np.sin(t)   # fingers: down, leaning forward a little
    N = u - (u @ A) * A; N /= np.linalg.norm(N)                 # plane normal ~ push direction
    W = np.cross(N, A)
    return np.column_stack([A, W, N]) @ np.column_stack([a, np.cross(n, a), n]).T


def push_object(arm, obj, point_local, finger, hand_shape, R_palm, dir_fn, distance, half_width, table_z, tip_h=0.012,
                lead=0.008, step=0.003, hover=0.04, hover_timeout=200, stop_fn=None, max_steps=600,
                stall_steps=40, max_reapproach=3, stall_exit=False):
    """Planar pushing with one fingertip (point_local may be a function obs -> point, e.g. a heading-correcting
    lateral offset): the tip goes beside the object (behind point_local w.r.t. the push direction,
    half_width + 1 cm away) at table_z + tip_h, then pushes along dir_fn(obs) (world, horizontal), the tip target
    re-anchored every step to the MEASURED object (contact point + `lead` into the object), until `distance` of
    object travel at the contact point or stop_fn(obs). Push near the object's end to rotate it, near its centre to slide."""
    hand_shape = np.asarray(hand_shape, float)
    obs = yield cmd(arm.cmd, hand_shape)

    def u_of(o):
        u = np.asarray(dir_fn(o), float); u[2] = 0.0
        return u / max(np.linalg.norm(u), 1e-9)

    pfn = point_local if callable(point_local) else (lambda o: point_local)

    def behind(o, back):
        p = _pt(o.objects[obj], pfn(o)); p[2] = table_z + tip_h
        return p - u_of(o) * back
    def approach(obs, hover_timeout):
        err = 1.0
        for t in range(hover_timeout):                   # above the start point
            tgt = behind(obs, half_width + 0.012) + np.array([0.0, 0.0, hover])
            err = float(np.linalg.norm(tgt - obs.tips[arm.side][finger]))
            if err < 0.008 and t > 5:
                break
            obs = yield cmd(palm_for_tip(obs, arm.side, finger, R_palm, tgt), hand_shape, lin=0.01, feedback='pos')
        hover_err = err
        for t in range(80):                              # down to the table beside the object
            tgt = behind(obs, half_width + 0.012)
            err = float(np.linalg.norm(tgt - obs.tips[arm.side][finger]))
            if err < 0.006:
                break
            obs = yield cmd(palm_for_tip(obs, arm.side, finger, R_palm, tgt), hand_shape, lin=0.004, feedback='pos')
        return obs, hover_err, err

    obs, hover_err, down_err = yield from approach(obs, hover_timeout)
    p0 = obs.objects[obj][:3, 3].copy()
    travel, k, back = 0.0, 0, half_width + 0.012
    hist, reapproach = [], 0
    while travel < distance and k < max_steps:
        k += 1
        if stop_fn is not None and stop_fn(obs):
            break
        back = max(back - step, half_width - lead)      # close the gap, then keep `lead` into the object
        tgt = behind(obs, back)
        obs = yield cmd(palm_for_tip(obs, arm.side, finger, R_palm, tgt), hand_shape, lin=0.01, feedback='pos')
        travel = float(np.linalg.norm((obs.objects[obj][:3, 3] - p0)[:2]))
        hist.append(travel)
        stalled = len(hist) > stall_steps and hist[-1] - hist[-stall_steps] < 0.004
        if stalled and stall_exit and reapproach >= max_reapproach:
            break                                        # no progress after all re-approaches: give up now, not at max_steps
        if stalled and reapproach < max_reapproach:
            reapproach += 1                              # stalled (contact lost / tip stuck): lift, re-approach, push again
            up = obs.palm[arm.side].copy(); up[2, 3] += hover
            for _ in range(10):
                obs = yield cmd(up, hand_shape)
            obs, _, _ = yield from approach(obs, 80)
            back, hist = half_width + 0.012, []
    done = stop_fn(obs) if stop_fn is not None else travel >= distance
    return Result(bool(done), '' if done else 'stalled', dict(hover_err=hover_err, down_err=down_err, travel=travel,
                                                              push_steps=k, reapproach=reapproach, force=float(obs.force[arm.side])))
