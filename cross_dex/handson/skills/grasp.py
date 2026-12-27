"""Grasp skills driven by measured fingertip positions (hand independent: uses Obs.tips, thumb..little)."""
import numpy as np

from .core import Result
from .manip import cmd, move_palm


def _rot(axis, ang):
    from scipy.spatial.transform import Rotation as R
    a = np.asarray(axis, float)
    return R.from_rotvec(a / np.linalg.norm(a) * ang).as_matrix()


def _mid(obs, side, fingers):
    t = obs.tips[side]
    th = t[0]
    opp = t[[f for f in fingers if f != 0]].mean(0)
    return 0.5 * (th + opp), th, opp


def pinch_grasp(arm, obj, palm_rot_in_obj, center_local, hand_open, hand_close, table_z, fingers=(0, 1, 2),
                hover_m=0.04, tip_clear=0.004, close_steps=20, settle=10, force_min=0.3, timeout=150):
    """Palm-down squeeze across an object lying on a table: (1) hover with the open hand so that the midpoint between the
    thumb tip and the opposing finger tips (measured) is hover_m above center_local (object frame); (2) descend, re-centred
    every step, until the lowest of these tips is tip_clear above table_z; (3) close at a fixed palm pose.
    Postcondition: contact force >= force_min. Data: tips in the object frame before/after closing."""
    level = [0.0]   # palm roll about the object's squeeze-normal axis (object z) that levels thumb vs finger tips

    def update_level(o):
        Ob = o.objects[obj]
        _, th, opp = _mid(o, arm.side, fingers)
        dh = opp[2] - th[2]
        dx = np.linalg.norm((opp - th)[:2])
        level[0] = float(np.clip(level[0] - 0.5 * np.arctan2(dh, max(dx, 0.02)), -0.5, 0.5))

    def goal(o, dz):
        Ob = o.objects[obj]
        ax = Ob[:3, 2]
        Rl = _rot(ax, level[0])
        Rg = Rl @ Ob[:3, :3] @ palm_rot_in_obj
        P = o.palm[arm.side]
        mid, _, _ = _mid(o, arm.side, fingers)
        off = P[:3, :3].T @ (mid - P[:3, 3])                      # tip midpoint in the palm frame (current shape)
        tgt = (Ob @ np.r_[center_local, 1.0])[:3]
        tgt[2] = max(tgt[2], table_z) + dz
        g = np.eye(4); g[:3, :3] = Rg; g[:3, 3] = tgt - Rg @ off
        return g
    def mid_err(o):
        Ob = o.objects[obj]
        m = (np.linalg.inv(Ob) @ np.r_[_mid(o, arm.side, fingers)[0], 1.0])[:3]
        return float(np.hypot(m[0] - center_local[0], m[2] - center_local[2]))
    obs = yield cmd(arm.cmd, hand_open)
    for t in range(timeout):                       # hover until the tip midpoint is over the centre (object frame)
        g = goal(obs, hover_m)
        if t % 5 == 4:
            update_level(obs)
        if t > 10 and mid_err(obs) < 0.008 and np.linalg.norm(obs.palm[arm.side][:3, 3] - g[:3, 3]) < 0.02:
            break
        obs = yield cmd(g, hand_open, feedback=True)
    else:
        return Result(False, 'hover_timeout', dict(mid_err=mid_err(obs)))
    dz, why = hover_m, 'timeout'
    zs = []
    for t in range(timeout):
        low = min(obs.tips[arm.side][f][2] for f in fingers)
        if low <= table_z + tip_clear:
            why = 'table'
            break
        zs.append(obs.palm[arm.side][2, 3])
        if len(zs) > 10 and zs[-10] - zs[-1] < 0.003:      # palm stopped descending (resting on the object / table)
            why = 'blocked'
            break
        if t % 5 == 4:
            update_level(obs)
        dz -= 0.002
        obs = yield cmd(goal(obs, dz), hand_open, lin=0.004, feedback=True)
    else:
        Oinv = np.linalg.inv(obs.objects[obj])
        return Result(False, 'descend_timeout', dict(tips_before=[(Oinv @ np.r_[t, 1])[:3].round(4).tolist() for t in obs.tips[arm.side]],
                                                     low_above_table=float(low - table_z), dz=dz,
                                                     palm_err_cmd=float(np.linalg.norm(obs.palm[arm.side][:3, 3] - arm.cmd[:3, 3]))))
    Oinv = np.linalg.inv(obs.objects[obj])
    before = [(Oinv @ np.r_[t, 1])[:3].round(4).tolist() for t in obs.tips[arm.side]]
    hold = obs.palm[arm.side].copy()
    hold_cmd = arm.cmd.copy()
    for k in range(close_steps + settle):
        a = min(1.0, (k + 1) / close_steps)
        obs = yield cmd(hold_cmd, (1 - a) * np.asarray(hand_open) + a * np.asarray(hand_close))
    Oinv = np.linalg.inv(obs.objects[obj])
    after = [(Oinv @ np.r_[t, 1])[:3].round(4).tolist() for t in obs.tips[arm.side]]
    f = obs.force[arm.side]
    ok = f >= force_min
    return Result(ok, '' if ok else 'no_contact', dict(force=f, tips_before=before, tips_after=after, palm=hold, stop=why,
                                                       low_above_table=float(low - table_z), level_deg=float(np.degrees(level[0])),
                                                       palm_h=float(hold[2, 3] - table_z), palm_axes_world=np.round(hold[:3, :3], 2).tolist()))


def power_grasp_press(arm, obj, palm_in_obj, hand_pre, hand_close, clear_m=0.06, press_max=0.025, drop_m=0.005,
                      close_steps=20, settle=10, force_min=0.3, timeout=150):
    """Palm-down power grasp: approach above palm_in_obj, descend onto it, keep lowering the palm (world z) until it stops
    descending (fingers/palm on the object or table, max press_max), then close the hand while lowering drop_m more.
    Postcondition: contact force >= force_min."""
    from .manip import approach_pregrasp
    r = yield from approach_pregrasp(arm, obj, palm_in_obj, hand_pre, clear_m, timeout)
    if not r.ok:
        return Result(False, r.cause, r.data)
    obs = yield cmd(arm.cmd, hand_pre)
    g = arm.cmd.copy(); zs = []; pressed = 0.0
    while pressed < press_max:
        zs.append(obs.palm[arm.side][2, 3])
        if len(zs) > 8 and zs[-8] - zs[-1] < 0.002:
            break
        pressed += 0.002; g = g.copy(); g[2, 3] -= 0.002
        obs = yield cmd(g, hand_pre, lin=0.004)
    for k in range(close_steps + settle):
        a = min(1.0, (k + 1) / close_steps)
        gk = g.copy(); gk[2, 3] -= drop_m * a
        obs = yield cmd(gk, (1 - a) * np.asarray(hand_pre) + a * np.asarray(hand_close))
    f = obs.force[arm.side]
    Oinv = np.linalg.inv(obs.objects[obj])
    ok = f >= force_min
    return Result(ok, '' if ok else 'no_contact', dict(force=f, pressed=pressed, tips_after=[(Oinv @ np.r_[t, 1])[:3].round(4).tolist() for t in obs.tips[arm.side]]))


def scoop_roll_grasp(arm, obj, palm_rot_in_obj, tip_target_local, slide_local, hand_open, hand_close, table_z,
                     fingers=(1, 2), tip_h=0.003, hover_m=0.05, close_steps=25, settle=10, raise_m=0.01, force_min=0.3,
                     timeout=200, relax_max=0.75):
    """Palm-down scoop under a low object edge, then roll it into the hand (author-style for flat objects with a raised
    rim, e.g. a spoon bowl). (1) put the mean of the `fingers` tips hover_m above tip_target_local (object frame),
    (2) descend until those tips are tip_h above the table (palm-stall stop), (3) slide the palm by slide_local
    (object-frame vector, wedges the tips under the edge), (4) close the hand while raising the palm raise_m.
    Postcondition: contact force >= force_min. Data: tip heights / tips in the object frame at each stage."""
    def tips_mean(o):
        return o.tips[arm.side][list(fingers)].mean(0)

    relax = [0.0]   # 0 = nominal palm orientation, 1 = measured (reachable) orientation

    def goal(o, dz, extra=np.zeros(3)):
        Ob = o.objects[obj]
        Rg = Ob[:3, :3] @ palm_rot_in_obj
        P = o.palm[arm.side]
        if relax[0] > 0:
            from scipy.spatial.transform import Rotation as R_, Slerp
            Rg = Slerp([0, 1], R_.from_matrix([Rg, P[:3, :3]]))(relax[0]).as_matrix()
        off = P[:3, :3].T @ (tips_mean(o) - P[:3, 3])
        tgt = (Ob @ np.r_[np.asarray(tip_target_local) + extra, 1.0])[:3]
        tgt[2] = table_z + dz
        g = np.eye(4); g[:3, :3] = Rg; g[:3, 3] = tgt - Rg @ off
        return g

    def local(o):
        Oinv = np.linalg.inv(o.objects[obj])
        return [(Oinv @ np.r_[t, 1])[:3].round(4).tolist() for t in o.tips[arm.side]]
    obs = yield cmd(arm.cmd, hand_open)
    good, e = 0, 1.0
    for t in range(timeout):
        g = goal(obs, hover_m)
        Ob = obs.objects[obj]
        m = (np.linalg.inv(Ob) @ np.r_[tips_mean(obs), 1.0])[:3]
        e = float(np.hypot(m[0] - tip_target_local[0], m[2] - tip_target_local[2]))
        good = good + 1 if e < 0.012 else 0
        if t > 10 and good >= 3:
            break
        obs = yield cmd(g, hand_open, feedback=True)
    else:
        if e > 0.03:
            return Result(False, 'hover_timeout', dict(hover_err=e))
    dz, zs, why = hover_m, [], 'timeout'
    for t in range(timeout):
        h = tips_mean(obs)[2] - table_z
        if h <= tip_h:
            why = 'table'
            break
        zs.append(obs.palm[arm.side][2, 3])
        if len(zs) > 10 and zs[-10] - zs[-1] < 0.003:
            if relax[0] >= relax_max:
                why = 'blocked'
                break
            relax[0] = min(relax_max, relax[0] + 0.25)   # stalled: let the palm orientation follow what the arm reaches
            zs = []
        dz = max(dz - 0.002, -0.05)
        obs = yield cmd(goal(obs, dz), hand_open, lin=0.004, feedback='pos')
    h_desc = float(tips_mean(obs)[2] - table_z)
    tips_desc = local(obs)
    perr = float(np.linalg.norm(obs.palm[arm.side][:3, 3] - goal(obs, dz)[:3, 3]))
    if why == 'blocked' and perr > 0.04 and h_desc > 0.02:
        return Result(False, 'unreachable', dict(stop=why, h_desc=h_desc, perr=perr, tips_desc=tips_desc))
    # slide (object frame direction, world-horizontal), palm height kept
    Ob = obs.objects[obj]
    sl = Ob[:3, :3] @ np.asarray(slide_local, float); sl[2] = 0.0
    g0 = arm.cmd.copy()
    n = max(1, int(np.ceil(np.linalg.norm(sl) / 0.003)))
    for k in range(n + 5):
        g = g0.copy(); g[:3, 3] += sl * min(1.0, (k + 1) / n)
        obs = yield cmd(g, hand_open, lin=0.004)
    tips_slide = local(obs)
    g0 = arm.cmd.copy()
    for k in range(close_steps + settle):
        a = min(1.0, (k + 1) / close_steps)
        g = g0.copy(); g[2, 3] += raise_m * a
        obs = yield cmd(g, (1 - a) * np.asarray(hand_open) + a * np.asarray(hand_close))
    f = obs.force[arm.side]
    ok = f >= force_min
    return Result(ok, '' if ok else 'no_contact', dict(force=f, stop=why, h_desc=h_desc, perr=perr, relax=relax[0], tips_desc=tips_desc, tips_slide=tips_slide,
                                                       tips_after=local(obs)))


FLEX = {'mcp': [0, 4, 8, 12, 16], 'pip': [2, 6, 10, 14, 18], 'dip': [3, 7, 11, 15, 19]}   # hand20: per finger (flex, abd, pip, dip)


def claw_pinch(arm, obj, palm_in_obj, hand_base, table_z, center_local, fingers=(1, 2, 3), tip_h=0.004, flex_rate=0.03,
               flex_max=1.6, squeeze=(0.5, 0.5), squeeze_steps=25, center_gain=0.5, force_min=0.3, timeout=150, press_max=0.06):
    """Claw grasp for a flat object when the palm cannot get low: keep the palm at a reachable pose above the object
    (palm_in_obj), bring the finger tips down to the table by flexing the MCP joints (closed loop on measured tip height,
    per finger, thumb included), keep the object centre between the thumb tip and the finger tips (palm translation,
    object frame x), then squeeze by flexing PIP/DIP (fingers) and thumb MCP/IP. Postcondition: contact force."""
    from .manip import approach_pregrasp
    r = yield from approach_pregrasp(arm, obj, palm_in_obj, hand_base, 0.05, timeout)
    if not r.ok:
        return Result(False, 'claw_' + r.cause, r.data)
    q = np.asarray(hand_base, float).copy()
    obs = yield cmd(arm.cmd, q)
    goal = arm.cmd.copy()
    group = [0] + list(fingers)
    zs, lowered = [], 0.0          # lower the palm while every tip is still well above the table and the palm moves
    while lowered < press_max and min(obs.tips[arm.side][f][2] for f in group) - table_z > tip_h + 0.01:
        zs.append(obs.palm[arm.side][2, 3])
        if len(zs) > 8 and zs[-8] - zs[-1] < 0.002:
            break
        lowered += 0.002; goal = goal.copy(); goal[2, 3] -= 0.002
        obs = yield cmd(goal, q.copy(), lin=0.004)
    reached = set()
    for t in range(timeout):
        tips = obs.tips[arm.side]
        for f in group:
            if f in reached:
                continue
            if tips[f][2] - table_z <= tip_h or q[FLEX['mcp'][f]] >= flex_max:
                reached.add(f)
            else:
                q[FLEX['mcp'][f]] += flex_rate
                if f == 0:
                    q[FLEX['pip'][0]] += flex_rate * 0.5
        # centre the object between thumb and fingers (object x), palm height fixed
        Ob = obs.objects[obj]
        Oinv = np.linalg.inv(Ob)
        th = (Oinv @ np.r_[tips[0], 1])[:3]
        fm = (Oinv @ np.r_[tips[list(fingers)].mean(0), 1])[:3]
        mid = 0.5 * (th[0] + fm[0])
        corr = Ob[:3, :3] @ np.array([center_gain * (center_local[0] - mid), 0, 0]); corr[2] = 0
        goal = goal.copy(); goal[:3, 3] += np.clip(corr, -0.003, 0.003)
        if len(reached) == len(group):
            break
        obs = yield cmd(goal, q.copy())
    Oinv = np.linalg.inv(obs.objects[obj])
    before = [(Oinv @ np.r_[t, 1])[:3].round(4).tolist() for t in obs.tips[arm.side]]
    hb = {f: round(float(obs.tips[arm.side][f][2] - table_z), 4) for f in group}
    q0 = q.copy()
    for k in range(squeeze_steps + 10):
        a = min(1.0, (k + 1) / squeeze_steps)
        qk = q0.copy()
        for f in fingers:
            qk[FLEX['pip'][f]] += squeeze[0] * a; qk[FLEX['dip'][f]] += squeeze[1] * a
        qk[FLEX['pip'][0]] += squeeze[0] * a; qk[FLEX['dip'][0]] += squeeze[1] * a
        obs = yield cmd(goal, qk)
    Oinv = np.linalg.inv(obs.objects[obj])
    f = obs.force[arm.side]
    ok = f >= force_min
    return Result(ok, '' if ok else 'no_contact', dict(force=f, tip_h_before=hb, lowered=lowered, tips_before=before, hand=qk.tolist(),
                                                       tips_after=[(Oinv @ np.r_[t, 1])[:3].round(4).tolist() for t in obs.tips[arm.side]]))


def follow_object_path(arm, obj, path_in_obj, hands, approach_clear=0.06, approach_timeout=150, lin=0.02, rot=0.2,
                       force_min=0.3, anchor='live', rise_min=0.02):
    """Grasp by following a demonstrated palm path expressed in the object frame (one pose + hand20 per control step).
    1) approach the first path pose from above (object re-read every step); 2) stream the path, each pose re-anchored to the
    MEASURED object ('live') or to the object pose at the path start ('start'); hand20 streamed with it.
    Fails with 'approach_timeout' or 'no_contact' (object contact force < force_min at the end)."""
    path_in_obj = [np.asarray(T, float) for T in path_in_obj]
    hands = [np.asarray(h, float) for h in hands]

    def above(o):
        g = o.objects[obj] @ path_in_obj[0]
        g = g.copy(); g[2, 3] += approach_clear
        return g
    r = yield from move_palm(arm, above, hands[0], tol_m=0.03, tol_deg=20.0, timeout=approach_timeout, feedback='pos')
    appr = dict(above_ok=r.ok, above_err=r.data.get('err'))
    r = yield from move_palm(arm, lambda o: o.objects[obj] @ path_in_obj[0], hands[0], tol_m=0.015, tol_deg=12.0,
                             timeout=approach_timeout // 2, feedback='pos', lin=0.006)
    appr.update(start_ok=r.ok, start_err=r.data.get('err'))   # continue anyway: the path itself converges (open loop as recorded)
    obs = yield cmd(arm.cmd, hands[0])
    z0 = obs.objects[obj][2, 3]
    S0 = obs.objects[obj].copy()
    for G, h in zip(path_in_obj, hands):
        base = obs.objects[obj] if anchor == 'live' else S0
        obs = yield cmd(base @ G, h, lin, rot)
    f = float(obs.force[arm.side])
    rise = float(obs.objects[obj][2, 3] - z0)
    ok = f >= force_min or rise > rise_min
    return Result(ok, '' if ok else 'no_contact', dict(force=f, rise=rise, hand=hands[-1].tolist(), **appr))


def overhang_fist_grasp(arm, obj, palm_in_obj, hand_pre, hand_close, up_local=(0.0, 1.0, 0.0), clear_m=0.06,
                        press_max=0.01, wrap_max=0.04, close_steps=20, settle=10, force_min=0.3, timeout=150,
                        tol_m=0.03, tol_deg=20.0, touch_force=0.3, need_wrap=True, wrap_ok=False, move_guard=0.0, need_above=False, reach_rot=False):
    """Palm-down fist grasp of a rod that overhangs an edge (nothing below it): approach above palm_in_obj (loose
    tolerance, translation feedback), descend, lower until the palm stalls on the rod (<= press_max), then close the hand
    while lowering the palm further (<= wrap_max) until >= 2 non-thumb fingertips are below the rod (object frame,
    along -up_local) so the fist wraps it. Postcondition: wrapped and contact force >= force_min."""
    from .manip import move_palm
    up = np.asarray(up_local, float)

    def above(o):
        g = o.objects[obj] @ palm_in_obj
        g = g.copy(); g[2, 3] += clear_m
        return g
    r = yield from move_palm(arm, above, hand_pre, tol_m, tol_deg, timeout, feedback='pos')
    appr = dict(above_ok=r.ok, above_err=r.data.get('err'))
    if reach_rot and not r.ok:           # orientation out of reach: keep the target position, take the palm rotation reached
        obs = yield cmd(arm.cmd, hand_pre)
        G = obs.objects[obj] @ palm_in_obj
        G[:3, :3] = obs.palm[arm.side][:3, :3]
        palm_in_obj = np.linalg.inv(obs.objects[obj]) @ G
        r = yield from move_palm(arm, above, hand_pre, tol_m, tol_deg, timeout // 2, feedback='pos')
        appr.update(above_ok=r.ok, above_err=r.data.get('err'), reach_rot=True)
    if need_above and not r.ok:          # the arm cannot reach above the rod: descending from here lands on the rod and flips it
        return Result(False, 'approach_timeout', appr)
    r = yield from move_palm(arm, lambda o: o.objects[obj] @ palm_in_obj, hand_pre, tol_m * 0.6, tol_deg, timeout // 2,
                             feedback='pos', lin=0.004)
    appr.update(at_ok=r.ok, at_err=r.data.get('err'))
    if not r.ok and r.data.get('err', (1, 0))[0] > 0.05:
        return Result(False, 'approach_timeout', appr)
    obs = yield cmd(arm.cmd, hand_pre)
    O0 = obs.objects[obj].copy()

    def moved(o):      # privileged object pose: the rod starts to tip / slide (e.g. levered off the edge)
        if move_guard <= 0:
            return False
        dz = abs(o.objects[obj][2, 3] - O0[2, 3])
        tilt = np.degrees(np.arccos(np.clip(o.objects[obj][:3, 2] @ O0[:3, 2], -1, 1)))
        return dz > move_guard or tilt > 3.0
    g = arm.cmd.copy(); zs = []; pressed = 0.0
    while pressed < press_max and float(obs.force[arm.side]) < touch_force and not moved(obs):   # light touch: never lever the rod
        zs.append(obs.palm[arm.side][2, 3])
        if len(zs) > 8 and zs[-8] - zs[-1] < 0.002:
            break
        pressed += 0.002; g = g.copy(); g[2, 3] -= 0.002
        obs = yield cmd(g, hand_pre, lin=0.004)

    def below(o):
        Oi = np.linalg.inv(o.objects[obj])
        return sum(float((Oi @ np.r_[t, 1])[:3] @ up) < -0.003 for t in o.tips[arm.side][1:])
    wrap = 0.0
    for k in range(close_steps + settle):
        a = min(1.0, (k + 1) / close_steps)
        if below(obs) < 2 and wrap < wrap_max and float(obs.force[arm.side]) < 3.0 and not moved(obs):
            wrap += 0.002
        gk = g.copy(); gk[2, 3] -= wrap
        obs = yield cmd(gk, (1 - a) * np.asarray(hand_pre) + a * np.asarray(hand_close), lin=0.004)
    f = float(obs.force[arm.side]); nb = below(obs)
    ok = (f >= force_min and (nb >= 2 or not need_wrap)) or (wrap_ok and nb >= 2)   # wrap_ok: geometric wrap is enough
    Oinv = np.linalg.inv(obs.objects[obj])
    return Result(ok, '' if ok else ('not_wrapped' if f >= force_min else 'no_contact'),
                  dict(force=f, pressed=pressed, wrap=wrap, below=nb, **appr,
                       tips_after=[(Oinv @ np.r_[t, 1])[:3].round(4).tolist() for t in obs.tips[arm.side]]))


def rod_fist_palm(obs, side, obj, R_ref_world, rod_point_local, rod_axis_local=(0.0, 0.0, 1.0), finger=2, frac=0.45,
                  height=0.035, perp_sign=0):
    """Palm-in-object pose for a palm-down fist around a rod: keep R_ref_world's palm normal, yaw it about world z so
    the measured finger direction (palm -> fingertip `finger`, current hand shape) is perpendicular to the rod axis,
    and place the palm so the point `frac` along the finger is `height` above the rod point. Hand-agnostic: only uses
    measured palm/tip positions."""
    from scipy.spatial.transform import Rotation as Rot
    O = obs.objects[obj]
    P = obs.palm[side]
    d_palm = P[:3, :3].T @ (obs.tips[side][finger] - P[:3, 3])          # palm -> tip in the palm frame
    d = R_ref_world @ d_palm
    a = O[:3, :3] @ np.asarray(rod_axis_local, float); a[2] = 0.0; a /= np.linalg.norm(a)
    dh = d.copy(); dh[2] = 0.0; dh /= np.linalg.norm(dh)
    perp = np.array([-a[1], a[0], 0.0])
    if (perp_sign == 0 and perp @ dh < 0) or (perp_sign != 0 and perp[1] * perp_sign < 0):
        perp = -perp                     # perp_sign: 0 = closest to the current finger direction, +1/-1 = fingers to world +y/-y
    ang = np.arctan2(np.cross(dh, perp)[2], dh @ perp)
    Rw = Rot.from_rotvec([0.0, 0.0, ang]).as_matrix() @ R_ref_world
    rp = (O @ np.r_[np.asarray(rod_point_local, float), 1.0])[:3]
    g = np.eye(4); g[:3, :3] = Rw
    g[:3, 3] = rp + np.array([0.0, 0.0, height]) - frac * (Rw @ d_palm)
    return np.linalg.inv(O) @ g
