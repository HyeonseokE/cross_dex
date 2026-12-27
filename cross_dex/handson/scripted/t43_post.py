"""t43 post-lift stages shared by every hand and grasp variant (t43_aspire, t43_skill): carry the held scissors to the
author's first-cut pose, thread the fingers to the deep pinch shape, cut by a narrow, slow open/close blend.
Generator protocol of cross_dex.handson.skills (yields cmd dicts, receives Obs with objects['F'], palm, h, cuts)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # cross_dex (repository root)
from cross_dex.handson.skills import manip as S  # noqa: E402
from cross_dex.handson.skills import articulated as A  # noqa: E402

POST_DEFAULT = dict(fcut_file=None, servo_file=None, raise_frac=1.0, raise_yaw_max=None, raise_settle=0, raise_acc=0, raise_peak=1.9, raise_lin=0.006, raise_rot_deg=4.0, raise_stall=15, raise_tol=0.012,
                    # paired demo (t43_pair.py): scissors way-points and cut pose of this layout's author demo instead of the
                    # aggregate raise pose; pair_file with {ep}
                    pair_file=None, pair_goal=None, pair_pos_frac=1.0, pair_rot_frac=0.0, pair_slow=1.0, pair_v=0.010, pair_w=0.07, pair_follow=0.2, pair_min_z=0.05,
                    raise_timeout=200, sink_steps=40, servo_rate=0.01, servo_s_min=-0.5, servo_s_max=1.0,
                    servo_thumb=0.0, servo_hold=4, open_thr=0.525, close_thr=0.18, cut_timeout=600, drop_m=0.015,
                    servo_boost=0.0, servo_cap=1.6, servo_brake=0.0, servo_s0=0.0, servo_dead_rate=None, servo_dead_band=0.03, post_hold=30,
                    # cut_mode 'ff': feedforward cut (articulated.ff_cycle) at the author's speed
                    cut_mode='servo', chain_file=None, ff_shapes='file', ff_ramp_open=4, ff_ramp_close=4, ff_s_open=1.0,
                    ff_s_close=0.0, ff_gain=0.1, ff_extra=0.6, ff_hold=1, ff_dwell_open=0, ff_dwell_close=0, ff_boost=0.0, ff_stall=0, ff_live=True, ff_sink=0, ff_seat=0, ff_seat_hold=0,
                    ff_tips=None, ff_base='pinch', ff_wq=0.004, ff_qlim=None, ff_ref=None, ff_wref=None,
                    # ff_contact: a half cycle counts only while both handles are pressed (task contact flags, privileged)
                    ff_contact=False)


def free_finger_filter(cfg):
    """Fingers that do not hold the scissors (ring, little) follow the author's hand instead of staying curled: their
    command is the author's median pose for the measured hinge angle (open ... closed, retargeted to this hand, from
    rt_ref right_q2), rate limited from the program's own command. cfg: open / closed = 8 joint values (ring 4, little 4,
    control order), h_open / h_closed = hinge angles of the two poses, rate = rad per step, index = action columns
    (EEF52 right hand ring + little = 18..25). Returns f(action, hinge) -> action, or None without cfg."""
    if not cfg:
        return None
    op, cl = np.asarray(cfg.get('open', []), float), np.asarray(cfg.get('closed', []), float)
    idx = list(cfg.get('index', range(18, 26)))     # [] = approach pose only
    h_open, h_closed, rate = cfg.get('h_open', 0.5), cfg.get('h_closed', 0.2), cfg.get('rate', 0.08)
    st = {}

    pre = np.asarray(cfg['pre'], float) if cfg.get('pre') is not None else None
    d_in, d_out = cfg.get('d_in', 0.18), cfg.get('d_out', 0.23)

    def f(a, hinge, F_pos=None):
        a = g(a, hinge, F_pos)
        if cfg.get('side_max') is not None:
            want = max(0.0, float(a[19]) - float(a[15]) - cfg['side_max'])
            st['side'] = st.get('side', 0.0) + float(np.clip(want - st.get('side', 0.0), -rate, rate))
            a[19] -= st['side']; a[23] -= cfg.get('side_little', 0.5) * st['side']
        return a

    def g(a, hinge, F_pos=None):
        a = np.array(a, copy=True)
        for col, (lo_, hi_) in (cfg.get('clip') or {}).items():     # joint command limits, e.g. no sideways splay of the middle finger
            a[int(col)] = min(max(float(a[int(col)]), lo_), hi_)
        if pre is not None and F_pos is not None and not st.get('released'):
            # open-hand approach (author: all five fingers extended until the hand is at the scissors): the author's
            # approach pose far away, blended into the program's own shape over the last d_out - d_in metres of the
            # commanded palm-to-scissors distance; switched off for good once the hand has arrived
            d = float(np.linalg.norm(np.asarray(a[:3], float) - np.asarray(F_pos, float)))
            w = 0.0 if st.get('arrived') else float(np.clip((d - d_in) / (d_out - d_in), 0.0, 1.0))
            if w <= 0.0 or float(hinge) < cfg.get('h_arrive', 0.62):     # at the scissors, or already moving them
                st['arrived'], w = True, 0.0
            prog = a[6:26].astype(float)
            if cfg.get('direct') and idx:     # free fingers go from the approach pose straight to their hinge pose
                s_ = float(np.clip((h_open - float(hinge)) / (h_open - h_closed), 0.0, 1.0))      # (never the program's shape)
                prog[np.asarray(idx) - 6] = op + s_ * (cl - op)
            goal = w * pre + (1.0 - w) * prog
            prevh = st.get('h', goal)
            st['h'] = prevh + np.clip(goal - prevh, -rate, rate)
            if st.get('arrived') and np.abs(goal - st['h']).max() < 1e-9:
                st['released'] = True       # the program's own shape is reached: hand over without a jump
                if cfg.get('direct') and idx:
                    st['q'] = st['h'][np.asarray(idx) - 6].copy()
            a[6:26] = st['h']
            if not st.get('released'):
                return a
        if not idx:
            return a
        s = float(np.clip((h_open - float(hinge)) / (h_open - h_closed), 0.0, 1.0))
        goal = op + s * (cl - op)
        prev = st.get('q', a[idx].astype(float))
        st['q'] = prev + np.clip(goal - prev, -rate, rate)
        a[idx] = st['q']
        return a
    return f


def author_cut_pose(F0, fcut_T, frac=1.0):
    """Author scissors pose at the first cut (stored in the initial yaw-aligned frame) placed at our initial pose."""
    Y = np.eye(4); Y[:3, :3] = R.from_euler('z', math.atan2(F0[1, 0], F0[0, 0])).as_matrix(); Y[:3, 3] = F0[:3, 3]
    Ft = Y @ np.asarray(fcut_T, float)
    Ft[:3, 3] = Y[:3, 3] + frac * (Ft[:3, 3] - Y[:3, 3])
    return Ft


def raise_servo(arm, p, F0, hand, z0, enter=lambda n: None, note=lambda m: None, G_rel=None, F_start=None):
    q = dict(POST_DEFAULT); q.update({k: v for k, v in p.items() if k in POST_DEFAULT})
    enter('raise')
    obs = yield S.cmd(arm.cmd, hand)
    if G_rel is None:   # palm in the scissors frame as measured now (else: as commanded at the grasp)
        G_rel = np.linalg.inv(obs.objects['F']) @ obs.palm[arm.side]
    if q['pair_file']:
        D = json.loads(Path(q['pair_file'].format(ep=p.get('_ep'))).read_text())
        Y = np.eye(4); Y[:3, :3] = R.from_euler('z', math.atan2(F0[1, 0], F0[0, 0])).as_matrix(); Y[:3, 3] = F0[:3, 3]
        way = [Y @ np.asarray(x, float) for x in D['via'] + [D['goal']]]
        way[-1][2, 3] = max(way[-1][2, 3], z0 + q['pair_min_z'])     # clear of the table while cutting (some authors cut 2-4 cm up)
        P0 = [np.asarray(obs.objects['F'], float)] + way
        lin = sum(np.linalg.norm(b_[:3, 3] - a_[:3, 3]) for a_, b_ in zip(P0[:-1], P0[1:]))
        ang = sum(R.from_matrix(a_[:3, :3].T @ b_[:3, :3]).magnitude() for a_, b_ in zip(P0[:-1], P0[1:]))
        n = int(max(8, q['pair_slow'] * (D['t']['cut'] - D['t']['lift']), lin / q['pair_v'], ang / q['pair_w']))
        r = yield from A.carry_path(arm, lambda o: o.objects['F'], way, G_rel, hand, n, q['pair_follow'], start_T=F_start)
        note(f'pair carry steps={n} (author {D["t"]["cut"] - D["t"]["lift"]})')
        enter('cut')
        return (yield from cut_stage(arm, p, r.data['hold'], hand, z0, note))
    Ft = author_cut_pose(F0, json.loads(Path(q['fcut_file']).read_text())['T'], q['raise_frac'])
    if q['pair_goal']:
        # cut pose of this layout's author demo (t43_pair.py 'goal', stored in the initial yaw-aligned frame): its position,
        # and its orientation blended with the aggregate cut orientation (pair_rot_frac 0 = aggregate, 1 = author). The
        # full author pose with the author's timing (pair_file) drops the scissors on most layouts.
        from scipy.spatial.transform import Slerp
        D = json.loads(Path(q['pair_goal'].format(ep=p.get('_ep'))).read_text())
        Y = np.eye(4); Y[:3, :3] = R.from_euler('z', math.atan2(F0[1, 0], F0[0, 0])).as_matrix(); Y[:3, 3] = F0[:3, 3]
        Gp = Y @ np.asarray(D['goal'], float)
        Ft[:3, 3] = Ft[:3, 3] + q['pair_pos_frac'] * (Gp[:3, 3] - Ft[:3, 3])
        Ft[2, 3] = max(Ft[2, 3], z0 + q['pair_min_z'])
        if q['pair_rot_frac'] > 0:
            Ft[:3, :3] = Slerp([0, 1], R.from_matrix([Ft[:3, :3], Gp[:3, :3]]))(q['pair_rot_frac']).as_matrix()
    if q['raise_yaw_max'] is not None:      # the cut orientation turns with the start yaw of the scissors; from about 20 deg on the arm
        y0 = math.degrees(math.atan2(F0[1, 0], F0[0, 0]))      # cannot turn the palm that far (it stops 20-47 deg short): use the
        Ft[:3, :3] = R.from_euler('z', min(0.0, q['raise_yaw_max'] - y0), degrees=True).as_matrix() @ Ft[:3, :3]      # orientation of a smaller yaw
        note(f'cut yaw {y0:.0f} -> {min(y0, q["raise_yaw_max"]):.0f} deg')
    r = yield from A.carry_to(arm, lambda o: o.objects['F'], Ft, G_rel, hand, q['raise_lin'], q['raise_rot_deg'], q['raise_tol'],
                              stall_steps=q['raise_stall'], timeout=q['raise_timeout'], start_T=F_start, acc_steps=q['raise_acc'], peak=q['raise_peak'])
    hold, ks = r.data['hold'], 0
    if q['raise_settle']:      # after a fast carry the palm still moves when the command has arrived; opening the scissors now drops them
        P = None
        for ks in range(int(q['raise_settle'])):
            obs = yield S.cmd(hold, hand)
            Q = obs.palm[arm.side].copy()
            if P is not None and np.linalg.norm(Q[:3, 3] - P[:3, 3]) < 0.0015 and R.from_matrix(P[:3, :3].T @ Q[:3, :3]).magnitude() < 0.012:
                break
            P = Q
        note(f'settle steps={ks + 1}')
    note(f'raise {r.ok} {r.cause} steps={r.data.get("steps")}')
    enter('cut')
    return (yield from cut_stage(arm, p, hold, hand, z0, note))


# author finger commands while cutting (demos e012201 / 202 / 204, LeRobot hand commands through the Wuji1 FK, medians of the
# extreme of every half cycle, m): thumb in the fixed frame F, index and middle in the moving-half frame
AUTHOR_TIPS = dict(open=dict(thumb=[-0.042, -0.045, -0.025], index=[0.070, -0.045, -0.015], middle=[0.080, -0.075, 0.015]),
                   close=dict(thumb=[0.010, -0.040, -0.025], index=[0.002, -0.075, -0.020], middle=[0.015, -0.100, -0.005]))
HINGE_P = np.array([-0.0038435, 0.004882, -0.00021])


def tip_shapes(chain, G, q_base, tips, h_open=0.9, h_close=0.0, w_q=0.004, qlim=None, ref=None, w_ref=None):
    """Open / closed hand shapes whose fingertips reach object-frame targets for the palm pose G (palm in F)."""
    Gi = np.linalg.inv(G)
    out = []
    for st, h in (('open', h_open), ('close', h_close)):
        T = {}
        for i, f in enumerate(('thumb', 'index', 'middle')):
            t = tips[st].get(f)
            if t is None:
                continue
            x = np.asarray(t, float)
            if f != 'thumb':
                x = R.from_rotvec([0, 0, h]).as_matrix() @ (x - HINGE_P) + HINGE_P
            T[i] = Gi[:3, :3] @ x + Gi[:3, 3]
        out.append(chain.solve(T, q_base, w_q, qlim=qlim, q_ref=(ref or {}).get(st), w_ref=w_ref))
    return out


def cut_stage(arm, p, hold, hand, z0, note=lambda m: None, chain=None):
    """Three cuts with the palm held at `hold`, starting from the hand shape `hand`."""
    q = dict(POST_DEFAULT); q.update({k: v for k, v in p.items() if k in POST_DEFAULT})
    if q['cut_mode'] == 'ff':
        return (yield from ff_stage(arm, p, q, hold, hand, z0, note))
    sv = json.loads(Path(q['servo_file'].format(hand=p['hand'], ep=p.get('_ep'))).read_text())   # {ep}: per-episode deep shape
    close, opn = np.asarray(sv['q_pinch'], float), np.asarray(sv['q_open'], float)
    for k in range(q['sink_steps']):      # fingers to the deep pinch shape (threads them further through the rings)
        w = (k + 1) / q['sink_steps']
        obs = yield S.cmd(hold, (1 - w) * np.asarray(hand, float) + w * close)
    mask = np.ones(20); mask[:4] = q['servo_thumb']
    r = yield from A.servo_cycle(arm, lambda o: hold, close, opn, lambda o: o.h, q['open_thr'], q['close_thr'],
                                 lambda o: o.cuts, 3, rate=q['servo_rate'], s_min=q['servo_s_min'],
                                 s_max=q['servo_s_max'], mask=mask, hold=q['servo_hold'], timeout=q['cut_timeout'],
                                 guard_fn=lambda o: 'dropped' if o.objects['F'][2, 3] - z0 < q['drop_m'] else '',
                                 stall_boost=q['servo_boost'], s_max_cap=q['servo_cap'], brake_lead=q['servo_brake'], s0=q['servo_s0'],
                                 dead_rate=q['servo_dead_rate'], dead_band=q['servo_dead_band'])
    note(f'cut {r.ok} {r.cause} half={r.data.get("half")}')
    if r.ok:     # the count can reach 3 on a step where a handle contact flickers: keep the closed hold so the task
        for _ in range(q['post_hold']):     # predicate (lifted + both handle contacts + 3 cuts) can register
            obs = yield S.cmd(hold, arm.hand)
    return r


def ff_stage(arm, p, q, hold, hand, z0, note):
    from cross_dex.handson.skills.hand_ik import HandChain
    sv = json.loads(Path(q['servo_file'].format(hand=p['hand'], ep=p.get('_ep'))).read_text())
    close, opn = np.asarray(sv['q_pinch'], float), np.asarray(sv['q_open'], float)
    hand = np.asarray(hand, float)
    chain = HandChain(q['chain_file'].format(hand=p['hand'])) if q['ff_shapes'] == 'tips' else None
    tips = q['ff_tips'] or AUTHOR_TIPS
    cache = {}

    def shapes(obs):
        if chain is None:
            return opn, close
        if q['ff_live'] or not cache:
            G = np.linalg.inv(obs.objects['F']) @ obs.palm[arm.side]
            cache['s'] = tip_shapes(chain, G, close if q['ff_base'] == 'pinch' else hand, tips, w_q=q['ff_wq'],
                                    qlim=q['ff_qlim'], ref=q['ff_ref'], w_ref=q['ff_wref'])
        return cache['s']
    for k in range(q['ff_sink']):
        w = (k + 1) / q['ff_sink']
        yield S.cmd(hold, (1 - w) * hand + w * close)
    if q['ff_seat'] > 0:      # one closing stroke first (threads thumb / index to the author's depth), then shapes re-read
        obs = yield S.cmd(hold, arm.hand)
        h0, sc = np.asarray(arm.hand, float).copy(), shapes(obs)[1]
        for k in range(q['ff_seat'] + q['ff_seat_hold']):
            obs = yield S.cmd(hold, h0 + min(1.0, (k + 1) / q['ff_seat']) * (sc - h0))
        cache.clear()
    r = yield from A.ff_cycle(arm, lambda o: hold, shapes, lambda o: o.h, q['open_thr'], q['close_thr'], lambda o: o.cuts, 3,
                              ramp_open=q['ff_ramp_open'], ramp_close=q['ff_ramp_close'], s_open=q['ff_s_open'],
                              s_close=q['ff_s_close'], gain=q['ff_gain'], extra_max=q['ff_extra'], hold=q['ff_hold'],
                              dwell_open=q['ff_dwell_open'], dwell_close=q['ff_dwell_close'], stall=q['ff_stall'], boost=q['ff_boost'], timeout=q['cut_timeout'],
                              guard_fn=lambda o: 'dropped' if o.objects['F'][2, 3] - z0 < q['drop_m'] else '',
                              contact_fn=(lambda o: bool(o.m.get('fixed_handle_contact')) and bool(o.m.get('moving_handle_contact')))
                              if q['ff_contact'] else None)
    note(f'cut {r.ok} {r.cause} half={r.data.get("half")}')
    if r.ok:
        for _ in range(q['post_hold']):
            yield S.cmd(hold, arm.hand)
    return r
