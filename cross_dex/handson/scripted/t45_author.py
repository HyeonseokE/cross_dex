"""Object-relative keyframes + layouts of the released PhysX/Wuji1 t45_stir_pot demos (b320_dutch_oven_stabilized_stirring).

Per episode (rigid bodies: 0 dutch_oven, 1 lid, 2 spoon; tcp sides: 0 right, 1 left; tcp = palm link):
  layout        construction/reset seeds, t0 pot / spoon / lid poses
  right grasp   lift frame = first frame the spoon rises 1 cm; grasp frame = first frame of the palm-in-spoon run
                (<=1.5 cm / 12 deg from its value at lift) that ends at the lift; pre-grasp = grasp - 15 frames
  stir          stir frames = frames where the official predicate (spoon head = spoon * (0,0,-0.10), 2.5..12 cm radius,
                |dz| <= 16 cm, <=35 deg/frame) accumulates angle; median head radius/height, angular speed, direction,
                spoon-in-pot and palm-in-pot poses, palm circle radius, palm-in-spoon while stirring
  left hold     hold frame = first frame after which palm-in-pot stays within 1.5 cm / 10 deg of the final value
Joints are reordered to EEF52 hand20 order (thumb..pinky x joint1..4). Aggregates: median position, chordal mean rotation.
Usage: python t45_author.py <physx_wuji1_states dir> <out.json> [eef52 dir]
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'handson' / 'scripts' / 'physx_wuji1'))
from states import read_episode, read_render_inputs  # noqa: E402

SOURCE = 'b320_dutch_oven_stabilized_stirring'
HEAD_LOCAL = np.array([0.0, 0.0, -0.10])


def T(p):
    m = np.eye(4)
    m[:3, :3] = R.from_quat(np.asarray(p)[[4, 5, 6, 3]]).as_matrix()
    m[:3, 3] = p[:3]
    return m


def rel(a, b):
    return np.linalg.inv(a) @ b


def rdeg(a, b):
    return float(np.degrees(np.linalg.norm(R.from_matrix(a[:3, :3].T @ b[:3, :3]).as_rotvec())))


def agg(mats):
    mats = [np.asarray(m) for m in mats]
    pos = np.median(np.stack([m[:3, 3] for m in mats]), 0)
    rot = R.from_matrix(np.stack([m[:3, :3] for m in mats])).mean()
    ang = np.degrees([np.linalg.norm((rot.inv() * R.from_matrix(m[:3, :3])).as_rotvec()) for m in mats])
    out = np.eye(4); out[:3, :3] = rot.as_matrix(); out[:3, 3] = pos
    return out, dict(pos_std=np.std(np.stack([m[:3, 3] for m in mats]), 0).tolist(),
                     rot_dev_deg_median=float(np.median(ang)), rot_dev_deg_p90=float(np.percentile(ang, 90)))


def hand20(q27):
    return q27[..., 7:].reshape(q27.shape[:-1] + (4, 5)).swapaxes(-1, -2).reshape(q27.shape[:-1] + (20,))


def stable_start(mats, ref, end, pos_tol, rot_tol):
    """First frame f <= end such that mats[f..end] all lie within tol of ref."""
    f = end
    while f > 0:
        m = mats[f - 1]
        if np.linalg.norm(m[:3, 3] - ref[:3, 3]) > pos_tol or rdeg(m, ref) > rot_tol:
            break
        f -= 1
    return f


def episode(root, name, eef_dir=None):
    meta, st = read_episode(root, name)
    src = read_render_inputs(root, meta)
    rb, tcp = st['physx_task_rigid_body_state'], st['physx_tcp_state']
    q = st['physx_robot_joint_position']
    n = len(rb)
    P = [T(rb[i, 0, :7]) for i in range(n)]
    S = [T(rb[i, 2, :7]) for i in range(n)]
    RP = [T(tcp[i, 0, :7]) for i in range(n)]
    LP = [T(tcp[i, 1, :7]) for i in range(n)]
    qR, qL = hand20(q[:, 0]), hand20(q[:, 1])
    r_in_s = [rel(S[i], RP[i]) for i in range(n)]
    l_in_p = [rel(P[i], LP[i]) for i in range(n)]
    z0 = S[0][2, 3]
    lifted = np.where(np.array([s[2, 3] for s in S]) > z0 + 0.01)[0]
    lift = int(lifted[0]) if len(lifted) else n - 1
    g_r = stable_start(r_in_s, r_in_s[lift], lift, 0.015, 12.0)
    pre_r = max(g_r - 15, 0)
    # official stirring accumulation (geometry only)
    acc, prev, sectors, stir, rows = 0.0, None, set(), [], []
    for i in range(n):
        head = (S[i] @ np.r_[HEAD_LOCAL, 1])[:3]
        d = head - P[i][:3, 3]
        r = float(np.linalg.norm(d[:2])); a = float(np.arctan2(d[1], d[0]))
        if 0.025 <= r <= 0.12 and abs(d[2]) <= 0.16:
            if prev is not None:
                da = (a - prev + np.pi) % (2 * np.pi) - np.pi
                if abs(da) <= np.radians(35):
                    acc += da
                    stir.append(i); rows.append((r, d[2], da))
            prev = a
            sectors.add(int(((a + np.pi) / (2 * np.pi)) * 6) % 6)
    rows = np.array(rows) if rows else np.zeros((0, 3))
    final_l = l_in_p[-1]
    g_l = stable_start(l_in_p, final_l, n - 1, 0.015, 10.0)
    pre_l = max(g_l - 15, 0)
    s_in_p = [rel(P[i], S[i]) for i in stir]
    rp_in_p = [rel(P[i], RP[i]) for i in stir]
    rp_xy = np.array([m[:3, 3] for m in rp_in_p]) if stir else np.zeros((0, 3))
    tilt = [float(np.degrees(np.arccos(np.clip(S[i][2, 2], -1, 1)))) for i in stir]
    first_stir = stir[0] if stir else n - 1
    out = dict(
        episode=name, frames=n, construction_seed=src['construction_seed'], reset_seed=src['episode_reset_seed'],
        pot0=rb[0, 0, :7].tolist(), spoon0=rb[0, 2, :7].tolist(), lid0=rb[0, 1, :7].tolist(),
        pot_drift_end_m=float(np.linalg.norm(rb[-1, 0, :3] - rb[0, 0, :3])),
        lift_frame=lift, grasp_r_frame=g_r, hold_l_frame=g_l, first_stir_frame=int(first_stir),
        stir_frames=len(stir), acc_deg=float(np.degrees(acc)), sectors=len(sectors),
        stir_dir=float(np.sign(acc)), stir_speed_deg_per_frame=float(np.degrees(np.median(np.abs(rows[:, 2])))) if len(rows) else None,
        head_radius_med=float(np.median(rows[:, 0])) if len(rows) else None,
        head_dz_med=float(np.median(rows[:, 1])) if len(rows) else None,
        spoon_tilt_stir_med=float(np.median(tilt)) if tilt else None,
        palm_r_in_spoon_grasp=r_in_s[min(g_r + 3, n - 1)].tolist(), palm_r_in_spoon_pre=r_in_s[pre_r].tolist(),
        palm_r_in_spoon_stir=(agg([r_in_s[i] for i in stir])[0].tolist() if stir else None),
        spoon_in_pot_stir=(agg(s_in_p)[0].tolist() if stir else None),
        palm_r_in_pot_stir=(agg(rp_in_p)[0].tolist() if stir else None),
        palm_r_stir_circle_radius=float(np.median(np.linalg.norm(rp_xy[:, :3] - rp_xy[:, :3].mean(0), axis=1))) if len(rp_xy) else None,
        palm_r_in_pot_lift=rel(P[lift], RP[lift]).tolist(),
        spoon_in_pot_first_stir=rel(P[first_stir], S[first_stir]).tolist(),
        palm_l_in_pot_hold=l_in_p[min(g_l + 3, n - 1)].tolist(), palm_l_in_pot_pre=l_in_p[pre_l].tolist(),
        palm_l_in_pot_final=final_l.tolist(),
        qR_pre=qR[pre_r].tolist(), qR_grasp=qR[min(g_r + 3, n - 1)].tolist(),
        qR_stir=(np.median(qR[stir], 0).tolist() if stir else None),
        qL_pre=qL[pre_l].tolist(), qL_hold=qL[min(g_l + 3, n - 1)].tolist(), qL_stir=(np.median(qL[stir], 0).tolist() if stir else None),
    )
    if eef_dir is not None and (Path(eef_dir) / f'{name}.npz').exists():
        e = np.load(Path(eef_dir) / f'{name}.npz')
        act, sta = e['actions'], e['states']
        # commanded minus measured hand joints (grip squeeze) at hold/grasp/stir
        out['squeeze_R_stir'] = (np.median(act[stir, 6:26] - sta[stir, 6:26], 0).tolist() if stir else None)
        out['squeeze_L_stir'] = (np.median(act[stir, 32:52] - sta[stir, 32:52], 0).tolist() if stir else None)
        out['eef_state_vs_tcp_err_m'] = float(np.max(np.abs(sta[:, :3] - tcp[:, 0, :3])))
    return out


def main():
    root, outp = Path(sys.argv[1]), Path(sys.argv[2])
    eef_dir = sys.argv[3] if len(sys.argv) > 3 else None
    eps = []
    for z in sorted(root.glob('states-*.zip')):
        for name in sorted(n[:-5] for n in zipfile.ZipFile(z).namelist() if n.endswith('.json') and n.startswith('e')):
            meta = json.loads(zipfile.ZipFile(z).read(name + '.json'))
            if meta['source_task'] != SOURCE:
                continue
            eps.append(episode(root, name, eef_dir))
    ok = [e for e in eps if e['stir_frames'] > 0]
    agg_out = {}
    for key in ('palm_r_in_spoon_grasp', 'palm_r_in_spoon_pre', 'palm_r_in_spoon_stir', 'spoon_in_pot_stir',
                'palm_r_in_pot_stir', 'palm_r_in_pot_lift', 'spoon_in_pot_first_stir',
                'palm_l_in_pot_hold', 'palm_l_in_pot_pre', 'palm_l_in_pot_final'):
        m, s = agg([e[key] for e in ok if e.get(key) is not None])
        agg_out[key] = dict(T=m.tolist(), pos=m[:3, 3].tolist(), rotvec=R.from_matrix(m[:3, :3]).as_rotvec().tolist(), **s)
    for key in ('qR_pre', 'qR_grasp', 'qR_stir', 'qL_pre', 'qL_hold', 'qL_stir', 'squeeze_R_stir', 'squeeze_L_stir'):
        a = np.stack([e[key] for e in ok if e.get(key) is not None]) if any(e.get(key) is not None for e in ok) else None
        if a is not None:
            agg_out[key] = dict(median=np.median(a, 0).tolist(), std=a.std(0).tolist(), n=len(a))
    for key in ('frames', 'lift_frame', 'grasp_r_frame', 'hold_l_frame', 'first_stir_frame', 'stir_frames', 'acc_deg',
                'sectors', 'stir_dir', 'stir_speed_deg_per_frame', 'head_radius_med', 'head_dz_med', 'spoon_tilt_stir_med',
                'palm_r_stir_circle_radius', 'pot_drift_end_m'):
        a = np.array([e[key] for e in ok if e.get(key) is not None], float)
        agg_out[key] = dict(median=float(np.median(a)), p10=float(np.percentile(a, 10)), p90=float(np.percentile(a, 90)),
                            mean=float(a.mean()))
    agg_out['left_before_right_grasp_frac'] = float(np.mean([e['hold_l_frame'] < e['grasp_r_frame'] for e in ok]))
    outp.write_text(json.dumps(dict(n=len(eps), n_with_stir=len(ok), aggregate=agg_out, episodes=eps), indent=1))
    show = {k: (v.get('pos'), v.get('rotvec'), v.get('pos_std'), v.get('rot_dev_deg_median')) if 'pos' in v else
            (v.get('median'), v.get('p10'), v.get('p90')) for k, v in agg_out.items() if isinstance(v, dict) and not k.startswith('q') and not k.startswith('squeeze')}
    print(json.dumps(show, indent=0, default=lambda x: round(x, 4) if isinstance(x, float) else x))


if __name__ == '__main__':
    main()
