"""Author (released PhysX/Wuji1) t50_water_plant demos: layouts, seeds and object-relative keyframes for imitation.

Per c04_water_plant episode (pre-action states, 30 Hz):
  press      = first frame with trigger (joint_0) >= 0.30 rad (the env's pull threshold)
  grasp      = first frame after which the palm pose in the bottle frame stays within 1.5 cm / 10 deg of its
               value at `press` (the hand no longer moves relative to the bottle)
  lift_start = first frame with bottle z > t0 + 1 cm
  aim        = last frame before the final trigger rise with trigger <= 0.05 (the bottle is aimed, finger not pressing)
Writes per-episode values plus robust aggregates (median position, chordal-mean rotation, median joints), and the
t0 layout (spray/plant pose, construction/reset seeds) for every episode.
Usage: python t50_author.py <physx_wuji1_states dir> <out.json> [--layouts layouts.json]
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'handson' / 'scripts' / 'physx_wuji1'))
from states import read_episode, read_render_inputs  # noqa: E402

SOURCE = 'c04_water_plant'
PULL, RELEASE = 0.30, 0.25
NOZZLE_LOCAL = np.array([0.0, 0.076, 0.072])
PLANT_TARGET_OFFSET = np.array([0.0, 0.0, 0.08])


def T(p):
    m = np.eye(4)
    m[:3, :3] = R.from_quat(np.asarray(p)[[4, 5, 6, 3]]).as_matrix()
    m[:3, 3] = p[:3]
    return m


def rel(a, b):
    return np.linalg.inv(a) @ b


def pose6(m):
    return np.r_[m[:3, 3], R.from_matrix(m[:3, :3]).as_rotvec()]


def agg(mats):
    pos = np.median(np.stack([m[:3, 3] for m in mats]), 0)
    rot = R.from_matrix(np.stack([m[:3, :3] for m in mats])).mean()
    ang = np.degrees([np.linalg.norm((rot.inv() * R.from_matrix(m[:3, :3])).as_rotvec()) for m in mats])
    spread = np.std(np.stack([m[:3, 3] for m in mats]), 0)
    out = np.eye(4); out[:3, :3] = rot.as_matrix(); out[:3, 3] = pos
    return out, dict(pos_std=spread.tolist(), rot_dev_deg_median=float(np.median(ang)), rot_dev_deg_p90=float(np.percentile(ang, 90)))


def yaw_frame(origin, fwd):
    """Gravity-aligned frame at `origin` with +y along the horizontal part of `fwd`."""
    f = np.asarray(fwd, float).copy(); f[2] = 0; f /= max(np.linalg.norm(f), 1e-9)
    m = np.eye(4); m[:3, 1] = f; m[:3, 2] = [0, 0, 1]; m[:3, 0] = np.cross(f, [0, 0, 1]); m[:3, 3] = origin
    return m


def episode_rows(root, names):
    for name in names:
        meta, st = read_episode(root, name)
        if meta['source_task'] != SOURCE:
            continue
        yield name, meta, st, read_render_inputs(root, meta)


def analyse(name, meta, st, src):
    bodies = meta['rigid_body_names']
    ip = next(i for i, n in enumerate(bodies) if n.endswith('plant/plant'))
    ia = next(i for i, n in enumerate(meta['articulation_names']) if n.endswith('link_2/link_2'))
    sp = st['physx_task_articulation_root_state'][:, ia, :7]   # spray bottle body (articulation root)
    pl = st['physx_task_rigid_body_state'][:, ip, :7]
    tr = st['physx_task_articulation_dof_position'][:, 0, 0]
    palm = st['physx_tcp_state'][:, 0, :7]
    q = st['physx_robot_joint_position'][:, 0, 7:]
    qg = q.reshape(-1, 4, 5).transpose(0, 2, 1).reshape(-1, 20)   # interleaved -> EEF52 hand20 order
    n = len(sp)
    S = [T(sp[i]) for i in range(n)]
    pressed = np.where(tr >= PULL)[0]
    press = int(pressed[0]) if len(pressed) else n - 1
    psm = [rel(S[i], T(palm[i])) for i in range(n)]
    ref = psm[press]
    ok = np.array([np.linalg.norm(m[:3, 3] - ref[:3, 3]) < 0.015 and
                   np.degrees(np.linalg.norm(R.from_matrix(ref[:3, :3].T @ m[:3, :3]).as_rotvec())) < 10 for m in psm[:press + 1]])
    bad = np.where(~ok)[0]
    g = int(bad[-1] + 1) if len(bad) else 0
    lifted = np.where(sp[:, 2] > sp[0, 2] + 0.01)[0]
    lift = int(lifted[0]) if len(lifted) else n - 1
    low = np.where(tr[:press + 1] <= 0.05)[0]
    aim = int(low[-1]) if len(low) else press
    fwd = lambda i: S[i][:3, 2]
    nozzle = lambda i: (S[i] @ np.r_[NOZZLE_LOCAL, 1])[:3]
    P0 = T(pl[0])
    # bottle pose at press in a frame at the plant whose +y points from the plant to the bottle's t0 position
    plant_frame = yaw_frame(pl[press, :3], sp[0, :3] - pl[0, :3])
    tgt = pl[press, :3] + PLANT_TARGET_OFFSET
    dvec = tgt - nozzle(press)
    yaw0 = float(np.degrees(np.arctan2(S[0][1, 2], S[0][0, 2])))   # heading of the spray axis (+z_local)
    # palm pose at t0 in bottle-yaw frame (approach direction reference)
    return dict(
        episode=name, frames=n, construction_seed=src['construction_seed'], reset_seed=src['episode_reset_seed'],
        spray0=sp[0].tolist(), plant0=pl[0].tolist(), spray_yaw0_deg=yaw0,
        spray0_full=st['physx_task_articulation_root_state'][0, ia].tolist(), trigger0=float(tr[0]),
        table0=st['physx_task_rigid_body_state'][0, next(i for i, n in enumerate(bodies) if n.endswith('table/table'))].tolist(),
        plant0_full=st['physx_task_rigid_body_state'][0, ip].tolist(),
        spray_fwd0=fwd(0).tolist(), palm0=palm[0].tolist(),
        spray_plant_dist=float(np.linalg.norm(sp[0, :2] - pl[0, :2])),
        grasp_frame=g, lift_frame=lift, aim_frame=aim, press_frame=press, success_frame_est=n - 1,
        trigger_max=float(tr.max()), trigger_at_grasp=float(tr[g]),
        spray_dz_press=float(sp[press, 2] - sp[0, 2]), spray_dz_max=float(sp[:, 2].max() - sp[0, 2]),
        spray_fwd_press=fwd(press).tolist(), nozzle_to_target_dist_press=float(np.linalg.norm(dvec)),
        aim_angle_deg_press=float(np.degrees(np.arccos(np.clip(np.dot(fwd(press), dvec / np.linalg.norm(dvec)), -1, 1)))),
        spray_yaw_change_deg=float((np.degrees(np.arctan2(S[press][1, 2], S[press][0, 2])) - yaw0 + 180) % 360 - 180),
        palm_in_spray_t0=psm[0].tolist(), palm_in_spray_lift=psm[max(lift - 1, 0)].tolist(),
        q_lift=qg[max(lift - 1, 0)].tolist(), palm_in_spray_grasp=psm[min(g + 2, n - 1)].tolist(),
        palm_in_spray_press=psm[press].tolist(),
        spray_in_plantframe_press=rel(plant_frame, S[press]).tolist(),
        spray_in_plantframe_aim=rel(yaw_frame(pl[aim, :3], sp[0, :3] - pl[0, :3]), S[aim]).tolist(),
        palm_in_plantframe_press=rel(plant_frame, T(palm[press])).tolist(),
        q_t0=qg[0].tolist(), q_before_grasp=qg[max(g - 8, 0)].tolist(), q_grasp=qg[min(g + 2, n - 1)].tolist(),
        q_aim=qg[aim].tolist(), q_press=qg[press].tolist(), q_end=qg[-1].tolist(),
        trigger=tr.tolist(), spray_z=sp[:, 2].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--layouts', type=Path, default=None, help='also write [{episode, construction_seed, reset_seed, spray, plant}]')
    a = ap.parse_args()
    eps = []
    for z in sorted(a.root.glob('states-*.zip')):
        names = sorted(n[:-5] for n in zipfile.ZipFile(z).namelist() if n.endswith('.json'))
        for name, meta, st, src in episode_rows(a.root, names):
            eps.append(analyse(name, meta, st, src))
    agg_out = {}
    for key in ('palm_in_spray_t0', 'palm_in_spray_lift', 'palm_in_spray_grasp', 'palm_in_spray_press', 'spray_in_plantframe_press',
                'spray_in_plantframe_aim', 'palm_in_plantframe_press'):
        m, s = agg([np.asarray(e[key]) for e in eps])
        agg_out[key] = dict(T=m.tolist(), pose6=pose6(m).tolist(), **s)
    for key in ('q_t0', 'q_lift', 'q_before_grasp', 'q_grasp', 'q_aim', 'q_press', 'q_end'):
        x = np.stack([e[key] for e in eps])
        agg_out[key] = dict(median=np.median(x, 0).tolist(), std=x.std(0).tolist())
    for key in ('frames', 'grasp_frame', 'lift_frame', 'aim_frame', 'press_frame', 'trigger_max', 'trigger_at_grasp',
                'spray_dz_press', 'spray_dz_max', 'nozzle_to_target_dist_press', 'aim_angle_deg_press',
                'spray_yaw_change_deg', 'spray_plant_dist'):
        x = np.array([e[key] for e in eps], float)
        agg_out[key] = dict(median=float(np.median(x)), p10=float(np.percentile(x, 10)), p90=float(np.percentile(x, 90)))
    a.out.write_text(json.dumps(dict(n=len(eps), aggregate=agg_out, episodes=eps)))
    if a.layouts:
        a.layouts.write_text(json.dumps([dict(episode=e['episode'], frames=e['frames'], construction_seed=e['construction_seed'],
                                              reset_seed=e['reset_seed'], spray=e['spray0'], plant=e['plant0'],
                                              spray_full=e['spray0_full'], plant_full=e['plant0_full'], table_full=e['table0'], trigger0=e['trigger0']) for e in eps], indent=1))
    print(len(eps), 'episodes')
    print(json.dumps({k: (v.get('pose6') or v.get('median'), v.get('pos_std'), v.get('rot_dev_deg_median'), v.get('p10'), v.get('p90'))
                      for k, v in agg_out.items()}, indent=0))


if __name__ == '__main__':
    main()
