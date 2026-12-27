"""Object-relative keyframes of the released PhysX/Wuji1 t47 demos (grasp, pre-press, press) for imitation.

For every ycb05 episode: grasp frame = first frame after which the palm pose in the drill frame stays within
1.5 cm / 10 deg of its final value; press frame = last frame (episodes end at success, trigger pressed);
pre-press = last frame before the final trigger rise with trigger <= 0.2. Writes per-episode values and
robust aggregates (median position, chordal-mean rotation, median joints).
Usage: python author_keyframes.py <physx_wuji1_states dir> <out.json>
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'handson' / 'scripts' / 'physx_wuji1'))
from states import read_episode  # noqa: E402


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


root, outp = Path(sys.argv[1]), Path(sys.argv[2])
eps = []
for z in sorted(root.glob('states-*.zip')):
    for name in sorted(n[:-5] for n in zipfile.ZipFile(z).namelist() if n.endswith('.json')):
        meta, st = read_episode(root, name)
        if meta['source_task'] != 'ycb05_drill_point_and_trigger':
            continue
        d = st['physx_task_articulation_root_state'][:, 0, :7]
        w = st['physx_task_rigid_body_state'][:, 1, :7]
        tr = st['physx_task_articulation_dof_position'][:, 0, 0]
        tr = (tr - tr[0]) / 0.004
        palm = st['physx_tcp_state'][:, 0, :7]
        q = st['physx_robot_joint_position'][:, 0, 7:]
        qg = q.reshape(-1, 4, 5).transpose(0, 2, 1).reshape(-1, 20)   # interleaved -> EEF52 hand20 order
        n = len(d)
        pdm = [rel(T(d[i]), T(palm[i])) for i in range(n)]
        end = pdm[-1]
        ok = np.array([np.linalg.norm(m[:3, 3] - end[:3, 3]) < 0.015 and
                       np.degrees(np.linalg.norm(R.from_matrix(end[:3, :3].T @ m[:3, :3]).as_rotvec())) < 10 for m in pdm])
        bad = np.where(~ok)[0]
        g = int(bad[-1] + 1) if len(bad) else 0
        rise = np.where(tr <= 0.2)[0]
        pre = int(rise[-1]) if len(rise) else n - 1
        tilt = [float(np.degrees(np.arccos(np.clip(T(d[i])[2, 2], -1, 1)))) for i in range(n)]
        start_tilt = int(np.argmax(np.array(tilt) > 15)) if max(tilt) > 15 else n - 1
        eps.append(dict(
            episode=name, frames=n, grasp_frame=g, prepress_frame=pre, tilt_start_frame=start_tilt,
            palm_in_drill_grasp=pdm[min(g + 3, n - 1)].tolist(), palm_in_drill_press=end.tolist(),
            drill_in_wood_press=rel(T(w[-1]), T(d[-1])).tolist(), drill_in_wood_prepress=rel(T(w[pre]), T(d[pre])).tolist(),
            q_before_grasp=qg[max(g - 10, 0)].tolist(), q_grasp=qg[min(g + 3, n - 1)].tolist(),
            q_prepress=qg[pre].tolist(), q_press=qg[-1].tolist(), trigger_end=float(tr[-1]),
            drill_tilt_press_deg=tilt[-1], drill_dz_press=float(d[-1, 2] - d[0, 2]),
            drill_yaw_change_before_grasp_deg=float(np.degrees(
                np.arctan2(T(d[g])[1, 1], T(d[g])[0, 1]) - np.arctan2(T(d[0])[1, 1], T(d[0])[0, 1])))))
agg_out = {}
for key in ('palm_in_drill_grasp', 'palm_in_drill_press', 'drill_in_wood_press', 'drill_in_wood_prepress'):
    m, s = agg([np.asarray(e[key]) for e in eps])
    agg_out[key] = dict(T=m.tolist(), pose6=pose6(m).tolist(), **s)
for key in ('q_before_grasp', 'q_grasp', 'q_prepress', 'q_press'):
    a = np.stack([e[key] for e in eps])
    agg_out[key] = dict(median=np.median(a, 0).tolist(), std=a.std(0).tolist())
for key in ('drill_tilt_press_deg', 'drill_dz_press', 'grasp_frame', 'tilt_start_frame', 'frames', 'drill_yaw_change_before_grasp_deg'):
    a = np.array([e[key] for e in eps], float)
    agg_out[key] = dict(median=float(np.median(a)), p10=float(np.percentile(a, 10)), p90=float(np.percentile(a, 90)))
outp.write_text(json.dumps(dict(n=len(eps), aggregate=agg_out, episodes=eps), indent=1))
print(json.dumps({k: (v.get('pose6') or v.get('median'), v.get('pos_std'), v.get('rot_dev_deg_median')) for k, v in agg_out.items()}, indent=0))
