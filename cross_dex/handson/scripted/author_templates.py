"""Pre-grasp motion templates from every Wuji1 t47 demo (palm trajectory + hand joints up to the grasp).

Per episode: frames [0, end] with end = grasp frame (middle finger flex > 0.9) + 3.
  turn_end: last frame before the grasp where the drill still turns (|yaw rate| > 0.5 deg/frame), 0 if never.
  palm_in_drill0[i], drill_in_drill0[i] (i <= turn_end): palm and drill poses in the drill's t0 frame (turn segment)
  palm_in_drill[i]  (i >  turn_end): palm pose in the drill's current frame (track the live drill)
  hand20[i]: Wuji1 hand joints (EEF52 order); drill0: (x, y, yaw_deg) for nearest-layout selection.
Usage: python author_templates.py <physx_wuji1_states dir> <render-inputs layouts json> <out.json>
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
    m = np.eye(4); m[:3, :3] = R.from_quat(np.asarray(p)[[4, 5, 6, 3]]).as_matrix(); m[:3, 3] = p[:3]; return m


root, layouts, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
seed_of = {r['episode']: r['reset_seed'] for r in json.loads(Path(layouts).read_text())}
eps = []
for z in sorted(root.glob('states-*.zip')):
    for name in sorted(n[:-5] for n in zipfile.ZipFile(z).namelist() if n.endswith('.json')):
        meta, st = read_episode(root, name)
        if meta['source_task'] != 'ycb05_drill_point_and_trigger':
            continue
        d = st['physx_task_articulation_root_state'][:, 0, :7]
        palm = st['physx_tcp_state'][:, 0, :7]
        q = st['physx_robot_joint_position'][:, 0, 7:].reshape(-1, 4, 5).transpose(0, 2, 1).reshape(-1, 20)
        g = int(np.argmax(q[:, 8] > 0.9)) if (q[:, 8] > 0.9).any() else len(d) - 1
        end = min(g + 3, len(d) - 1)
        Rd = R.from_quat(d[:, [4, 5, 6, 3]]).as_matrix()
        yaw = np.degrees(np.unwrap(np.arctan2(Rd[:, 1, 1], Rd[:, 0, 1])))
        rate = np.abs(np.gradient(yaw))
        turning = np.where(rate[:g] > 0.5)[0]
        turn_end = int(turning[-1]) if len(turning) and abs(yaw[g] - yaw[0]) > 10 else 0
        D0inv = np.linalg.inv(T(d[0]))
        w = st['physx_task_rigid_body_state'][:, 1, :7]
        tr = st['physx_task_articulation_dof_position'][:, 0, 0]
        tr = (tr - tr[0]) / 0.004
        # the demo's press pose: drill in the wood frame at the first full trigger press well after the grasp
        presses = [i for i in range(end + 30, len(d)) if tr[i] >= 0.8]
        pf = presses[0] if presses else len(d) - 1
        eps.append(dict(
            episode=name, reset_seed=seed_of.get(name), drill0=[float(d[0, 0]), float(d[0, 1]), float(yaw[0])],
            turn_end=turn_end, end=end, turn_deg=float(yaw[g] - yaw[0]),
            palm_in_drill0=[(D0inv @ T(palm[i])).round(6).tolist() for i in range(turn_end + 1)],
            drill_in_drill0=[(D0inv @ T(d[i])).round(6).tolist() for i in range(turn_end + 1)],
            palm_in_drill=[(np.linalg.inv(T(d[i])) @ T(palm[i])).round(6).tolist() for i in range(turn_end + 1, end + 1)],
            hand20=q[:end + 1].round(5).tolist(),
            press_frame=int(pf), press_drill_in_wood=(np.linalg.inv(T(w[pf])) @ T(d[pf])).round(6).tolist(),
            press_hand20=q[pf].round(5).tolist()))
out.write_text(json.dumps(eps))
print(len(eps), 'episodes; turned', sum(e['turn_end'] > 0 for e in eps), 'median frames', int(np.median([e['end'] for e in eps])))
