"""Extract the Wuji1 demo's pre-grasp drill-turn motion as a template in the initial drill frame.

palm(t) expressed in the drill's t0 frame for frames [0, end] of one author episode (default e016805, a turned
episode whose turn angle (−49°) is near the median of the 67 turned demos), plus the Wuji1 hand joints (EEF52 order).
Usage: python author_turn_template.py <physx_wuji1_states dir> <out.json> [episode] [end_frame]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'handson' / 'scripts' / 'physx_wuji1'))
from states import read_episode  # noqa: E402


def T(p):
    m = np.eye(4); m[:3, :3] = R.from_quat(np.asarray(p)[[4, 5, 6, 3]]).as_matrix(); m[:3, 3] = p[:3]; return m


root, out = sys.argv[1], Path(sys.argv[2])
ep = sys.argv[3] if len(sys.argv) > 3 else 'e016805'
end = int(sys.argv[4]) if len(sys.argv) > 4 else 90
meta, st = read_episode(root, ep)
d = st['physx_task_articulation_root_state'][:, 0, :7]
palm = st['physx_tcp_state'][:, 0, :7]
q = st['physx_robot_joint_position'][:, 0, 7:].reshape(-1, 4, 5).transpose(0, 2, 1).reshape(-1, 20)
D0inv = np.linalg.inv(T(d[0]))
Rd = R.from_quat(d[:, [4, 5, 6, 3]]).as_matrix()
yaw = np.degrees(np.unwrap(np.arctan2(Rd[:, 1, 1], Rd[:, 0, 1])))
out.write_text(json.dumps(dict(
    episode=ep, end_frame=end, fps=30,
    palm_in_drill0=[(D0inv @ T(palm[i])).tolist() for i in range(end + 1)],
    hand20=[q[i].tolist() for i in range(end + 1)],
    drill_yaw_change_deg=float(yaw[end] - yaw[0]),
    drill_in_drill0_end=(D0inv @ T(d[end])).tolist())))
print(ep, 'frames', end + 1, 'turn', round(float(yaw[end] - yaw[0]), 1))
