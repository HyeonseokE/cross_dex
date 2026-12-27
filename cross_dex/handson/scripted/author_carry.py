"""Author carry paths for t47: per Wuji1 episode, the drill pose in the wood frame for every frame from the grasp (template
`end`) to the trigger press (`press_frame`). Usage: python author_carry.py <physx_wuji1_states dir> <author_templates.json> <out.json>"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'handson' / 'scripts' / 'physx_wuji1'))
from states import read_episode  # noqa: E402


def T(p):
    m = np.eye(4); m[:3, :3] = R.from_quat(np.asarray(p)[[4, 5, 6, 3]]).as_matrix(); m[:3, 3] = p[:3]; return m


root, tpl, out = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
res = {}
for e in tpl:
    _, st = read_episode(root, e['episode'])
    d = st['physx_task_articulation_root_state'][:, 0, :7]
    w = st['physx_task_rigid_body_state'][:, 1, :7]
    q = st['physx_robot_joint_position'][:, 0, :7]
    res[e['episode']] = dict(start=e['end'], press=e['press_frame'],
                             drill_in_wood=[(np.linalg.inv(T(w[i])) @ T(d[i])).round(5).tolist() for i in range(e['end'], e['press_frame'] + 1)],
                             arm_q_press=q[e['press_frame']].round(4).tolist(), arm_q_grasp=q[e['end']].round(4).tolist())
out.write_text(json.dumps(res))
print(len(res), 'episodes, median carry frames', int(np.median([len(v['drill_in_wood']) for v in res.values()])))
