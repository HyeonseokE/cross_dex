"""Per-episode author references for t43_aspire.py (CPU, numpy only).

For every d05_scissors_three_cuts episode in physx_wuji1_states: reset / construction seed, t0 scissors root pose
(xyz + wxyz) and table height delta (for env.restore_recorded_initial_state), author right-arm joints and hinge per
frame, lift frame / cut cycles / frames from t43_author.py output.
Usage: python t43_refs.py <physx_wuji1_states dir> <author_t43_all.json (t43_author.py)> <out.json>
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'handson' / 'scripts' / 'physx_wuji1'))
from states import read_episode  # noqa: E402

root, auth, out = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
by = {e['name']: e for e in auth['episodes']}
res = {}
for z in sorted(root.glob('states-*.zip')):
    for name in sorted(n[:-5] for n in zipfile.ZipFile(z).namelist() if n.endswith('.json')):
        if name not in by:
            continue
        e = by[name]
        meta, st = read_episode(root, name)
        si = meta['robot_sides'].index('right')
        sc = st['physx_task_articulation_root_state'][:, 0, :7]
        dof = st['physx_task_articulation_dof_position']
        res[name] = dict(
            reset_seed=int(e['reset_seed']), construction_seed=int(e['construction_seed']), frames=int(e['frames']),
            scissors0=sc[0].astype(float).tolist(), table_delta=float(e['t0']['table'][2]), yaw_deg=float(e['t0']['yaw_deg']),
            xy=[float(v) for v in e['t0']['scissors_xy']], lift=e['keyframes'].get('lift'), cut_start=e['keyframes'].get('cut_start'),
            n_cycles=int(e['n_cycles']), cycles=e.get('cycles'),
            arm_q=np.round(st['physx_robot_joint_position'][:, si, :7], 4).tolist(),
            hinge=np.round(dof.reshape(len(dof), -1)[:, 0], 4).tolist(),
            scissors=np.round(sc, 5).tolist())
out.write_text(json.dumps(res))
print(len(res), 'episodes')
