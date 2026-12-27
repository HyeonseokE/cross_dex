"""Sanity check of success.py on recorded states (no contact forces are recorded, so every contact pair
is assumed active). Geometry/joint parts of each check should fire at or before the recorded first success.
Usage: python validate_success.py <episode_dir>..."""
import sys

import numpy as np

import success as SC
from replay_steel import leaf, load_episode, quat_wxyz_to_xyzw


def states(rec, sch):
    names = {}
    st = rec['next_newton_task_rigid_body_state']
    for i, n in enumerate(sch.get('rigid_body_names', [])):
        names[leaf(n)] = ('r', i)
    for i, n in enumerate(sch.get('articulation_names', [])):
        names[leaf(n)] = ('a', i)
    vis = rec.get('next_newton_visual_body_pose')
    vlab = [leaf(x) for x in sch['recorded_visual_state']['body_labels']] if vis is not None else []
    for t in range(len(st)):
        pose, full, vel = {}, {}, {}
        for n, (k, i) in names.items():
            x = st[t][i] if k == 'r' else rec['next_newton_task_articulation_root_state'][t][i]
            q = quat_wxyz_to_xyzw(x[3:7])
            pose[n], full[n], vel[n] = x[:3], (x[:3], q), np.concatenate([x[7:10], x[10:13]])
        dof = {}
        for ai, an in enumerate(sch.get('articulation_names', [])):
            for k, dn in enumerate(sch['articulation_dof_names'].get(an, [])):
                dof[dn] = float(rec['next_newton_task_articulation_dof_position'][t][ai, k])
        links = {s: [vis[t][j][:3] for j, l in enumerate(vlab) if l == f'{s}_palm_link' or l.startswith(f'{s}_finger')]
                 for s in ('left', 'right')} if vlab else {'left': [], 'right': []}
        yield dict(step=t, pose=pose, pose_full=full, vel=vel, dof=dof, links=links)


for ep in sys.argv[1:]:
    rec, sch, man = load_episode(ep)
    cls = next(c for k, c in SC.TASKS.items() if k in ep)
    ck = None
    for s in states(rec, sch):
        s['force'] = {p: 1.0 for p in cls.pairs}
        if ck is None:
            ck = cls(dict(dof0=dict(s['dof'])))
        for _ in range(5):
            ck.substep(s)
        ck.control(s['step'], s)
    rs = int(np.argmax(rec['succeed'])) if rec['succeed'].any() else None
    print(f'{cls.__name__} recorded_first_success={rs} ours={ck.success_step} failure={ck.failure} last={ck.trace[-1]}', flush=True)
