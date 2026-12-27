"""t37 grasp-judge study (read only): how often the task's safe-brush-grasp GEOMETRY holds while the brush is held, with
(a) the task's fixed Wuji1 fingertip offsets (what the environment uses for every hand) and (b) this hand's own
fingertip offsets (t37_retarget_<hand>.json predicate_tip_offsets). The environment's judge is not changed: link poses
come from forward kinematics of recorded joint positions (written into a live env, kinematic update only), the brush
pose from the recording, and the task's own geometry function is called with each offset set.

Held steps = brush raised > 2 cm above its start (it can only be up if the hand holds it); for our rollouts also
thumb + one opposing finger in contact (ff), reported separately.

  python t37_judge.py --hand wuji1 --author <states zip> --episodes e005965,...       (author demos, Wuji1)
  python t37_judge.py --hand wuji2 --runs '<run dir glob>/e*/rollout.npz' --offsets t37_retarget_{hand}.json
"""
import argparse
import glob
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'retarget_skill'))
sys.path.insert(0, str(HERE.parents[2]))
from envutil import build_env, reset_episode, T7  # noqa: E402

TASK = 't37_scrub_bottle'


def link_poses(env, side, q):
    """Write joint positions (physx order) for one robot, kinematic update, return {body name: 4x4}."""
    import torch
    robot = env._robots[side]
    pos = robot.data.joint_pos.clone()
    pos[0, :] = torch.as_tensor(np.asarray(q, np.float64), dtype=pos.dtype, device=pos.device)
    robot.write_joint_state_to_sim(pos, torch.zeros_like(pos))
    sim = env.sim if hasattr(env, 'sim') else None
    view = robot._physics_sim_view if hasattr(robot, '_physics_sim_view') else None
    if view is not None and hasattr(view, 'update_articulations_kinematic'):
        view.update_articulations_kinematic()
    elif sim is not None:
        sim.forward()
    tr = robot.root_physx_view.get_link_transforms()
    tr = np.asarray(tr.detach().cpu().numpy() if hasattr(tr, 'detach') else tr, np.float64)[0]   # xyzw
    out = {}
    for i, n in enumerate(robot.body_names):
        p = tr[i]
        out[n] = T7(np.r_[p[:3], p[6], p[3:6]])
    return out


def tips_from(links, offsets):
    return {k: (links[b] @ np.r_[np.asarray(o, float), 1.0])[:3] for k, (b, o) in offsets.items() if b in links}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True)
    ap.add_argument('--author', default=None, help='Wuji1 author states zip')
    ap.add_argument('--episodes', default='')
    ap.add_argument('--runs', default=None, help='glob of rollout.npz')
    ap.add_argument('--offsets', default=None, help='t37_retarget_{hand}.json (hand own tip offsets)')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--every', type=int, default=1)
    a = ap.parse_args()
    import os
    ws = Path(os.environ.get('WORKSPACE', '/workspace'))
    bdir = ws / '.cache' / 'crosshand_t37j_build' / a.hand
    bdir.mkdir(parents=True, exist_ok=True)
    env, wrapped, contract = build_env(TASK, a.hand, bdir, 673163827, cameras=False)
    reset_episode(TASK, env, wrapped, contract, 673163827, ws / '.tmp' / 't37j_reset')
    import handson.sim.isaaclab.abc_collection_env as abc
    cls = type(env)
    off_w1 = {k: (v[0], np.asarray(v[1], float)) for k, v in abc._B02_WUJI_FINGERTIP_LOCAL_OFFSETS.items()}
    off_own = off_w1 if not a.offsets else {k: (v[0], np.asarray(v[1], float)) for k, v in
                                            json.loads(Path(a.offsets.format(hand=a.hand)).read_text())['right']['predicate_tip_offsets'].items()}
    items = []
    if a.author:
        z = zipfile.ZipFile(a.author)
        for ep in a.episodes.split(','):
            d = np.load(io.BytesIO(z.read(f'{ep}.npz')))
            items.append((ep, d['physx_robot_joint_position'][:, 0], d['physx_task_rigid_body_state'][:, 1, :7], None, None))
    if a.runs:
        for f in sorted(glob.glob(a.runs)):
            d = np.load(f)
            items.append((str(Path(f).parent.relative_to(Path(f).parents[2])), d['sub_q'][:, -1, 0], d['brush'], d['ff'],
                          d['tips_b'] if 'tips_b' in d.files else None))
    rows = []
    for name, Q, BR, FF, TB in items:
        z0 = float(BR[0][2])
        idx = [k for k in range(0, len(Q), a.every) if float(BR[k][2]) > z0 + 0.02]
        r = dict(name=name, lifted=len(idx), w1_true=0, own_true=0, ff_held=0, w1_true_ff=0, own_true_ff=0, w1_err=[], own_err=[], fk_err_mm=[])
        for k in idx:
            links = link_poses(env, 'right', Q[k])
            M = T7(BR[k])
            res = {}
            for tag, off in (('w1', off_w1), ('own', off_own)):
                ok, _, err, _ = cls._hs005_safe_brush_grasp_geometry(M, tips_from(links, off))
                res[tag] = bool(ok)
                r[tag + '_true'] += int(ok); r[tag + '_err'].append(min(float(err), 1.0))
            if TB is not None:              # FK check against the live link4 origins of the rollout (brush frame)
                Mi = np.linalg.inv(M)
                f3 = [n for n in links if n.startswith('right_finger3_link')]
                fb = (Mi @ links[sorted(f3)[-1]])[:3, 3]
                r['fk_err_mm'].append(float(np.linalg.norm(fb - TB[k][2])) * 1000)
            if FF is not None and FF[k][1] > 0.5 and (FF[k][2:] > 0.5).sum() >= 1:
                r['ff_held'] += 1; r['w1_true_ff'] += int(res['w1']); r['own_true_ff'] += int(res['own'])
        for t in ('w1_err', 'own_err', 'fk_err_mm'):
            r[t] = round(float(np.median(r[t])) * (1 if t == 'fk_err_mm' else 1000), 1) if r[t] else None
        rows.append(r)
        print('T37J', json.dumps(r), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(hand=a.hand, rows=rows), indent=1))
    print('T37J DONE', flush=True)
    import shutil
    shutil.rmtree(bdir, ignore_errors=True)
    os._exit(0)


if __name__ == '__main__':
    main()
