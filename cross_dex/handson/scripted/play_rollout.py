"""State playback of a recorded crosshand rollout (rollout.npz) with the official cameras: no physics steps, no policy.
Every rendered frame writes the recorded robot joints and task-object poses back into the scene, so the video shows the
recorded success itself (a re-run could differ). Saves main-camera JPEGs f%05d.jpg plus frames.json.

Usage: run.sh play_rollout.py --task <task> --hand <hand> --npz <rollout.npz> --seed <reset seed> --out <dir> [--stride 2]
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import pose_T, T_pose  # noqa: E402

# rollout.npz field -> (kind, substring of the body / articulation name in the trace schema)
OBJECTS = {
    't50_water_plant': [('spray', 'art', 'link_2'), ('plant', 'rigid', 'plant')],
    't45_stir_pot': [('pot', 'any', 'oven'), ('spoon', 'any', 'spoon')],
    't47_trigger_drill_on_block': [('drill', 'any', 'drill'), ('wood', 'any', 'wood')],
    't43_squeeze_scissors': [('root', 'art', ''), ('F', 'art', '')],
    't37_scrub_bottle': [('bottle', 'any', 'bottle'), ('brush', 'any', 'brush')],
}
DOF = {'t50_water_plant': 'trigger', 't47_trigger_drill_on_block': 'trigger', 't43_squeeze_scissors': None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True); ap.add_argument('--hand', required=True)
    ap.add_argument('--npz', required=True); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True, type=Path); ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--construction-seed', type=int, default=0)
    ap.add_argument('--root-from-f', default='', help='JSON 4x4: articulation root in the F frame (t43 aspire rollouts)')
    a = ap.parse_args()
    z = np.load(a.npz, allow_pickle=True)
    q = z['q'] if 'q' in z.files else z['sub_q'][:, -1]
    a.out.mkdir(parents=True, exist_ok=True)
    common.TASK = a.task
    if a.hand != 'wuji1':
        # The packaged robot surfaces (Blender bundle) are Wuji1 meshes. Some task scenes attach them to any hand, which
        # draws Wuji1 parts on Wuji2/Sharpa links. Keep each hand's own MJCF visuals instead (this process only).
        from handson.sim.isaaclab import default_appearance
        default_appearance.apply_robot = lambda stage, roots: dict(links=0, link_names=[], attached=[])
    env, wrapped, contract = common.build_env(a.hand, a.out, a.construction_seed, cameras=True)
    common.reset_episode(env, wrapped, contract, a.seed, a.out)
    import re
    from pxr import Usd, UsdGeom
    hidden = []
    for prim in env._stage.Traverse():      # MJCF site markers (fingertip / flange dots) are not part of the robot
        n = prim.GetName()
        if '/HandsOnRobots/' in str(prim.GetPath()) or '/World/env' in str(prim.GetPath()):
            if re.search(r'finger\d_tip$|attachment_site|optical_site|_site$', n) and prim.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(prim).MakeInvisible(); hidden.append(str(prim.GetPath()))
    print('HIDDEN SITES', len(hidden), hidden[:6], 'BLENDER',
          sum('BlenderVisuals' in str(p.GetPath()) for p in env._stage.Traverse()), flush=True)
    from handson.evaluation import cameras
    from handson.evaluation.native import capture
    from PIL import Image
    trace = env._physx_ground_truth_trace
    schema = trace.schema()
    px = schema['physx']
    rigid, art = list(px.get('rigid_body_names', [])), list(px.get('articulation_names', []))
    print('SCHEMA rigid', rigid, 'art', art, 'dofs', px.get('articulation_dof_names'), flush=True)
    maps = []
    for key, kind, sub in OBJECTS[a.task]:
        if key not in z.files or any(m[3] == 'art' and kind == 'art' for m in maps):
            continue
        hit = [('art', i) for i, n in enumerate(art) if sub in n.lower()] if kind in ('art', 'any') else []
        hit += [('rigid', i) for i, n in enumerate(rigid) if sub in n.split('/')[-1].lower()] if kind in ('rigid', 'any') else []
        if not hit:
            raise ValueError(f'no body for {key} ({sub}) in {rigid + art}')
        maps.append((key, hit[0][0], hit[0][1], hit[0][0]))
    print('MAP', maps, flush=True)
    base = {k: np.asarray(v).copy() for k, v in trace.snapshot().items()}
    F2R = np.asarray(json.loads(a.root_from_f)) if a.root_from_f else np.eye(4)
    dof = 'hinge' if 'hinge' in z.files else ('h' if 'h' in z.files else DOF.get(a.task))
    # main camera only: switch the wrist render products off, then drop them from the capture schedule
    for role, tex in cameras.role_render_products(env._cameras).items():
        tex.set_updates_enabled(role == 'main')
    for role in [r for r in cameras.SENSORS if r != 'main']:
        cameras.SENSORS.pop(role)
    job = dict(task=a.task, paper_variant=None)
    frames, t0 = list(range(0, len(q), a.stride)), time.monotonic()
    if frames[-1] != len(q) - 1:
        frames.append(len(q) - 1)
    for n, k in enumerate(frames):
        f = {kk: v.copy() for kk, v in base.items()}
        f['physx_robot_joint_position'] = q[k].astype(base['physx_robot_joint_position'].dtype)
        f['physx_robot_joint_target'] = f['physx_robot_joint_position'].copy()
        f['physx_robot_joint_velocity'][:] = 0
        for key, kind, i, _ in maps:
            p = np.asarray(z[key][k], dtype=np.float64)
            if key == 'F':
                p = T_pose(pose_T(p) @ F2R)
            field = 'physx_task_articulation_root_state' if kind == 'art' else 'physx_task_rigid_body_state'
            f[field][i, :7] = p[:7]; f[field][i, 7:] = 0
        if dof and art and f.get('physx_task_articulation_dof_position') is not None and f['physx_task_articulation_dof_position'].size:
            f['physx_task_articulation_dof_position'][0, 0] = float(z[dof][k])
            f['physx_task_articulation_dof_velocity'][:] = 0
        trace.restore(f, schema, sync=True)
        got = trace.snapshot()
        err = float(np.max(np.abs(np.asarray(got['physx_robot_joint_position']) - f['physx_robot_joint_position'])))
        for key, kind, i, _ in maps:
            field = 'physx_task_articulation_root_state' if kind == 'art' else 'physx_task_rigid_body_state'
            err = max(err, float(np.max(np.abs(np.asarray(got[field])[i, :3] - f[field][i, :3]))))
        for _ in range(3 if n == 0 else 1):
            img = cameras.render_probe(env, job, a.out, k, a.seed, 'play', capture, save_png=False)
        im = Image.fromarray(img['main']); im.thumbnail((960, 960)); im.save(a.out / f'f{k:05d}.jpg', quality=92)
        if n < 3 or n % 20 == 0:
            print(f'FRAME {k}/{len(q)} err={err:.2e} t={time.monotonic() - t0:.0f}s', flush=True)
    (a.out / 'frames.json').write_text(json.dumps(dict(npz=a.npz, steps=len(q), stride=a.stride, frames=frames)))
    print('PLAY DONE', a.out, len(frames), flush=True)


if __name__ == '__main__':
    code = 0
    try:
        main()
    except Exception:
        traceback.print_exc(); code = 1
    sys.stdout.flush(); sys.stderr.flush()
    import shutil
    if '--out' in sys.argv:
        shutil.rmtree(Path(sys.argv[sys.argv.index('--out') + 1]) / 'scene-cache', ignore_errors=True)
    os._exit(code)
