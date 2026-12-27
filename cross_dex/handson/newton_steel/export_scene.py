"""Export the physics part of the native HandsOn task scene (public Isaac Lab constructor) as one flat USD.

The Sharpa W02 recordings were collected in the HandsOn/DexJoCo Isaac Lab scene with the Newton
SolverSteel backend. That collector revision is not public, but the public constructor builds the same
task scenes (Isaac Sim 5.1, PhysX). We build it once with the Sharpa hand, de-instance and flatten the
composed stage, drop everything without physics (room, lights, cameras, visual meshes, materials) and
save binary USD for the pure-Newton replay (replay_steel.py, newton.ModelBuilder.add_usd).

Usage (PhysX env):  python export_scene.py <episode_dir> <out_dir> [--hand sharpa]
"""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay_newton import task_from_dir  # noqa: E402


def physics_only(stage, out_file):
    from pxr import Usd, UsdGeom, UsdPhysics, Sdf
    # De-instance so that collision geometry inside prototypes is written as ordinary prims.
    changed = True
    while changed:
        changed = False
        for prim in stage.Traverse():
            if prim.IsInstanceable():
                prim.SetInstanceable(False)
                changed = True
    flat = stage.Flatten()
    tmp = Usd.Stage.Open(flat)
    physics = set()

    def is_physics(prim):
        return (prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.CollisionAPI)
                or prim.HasAPI(UsdPhysics.ArticulationRootAPI) or prim.HasAPI(UsdPhysics.MassAPI)
                or prim.IsA(UsdPhysics.Joint) or prim.IsA(UsdPhysics.Scene)
                or prim.HasAPI(UsdPhysics.CollisionGroup) or prim.IsA(UsdPhysics.CollisionGroup))

    for prim in tmp.Traverse():
        if is_physics(prim):
            p = prim.GetPath()
            while p != Sdf.Path.absoluteRootPath:
                physics.add(p)
                p = p.GetParentPath()
            # keep what a collider/material binding needs: physics materials under the collider
    remove = []
    for prim in tmp.Traverse():
        path = prim.GetPath()
        if path in physics:
            if prim.IsA(UsdGeom.Gprim) and not prim.HasAPI(UsdPhysics.CollisionAPI) and not is_physics(prim):
                remove.append(path)
            continue
        if prim.HasAPI(UsdPhysics.MaterialAPI):
            continue
        parent = path.GetParentPath()
        if parent in physics or parent == Sdf.Path.absoluteRootPath:
            # keep descendants of colliders (e.g. mesh children used as collision source)
            if parent in physics and tmp.GetPrimAtPath(parent).HasAPI(UsdPhysics.CollisionAPI):
                continue
            remove.append(path)
    for path in remove:
        flat.GetPrimAtPath(path) and tmp.RemovePrim(path)
    tmp.GetRootLayer().Export(str(out_file))
    return len(physics), len(remove)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('episode')
    p.add_argument('output')
    p.add_argument('--hand', default='sharpa')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    task = task_from_dir(a.episode)
    from handson.evaluation.task_contracts import configure
    from handson.evaluation.cameras import install_launcher
    from handson.evaluation.native import construct
    configure(task, None)
    os.environ.update(CROSSHAND_HAND_TYPE=a.hand, HANDSON_BACKGROUND_MODE='off',
                      HANDSON_ISAACLAB_CACHE=str((out / 'scene-cache').resolve()),
                      HANDSON_RECORD_PHYSX_GROUND_TRUTH='0', HANDSON_STABLE_RECORDING_ORIGIN='0')
    install_launcher()
    env, wrapped, _ = construct(task, a.seed)
    info = dict(task=task)
    try:
        env.reset(seed=a.seed)
        info.update(hand=env.hand_type, physics_dt=env._physics_dt, substeps=env._n_substeps)
        try:
            info['robots'] = {side: dict(joint_names=list(r.joint_names), body_names=list(r.body_names),
                                         prim=str(getattr(r.cfg, 'prim_path', '')))
                              for side, r in env._robots.items()}
        except Exception:
            info['robots_error'] = traceback.format_exc()
        n_keep, n_removed = physics_only(env._stage, out / 'scene.usdc')
        info.update(kept_prims=n_keep, removed_prims=n_removed)
        from pxr import Usd, UsdPhysics
        st = Usd.Stage.Open(str(out / 'scene.usdc'))
        info['rigid_bodies'] = [str(x.GetPath()) for x in st.Traverse() if x.HasAPI(UsdPhysics.RigidBodyAPI)]
        info['joints'] = [str(x.GetPath()) for x in st.Traverse() if x.IsA(UsdPhysics.Joint)]
        info['articulation_roots'] = [str(x.GetPath()) for x in st.Traverse() if x.HasAPI(UsdPhysics.ArticulationRootAPI)]
        info['colliders'] = sum(1 for x in st.Traverse() if x.HasAPI(UsdPhysics.CollisionAPI))
        (out / 'SCENE.json').write_text(json.dumps(info, indent=1, default=str) + '\n')
        print('CROSSHAND EXPORT', task, len(info['rigid_bodies']), 'bodies', len(info['joints']), 'joints',
              info['colliders'], 'colliders', flush=True)
    except Exception:
        info['error'] = traceback.format_exc()
        (out / 'SCENE.json').write_text(json.dumps(info, indent=1, default=str) + '\n')
        print('CROSSHAND EXPORT ERROR', info['error'][-800:], flush=True)
    finally:
        import shutil
        shutil.rmtree(out / 'scene-cache', ignore_errors=True)
        wrapped.close()


if __name__ == '__main__':
    main()
