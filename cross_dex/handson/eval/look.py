"""Pictures of the evaluator for Wuji2 and Sharpa: the same robot surfaces as in our demonstration videos. No physics, no success check is touched; Wuji1 is left as the authors draw it."""
import json
import os
from pathlib import Path


def shared_wrist_mask(env):
    """Wrist pictures of all demonstration videos, the authors' Wuji1 originals included, hide the wrist hardware of BOTH arms (the authors' 'legacy shared mask', scripts/physx_wuji1/render_rgbd.py);
    their evaluator now hides only the camera's own side, so the other arm shows a flange that the training pictures do not have."""
    env._wrist_obstruction_visibility = None                         # built again from the present stage, arm surfaces included
    own = env._set_wrist_obstructions_hidden; env._set_wrist_obstructions_hidden = lambda hidden: own(bool(hidden))


def install_wuji1_mask():
    """the same mask for Wuji1 (policy/evaluate.py: our policies are trained on the authors' Wuji1 videos); cross_dex.handson.eval leaves Wuji1 as the authors have it"""
    if os.environ.get('CROSSHAND_HAND_TYPE', 'wuji1') != 'wuji1':
        return
    from handson.evaluation import task_contracts as C
    init = C.initialize

    def initialize(env, *a, **k):
        out = init(env, *a, **k); shared_wrist_mask(env); print('LOOK', json.dumps(dict(hidden_sites=0, arm_surfaces=0, shared_wrist_mask=True)), flush=True)
        return out
    C.initialize = initialize


def install_look():
    """Wuji2 / Sharpa are drawn as in our demonstration videos (render/render_dataset.py build): the hand's own model, no coloured site markers, the authors' surfaces on the arm
    links.  Without this the evaluator puts Wuji1 surfaces on the other hands in some tasks (t43) and leaves the arm plain in others.  Pictures only, no physics."""
    if os.environ.get('CROSSHAND_HAND_TYPE', 'wuji1') == 'wuji1':
        return
    from handson.evaluation import task_contracts as C
    from handson.sim.isaaclab import default_appearance
    from ..render.render_dataset import SITES, arm_surfaces
    default_appearance.apply_robot = lambda stage, roots: dict(links=0, link_names=[], attached=[]); init = C.initialize

    def initialize(env, *a, **k):
        out = init(env, *a, **k); from pxr import UsdGeom; n = 0
        for q in env._stage.Traverse():
            if ('/HandsOnRobots/' in str(q.GetPath()) or '/World/env' in str(q.GetPath())) and SITES.search(q.GetName()) and q.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(q).MakeInvisible(); n += 1
        m = arm_surfaces(env, Path(os.environ['HANDSON_ISAACLAB_CACHE'])); shared_wrist_mask(env); print('LOOK', json.dumps(dict(hidden_sites=n, arm_surfaces=m, shared_wrist_mask=True)), flush=True)
        return out
    C.initialize = initialize
