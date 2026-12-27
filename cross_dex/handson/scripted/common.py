"""Shared t47 scripted-collection helpers: env construction (same path as cross_dex/handson/replay_newton.py),
per-episode reset with the task's own seeded layout randomization, geometry/contact probes."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

TASK = 't47_trigger_drill_on_block'


def pose_T(p):
    p = np.asarray(p, dtype=np.float64)
    m = np.eye(4)
    m[:3, :3] = R.from_quat(p[[4, 5, 6, 3]]).as_matrix()
    m[:3, 3] = p[:3]
    return m


def T_pose(m):
    q = R.from_matrix(m[:3, :3]).as_quat()
    return np.concatenate([m[:3, 3], q[[3, 0, 1, 2]]])


def pin_gpu(env_cls):
    """Run on one physical GPU (CROSSHAND_GPU=<physical index>) while Isaac stays on cuda:0.

    usdrt only supports cuda:0 (a cuda:1 device hangs at UsdStage::SelectPrims), and CUDA_VISIBLE_DEVICES
    alone makes Kit pick Vulkan GPU 0, which CUDA cannot see. So: CUDA_VISIBLE_DEVICES=<i> (set by run.sh),
    CUDA/physics device 0, Kit renderer activeGpu=<i> (Vulkan enumerates all GPUs), multi-GPU off."""
    from isaaclab.app import AppLauncher
    if os.environ.get('CROSSHAND_DEVICE') == 'cpu':
        # CPU PhysX pipeline (diagnostic / search only; the official evaluator runs GPU PhysX on cuda:0)
        orig_launcher = AppLauncher.__init__

        def launcher(app, launcher_args=None, **kwargs):
            args = dict(vars(launcher_args) if hasattr(launcher_args, '__dict__') else launcher_args or {})
            args['device'] = 'cpu'
            return orig_launcher(app, args, **kwargs)
        AppLauncher.__init__ = launcher
        orig_init = env_cls.__init__

        def init(self, *a, **k):
            k['isaac_device'] = 'cpu'
            return orig_init(self, *a, **k)
        env_cls.__init__ = init
        return
    gpu = os.environ.get('CROSSHAND_GPU')
    if gpu is None:
        return
    orig = AppLauncher._create_app

    def create_app(app, *a, **k):
        app._sim_app_config['active_gpu'] = int(os.environ.get('CROSSHAND_RENDER_GPU', gpu))  # Vulkan order may differ from CUDA's
        app._sim_app_config['physics_gpu'] = 0
        app._sim_app_config['multi_gpu'] = False
        return orig(app, *a, **k)
    AppLauncher._create_app = create_app


def build_env(hand, out, construction_seed=0, cameras=True):
    """Construct the PhysX t47 env once. Returns (env, wrapped, contract).
    cameras=False: no recording cameras (faster rollouts; physics identical, render path only)."""
    os.environ['CROSSHAND_HAND_TYPE'] = hand
    from handson.evaluation.task_contracts import configure, install_native_trace
    from handson.evaluation.cameras import install_launcher, install_native_camera_creation
    from handson.evaluation.native import construct
    from handson.tasks.registry import TASKS
    contract = configure(TASK, None)
    os.environ['CROSSHAND_HAND_TYPE'] = hand
    os.environ['HANDSON_BACKGROUND_MODE'] = 'off'
    os.environ['HANDSON_ISAACLAB_CACHE'] = str((Path(out) / 'scene-cache').resolve())
    os.environ['HANDSON_ISAACLAB_DEFER_CAMERA_RENDER'] = '0' if cameras else '1'
    os.environ['HANDSON_ISAACLAB_REQUIRE_REAL_RECORDING_CAMERAS'] = '1' if cameras else '0'
    install_launcher()
    from handson.sim.isaaclab.abc_collection_env import HandsOnABCIsaacLabEnv
    install_native_camera_creation(HandsOnABCIsaacLabEnv)
    pin_gpu(HandsOnABCIsaacLabEnv)
    adapter = TASKS[TASK].evaluation_adapter(None)
    if cameras:
        adapter.prepare_cameras()
    install_native_trace(TASK, Path(out), None)
    adapter.prepare(Path(out))
    env, wrapped, _ = construct(TASK, construction_seed)
    if cameras and not env._cameras:
        env._init_recording_cameras()
    return env, wrapped, contract


def reset_episode(env, wrapped, contract, seed, ep_out):
    """Seeded reset (task's own layout sampler) + native recording-origin settle."""
    from handson.evaluation.task_contracts import initialize
    Path(ep_out).mkdir(parents=True, exist_ok=True)
    for f in ('ORIGIN_IMPLEMENTATION.json', 'ORIGIN_PARAMETERS.json', 'CHECKER_LAYOUT_PATCH.json'):
        (Path(ep_out) / f).unlink(missing_ok=True)
    obs, info = env.reset(seed=int(seed))
    obs, info = initialize(env, wrapped, obs, info, contract, Path(ep_out))
    return obs, info


def object_poses(env):
    from handson.sim.isaaclab.ycb05_semantics import YCB05_DRILL_NAME, YCB05_WOOD_NAME
    env._refresh_object_poses()
    return (np.asarray(env._poses[YCB05_DRILL_NAME], dtype=np.float64).copy(),
            np.asarray(env._poses[YCB05_WOOD_NAME], dtype=np.float64).copy())


def body_world(env, side, name):
    robot = env._robots[side]
    names = list(robot.body_names)
    if name not in names:
        return None
    p = np.asarray(robot.data.body_state_w.detach().cpu().numpy())[0, names.index(name), :7].copy()
    if getattr(env, '_isaaclab_uses_xyzw', False):
        p[3:] = p[[6, 3, 4, 5]]
    return p


def prim_world(env, name):
    from pxr import UsdGeom
    prim = env._find_rigid_body_prim(name)
    if prim is None:
        return None
    m = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)).T
    return m


def metrics(env):
    return env._ycb05_live_metrics(update_contact_grace=False)


def jdump(path, value):
    from handson.evaluation.readback import plain
    Path(path).write_text(json.dumps(plain(value), indent=2) + '\n')


def prim_bbox_in(env, name, frame_T):
    """Axis-aligned bounds of a rigid body's collision/visual geometry, expressed in frame_T (4x4 world)."""
    from pxr import Usd, UsdGeom
    prim = env._find_rigid_body_prim(name)
    if prim is None:
        return None
    pts = []
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdGeom.Mesh):
            m = np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)).T
            v = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], dtype=np.float64)
            if len(v):
                w = (m[:3, :3] @ v.T).T + m[:3, 3]
                pts.append(w)
    if not pts:
        return None
    w = np.concatenate(pts)
    inv = np.linalg.inv(frame_T)
    loc = (inv[:3, :3] @ w.T).T + inv[:3, 3]
    return np.stack([loc.min(0), loc.max(0)])


class SubstepRecorder:
    """Per-substep readback of drive targets / joint state via the env's post-substep hook."""
    FIELDS = ('physx_robot_joint_target', 'physx_robot_joint_position', 'physx_robot_joint_velocity')

    def __init__(self, env):
        self.env = env
        self.rows = []
        env._handson_post_physics_substep_callback = self._cb

    def _cb(self, index, count):
        f = self.env._physx_ground_truth_trace.latest_substep_fields(self.FIELDS)
        self.rows.append(f)

    def pop(self):
        rows, self.rows = self.rows, []
        return {k: np.stack([r[k] for r in rows]) for k in self.FIELDS} if rows else None

    def close(self):
        self.env._handson_post_physics_substep_callback = None
