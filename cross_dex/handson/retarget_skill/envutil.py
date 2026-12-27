"""PhysX env helpers for the retargeting track: construction for any HandsOn task / hand, seeded reset (re-entrant),
live object poses by recorded prim name (PhysX ground-truth trace), per-substep drive-target readback."""
import importlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R


def T7(p):
    p = np.asarray(p, dtype=np.float64)
    m = np.eye(4)
    m[:3, :3] = R.from_quat(p[[4, 5, 6, 3]]).as_matrix()
    m[:3, 3] = p[:3]
    return m


def pose7(m):
    q = R.from_matrix(m[:3, :3]).as_quat()
    return np.concatenate([m[:3, 3], q[[3, 0, 1, 2]]])


def pin_gpu():
    """Isaac on cuda:0 of CUDA_VISIBLE_DEVICES=<CROSSHAND_GPU>, Kit renderer on the same physical GPU."""
    gpu = os.environ.get('CROSSHAND_GPU')
    if gpu is None:
        return
    # Kit (Vulkan) device index of that GPU; differs from the CUDA index on some servers -> CROSSHAND_KIT_GPU
    kit = int(os.environ.get('CROSSHAND_KIT_GPU', gpu))
    from isaaclab.app import AppLauncher
    orig = AppLauncher._create_app

    def create_app(app, *a, **k):
        app._sim_app_config['active_gpu'] = kit
        app._sim_app_config['physics_gpu'] = 0
        app._sim_app_config['multi_gpu'] = False
        return orig(app, *a, **k)
    AppLauncher._create_app = create_app


def build_env(task, hand, build_dir, construction_seed, cameras=False):
    os.environ['CROSSHAND_HAND_TYPE'] = hand
    from handson.evaluation.task_contracts import configure, install_native_trace
    from handson.evaluation.cameras import install_launcher, install_native_camera_creation
    from handson.evaluation.native import construct
    from handson.tasks.registry import TASKS
    contract = configure(task, None)
    os.environ['CROSSHAND_HAND_TYPE'] = hand
    os.environ['HANDSON_BACKGROUND_MODE'] = 'off'
    os.environ['HANDSON_ISAACLAB_CACHE'] = str((Path(build_dir) / 'scene-cache').resolve())
    os.environ['HANDSON_ISAACLAB_DEFER_CAMERA_RENDER'] = '0' if cameras else '1'
    os.environ['HANDSON_ISAACLAB_REQUIRE_REAL_RECORDING_CAMERAS'] = '1' if cameras else '0'
    install_launcher()
    from handson.sim.isaaclab.abc_collection_env import HandsOnABCIsaacLabEnv
    install_native_camera_creation(HandsOnABCIsaacLabEnv)
    pin_gpu()
    adapter = TASKS[task].evaluation_adapter(None)
    if cameras:
        adapter.prepare_cameras()
    install_native_trace(task, Path(build_dir), None)
    adapter.prepare(Path(build_dir))
    env, wrapped, _ = construct(task, int(construction_seed))
    if cameras and not env._cameras:
        env._init_recording_cameras()
    return env, wrapped, contract


_ORIGIN_FN = {}


def reset_episode(task, env, wrapped, contract, seed, ep_out):
    """Seeded reset + native recording-origin settle. Re-entrant: task_contracts.initialize replaces the origin module's
    _contact_penetration_summary by a compiled copy, so restore the packaged original before every reset."""
    from handson.evaluation import task_contracts
    from handson.evaluation.task_contracts import initialize
    impl = json.loads((Path(task_contracts.__file__).with_name('origin_implementations.json')).read_text()).get(task)
    if impl and impl.get('module'):
        try:
            mod = importlib.import_module(impl['module'])
            if hasattr(mod, '_contact_penetration_summary'):
                _ORIGIN_FN.setdefault(task, mod._contact_penetration_summary)
                mod._contact_penetration_summary = _ORIGIN_FN[task]
        except Exception:
            pass
    Path(ep_out).mkdir(parents=True, exist_ok=True)
    for f in ('ORIGIN_IMPLEMENTATION.json', 'ORIGIN_PARAMETERS.json', 'CHECKER_LAYOUT_PATCH.json'):
        (Path(ep_out) / f).unlink(missing_ok=True)
    obs, info = env.reset(seed=int(seed))
    return initialize(env, wrapped, obs, info, contract, Path(ep_out))


class Objects:
    """Live task object poses (wxyz) by recorded prim name, from the PhysX ground-truth trace."""

    def __init__(self, env):
        self.trace = env._physx_ground_truth_trace
        self.bodies = [str(n) for n in self.trace.schema()['physx'].get('rigid_body_names', [])]
        self.arts = [e.name for e in self.trace.articulations]
        self.snap = None

    def refresh(self):
        self.snap = self.trace.snapshot()
        return self.snap

    def pose(self, kind, name):
        if kind == 'body':
            return np.asarray(self.snap['physx_task_rigid_body_state'])[self.bodies.index(name), :7].astype(np.float64)
        return np.asarray(self.snap['physx_task_articulation_root_state'])[self.arts.index(name), :7].astype(np.float64)

    def dof(self):
        v = self.snap.get('physx_task_articulation_dof_position')
        return None if v is None else np.asarray(v, dtype=np.float64)


def palm_world(env, side):
    from handson.eef52 import measured_palm_pose
    return measured_palm_pose(env, side)[0]


class SubstepRecorder:
    FIELDS = ('physx_robot_joint_target', 'physx_robot_joint_position', 'physx_robot_joint_velocity')

    def __init__(self, env):
        self.env = env
        self.rows = []
        env._handson_post_physics_substep_callback = self._cb

    def _cb(self, index, count):
        self.rows.append(self.env._physx_ground_truth_trace.latest_substep_fields(self.FIELDS))

    def pop(self):
        rows, self.rows = self.rows, []
        return {k: np.stack([r[k] for r in rows]) for k in self.FIELDS} if rows else None

    def close(self):
        self.env._handson_post_physics_substep_callback = None


def jdump(path, value):
    from handson.evaluation.readback import plain
    Path(path).write_text(json.dumps(plain(value), indent=2) + '\n')
