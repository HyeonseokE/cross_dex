"""t45 helpers on top of common.py (read-only import): env construction for t45_stir_pot with an optional CPU PhysX
pipeline whose Kit renderer stays on the pinned GPU (CROSSHAND_GPU) instead of Vulkan GPU 0."""
import os
from pathlib import Path

import numpy as np

import common

TASK = 't45_stir_pot'


def pin(env_cls):
    """common.pin_gpu, plus: CROSSHAND_KIT_GPU = Kit/Vulkan renderer index when it differs from the CUDA index
    (servers whose Vulkan/EGL order differs from CUDA order); in CPU mode also keep the renderer pinned."""
    kit = os.environ.get('CROSSHAND_KIT_GPU')
    gpu = os.environ.get('CROSSHAND_GPU')
    if kit is not None and os.environ.get('CROSSHAND_DEVICE') != 'cpu':
        from isaaclab.app import AppLauncher
        orig = AppLauncher._create_app

        def create_app(app, *a, **k):
            app._sim_app_config['active_gpu'] = int(kit)
            app._sim_app_config['physics_gpu'] = 0
            app._sim_app_config['multi_gpu'] = False
            return orig(app, *a, **k)
        AppLauncher._create_app = create_app
        return
    common.pin_gpu(env_cls)
    if os.environ.get('CROSSHAND_DEVICE') == 'cpu' and gpu is not None:
        from isaaclab.app import AppLauncher
        orig = AppLauncher._create_app

        def create_app(app, *a, **k):
            app._sim_app_config['active_gpu'] = int(gpu)
            app._sim_app_config['physics_gpu'] = 0
            app._sim_app_config['multi_gpu'] = False
            return orig(app, *a, **k)
        AppLauncher._create_app = create_app


def build_env(hand, out, construction_seed=0, cameras=True):
    """Same path as common.build_env, for TASK, with pin()."""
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
    from handson.sim.isaaclab.b320_bimanual_env import HandsOnB320BimanualIsaacLabEnv
    from handson.sim.isaaclab.abc_collection_env import HandsOnABCIsaacLabEnv
    install_native_camera_creation(HandsOnABCIsaacLabEnv)
    pin(HandsOnB320BimanualIsaacLabEnv if os.environ.get('CROSSHAND_DEVICE') == 'cpu' else HandsOnABCIsaacLabEnv)
    adapter = TASKS[TASK].evaluation_adapter(None)
    if cameras:
        adapter.prepare_cameras()
    install_native_trace(TASK, Path(out), None)
    adapter.prepare(Path(out))
    env, wrapped, _ = construct(TASK, construction_seed)
    if cameras and not env._cameras:
        env._init_recording_cameras()
    return env, wrapped, contract


def poses(env):
    """dutch_oven, spoon world poses (wxyz)."""
    return np.asarray(env._pose('dutch_oven'), float).copy(), np.asarray(env._pose('spoon'), float).copy()
