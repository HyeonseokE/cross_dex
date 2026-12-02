#!/usr/bin/env python
"""ours: run the common evaluator (DexVerse baselines/lerobot_dp/eval_lerobot.py) UNCHANGED with the M2 policy server
(m2_server.py, DexLatent venv) and a privileged scene observation for the oracle M2 (RSS2027 compgen oracle, 2026-11-28).

The evaluator file is executed as a module (not edited); before its main() runs, two of its functions are wrapped:
  start_server  -> its Popen of policy_server.py is replaced by m2_server.py (as shared_eval/pi05/run_eval_shared.py)
  observe       -> the message gets, besides the images and observation.state (unchanged):
     privileged.object_pose  object root pose (pos, quat wxyz) from scene.get_state(is_relative=True) = the pickle state frame
                             of the affordance labels (make_labels.py)
     privileged.target       functional target: success_marker position, or the nail head (hammer_target root pose,
                             NAIL_HEAD minus the nail joint, as make_labels.py)
     privileged.subtask      0 until lift onset, then 1. make_labels.py's rule (object 1 cm above its height at step 10 for 5
                             steps, from step 15), applied causally: it switches 4 steps after the labelled onset.
Everything else (restore of the recorded start, success probe, video, metrics.json) is the evaluator's own.

  source /workspace/codes/_setup/dexverse_env.sh DexVerse
  python eval_m2.py --demos <pkl> --ckpt <cell folder with server.json> --output_dir <dir> --headless [--episodes 0,1]
"""
import os
import runpy
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.environ.get("WORKSPACE", "/workspace")
EVALUATOR = os.path.join(os.environ.get("XLVLA_COMMON_DP", f"{WS}/codes/dexverse/DexVerse/baselines/lerobot_dp"), "eval_lerobot.py")
PYTHON = os.environ.get("XLVLA_DEXLATENT_PYTHON", f"{WS}/envs/dexverse/dexlatent/bin/python")
SERVER = os.path.join(HERE, "m2_server.py")
NAIL_HEAD = np.array([0.0, 0.0, 0.050 + 0.084])   # = affordance/make_labels.py

_Popen = subprocess.Popen


class _SwapServer(_Popen):
    def __init__(self, cmd, *a, **k):
        if isinstance(cmd, list) and len(cmd) > 1 and str(cmd[1]).endswith("policy_server.py"):
            cmd = [PYTHON, SERVER] + list(cmd[2:])
        super().__init__(cmd, *a, **k)


def _quat_R(q):  # wxyz
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Tracker:
    """per episode: object heights since the restore -> causal subtask"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.z, self.sub = [], 0

    def step(self, obj_z):
        self.z.append(obj_z); s = len(self.z) - 1; t = s - 4
        if not self.sub and t >= 15:
            ref = self.z[min(10, s)] + 0.01
            if all(h > ref for h in self.z[t:s + 1]):
                self.sub = 1
        return self.sub


def _np(x):
    return x.detach().cpu().numpy().astype(np.float64) if hasattr(x, "detach") else np.asarray(x, np.float64)


def privileged(env, tracker):
    st = env.scene.get_state(is_relative=True)
    obj = _np(st["rigid_object"]["object"]["root_pose"]).reshape(-1, 7)[0]
    art = st.get("articulation", {})
    if "hammer_target" in art:
        nail = _np(art["hammer_target"]["root_pose"]).reshape(-1, 7)[0]
        j = float(_np(art["hammer_target"]["joint_position"]).ravel()[0])
        target = _quat_R(nail[3:7]) @ (NAIL_HEAD - np.array([0.0, 0.0, j])) + nail[:3]
    else:
        target = _np(st["rigid_object"]["success_marker"]["root_pose"]).reshape(-1, 7)[0, :3]
    sub = tracker.step(float(obj[2]))
    return obj, target, np.array([float(sub)])


if __name__ == "__main__":
    subprocess.Popen = _SwapServer
    sys.argv = [EVALUATOR] + sys.argv[1:]
    G = runpy.run_path(EVALUATOR, run_name="eval_m2_common")["main"].__globals__   # module ran up to its definitions
    tracker = Tracker()
    _observe, _restore = G["observe"], G["restore_episode"]

    def restore_episode(env, episode):
        tracker.reset()
        return _restore(env, episode)

    def observe(env, keys, order, refresh):
        message = _observe(env, keys, order, refresh)
        for k, v in zip(("object_pose", "target", "subtask"), privileged(env, tracker)):
            v = np.ascontiguousarray(v, np.float64)
            message[f"privileged.{k}"] = (v.shape, "float64", v.tobytes())
        return message

    G["observe"], G["restore_episode"] = observe, restore_episode
    try:
        G["main"]()
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        G["simulation_app"].close()
