"""Hand-agnostic closed-loop skill library (ASPIRE-style code-as-policy) for the HandsOn bimanual PhysX envs.

Skills are generators: an arm program does `res = yield from skill(arm, ...)`. Every yield hands one command
(palm goal 4x4 world, hand20 joint targets, speed) to the runner and receives the next observation (Obs).
Each skill checks its postcondition and returns a Result(ok, cause, data) instead of continuing blindly.
Status: see LIBRARY.md (proposed / verified).
"""
from .core import Obs, Arm, Result, Runner, pose_T, T_pose, step_towards, pose_err, align  # noqa: F401
