"""Write dexjoco_actuator_joints.json: for every DexJoCo-X hand and side, the joint each finger actuator drives, in actuator
order, read from the compiled MuJoCo models (actuator_trnid) of all six tasks (they must agree). Run with the DexJoCo-X
environment from the DexJoCo-X root:  python <this file>

Why (2026-11-27): the XL-VLA hand models list joints in the state (qpos) order of the contracts, which differs from the
actuator order for LEAP (both sides: actuator i drives joint "i", qpos order 1, 0, 2, 3, 5, 4, ...) and the left Allegro
(actuators ff, mf, rf, th; qpos rf, mf, ff, th). Feeding actuator targets "as is" would scramble those hands' joints.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "evaluation")
from runtime import PROTOCOL, Runtime  # noqa: E402

out = {}
for task in PROTOCOL["tasks"]:
    for hand in PROTOCOL["hands"]:
        rt = Runtime(task, hand, PROTOCOL["test_scene_seeds"][task][0], "arm40_v1", "native", render=False)
        m = rt.m
        for side, ids in rt.e._native_ctrl_ids.items():
            pre = f"benchhand_{side}_native_"
            joints = [m.joint(int(m.actuator_trnid[int(i), 0])).name[len(pre):] for i in ids]
            if not np.allclose(m.actuator_ctrlrange[ids], [m.jnt_range[int(m.actuator_trnid[int(i), 0])] for i in ids], atol=1e-3):
                raise ValueError(f"{task}/{hand}/{side}: actuator range != joint range")
            key = f"{hand}/{side}"
            if key in out and out[key] != joints:
                raise ValueError(f"{key}: actuator joints differ between tasks")
            out[key] = joints
        rt.close()
path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "dexjoco_actuator_joints.json")
path.write_text(json.dumps(out, indent=1))
print("wrote", path, len(out), "hand/sides")
