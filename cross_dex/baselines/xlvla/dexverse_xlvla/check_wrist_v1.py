"""Check that dexverse_xlvla.wrist (XLVLA_WRIST_CONVENTION=v1, from the raw wrist joints + the measured calibration) gives
the same numbers as the DexVerse recorder's own columns (action.wrist_v1_rot6d / observation.state.wrist_v1_rot6d,
DexVerse docs/wrist_convention.md), and that the inverse returns the recorded wrist actions.

  XLVLA_WRIST_CONVENTION=v1 python -m dexverse_xlvla.check_wrist_v1 --wrist <wrist_calib_<task>.json> \
      --dataset <LeRobot dataset dir of one hand> [<another> ...]
"""
import argparse
import glob
import json
import re

import numpy as np
import pandas as pd

from dexverse_xlvla.hands import CanonicalHandModel
from dexverse_xlvla.wrist import load_wrists

ap = argparse.ArgumentParser()
ap.add_argument("--wrist", required=True)
ap.add_argument("--dataset", nargs="+", required=True)
ap.add_argument("--rows", type=int, default=400)
a = ap.parse_args()

bad = 0
for root in a.dataset:
    info = json.load(open(glob.glob(f"{root}/**/meta/info.json", recursive=True)[0]))
    base = glob.glob(f"{root}/**/meta/info.json", recursive=True)[0].rsplit("/meta/", 1)[0]
    task_meta = json.load(open(f"{base}/meta/isaac_tasks.json"))
    hand = re.search(r"floating_([a-z]+)_right", task_meta["robot_type"]).group(1)
    assert task_meta.get("wrist_convention") == "v1", f"{base}: no wrist_convention v1 in meta/isaac_tasks.json"
    w = load_wrists(a.wrist, {hand: CanonicalHandModel(hand)})[hand]
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{base}/data/*/*.parquet"))])
    idx = np.linspace(0, len(df) - 1, min(a.rows, len(df))).astype(int)
    st = np.stack(df["observation.state"].to_numpy())[idx]
    ac = np.stack(df["action"].to_numpy())[idx]
    ws = np.stack(df["observation.state.wrist_v1_rot6d"].to_numpy())[idx][:, :9]
    wa = np.stack(df["action.wrist_v1_rot6d"].to_numpy())[idx][:, :9]
    names = info["features"]["action"]["names"]
    e_s = np.abs(w.vec_from_joints(st[:, :6]) - ws)
    e_a = np.abs(w.vec_from_actions(ac[:, :6]) - wa)
    back = w.actions_from_vec(wa[:50], q_init=w.joints(ac[0, :6]))
    e_b = np.abs(w.vec_from_actions(back) - wa[:50])     # compared as poses (Euler triples are not unique)
    ok = max(e_s[:, :3].max(), e_a[:, :3].max(), e_b[:, :3].max()) < 1e-4 and max(e_s[:, 3:].max(), e_a[:, 3:].max(), e_b[:, 3:].max()) < 1e-4
    bad += not ok
    print(f"{hand:8s} {len(df)} frames, wrist action columns {names[:6]}\n"
          f"   state : pos {e_s[:, :3].max() * 1000:.4f} mm, rot6d {e_s[:, 3:].max():.6f}\n"
          f"   action: pos {e_a[:, :3].max() * 1000:.4f} mm, rot6d {e_a[:, 3:].max():.6f}\n"
          f"   decode: pos {e_b[:, :3].max() * 1000:.4f} mm, rot6d {e_b[:, 3:].max():.6f}   {'OK' if ok else 'MISMATCH'}", flush=True)
print("WRIST V1 CHECK " + ("OK" if bad == 0 else f"FAILED ({bad})"))
