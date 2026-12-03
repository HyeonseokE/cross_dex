"""Bimanual version of check_wrist_v1: dexverse_xlvla.wrist (v1, from the raw wrist joints + the bimanual calibration of
measure_wrist_bimanual.py) must give the same numbers as the DexVerse recorder's columns action.wrist_v1_rot6d /
observation.state.wrist_v1_rot6d for BOTH hands, and the inverse must return the recorded wrist actions.

  python -m dexverse_xlvla.check_wrist_v1_bimanual --wrist <wrist_calib_<task>.json> --dataset <LeRobot dataset dir> [...]
"""
import argparse
import glob
import json
import re

import numpy as np
import pandas as pd

from dexverse_xlvla.wrist import Wrist, v1_bimanual

ap = argparse.ArgumentParser()
ap.add_argument("--wrist", required=True)
ap.add_argument("--dataset", nargs="+", required=True)
ap.add_argument("--rows", type=int, default=400)
a = ap.parse_args()

calib_all = json.load(open(a.wrist))
bad = 0
for root in a.dataset:
    base = glob.glob(f"{root}/**/meta/info.json", recursive=True)[0].rsplit("/meta/", 1)[0]
    info = json.load(open(f"{base}/meta/info.json"))
    task_meta = json.load(open(f"{base}/meta/isaac_tasks.json"))
    hand = re.search(r"floating_([a-z]+)_bimanual", task_meta["robot_type"]).group(1)
    assert task_meta.get("wrist_convention") == "v1", f"{base}: no wrist_convention v1 in meta/isaac_tasks.json"
    calib = calib_all[hand]
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{base}/data/*/*.parquet"))])
    idx = np.linspace(0, len(df) - 1, min(a.rows, len(df))).astype(int)
    st = np.stack(df["observation.state"].to_numpy())[idx]
    ac = np.stack(df["action"].to_numpy())[idx]
    ws = np.stack(df["observation.state.wrist_v1_rot6d"].to_numpy())[idx]
    wa = np.stack(df["action.wrist_v1_rot6d"].to_numpy())[idx]
    f = info["features"]
    if f["action"]["names"] != calib["action_joints"]:
        raise ValueError(f"{base}: dataset action names differ from the calibration's action joints")
    for side in ("right", "left"):
        c = calib["sides"][side]
        w = Wrist(c, np.eye(4), v1=v1_bimanual(hand, side, c))
        wd = list(c["wrist_dims"])
        sd = [f["observation.state"]["names"].index(n) for n in c["action_joints"]]
        ca = [i for i, n in enumerate(f["action.wrist_v1_rot6d"]["names"]) if n.startswith(f"{side}_wrist_")]
        cs = [i for i, n in enumerate(f["observation.state.wrist_v1_rot6d"]["names"]) if n.startswith(f"{side}_wrist_")]
        assert len(ca) == 9 and len(cs) == 9, (side, ca, cs)
        e_s = np.abs(w.vec_from_joints(st[:, sd]) - ws[:, cs])
        e_a = np.abs(w.vec_from_actions(ac[:, wd]) - wa[:, ca])
        back = w.actions_from_vec(wa[:50, ca], q_init=w.joints(ac[0, wd]))
        e_b = np.abs(w.vec_from_actions(back) - wa[:50, ca])     # compared as poses (Euler triples are not unique)
        ok = max(e_s.max(), e_a.max(), e_b.max()) < 1e-4
        bad += not ok
        print(f"{hand:8s} {side:5s} {len(df)} frames, body {c['body']}, wrist action columns {[f['action']['names'][i] for i in wd]}\n"
              f"   state : pos {e_s[:, :3].max() * 1000:.4f} mm, rot6d {e_s[:, 3:].max():.6f}\n"
              f"   action: pos {e_a[:, :3].max() * 1000:.4f} mm, rot6d {e_a[:, 3:].max():.6f}\n"
              f"   decode: pos {e_b[:, :3].max() * 1000:.4f} mm, rot6d {e_b[:, 3:].max():.6f}   {'OK' if ok else 'MISMATCH'}", flush=True)
print("WRIST V1 BIMANUAL CHECK " + ("OK" if bad == 0 else f"FAILED ({bad})"))
