"""Wrist state / action of the teleop LeRobot sets re-expressed at the arm mounting face (RSS2027, 2026-11-25).

Images, finger joints and everything else of the source sets stay as they are; this only writes the two wrist vectors, one
parquet per <task>/<hand>, row-aligned to the source set by `index` (episode_index, frame_index kept):
  observation.state.wrist_mount  [x, y, z, rot6d]  wrist pose of the recorded wrist JOINTS   (observation.state[:6])
  action.wrist_mount             [x, y, z, rot6d]  wrist pose the wrist ACTION commands        (action[:6] -> joint targets)
Pose = dexverse_xlvla.wrist.Wrist.pose with load_wrists(mount=mount_flange.json): axes of the canonical wrist frame, origin at
the hand's arm mounting face, expressed in the simulator world frame of the task (same converter the policy data uses).
Checks per set (meta.json): joints -> vector -> joints round trip, action(t) vs state(t+1) distance, origin travel (not constant).

  python wrist_export.py --ckpt <any latent ckpt (hand models)> --wrist <dir with wrist_calib_<task>.json> --mount mount_flange.json
         --out <dir> [--task T1,T2] [--hands ...]        (dexlatent env; source sets: $XLVLA_TELEOP_ROOT)
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

HANDS = ["shadow", "inspire", "sharpa", "wuji", "allegro", "leap"]
NAMES = [f"wrist_{n}" for n in ("x", "y", "z", "r6d_0", "r6d_1", "r6d_2", "r6d_3", "r6d_4", "r6d_5")]


def main():
    ap = argparse.ArgumentParser()
    for k in ("ckpt", "wrist", "mount", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--task", default="Dexverse-GraspKettle-v0,Dexverse-GraspBleach-v0,Dexverse-GraspPan-v0"); ap.add_argument("--hands", nargs="*", default=HANDS)
    a = ap.parse_args()
    from dexverse_xlvla.check_hands import dataset_dir
    from dexverse_xlvla.eval_latent import load
    from dexverse_xlvla.wrist import load_wrists
    tr = load(a.ckpt); M = {h: tr.hand_models[h] for h in a.hands}; mount = json.load(open(a.mount)); rng = np.random.default_rng(0)
    for t in a.task.split(","):
        W = load_wrists(f"{a.wrist}/wrist_calib_{t}.json", M, mount=a.mount); os.makedirs(f"{a.out}/{t}", exist_ok=True)
        for h in a.hands:
            src = dataset_dir(t, h); info = json.load(open(f"{src}/meta/info.json")); w = W[h]
            df = pd.concat([pd.read_parquet(f, columns=["observation.state", "action", "episode_index", "frame_index", "index"])
                            for f in sorted(glob.glob(f"{src}/data/*/*.parquet"))]).sort_values("index").reset_index(drop=True)
            q = np.stack(df["observation.state"].to_numpy()).astype(np.float64)[:, :6]; act = np.stack(df["action"].to_numpy()).astype(np.float64)[:, :6]
            s, v = w.vec_from_joints(q), w.vec_from_actions(act)
            pick = np.sort(rng.choice(len(q), min(200, len(q)), replace=False)); back = np.stack([w.joints_from_vec(s[i:i + 1], q[i] + 0.01)[0] for i in pick])
            ep = df["episode_index"].to_numpy(); nxt = np.nonzero(ep[1:] == ep[:-1])[0]
            chk = {"frames": int(len(df)), "episodes": int(df["episode_index"].nunique()), "roundtrip_joint_max_rad": float(np.abs(back - q[pick]).max()),
                   "action_t_vs_state_t+1_mm_median": float(np.median(np.linalg.norm(v[nxt, :3] - s[nxt + 1, :3], axis=1)) * 1e3),
                   "action_t_vs_state_t_mm_median": float(np.median(np.linalg.norm(v[:, :3] - s[:, :3], axis=1)) * 1e3),
                   "origin_travel_mm": (np.ptp(s[:, :3], 0) * 1e3).round(1).tolist(), "state_mean_xyz": s[:, :3].mean(0).round(4).tolist()}
            out = df[["index", "episode_index", "frame_index"]].copy()
            out["observation.state.wrist_mount"] = list(s.astype(np.float32)); out["action.wrist_mount"] = list(v.astype(np.float32))
            out.to_parquet(f"{a.out}/{t}/{h}_right.parquet", index=False)
            json.dump({"task": t, "hand": h, "source_set": os.path.basename(src), "source_robot_type": info.get("robot_type"), "names": NAMES,
                       "wrist_joint_names": info["features"]["observation.state"]["names"][:6] if isinstance(info["features"]["observation.state"].get("names"), list) else None,
                       "mount_point_root_frame_m": mount[h]["point"], "mount_source": mount[h].get("source"), "wrist_calib": os.path.basename(f"{a.wrist}/wrist_calib_{t}.json"),
                       "check": chk}, open(f"{a.out}/{t}/{h}_right.meta.json", "w"), indent=1)
            print(t, h, chk, flush=True)


if __name__ == "__main__":
    main()
