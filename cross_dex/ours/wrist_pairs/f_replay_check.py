"""ours: open-loop replay of a hand's own demos THROUGH the f-common wrist, as a policy would act (RSS2027, 2026-11-25).

Per pickle episode: actions -> the training vector of make_dataset_f.py ([EE_common 9 | finger latent 32]: mounting-face wrist of
the action terms, f on the clamped finger targets) -> back the way the evaluation session does it (shared_eval/pi05/session_server.py
wrist_f: fingers = D_h(z), wrist = EE_common o f(decoded fingers) o A^-1 -> wrist joints by IK -> action terms).
Writes the replay folder of dexverse_xlvla.replay (actions.npz, policy/server.json mode replay, replay.json) for the common
evaluator, and prints: the wrist action error against the recorded actions, the dataset rows against this script's vectors,
and how far f moves the wrist.

  XLVLA_WRIST_MOUNT=<mount_flange.json> python f_replay_check.py --task <Task> --hand <h> --ckpt <latent.pt> --wrist <calib dir> \
      --xwo <repo> --f <ckpt> --bridge <json> --out <dir> [--episodes 0-1] [--dataset <make_dataset_f out>]
"""
import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    for k in ("task", "hand", "ckpt", "wrist", "xwo", "f", "bridge", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--episodes", default="0-1"); ap.add_argument("--dataset", default=""); ap.add_argument("--no_f", action="store_true", help="control: recorded wrist actions, decoded fingers only")
    a = ap.parse_args(); a.out = os.path.abspath(a.out); mount = os.environ["XLVLA_WRIST_MOUNT"]
    from dexverse_xlvla.eval_latent import dec, enc, load
    from dexverse_xlvla.replay import action_names, episode_list, pkl_path
    from dexverse_xlvla.wrist import load_wrists
    from f_common import FCommon
    tr = load(a.ckpt); m = tr.hand_models[a.hand]; names = action_names(a.task, a.hand); idx = m.data_index(names)
    for ae in tr.autoencoders.values():
        ae.eval()
    w = load_wrists(f"{a.wrist}/wrist_calib_{a.task}.json", {a.hand: m})[a.hand]
    fc = FCommon({"xwo": a.xwo, "f": a.f, "bridge": a.bridge, "mount": mount}, {a.hand: m})
    src = pkl_path(a.task, a.hand); d = pickle.load(open(src, "rb")); eps = episode_list(a.episodes); os.makedirs(f"{a.out}/policy", exist_ok=True)
    data = None
    if a.dataset:
        data = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.dataset}/{a.task}/{a.hand}/data/*/*.parquet"))])
    actions, rep = {}, {}
    for k in eps:
        act = np.asarray(d["episodes"][k]["actions"], np.float64)
        qn = m.angles_to_normalized(torch.tensor(act[:, idx], dtype=torch.float32)).clamp(-1, 1)
        x = w.vec_from_actions(act[:, :6]); ee = fc.to_common(a.hand, x, fc.angles(a.hand, qn))          # training vector (wrist part)
        with torch.no_grad():
            z = enc(tr, a.hand, qn); qd = dec(tr, a.hand, z).clamp(-1, 1)
        ang = fc.angles(a.hand, qd); xb = fc.from_common(a.hand, ee, ang)                                  # inference side
        out = np.zeros_like(act); out[:, :6] = w.actions_from_vec(xb, q_init=w.joints(act[0, :6])); out[:, idx] = ang
        if a.no_f:
            out[:, :6] = act[:, :6]
        actions[k] = out.astype(np.float32)
        r = {"steps": len(act), "wrist_action_err_max": float(np.abs(out[:, :6] - act[:, :6]).max()),
             "wrist_pos_err_mm_max": float(np.linalg.norm(xb[:, :3] - x[:, :3], axis=1).max() * 1e3),
             "finger_err_rad_max": float(np.abs(out[:, idx] - act[:, idx]).max()),
             "f_shift_mm_mean": float(np.linalg.norm(ee[:, :3] - x[:, :3], axis=1).mean() * 1e3),
             "ee_range_m": np.ptp(ee[:, :3], axis=0).round(3).tolist()}
        if data is not None:
            row = np.stack(data[data["episode_index"] == k]["action"].to_numpy())
            r["dataset_rows"] = len(row); r["dataset_vs_script_max"] = float(np.abs(row[:len(ee), :9] - ee[:len(row)]).max()) if len(row) else None
        rep[k] = r; print(k, json.dumps(r), flush=True)
    np.savez(f"{a.out}/actions.npz", **{str(k): v for k, v in actions.items()})
    json.dump({"mode": "replay", "actions": f"{a.out}/actions.npz", "episodes": eps}, open(f"{a.out}/policy/server.json", "w"))
    json.dump({"src": a.hand, "dst": a.hand, "mode": "f-common", "ckpt": a.ckpt, "f": a.f, "episodes": eps, "frame_fit": fc.fit[a.hand],
               "max_steps": int(max(len(v) for v in actions.values())) + 120, "src_pkl": src, "demos": src, "check": rep},
              open(f"{a.out}/replay.json", "w"), indent=1)
    print(src)


if __name__ == "__main__":
    main()
