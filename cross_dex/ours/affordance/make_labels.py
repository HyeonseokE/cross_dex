"""Hand-agnostic affordance labels from the teleop demos (RSS2027 affordance-guided, 2026-11-27).

Per frame of every teleop episode (4 single-hand tasks x 6 hands x 50 demos), in the WORLD frame of the recorded states:
  subtask          0 = "grasp the <object>" (before lift onset), 1 = after it ("lift ..." / "strike the nail with the hammer")
  contact_pt       contact affordance: the task's grasp region centre (object frame, pooled over the hands) moved with the object
  contact_pt_loo   same, pooled WITHOUT this episode's hand (for held-out (hand, task) cells)
  tool_pt          functional affordance on the held object: the point the benchmark's own success rule measures (FUNC below,
                   copied from DexVerse tasks/config/functional/*_cfg.py, 2026-11-27): kettle spout / bleach mouth / pan origin /
                   hammer striking-face centre
  target_pt        functional affordance on the target: the task's success_marker (pour goal over the mug / stove burner) or the nail head
Printed check per cell: the smallest tool-to-target distance of each episode (xy for the pour-style tasks, 3-D for the hammer) -
every demo is a success, so it has to fall inside the task's success threshold.
Lift onset = wrist_pairs/task_f.py's rule: first step (>= 15) the object is 1 cm above its height at step 10 for 5 steps.
Grasp region centres come from wrist_pairs/grasp_strategy.py (grasp_points.npz: pinch centre at lift onset in the object frame).
Nothing here is a measured contact: the pickles hold no contact data.

  python make_labels.py [--pkl <teleop_pkl root>] [--grasp <grasp_points.npz>] [--out <dir>] [--workers 8]
"""
import argparse
import glob
import json
import os
import pickle
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.spatial.transform import Rotation

WS = os.environ.get("WORKSPACE", "/workspace")
TASKS = {"GraspKettle": "kettle", "GraspBleach": "bleach bottle", "GraspPan": "pan", "FunctionalHammerStrike": "hammer"}
HANDS = ["shadow", "inspire", "sharpa", "wuji", "allegro", "leap"]
# tool point in the object's root frame (m), success threshold (m), and what the benchmark asks for
FUNC = {"GraspKettle": ((0.0, -0.13, 0.12), 0.05, "pour the kettle over the mug"),                 # pour_goal_object_local_offset, pour_goal_xy_threshold
        "GraspBleach": ((0.0, -0.4, -0.03), 0.02, "pour the bleach bottle at the goal"),
        "GraspPan": ((0.0, 0.0, 0.0), 0.025, "place the pan on the stove"),
        "FunctionalHammerStrike": ((-0.0203 * 1.2, 0.1303 * 1.2, 0.0141 * 1.2), 0.04, "strike the nail with the hammer")}  # face_center_unscaled x object_scale, face_lateral_max
NAIL_HEAD = (0.0, 0.0, 0.050 + 0.084)   # nail_board.urdf: the nail link starts at the board top (root + 0.05) and nail_head_local_offset is in the nail link frame; the joint value moves it down


def mat(p):
    p = np.asarray(p, np.float64).reshape(-1, 7); M = np.tile(np.eye(4), (len(p), 1, 1))
    M[:, :3, :3] = Rotation.from_quat(p[:, [4, 5, 6, 3]]).as_matrix(); M[:, :3, 3] = p[:, :3]; return M  # pickle quaternion = (w, x, y, z)


def lift_onset(z):
    up = z > z[min(10, len(z) - 1)] + 0.01
    for t in range(15, len(z) - 4):
        if up[t:t + 5].all():
            return t
    return -1


def extract(path):
    warnings.filterwarnings("ignore"); D = pickle.load(open(path, "rb")); eps = []
    for e in D["episodes"]:
        S = e["states"]; obj = np.stack([np.asarray(s["rigid_object"]["object"]["root_pose"]).reshape(7) for s in S])
        rob = np.stack([np.concatenate([np.asarray(s["articulation"]["robot"]["root_pose"]).reshape(7)[:3],
                                        np.asarray(s["articulation"]["robot"]["joint_position"]).reshape(-1)[:3]]) for s in S])
        bq = np.asarray(S[0]["articulation"]["robot"]["root_pose"]).reshape(7)[[4, 5, 6, 3]]                 # the translation joints live in the (possibly rotated) base frame
        r = {"obj": obj, "rob": rob, "base_R": Rotation.from_quat(bq).as_matrix(), "lift": lift_onset(obj[:, 2]), "success": bool(e["success"]), "n_act": len(e["actions"]),
             "marker": None if "success_marker" not in S[0]["rigid_object"] else np.stack([np.asarray(s["rigid_object"]["success_marker"]["root_pose"]).reshape(7)[:3] for s in S])}
        tg = S[0]["articulation"].get("hammer_target")
        if tg is not None:
            j = np.array([float(np.asarray(s["articulation"]["hammer_target"]["joint_position"]).ravel()[0]) for s in S]); dj = np.abs(j - j[0])
            r["nail"] = np.stack([np.asarray(s["articulation"]["hammer_target"]["root_pose"]).reshape(7) for s in S])
            r["strike"] = int(np.argmax(dj > 0.1 * dj.max())) if dj.max() > 1e-3 else -1; r["nail_q"] = j
        eps.append(r)
    return os.path.basename(path), eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default=f"{WS}/datasets/dexverse/teleop_pkl_bs1")
    ap.add_argument("--grasp", default=f"{WS}/datasets/dexverse/grasp_taxonomy/dexonomy/_work/grasp_strategy/grasp_points.npz")
    ap.add_argument("--out", default=f"{WS}/datasets/dexverse/affordance_labels")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); G = np.load(a.grasp); files = {}
    for t in TASKS:
        for h in HANDS:
            hit = sorted(glob.glob(f"{a.pkl}/*/Dexverse-{t}-v0/Dexverse-{t}-v0_*_floating_{h}_right.pkl")); assert len(hit) == 1, (t, h, hit); files[t, h] = hit[0]
    with Pool(a.workers) as pool:
        E = dict(pool.map(extract, list(files.values())))
    E = {k: E[os.path.basename(v)] for k, v in files.items()}; meta = {"frame": "world (as recorded in the pickle states)", "tasks": {}}; frames = 0
    for t, noun in TASKS.items():
        hm = {h: G[f"{t}|{h}|c"].mean(0) for h in HANDS}; c = np.mean(list(hm.values()), 0)                   # each hand counts once
        loo = {h: np.mean([hm[k] for k in HANDS if k != h], 0) for h in HANDS}
        rad = float(np.mean([np.linalg.norm(G[f"{t}|{h}|c"] - c, axis=1).mean() for h in HANDS]))
        m = {"contact_centre_obj_m": c.tolist(), "contact_radius_m": rad, "contact_centre_loo_obj_m": {h: v.tolist() for h, v in loo.items()},
             "loo_shift_mm": {h: float(np.linalg.norm(loo[h] - c) * 1e3) for h in HANDS},
             "subtasks": [f"grasp the {noun}", FUNC[t][2]], "tool_pt_obj_m": list(FUNC[t][0]), "success_threshold_m": FUNC[t][1], "hands": {}}
        tool = np.array(FUNC[t][0])
        for h in HANDS:
            out = {k: [] for k in ("episode", "step", "subtask", "obj_pose", "contact_pt", "contact_pt_loo", "tool_pt", "target_pt")}; chk = []; nolift = 0; fmin = []
            for ei, e in enumerate(E[t, h]):
                n = len(e["obj"]); T = mat(e["obj"]); L = e["lift"]; nolift += L < 0
                out["episode"].append(np.full(n, ei)); out["step"].append(np.arange(n)); out["subtask"].append((np.arange(n) >= L).astype(np.int8) if L >= 0 else np.zeros(n, np.int8))
                out["obj_pose"].append(e["obj"]); out["contact_pt"].append(T[:, :3, :3] @ c + T[:, :3, 3]); out["contact_pt_loo"].append(T[:, :3, :3] @ loo[h] + T[:, :3, 3])
                out["tool_pt"].append(T[:, :3, :3] @ tool + T[:, :3, 3])
                if "nail" in e:
                    N = mat(e["nail"]); out["target_pt"].append(np.einsum("nij,nj->ni", N[:, :3, :3], np.array(NAIL_HEAD) - np.c_[np.zeros((n, 2)), e["nail_q"]]) + N[:, :3, 3]); fmin.append(np.linalg.norm(out["tool_pt"][-1] - out["target_pt"][-1], axis=1).min())
                else:
                    out["target_pt"].append(e["marker"]); fmin.append(np.linalg.norm((out["tool_pt"][-1] - e["marker"])[:, :2], axis=1).min())
                if L >= 0:
                    chk.append(np.linalg.norm(out["contact_pt"][-1][L] - (e["rob"][L, :3] + e["base_R"] @ e["rob"][L, 3:])))   # region centre to the hand base at lift onset
            out = {k: np.concatenate(v) for k, v in out.items()}; np.savez_compressed(f"{a.out}/{t}_{h}.npz", **out); frames += len(out["step"])
            lifts = [e["lift"] for e in E[t, h] if e["lift"] >= 0]; strikes = [e["strike"] for e in E[t, h] if e.get("strike", -1) > 0]
            m["hands"][h] = {"episodes": len(E[t, h]), "frames": int(len(out["step"])), "actions": int(sum(e["n_act"] for e in E[t, h])), "no_lift": int(nolift),
                             "lift_step_mean": float(np.mean(lifts)), "lift_frac_mean": float(np.mean([e["lift"] / len(e["obj"]) for e in E[t, h] if e["lift"] >= 0])),
                             "subtask1_share": float(out["subtask"].mean()), "centre_to_hand_base_mm": [float(np.mean(chk) * 1e3), float(np.std(chk) * 1e3)],
                             "strike_after_lift_steps": float(np.mean([e["strike"] - e["lift"] for e in E[t, h] if e.get("strike", -1) > 0 and e["lift"] >= 0])) if strikes else None,
                             "tool_to_target_min_mm": [float(np.mean(fmin) * 1e3), float(np.max(fmin) * 1e3)], "inside_threshold": int(np.sum(np.array(fmin) <= FUNC[t][1]))}
            s = m["hands"][h]; print(f"{t:24s} {h:8s} ep {s['episodes']} frames {s['frames']} actions {s['actions']} no-lift {s['no_lift']} lift at {s['lift_frac_mean']:.2f} "
                                     f"subtask1 {s['subtask1_share']:.2f} centre-to-base {s['centre_to_hand_base_mm'][0]:.0f} +- {s['centre_to_hand_base_mm'][1]:.0f} mm | tool-to-target min {s['tool_to_target_min_mm'][0]:.0f} (worst {s['tool_to_target_min_mm'][1]:.0f}) mm, {s['inside_threshold']}/50 inside {FUNC[t][1] * 1e3:.0f} mm"
                                     + (f" strike {s['strike_after_lift_steps']:.0f} steps after lift" if strikes else ""), flush=True)
        meta["tasks"][t] = m; print(f"== {t}: contact radius {rad * 1e3:.1f} mm, leave-one-hand-out shift {max(m['loo_shift_mm'].values()):.1f} mm max"
                                    f", tool point {np.round(tool * 1e3, 1).tolist()} mm", flush=True)
    meta["frames"] = frames; json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1); print("total frames", frames, "->", a.out)


if __name__ == "__main__":
    main()
