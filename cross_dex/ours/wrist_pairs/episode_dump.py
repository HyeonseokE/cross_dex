"""One teleop episode with the wrist re-expressed at the arm mounting face (RSS2027, 2026-11-24).

Per hand: episode --episode of the GraspKettle teleop pickle -> per step the root-link world pose, the link poses in the
root frame (same FK as the hand model), the kettle pose, and the policy-side wrist vector [x, y, z, rot6d] with the old
origin (pinch point of the canonical frame) and the new one (dexverse_xlvla.wrist.load_wrists(mount=...)).
Checks printed per hand: (1) joints -> new vector -> joints round trip, (2) new origin - old origin is the same fixed
vector in the wrist frame at every step, (3) new origin moves (not constant), (4) fingertips of this FK vs the hand model.

  python episode_dump.py --latent <model.pt> --wrist <wrist_calib_<task>.json> --mount mount_flange.json --out ep.json
"""
import argparse
import json
import pickle

import numpy as np
import torch
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

TASK = "Dexverse-GraspKettle-v0"
HANDS = ["shadow", "inspire", "sharpa", "wuji", "allegro", "leap"]


def main():
    ap = argparse.ArgumentParser()
    for k in ("latent", "wrist", "mount", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--episode", type=int, default=0); ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args()
    from HandLatent.kinematics import axis_angle_to_matrix
    from dexverse_xlvla.eval_latent import load
    from dexverse_xlvla.replay import action_names, pkl_path
    from dexverse_xlvla.wrist import load_wrists
    tr = load(a.latent); M = {h: tr.hand_models[h] for h in HANDS}
    Wo = load_wrists(a.wrist, M); Wn = load_wrists(a.wrist, M, mount=a.mount); res = {}
    for h in HANDS:
        m = M[h]; D = pickle.load(open(pkl_path(TASK, h), "rb")); names = action_names(TASK, h)
        pn = [n.replace(".", "_") for n in D["action_layout"]["robot_joint_names"]]; col = [pn.index(n.replace(".", "_")) for n in names]
        S = D["episodes"][a.episode]["states"]
        jp = np.stack([np.asarray(s["articulation"]["robot"]["joint_position"])[0] for s in S]).astype(np.float64)[:, col]
        ob = np.stack([np.asarray(s["rigid_object"]["object"]["root_pose"])[0] for s in S]).astype(np.float64)
        vo, vn = Wo[h].vec_from_joints(jp[:, :6]), Wn[h].vec_from_joints(jp[:, :6])
        back = Wn[h].joints_from_vec(vn, jp[0, :6]); Po, Pn = [Wo[h].pose(q) for q in jp[:, :6]], [Wn[h].pose(q) for q in jp[:, :6]]
        d = np.stack([(np.linalg.inv(o) @ n)[:3, 3] for o, n in zip(Po, Pn)])
        idx = m.data_index(names); qn = m.angles_to_normalized(torch.tensor(jp[:, :len(names)][:, idx], dtype=torch.float32)).clamp(-1, 1)
        links = [m.root_link] + [m.joint_specs[j].child for j in m.traversal_order]; fr = []; tipchk = 0.0
        for t in range(0, len(jp), a.stride):
            w = Wn[h]; qc = np.zeros(6); qc[w.perm] = jp[t, :6]; R = np.eye(4)
            for s_, x in zip(w.S, qc):
                R = R @ expm(s_ * x)
            R = R @ w.M                                                        # root link world pose
            ang = m._normalized_to_all_joint_angles(qn[t:t + 1].double()); T = {m.root_link: torch.eye(4, dtype=torch.float64)}
            for j in m.traversal_order:
                s_ = m.joint_specs[j]; J = torch.eye(4, dtype=torch.float64)
                if s_.kind == "revolute":
                    J[:3, :3] = axis_angle_to_matrix(s_.axis.double().unsqueeze(0), ang[j].double())[0]
                T[s_.child] = T[s_.parent] @ s_.origin_transform.double() @ J
            tips, _, _ = m._raw(qn[t:t + 1])
            tipchk = max(tipchk, max(float((T[l][:3, 3] - tips[0, i].double()).norm()) for i, l in enumerate(m.tip_links)))
            K = np.eye(4); K[:3, :3] = Rotation.from_quat(ob[t][[4, 5, 6, 3]]).as_matrix(); K[:3, 3] = ob[t, :3]
            fr.append({"t": t, "root": np.round(R, 5).flatten().tolist(), "obj": np.round(K, 5).flatten().tolist(),
                       "T": [[round(float(x), 5) for x in T[l][:3].flatten()] for l in links],
                       "old": np.round(vo[t], 4).tolist(), "new": np.round(vn[t], 4).tolist()})
        chk = {"roundtrip_joint_max": float(np.abs(back - jp[:, :6]).max()), "offset_mm": (d.mean(0) * 1e3).round(2).tolist(), "offset_std_mm": float(d.std(0).max() * 1e3),
               "new_origin_travel_mm": float(np.ptp(vn[:, :3], 0).max() * 1e3), "old_origin_travel_mm": float(np.ptp(vo[:, :3], 0).max() * 1e3), "fk_tip_max_mm": tipchk * 1e3}
        res[h] = {"links": links, "frames": fr, "steps": len(jp), "check": chk, "names": names[:6], "pkl": pkl_path(TASK, h).split("/")[-1]}
        print(h, "steps", len(jp), "frames", len(fr), chk, flush=True)
    json.dump({"task": TASK, "episode": a.episode, "hands": res}, open(a.out, "w"), separators=(",", ":"))


if __name__ == "__main__":
    main()
