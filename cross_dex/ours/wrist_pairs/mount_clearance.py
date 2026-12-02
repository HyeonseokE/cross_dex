"""Do the mount-side parts (forearm / flange, not in the DexVerse hand assets) touch the table or the kettle in the teleop
demos? (RSS2027, 2026-11-24)

Per hand, every episode and step of the GraspKettle teleop pickle: root-link world pose (same chain as dexverse_xlvla.wrist)
-> vertices of the parts (parts.json: root-link frame, 1e-4 m) and the mounting-face point (mount_flange.json).
Table top = lowest kettle vertex at step 10 of the episode (kettle settled on the table).
  table_mm   min over steps of (lowest part vertex z - table top)        < 0 = the part is below the table top
  kettle_mm  min over steps of nearest distance part vertex <-> kettle surface samples (5 mm contact threshold reported)
  face_mm    min over steps of (mounting-face point z - table top)        room left for the arm behind the face

  python mount_clearance.py --latent <model.pt> --wrist <wrist_calib.json> --mount mount_flange.json --parts parts.json --kettle kettle.json --json out.json
"""
import argparse
import json
import pickle

import numpy as np
from scipy.linalg import expm
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

TASK = "Dexverse-GraspKettle-v0"


def main():
    ap = argparse.ArgumentParser()
    for k in ("latent", "wrist", "mount", "parts"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--kettle", default="")
    ap.add_argument("--json", default=""); ap.add_argument("--task", default=TASK); ap.add_argument("--table", type=float, default=None, help="table top z (m); given = no kettle mesh (other tasks)"); ap.add_argument("--hands", nargs="*", default=["shadow", "inspire", "sharpa", "wuji", "allegro", "leap"])
    a = ap.parse_args()
    from dexverse_xlvla.eval_latent import load
    from dexverse_xlvla.replay import action_names, pkl_path
    from dexverse_xlvla.wrist import load_wrists
    tr = load(a.latent); W = load_wrists(a.wrist, {h: tr.hand_models[h] for h in a.hands}); P = json.load(open(a.parts))
    MP = {h: v["point"] for h, v in json.load(open(a.mount)).items() if not h.startswith("_")}
    kv = tree = None
    if a.table is None:
        K = json.load(open(a.kettle)); kv = np.array(K["v"], float).reshape(-1, 3) * 1e-4; kf = np.array(K["f"]).reshape(-1, 3)
        rng = np.random.default_rng(0); tri = kv[kf]; ar = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        pick = rng.choice(len(kf), 60000, p=ar / ar.sum()); u = rng.random((60000, 2)); s = u.sum(1) > 1; u[s] = 1 - u[s]
        ks = tri[pick, 0] + u[:, :1] * (tri[pick, 1] - tri[pick, 0]) + u[:, 1:] * (tri[pick, 2] - tri[pick, 0]); tree = cKDTree(ks)   # kettle frame
    out = {}
    for h in a.hands:
        w = W[h]; D = pickle.load(open(pkl_path(a.task, h), "rb")); names = action_names(a.task, h)
        pn = [n.replace(".", "_") for n in D["action_layout"]["robot_joint_names"]]; col = [pn.index(n.replace(".", "_")) for n in names[:6]]
        pv = [np.array(p["v"], float).reshape(-1, 3) * 1e-4 for p in P[h]["parts"]]; pv = np.concatenate(pv) if pv else np.zeros((0, 3)); rows = []
        for e, ep in enumerate(D["episodes"]):
            S = ep["states"]; jp = np.stack([np.asarray(s_["articulation"]["robot"]["joint_position"])[0] for s_ in S]).astype(np.float64)[:, col]
            ob = np.stack([np.asarray(s_["rigid_object"]["object"]["root_pose"])[0] for s_ in S]).astype(np.float64)
            def kT(x):
                T = np.eye(4); T[:3, :3] = Rotation.from_quat(x[[4, 5, 6, 3]]).as_matrix(); T[:3, 3] = x[:3]; return T
            t0 = min(10, len(S) - 1); K0 = kT(ob[t0]); table = a.table if a.table is not None else float((kv @ K0[:3, :3].T + K0[:3, 3])[:, 2].min())
            tz, kd, fz = [], [], []
            for t in range(len(jp)):
                qc = np.zeros(6); qc[w.perm] = jp[t]; R = np.eye(4)
                for s_, x in zip(w.S, qc):
                    R = R @ expm(s_ * x)
                R = R @ w.M; fz.append(float((R[:3, :3] @ MP[h] + R[:3, 3])[2] - table))
                if len(pv):
                    x = pv @ R[:3, :3].T + R[:3, 3]; tz.append(float(x[:, 2].min() - table))
                    Ki = np.linalg.inv(kT(ob[t])); kd.append(float(tree.query(x @ Ki[:3, :3].T + Ki[:3, 3])[0].min()) if tree is not None else float(np.linalg.norm(x - ob[t, :3], axis=1).min()))
            rows.append({"episode": e, "table_z": table, "steps": len(jp), "face_mm": min(fz) * 1e3, "face_t": int(np.argmin(fz)),
                         **({"table_mm": min(tz) * 1e3, "table_t": int(np.argmin(tz)), "kettle_mm": min(kd) * 1e3, "kettle_t": int(np.argmin(kd))} if len(pv) else {})})
        out[h] = rows; g = lambda k: np.array([r[k] for r in rows])   # noqa: E731
        msg = f"{h:8s} episodes {len(rows)}  face min/median {g('face_mm').min():7.1f} / {np.median(g('face_mm')):7.1f} mm"
        if len(pv):
            msg += (f"  | parts-table min/median {g('table_mm').min():7.1f} / {np.median(g('table_mm')):7.1f} mm, episodes < 0: {(g('table_mm') < 0).sum()}"
                    f"  | parts-kettle min/median {g('kettle_mm').min():6.1f} / {np.median(g('kettle_mm')):6.1f} mm, episodes < 5 mm: {(g('kettle_mm') < 5).sum()}")
        print(msg + f"  | table z {rows[0]['table_z']:.4f}" + ("  worst episodes (table): " + str([(r["episode"], round(r["table_mm"], 1)) for r in sorted(rows, key=lambda r: r["table_mm"])[:4]]) if len(pv) else ""), flush=True)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
