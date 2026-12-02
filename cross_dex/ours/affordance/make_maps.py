"""Hand-agnostic affordance maps on the object surface (RSS2027 affordance-guided, 2026-11-27).

Label format = 3-D affordance datasets (3D AffordanceNet, PIAD): a point cloud of the object and a score in [0, 1] per point,
one channel per affordance type. Two channels, from two different sources:
  contact      hand <-> object. Every finger-pad centre (and the palm origin) of every demo frame after lift onset is dropped
               on the surface; a pad closer than --tau counts as touching and adds a Gaussian (--sigma) around its foot point.
               Each hand's map is scaled to max 1, the six hands are averaged (a hand counts once), the result scaled to max 1.
               contact_loo[h] = the same without hand h (for held-out (hand, task) cells); functional_loo[h] likewise.
  functional   object <-> target. hammer: the surface near the nail head while the nail is being driven (demos);
               pan: the downward-facing surface resting on the stove in the last frame (demos); kettle / bleach: nothing touches, so a
               Gaussian around the surface point nearest to the benchmark's pour point (task definition, not demos).
Pad centres come from the colleague's hand model through wrist_pairs/task_f.py's cache (wrist pose in the object frame + finger
joints); nothing here is a measured contact. Object meshes are read from the task's USD and scaled by the task's object_scale.

  python make_maps.py --work <.../dexonomy/_work> [--assets <.../assets/dexverse/assets>] [--out <affordance_labels dir>]
"""
import argparse
import glob
import json
import os
import pickle
import sys
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

WS = os.environ.get("WORKSPACE", "/workspace")
TASKS = ["GraspKettle", "GraspBleach", "GraspPan", "FunctionalHammerStrike"]            # order of task_f.py's cache
SCALE = {"GraspKettle": 1.0, "GraspBleach": 1.7, "GraspPan": 1.0, "FunctionalHammerStrike": 1.2}   # object_scale of each task cfg (2026-11-27)
POUR = {"GraspKettle": (0.0, -0.13, 0.12), "GraspBleach": (0.0, -0.4, -0.03)}           # pour_goal_object_local_offset
NAIL_HEAD = np.array([0.0, 0.0, 0.050 + 0.084])   # nail_board.urdf: nail link frame at the board top (root + 0.05), head centre 0.084 above it


def load_mesh(usd, scale):
    from pxr import Usd, UsdGeom
    import trimesh
    st = Usd.Stage.Open(usd); root = st.GetDefaultPrim(); cache = UsdGeom.XformCache(); V, F, n0 = [], [], 0
    Rinv = np.linalg.inv(np.array(cache.GetLocalToWorldTransform(root)).T) if root else np.eye(4)   # express everything in the default prim's frame
    for p in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(p).ComputeVisibility() == "invisible" or "collision" in str(p.GetPath()).lower():
            continue
        m = UsdGeom.Mesh(p); pts = m.GetPointsAttr().Get(); cnt = m.GetFaceVertexCountsAttr().Get(); idx = m.GetFaceVertexIndicesAttr().Get()
        if not pts or not cnt:
            continue
        M = Rinv @ np.array(cache.GetLocalToWorldTransform(p)).T; v = np.c_[np.array(pts, np.float64), np.ones(len(pts))] @ M.T; k = 0
        for c in cnt:
            for j in range(1, c - 1):
                F.append((n0 + idx[k], n0 + idx[k + j], n0 + idx[k + j + 1]))
            k += c
        V.append(v[:, :3]); n0 += len(pts)
    V = np.concatenate(V) * scale; mesh = trimesh.Trimesh(V, np.array(F), process=False)
    return mesh, float(UsdGeom.GetStageMetersPerUnit(st)), str(UsdGeom.GetStageUpAxis(st))


def mat(p):
    p = np.asarray(p, np.float64).reshape(-1, 7); M = np.tile(np.eye(4), (len(p), 1, 1))
    M[:, :3, :3] = Rotation.from_quat(p[:, [4, 5, 6, 3]]).as_matrix(); M[:, :3, 3] = p[:, :3]; return M


def demo_points(path):
    """Per episode, in the object frame: nail-head positions while the nail is driven (hammer) and the world pose of the last frame."""
    warnings.filterwarnings("ignore"); D = pickle.load(open(path, "rb")); nail = []; last = []
    for e in D["episodes"]:
        S = e["states"]; obj = mat(np.stack([np.asarray(s["rigid_object"]["object"]["root_pose"]).reshape(7) for s in S])); last.append(obj[-1])
        if "hammer_target" in S[0]["articulation"]:
            j = np.array([float(np.asarray(s["articulation"]["hammer_target"]["joint_position"]).ravel()[0]) for s in S]); mv = np.nonzero(np.abs(np.diff(j)) > 1e-4)[0]
            N = mat(np.stack([np.asarray(s["articulation"]["hammer_target"]["root_pose"]).reshape(7) for s in S]))
            for k in mv:                                                                   # frames just before each step the nail moves in
                head = N[k, :3, :3] @ (NAIL_HEAD - np.array([0, 0, j[k]])) + N[k, :3, 3]    # head travels down the joint axis
                nail.append(np.linalg.inv(obj[k])[:3, :3] @ head + np.linalg.inv(obj[k])[:3, 3])
    return os.path.basename(path), {"nail": np.array(nail).reshape(-1, 3), "last": np.array(last)}


def splat(P, tree, foot, sigma):
    """Sum of Gaussians around the foot points (surface point indices) -> one score per surface point."""
    acc = np.zeros(len(P))
    for f, c in zip(*np.unique(foot, return_counts=True)):
        nb = tree.query_ball_point(P[f], 3 * sigma); acc[nb] += c * np.exp(-((P[nb] - P[f]) ** 2).sum(1) / (2 * sigma ** 2))
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--assets", default=f"{WS}/assets/dexverse/assets")
    ap.add_argument("--pkl", default=f"{WS}/datasets/dexverse/teleop_pkl_bs1"); ap.add_argument("--out", default=f"{WS}/datasets/dexverse/affordance_labels")
    ap.add_argument("--points", type=int, default=6000); ap.add_argument("--sigma", type=float, default=0.008); ap.add_argument("--tau", type=float, nargs="+", default=[0.01, 0.02, 0.03])
    a = ap.parse_args(); sys.path.insert(0, a.work); import torch; import trimesh; import train_f_cmp as T
    C, tf = T.load_pd2(f"{a.work}/xwo"); from xwo_inspire.coupling import couple
    bridge = json.load(open(f"{a.work}/xwo_inspire/inspire_bridge.json")); bridge["mimic"] = {k: tuple(v) for k, v in bridge["mimic"].items()}; HANDS = list(C.HANDS) + ["inspire"]
    hands = [C.Hand(h, "cpu") for h in HANDS]; couple(hands[-1].fk, bridge["mimic"]); K = T.mount_K(f"{a.work}/mount_flange.json", hands, C, HANDS, bridge)
    D = np.load(f"{a.work}/task_f6/task_wrist.npz"); R = {"hands": HANDS, "sigma_m": a.sigma, "tau_m": a.tau, "tasks": {}}
    need = [f for t in ("GraspPan", "FunctionalHammerStrike") for f in sorted(glob.glob(f"{a.pkl}/*/Dexverse-{t}-v0/*_right.pkl"))]
    with Pool(8) as pool:
        DP = dict(pool.map(demo_points, need))
    for ti, t in enumerate(TASKS):
        usd = pickle.load(open(sorted(glob.glob(f"{a.pkl}/*/Dexverse-{t}-v0/*_shadow_right.pkl"))[0], "rb"))["usd_path"]; usd = a.assets + usd.split("/assets", 1)[1]
        mesh, mpu, up = load_mesh(usd, SCALE[t]); P, fi = trimesh.sample.sample_surface(mesh, a.points, seed=0); P = np.asarray(P); Nn = np.asarray(mesh.face_normals[fi]); tree = cKDTree(P)
        info = {"usd": usd.split("/assets/", 1)[-1], "scale": SCALE[t], "meters_per_unit": mpu, "up_axis": up, "bbox_m": [mesh.bounds[0].round(3).tolist(), mesh.bounds[1].round(3).tolist()], "hands": {}}
        maps = {tau: [] for tau in a.tau}
        for hi, (h, H) in enumerate(zip(HANDS, hands)):
            W, q, b = (D[f"{ti}_{hi}_{k}"] for k in ("W", "q", "b")); m = b >= 20; Pm = W[m].astype(np.float64) @ np.linalg.inv(K[hi])   # canonical palm frame in the object frame, frames after lift onset
            with torch.no_grad():
                fing, _, _ = H.features(torch.tensor(q[m][:, :H.dof]))
            pc = fing[:, :, :3].double().numpy()[:, H.valid]; pw = np.einsum("nij,nfj->nfi", Pm[:, :3, :3], pc) + Pm[:, None, :3, 3]
            cand = np.concatenate([pw, Pm[:, None, :3, 3]], 1); d, foot = tree.query(cand.reshape(-1, 3)); dd = d.reshape(cand.shape[:2])
            info["hands"][h] = {"frames": int(m.sum()), "pad_to_surface_mm_median": np.round(np.median(dd[:, :-1], 0) * 1e3, 1).tolist(), "palm_to_surface_mm_median": float(np.median(dd[:, -1]) * 1e3),
                                "touching_share": {f"{int(tau * 1e3)}mm": float((d < tau).mean()) for tau in a.tau}}
            for tau in a.tau:
                x = splat(P, tree, foot[d < tau], a.sigma); maps[tau].append(x / max(x.max(), 1e-9))
        out = {"points": P.astype(np.float32), "normals": Nn.astype(np.float32)}
        for tau in a.tau:
            M = np.array(maps[tau]); pooled = M.mean(0); out[f"contact_t{int(tau * 1e3)}"] = (pooled / pooled.max()).astype(np.float32)
            if tau == a.tau[len(a.tau) // 2]:
                out["contact"] = out[f"contact_t{int(tau * 1e3)}"]; out["contact_hand"] = M.astype(np.float32)
                loo = np.array([np.delete(M, i, 0).mean(0) for i in range(len(HANDS))]); out["contact_loo"] = (loo / loo.max(1, keepdims=True)).astype(np.float32)
                c = out["contact"]; info["contact_area_share"] = {"score>0.5": float((c > 0.5).mean()), "score>0.1": float((c > 0.1).mean())}
                info["loo_iou_at_0.3"] = {h: float(((out["contact_loo"][i] > 0.3) & (c > 0.3)).sum() / max(((out["contact_loo"][i] > 0.3) | (c > 0.3)).sum(), 1)) for i, h in enumerate(HANDS)}
                info["hand_vs_rest_iou_at_0.3"] = {h: float(((M[i] > 0.3) & (out["contact_loo"][i] > 0.3)).sum() / max(((M[i] > 0.3) | (out["contact_loo"][i] > 0.3)).sum(), 1)) for i, h in enumerate(HANDS)}
        def functional(skip=None):                                                   # skip = a hand whose demos must not be used (held-out cell)
            if t in POUR:
                d0, f0 = tree.query(np.array(POUR[t])); return np.exp(-((P - P[f0]) ** 2).sum(1) / (2 * 0.015 ** 2)), f"task definition: pour point, {d0 * 1e3:.0f} mm off the surface"
            files = [k for k in DP if f"Dexverse-{t}-v0" in k and (skip is None or f"_floating_{skip}_right" not in k)]
            if t == "GraspPan":
                x = np.zeros(len(P))
                for f in files:
                    for Tl in DP[f]["last"]:
                        z = (P @ Tl[:3, :3].T + Tl[:3, 3])[:, 2]; x += (z < z.min() + 0.004) & ((Nn @ Tl[:3, :3].T)[:, 2] < -0.5)   # facing down: the underside, not the inner floor 4 mm above it
                return x, "demos: downward-facing surface within 4 mm of the lowest point in the last frame"
            nail = np.concatenate([DP[k]["nail"] for k in files]); d, foot = tree.query(nail)
            return splat(P, tree, foot[d < 0.02], a.sigma), f"demos: nail head within 20 mm of the surface while the nail moves ({int((d < 0.02).sum())} of {len(d)} frames)"
        x, info["functional_source"] = functional(); out["functional"] = (x / x.max()).astype(np.float32); info["functional_area_share"] = {"score>0.5": float((out["functional"] > 0.5).mean())}
        fl = np.array([functional(h)[0] for h in HANDS]); out["functional_loo"] = (fl / fl.max(1, keepdims=True)).astype(np.float32); fn = out["functional"]
        info["functional_loo_iou_at_0.3"] = {h: float(((out["functional_loo"][i] > 0.3) & (fn > 0.3)).sum() / max(((out["functional_loo"][i] > 0.3) | (fn > 0.3)).sum(), 1)) for i, h in enumerate(HANDS)}
        info["overlap_contact_functional"] = float(((out["contact"] > 0.3) & (out["functional"] > 0.3)).mean())
        np.savez_compressed(f"{a.out}/map_{t}.npz", **out); R["tasks"][t] = info
        print(f"== {t}: {info['usd']} units {mpu} up {up} bbox {info['bbox_m']} | contact area >0.5 {info['contact_area_share']['score>0.5']:.3f} >0.1 {info['contact_area_share']['score>0.1']:.3f}"
              f" | functional >0.5 {info['functional_area_share']['score>0.5']:.3f} ({info['functional_source']}) | overlap {info['overlap_contact_functional']:.4f}"
              f" | functional without one hand IoU {min(info['functional_loo_iou_at_0.3'].values()):.2f}..{max(info['functional_loo_iou_at_0.3'].values()):.2f}")
        for h in HANDS:
            s = info["hands"][h]; print(f"   {h:8s} frames {s['frames']:5d} pad-to-surface median mm {s['pad_to_surface_mm_median']} palm {s['palm_to_surface_mm_median']:.0f} touching {s['touching_share']}"
                                        f" | this hand vs the other five IoU {info['hand_vs_rest_iou_at_0.3'][h]:.2f}, map without it IoU {info['loo_iou_at_0.3'][h]:.2f}")
    json.dump(R, open(f"{a.out}/maps_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
