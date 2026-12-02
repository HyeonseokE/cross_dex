"""Independent USD forward-kinematics check of the bimanual mounting-face wrist files, both hands (2026-11-26).

The bimanual files of HF Dexverse-CSI/cross-dex-hand-mount (wrist/<bimanual task>/<hand>_{right,left}.parquet, made by
code/wrist_export_bimanual.py) move the wrist origin with a data-only rule: new = pinch-origin vector - R c, c fitted from the
single-arm right hand, and for the left hand c_left = diag(1, 1, -1) c_right (assumed z-mirror). This script checks the files
against the simulator assets, without any of our wrist calibration (same idea as code/verify_wrist_usd_fk.py for the single-arm
right hand):

1. Mount point of each side in its own root-link frame, from the bimanual USD:
   right = the point of code/mount_flange.json (manufacturer face, right-hand root-link frame);
   left  = the same physical point carried over by the reflection that maps the RIGHT hand's root-link geometry onto the LEFT
           hand's root-link geometry (meshes of the root link and the links fixed to it, both read from the bimanual USD;
           best of the 48 signed axis permutations with det -1 + translation, nearest-neighbour fit). So the left point comes
           from the left hand's own asset, not from the z-mirror assumption.
2. FK from the six floating wrist joints of that side (joint frames and axes read with pxr) to the root link, then to that point.
3. Rigid fit (robot base pose in the task world, unknown here) of the FK points onto the exported origins of every frame;
   residual = distance after the fit. Axis drift = change over the set of (exported canonical frame) relative to (root link).
   A file is correct when the residual is ~0 (the exported origin is exactly that point of the root link) and the drift is ~0.
4. If it is not, the data itself tells which root-link point the file used (linear least squares given the fitted base
   rotation), reported next to the USD point.

  python verify_mount_bimanual_usd.py --usd <robot_agents dir> --demos <dv-demos-v0 local dir> --mount <cross-dex-hand-mount dir>
         [--tasks ...] [--hands ...] [--frames 3000] [--out report.json]
"""
import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial import cKDTree

TASKS = {"OpenFlatFolder": ("articulation", "Dexverse-OpenFlatFolder-v1"), "SlideUtilityKnife": ("articulation", "Dexverse-SlideUtilityKnife-v1"),
         "BimanualLiftTray": ("bimanual", "Dexverse-BimanualLiftTray-v0"), "BimanualLiftCarton": ("bimanual", "Dexverse-BimanualLiftCarton-v0")}
HANDS = ["allegro", "inspire", "leap", "shadow", "sharpa", "wuji"]
USD_BI = {"allegro": "allegro/floating_allegro_hand_bimanual/floating_allegro_hand_bimanual.usd",
          "inspire": "inspire/floating_inspire_hand_bimanual/floating_inspire_hand_bimanual.usd",
          "leap": "leap/usd/bimanual_leap/bimanual_leap_hand.usd",
          "shadow": "shadow/floating_shadow_bimanual/floating_shadow_bimanual.usd",
          "sharpa": "sharpa/floating_sharpa_wave_bimanual/floating_sharpa_wave_bimanual_mitmode.usda",
          "wuji": "wuji/floating_wuji_hand_bimanual/floating_wuji_hand_bimanual.usd"}
# single-arm right USD and the root link that mount_flange.json refers to (as in code/verify_wrist_usd_fk.py; None = last floating link)
USD_R = {"shadow": ("shadow/floating_shadow_right/floating_shadow_right.usd", None),
         "sharpa": ("sharpa/floating_sharpa_wave_right/floating_sharpa_wave_right_mitmode.usda", "right_hand_C_MC"),
         "allegro": ("allegro/floating_allegro_hand_right/floating_allegro_hand_right.usd", "base_link"),
         "inspire": ("inspire/floating_inspire_hand_right/floating_inspire_hand_right.usd", "base"),
         "leap": ("leap/usd/floating_leap_right/floating_leap_hand.usd", "base_link"),
         "wuji": ("wuji/floating_wuji_hand_right/floating_wuji_hand_right.usd", "right_palm_link")}


def T(p, q):
    M = np.eye(4); M[:3, :3] = np.array(Gf.Matrix3d(Gf.Quatd(q.GetReal(), *q.GetImaginary()))).T; M[:3, 3] = list(p); return M


def joints(stage):
    out = {}
    for p in stage.Traverse():
        k = "R" if p.IsA(UsdPhysics.RevoluteJoint) else "P" if p.IsA(UsdPhysics.PrismaticJoint) else "F" if p.IsA(UsdPhysics.FixedJoint) else None
        if not k:
            continue
        j = UsdPhysics.Joint(p); b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if not (b0 and b1):
            continue
        d = dict(kind=k, b0=str(b0[0]), b1=str(b1[0]),
                 L0=T(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get()), L1=T(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get()))
        if k != "F":
            ax = (UsdPhysics.RevoluteJoint(p) if k == "R" else UsdPhysics.PrismaticJoint(p)).GetAxisAttr().Get(); d["axis"] = "XYZ".index(ax)
        out[p.GetName()] = d
    return out


def chain_order(J, names):
    sub = {n: J[n] for n in names}
    assert len(sub) == 6, names
    b1s = {j["b1"] for j in sub.values()}; cur = [n for n, j in sub.items() if j["b0"] not in b1s][0]; order = []
    while cur:
        order.append(cur); nx = [n for n, j in sub.items() if j["b0"] == sub[cur]["b1"]]; cur = nx[0] if nx else None
    return order


def fixed_from(J, body):
    """bodies fixed to `body` (outward), with the transform body frame -> that body frame"""
    out, todo = {body: np.eye(4)}, [body]
    while todo:
        b = todo.pop()
        for n, j in J.items():
            if j["kind"] == "F" and j["b0"] == b and j["b1"] not in out and "tip" not in n.lower():
                out[j["b1"]] = out[b] @ j["L0"] @ np.linalg.inv(j["L1"]); todo.append(j["b1"])
    return out


def walk_root(J, last, want):
    """the frame code/verify_wrist_usd_fk.py used for the single-arm right hand: follow fixed joints from the last floating link
    until a body named `want` (or until none follows) -> transform last floating link -> that body"""
    body, X = last, np.eye(4)
    while want and body.split("/")[-1] != want:
        nx = [(j["b1"], j["L0"] @ np.linalg.inv(j["L1"])) for j in J.values() if j["kind"] == "F" and j["b0"] == body]
        if not nx:
            break
        body, M = nx[0]; X = X @ M
    return body, X


def fk(J, order, names, q):
    Ms = []
    for row in q:
        M = np.eye(4)
        for n in order:
            j = J[n]; x = row[names.index(n)]; G = np.eye(4)
            if j["kind"] == "R":
                c, s = np.cos(x), np.sin(x); a, b = [(1, 2), (2, 0), (0, 1)][j["axis"]]; G[a, a] = c; G[a, b] = -s; G[b, a] = s; G[b, b] = c
            else:
                G[j["axis"], 3] = x
            M = M @ j["L0"] @ G @ np.linalg.inv(j["L1"])
        Ms.append(M)
    return np.array(Ms)


def mesh_points(stage, bodies, root):
    """mesh vertices of `bodies` (paths) in the frame of `root` (path), default pose of the stage"""
    xc = UsdGeom.XformCache(); Wr = np.array(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(root))).T
    pts = []
    for b in bodies:
        bp = stage.GetPrimAtPath(b)
        for p in Usd.PrimRange(bp, Usd.TraverseInstanceProxies()):
            if p != bp and p.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            if p.IsA(UsdGeom.Mesh):
                v = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], float)
                if not len(v):
                    continue
                M = np.linalg.inv(Wr) @ np.array(xc.GetLocalToWorldTransform(p)).T
                pts.append(v @ M[:3, :3].T + M[:3, 3])
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def reflection(src, dst):
    """best x -> S x + t (S signed permutation, det -1) mapping src onto dst point sets -> S, t, rms (m)"""
    rng = np.random.default_rng(0)
    a = src[rng.choice(len(src), min(len(src), 4000), replace=False)]; b = dst[rng.choice(len(dst), min(len(dst), 4000), replace=False)]
    tree = cKDTree(b); best = None
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            S = np.zeros((3, 3)); S[range(3), perm] = sg
            if np.linalg.det(S) > 0:
                continue
            t = b.mean(0) - S @ a.mean(0)
            for _ in range(15):   # translation-only ICP
                d, i = tree.query(a @ S.T + t); t = t + (b[i] - (a @ S.T + t)).mean(0)
            rms = float(np.sqrt((d ** 2).mean()))
            if best is None or rms < best[2]:
                best = (S, t, rms)
    return best


def r6(v):
    a, b = v[:, :3], v[:, 3:6]; x = a / np.linalg.norm(a, axis=1, keepdims=True); b = b - (x * b).sum(1, keepdims=True) * x
    y = b / np.linalg.norm(b, axis=1, keepdims=True); return np.stack([x, y, np.cross(x, y)], -1)


def rigid(P, X):
    pc, xc = P.mean(0), X.mean(0); U, _, Vt = np.linalg.svd((X - xc).T @ (P - pc)); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    B = U @ D @ Vt; return B, xc - B @ pc


def data_point(Ms, X, p0):
    """the root-link point the file uses: X = B (R p + t) + b, alternating rigid B and linear (b, p) -> p, residuals (m)"""
    p = np.asarray(p0, float)
    for _ in range(6):
        P = np.einsum("tij,j->ti", Ms[:, :3, :3], p) + Ms[:, :3, 3]; B, b = rigid(P, X)
        A = np.concatenate([np.concatenate([np.eye(3), B @ R], 1) for R in Ms[:, :3, :3]])
        y = (X - Ms[:, :3, 3] @ B.T).reshape(-1); sol, *_ = np.linalg.lstsq(A, y, rcond=None); p = sol[3:]
    return p, np.linalg.norm((A @ sol - y).reshape(-1, 3), axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usd", required=True); ap.add_argument("--demos", required=True); ap.add_argument("--mount", required=True)
    ap.add_argument("--tasks", default=",".join(TASKS)); ap.add_argument("--hands", default=",".join(HANDS))
    ap.add_argument("--frames", type=int, default=3000); ap.add_argument("--out", default="verify_mount_bimanual_usd.json")
    a = ap.parse_args()
    flange = {h: v["point"] for h, v in json.load(open(f"{a.mount}/code/mount_flange.json")).items() if not h.startswith("_")} \
        if os.path.exists(f"{a.mount}/code/mount_flange.json") else None
    rows = []
    for h in a.hands.split(","):
        stage = Usd.Stage.Open(f"{a.usd}/{USD_BI[h]}"); J = joints(stage)
        # root link of each side: the body fixed to the last floating link with the same transform as in the single-arm right USD
        sr = Usd.Stage.Open(f"{a.usd}/{USD_R[h][0]}"); Jr = joints(sr)
        info = {}
        for t in a.tasks.split(","):
            cat, env = TASKS[t]
            d = glob.glob(f"{a.demos}/v0/teleop_lerobot/{cat}/{env}/floating_{h}_bimanual")[0]
            names_all = json.load(open(f"{d}/meta/info.json"))["features"]["observation.state"]["names"]
            st = pd.concat([pd.read_parquet(f, columns=["index", "observation.state"]) for f in sorted(glob.glob(f"{d}/data/*/*.parquet"))]).sort_values("index")
            S = np.stack(st["observation.state"].to_numpy()).astype(np.float64)
            for side in ("right", "left"):
                meta = json.load(open(f"{a.mount}/wrist/{env}/{h}_{side}.meta.json"))
                wn = meta["wrist_joint_names"]
                w = pd.read_parquet(f"{a.mount}/wrist/{env}/{h}_{side}.parquet").sort_values("index")
                assert (w["index"].to_numpy() == st["index"].to_numpy()).all(), (t, h, side)
                X = np.stack(w["observation.state.wrist_mount"].to_numpy()).astype(np.float64)
                q = S[:, [names_all.index(n) for n in wn]]
                order = chain_order(J, wn)
                last = J[order[-1]]["b1"]
                if side not in info:
                    # right root: match the single-arm (last floating link -> root) transform; left root: the mirror-named body
                    fr = fixed_from(J, last)
                    if USD_R[h][1] is None or h == "leap":   # leap: no official mount transform, its point is taken in the last floating link frame
                        root, Mroot = last, np.eye(4)
                    else:
                        orr = chain_order(Jr, json.load(open(f"{a.mount}/wrist/Dexverse-GraspKettle-v0/{h}_right.meta.json"))["wrist_joint_names"])
                        _, Ts = walk_root(Jr, Jr[orr[-1]]["b1"], USD_R[h][1])
                        if side == "right":
                            cand = [(b, M) for b, M in fr.items() if np.abs(M - Ts).max() < 1e-4]
                        else:
                            rname = info["right"]["root"].split("/")[-1]
                            lname = rname.replace("right", "left").replace("rh_", "lh_").replace("Right", "Left")
                            cand = [(b, M) for b, M in fr.items() if b.split("/")[-1] == lname]
                        assert cand, (h, side, [b.split("/")[-1] for b in fr])
                        root, Mroot = cand[0]
                    bodies = [b for b in fixed_from(J, root)]
                    info[side] = dict(root=root, Mroot=Mroot, bodies=bodies)
                    if side == "right":
                        # leap: the single-arm check (code/verify_wrist_usd_fk_leap.py) also took the point from the data; it is
                        # set below from this right-hand file and then carried to the left hand by the geometry mirror
                        info["right"]["point"] = None if h == "leap" else np.array(flange[h], float)
                    else:
                        src = mesh_points(stage, info["right"]["bodies"], info["right"]["root"])
                        dst = mesh_points(stage, bodies, root)
                        Sm, tm, rms = reflection(src, dst)
                        info["left"].update(point=Sm @ info["right"]["point"] + tm, S=Sm, rms=rms, npts=(len(src), len(dst)))
                inf = info[side]
                sel = np.linspace(0, len(q) - 1, min(a.frames, len(q))).astype(int)
                Ms = fk(J, order, wn, q[sel]) @ inf["Mroot"]
                if inf["point"] is None:
                    inf["point"] = data_point(Ms, X[sel, :3], np.zeros(3))[0]
                P = np.einsum("tij,j->ti", Ms[:, :3, :3], inf["point"]) + Ms[:, :3, 3]
                B, b = rigid(P, X[sel, :3]); res = np.linalg.norm(P @ B.T + b - X[sel, :3], axis=1)
                rel = np.einsum("tji,tjk->tik", np.einsum("ij,tjk->tik", B, Ms[:, :3, :3]), r6(X[sel, 3:]))
                ang = np.degrees(np.arccos(np.clip((np.einsum("tii->t", np.einsum("ij,tjk->tik", rel[0].T, rel)) - 1) / 2, -1, 1)))
                pdata, rdata = data_point(Ms, X[sel, :3], inf["point"])
                sol = np.r_[np.zeros(3), pdata]
                row = dict(task=t, hand=h, side=side, frames=int(len(sel)), root=inf["root"].split("/")[-1],
                           usd_point_root_m=np.round(inf["point"], 5).tolist(), residual_max_mm=round(float(res.max() * 1e3), 4),
                           residual_median_mm=round(float(np.median(res) * 1e3), 4), axis_drift_max_deg=round(float(ang.max()), 4),
                           file_point_root_m=np.round(sol[3:], 5).tolist(), file_point_fit_residual_max_mm=round(float(rdata.max() * 1e3), 4),
                           file_minus_usd_mm=round(float(np.linalg.norm(sol[3:] - inf["point"]) * 1e3), 2))
                if side == "left":
                    row.update(mirror_S=inf["S"].astype(int).tolist(), mirror_fit_rms_mm=round(inf["rms"] * 1e3, 3), mirror_points=inf["npts"])
                rows.append(row); print(json.dumps(row), flush=True)
    json.dump(rows, open(a.out, "w"), indent=1)
    print("VERIFY_DONE", a.out)


if __name__ == "__main__":
    main()
