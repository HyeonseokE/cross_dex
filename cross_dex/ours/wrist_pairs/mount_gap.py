"""Wrist origin at the mount (URDF root link) vs at the canonical pinch point: gap between hands (RSS2027, 2026-11-24).

"old" = the wrist frame the multi-hand policies use now (CanonicalHandModel: canonical axes, origin at the pinch point).
"new" = same axes, origin moved to the mount: the root link origin pushed along the finger direction (canonical x) to the
bottom of the hand body (--mount_shift, per hand, metres; Allegro's base_link origin sits 97 mm above the bottom).
Both are fixed per hand, so new = old @ Trans(t_h), t_h = model.canon[:3, 3] + [shift_h, 0, 0].
  A  Dexonomy contact-matched scenes (same grasp, 6 hands): pairwise wrist position gap old / new, example scenes.
  B  GraspKettle teleop demos (each hand's own 50 demos): wrist origin in the kettle frame at lift onset, old / new.
Writes one JSON for the viewer.

  python mount_gap.py --pairs pairs.npz --urdf <urdf dir> --latent <space model.pt> --wrist <wrist_calib.json> --out out.json
"""
import argparse
import json
import os
import pickle

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from canon_gap import kabsch
from train_f6 import HANDS, SHADOW_MJ, SPEC
from urdf_fk import Hand
import itertools

TASK = "Dexverse-GraspKettle-v0"


def fit_canon(H, m):   # pose of the model's canonical frame in the Dexonomy URDF root link
    torch.manual_seed(0); q = H.lower + torch.rand(200, len(H.names)) * (H.upper - H.lower)
    with torch.no_grad():
        tr_ = torch.stack([c[:, -1] for c in H.chain_points(q)], 1).double().numpy(); nm = [n.replace(".", "_") for n in H.names]
        ang = torch.zeros(200, len(m.dof_joints))
        for i, n in enumerate(m.dof_joints):
            if n.replace(".", "_") in nm:
                ang[:, i] = q[:, nm.index(n.replace(".", "_"))]
        tc = m._forward_internal(m.angles_to_normalized(ang).clamp(-1, 1))[0].double().numpy()
    best = None
    for p in itertools.permutations(range(tc.shape[1]), tr_.shape[1]):
        T, e = kabsch(tc[:, list(p)].reshape(-1, 3), tr_.reshape(-1, 3))
        if best is None or e < best[1]:
            best = (T, e)
    return best


def shift(X, t):
    Y = X.copy(); Y[..., :3, 3] = X[..., :3, 3] + np.einsum("...ij,j->...i", X[..., :3, :3], t)
    return Y


def pair_stats(P):   # P {hand: [N,3]} matched rows -> median pair distance matrix (mm) and group means
    M = np.zeros((6, 6))
    for i, a in enumerate(HANDS):
        for j, b in enumerate(HANDS):
            M[i, j] = np.median(np.linalg.norm(P[a] - P[b], axis=1)) * 1e3
    five = [0, 1, 2, 3]; g = lambda I, J: float(np.mean([M[i, j] for i in I for j in J if i != j]))   # noqa: E731
    return M, {"five": g(five, five), "allegro": g([4], five), "leap": g([5], five), "all": g(range(6), range(6))}


def main():
    ap = argparse.ArgumentParser()
    for k in ("pairs", "urdf", "latent", "wrist", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--scenes", type=int, default=8); ap.add_argument("--mount_shift", default="", help="json {hand: metres along canonical x}")
    a = ap.parse_args()
    from dexverse_xlvla.eval_latent import load
    from dexverse_xlvla.replay import action_names, pkl_path
    from dexverse_xlvla.wrist import load_wrists
    tr = load(a.latent); res = {"hands": HANDS, "t_mm": {}}
    sh = json.load(open(a.mount_shift)) if a.mount_shift else {}
    def mount_t(h):   # mount origin in canonical axes: scalar = shift of the root origin along canonical x, [x, y, z] = point in the root-link frame
        C = tr.hand_models[h].canon.double().numpy(); v = sh.get(h, 0.0)
        return C[:3, :3] @ np.asarray(v, float) + C[:3, 3] if isinstance(v, (list, tuple)) else C[:3, 3] + np.array([v, 0, 0])
    t = {h: mount_t(h) for h in HANDS}
    for h in HANDS:
        res["t_mm"][h] = (t[h] * 1e3).round(1).tolist()

    # ---- A: Dexonomy same-grasp scenes
    d = np.load(a.pairs); Hs, C = {}, {}
    for h in HANDS:
        s = SPEC[h]; Hs[h] = Hand(os.path.join(a.urdf, s[0]), s[1], s[2]); C[h], e = fit_canon(Hs[h], tr.hand_models[h]); print(h, "canonical fit mm", round(e, 3), flush=True)
    ok = np.all([d[f"ok_{h}"] for h in HANDS[1:]], 0); idx = np.nonzero(ok)[0]
    root = {"shadow": d["palm_T"][ok].astype(np.float64)}; q = {"shadow": d["shadow_q"][ok][:, 7:][:, [SHADOW_MJ.index(n) for n in Hs["shadow"].names]]}
    for h in HANDS[1:]:
        root[h] = d[f"T_{h}"][ok].astype(np.float64); q[h] = d[f"q_{h}"][ok]
    old = {h: root[h] @ C[h] for h in HANDS}; new = {h: shift(old[h], t[h]) for h in HANDS}
    Mo, go = pair_stats({h: old[h][:, :3, 3] for h in HANDS}); Mn, gn = pair_stats({h: new[h][:, :3, 3] for h in HANDS})
    print("A scenes", int(ok.sum()), "old", {k: round(v, 1) for k, v in go.items()}, "new", {k: round(v, 1) for k, v in gn.items()}, flush=True)
    for nm, X in (("old", old), ("new", new)):   # offset from shadow in shadow's axes: constant part vs pose-dependent rest
        for h in HANDS[1:]:
            v = np.einsum("nji,nj->ni", X["shadow"][:, :3, :3], X[h][:, :3, 3] - X["shadow"][:, :3, 3]) * 1e3
            print(f"  {nm} {h:8s} mean {np.round(v.mean(0), 1).tolist()} |mean| {np.linalg.norm(v.mean(0)):.1f} rest {np.linalg.norm(v - v.mean(0), axis=1).mean():.1f}", flush=True)
    resid = {}
    for nm, X in (("old", old), ("new", new)):   # gap left after removing each pair's constant offset (what a per-hand constant can fix)
        R_ = np.zeros((6, 6))
        for i, hi in enumerate(HANDS):
            for j, hj in enumerate(HANDS):
                v = np.einsum("nji,nj->ni", X[hi][:, :3, :3], X[hj][:, :3, 3] - X[hi][:, :3, 3]); R_[i, j] = np.median(np.linalg.norm(v - v.mean(0), axis=1)) * 1e3
        five = [0, 1, 2, 3]; g = lambda I, J: float(np.mean([R_[i, j] for i in I for j in J if i != j]))   # noqa: E731
        resid[nm] = {"five": g(five, five), "allegro": g([4], five), "leap": g([5], five), "all": g(range(6), range(6))}
    print("A residual after per-pair constant", {k: {kk: round(vv, 1) for kk, vv in v.items()} for k, v in resid.items()}, flush=True)
    types = d["type"][ok].astype(str); rng = np.random.default_rng(0); pick = []
    for ty in list(dict.fromkeys(types[rng.permutation(len(types))]))[:a.scenes]:
        pick.append(int(rng.choice(np.nonzero(types == ty)[0])))
    scenes = []
    for k in pick:
        sc = {"type": str(types[k]), "hands": {}}
        for h in HANDS:
            with torch.no_grad():
                ch = Hs[h].chain_points(torch.tensor(q[h][k:k + 1], dtype=torch.double))
            R_, p = root[h][k, :3, :3], root[h][k, :3, 3]; lines = [np.concatenate([p[None], c[0].numpy() @ R_.T + p]) for c in ch]
            sc["hands"][h] = {"chains": [(l * 1e4).round().astype(int).flatten().tolist() for l in lines], "X": old[h][k].round(5).flatten().tolist()}
        P = {m_: np.stack([X[h][k, :3, 3] for h in HANDS]) for m_, X in (("old", old), ("new", new))}
        sc["spread"] = {m_: float(np.median([np.linalg.norm(v[i] - v[j]) for i in range(6) for j in range(i + 1, 6)]) * 1e3) for m_, v in P.items()}
        sc["contacts"] = (d["pc"][idx[k]] * 1e4).round().astype(int).flatten().tolist(); scenes.append(sc)
    res["dexo"] = {"n": int(ok.sum()), "total": int(len(ok)), "old": go, "new": gn, "old_M": Mo.round(1).tolist(), "new_M": Mn.round(1).tolist(), "resid": resid, "scenes": scenes}

    # ---- B: GraspKettle demos
    W = load_wrists(a.wrist, {h: tr.hand_models[h] for h in HANDS}); kt = {}
    for h in HANDS:
        D = pickle.load(open(pkl_path(TASK, h), "rb")); names = action_names(TASK, h); pn = [n.replace(".", "_") for n in D["action_layout"]["robot_joint_names"]]
        col = [pn.index(n.replace(".", "_")) for n in names[:6]]; G = {"old": [], "new": []}; paths = {"old": [], "new": []}
        for ep in D["episodes"]:
            S = ep["states"]; jp = np.stack([np.asarray(s["articulation"]["robot"]["joint_position"])[0] for s in S]).astype(np.float64)[:, col]
            ob = np.stack([np.asarray(s["rigid_object"]["object"]["root_pose"])[0] for s in S]).astype(np.float64); z = ob[:, 2]
            up = z > z[min(10, len(z) - 1)] + 0.01; up[:15] = False; run = np.convolve(up, np.ones(5), "valid") == 5
            if not run.any():
                continue
            tl = int(np.argmax(run)); o = ob[min(10, tl)]; K = np.eye(4); K[:3, :3] = Rotation.from_quat(o[[4, 5, 6, 3]]).as_matrix(); K[:3, 3] = o[:3]; Ki = np.linalg.inv(K)
            ts = np.arange(tl - 40, tl + 21); X = np.stack([Ki @ W[h].pose(jp[int(np.clip(i, 0, len(jp) - 1))]) for i in ts])
            for nm, Y in (("old", X), ("new", shift(X, t[h]))):
                G[nm].append(Y[40, :3, 3]); paths[nm].append(Y[:, :3, 3])
        kt[h] = {nm: {"pts": np.stack(G[nm]), "path": np.mean(paths[nm], 0)} for nm in G}; kt[h]["Xmean_rot"] = None
        print("B", h, "episodes", len(G["old"]), flush=True)
    out = {"hands": {}, "stats": {}}
    for nm in ("old", "new"):
        mu = {h: kt[h][nm]["pts"].mean(0) for h in HANDS}; M = np.array([[np.linalg.norm(mu[i] - mu[j]) * 1e3 for j in HANDS] for i in HANDS])
        five = [0, 1, 2, 3]; g = lambda I, J: float(np.mean([M[i, j] for i in I for j in J if i != j]))   # noqa: E731
        out["stats"][nm] = {"five": g(five, five), "allegro": g([4], five), "leap": g([5], five), "all": g(range(6), range(6)), "M": M.round(1).tolist(),
                            "within": {h: float(np.linalg.norm(kt[h][nm]["pts"] - mu[h], axis=1).mean() * 1e3) for h in HANDS}}
        print("B", nm, {k: (round(v, 1) if isinstance(v, float) else "") for k, v in out["stats"][nm].items() if k != "M"}, flush=True)
    for h in HANDS:
        out["hands"][h] = {nm: {"pts": (kt[h][nm]["pts"] * 1e4).round().astype(int).flatten().tolist(), "path": (kt[h][nm]["path"] * 1e4).round().astype(int).flatten().tolist()} for nm in ("old", "new")}
    res["kettle"] = out
    json.dump(res, open(a.out, "w"), separators=(",", ":"))


if __name__ == "__main__":
    main()
