"""Do the hands agree better on wrist MOTION than on wrist POSE in the teleop demos? (RSS2027, 2026-11-25)

Six hands x four tasks, teleop pickles. World pose of the hand per step at two reference points (axes of the colleague's
canonical palm frame): "mount" = arm mounting face (mount_flange.json), "grasp" = a fixed point of the hand = its mean pinch
centre (thumb pad / nearest finger pad midpoint at lift onset, averaged over the four tasks, in the palm frame).
Phase bins as task_f.py (pre = 40 steps before lift onset, post = lift .. end; 20 bins each). Per task, bin and hand, mean
over episodes of
  pose      world position p_t and rotation R_t
  motion    over the next H steps (H = 10 = one action chunk): world delta dp = p_{t+H} - p_t, dR = R_{t+H} R_t^T
            body  delta = X_t^-1 X_{t+H} (translation, rotation) for comparison
Reported: distance between the hands' means (mean over hand pairs, median over bins; mm / deg), the mean size of the motion
itself, and the spread inside one hand.

  python rel_motion.py --xwo <repo> --pkl <teleop_pkl root> --mount mount_flange.json --inspire inspire_bridge.json --out <dir>
"""
import argparse
import glob
import json
import os
import pickle

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

import train_f_cmp as T

TASKS = ["GraspKettle", "GraspBleach", "GraspPan", "FunctionalHammerStrike"]
NB, HZ = 40, 10


def main():
    ap = argparse.ArgumentParser()
    for k in ("xwo", "pkl", "mount", "inspire", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--points", default="", help="json {name: {hand: [x, y, z] in the palm frame (m)}}: extra reference points")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); C, tf = T.load_pd2(os.path.abspath(a.xwo))
    from xhand_latent.kinematics import palm_transform
    from xhand_latent.reference_kin import make_T
    from xwo_inspire.coupling import couple
    bridge = json.load(open(a.inspire)); bridge["mimic"] = {k: tuple(v) for k, v in bridge["mimic"].items()}; HANDS = list(C.HANDS) + ["inspire"]; NH = len(HANDS)
    hands = [C.Hand(h, "cpu") for h in HANDS]; couple(hands[-1].fk, bridge["mimic"]); K = T.mount_K(a.mount, hands, C, HANDS, bridge)
    cache = f"{a.out}/world.npz"
    if not os.path.exists(cache):
        out = {}
        for ti, t in enumerate(TASKS):
            for hi, (h, H) in enumerate(zip(HANDS, hands)):
                tn = f"Dexverse-{t}-v0"; f = max(glob.glob(f"{a.pkl}/*/{tn}/{tn}_*_floating_{h}_right.pkl"), key=os.path.getsize); d = pickle.load(open(f, "rb"))
                names = d["action_layout"]["robot_joint_names"]; fk = H.fk; P0 = palm_transform(fk.spec); X, Q, EP, B, TT = [], [], [], [], []
                for e, ep in enumerate(d["episodes"]):
                    S = ep["states"]; st = lambda k1, k2, k3: np.stack([np.asarray(s[k1][k2][k3])[0] for s in S]).astype(np.float64)   # noqa: E731
                    jp, root, obj = st("articulation", "robot", "joint_position"), st("articulation", "robot", "root_pose"), st("rigid_object", "object", "root_pose")
                    z = obj[:, 2]; up = z > z[min(10, len(z) - 1)] + 0.01; up[:15] = False; run = np.convolve(up, np.ones(5), "valid") == 5
                    if not run.any():
                        continue
                    tl = int(np.argmax(run)); pre = np.arange(max(tl - 40, 0), tl); post = np.arange(tl, len(S)); n = len(S)
                    b = np.full(n, -1); b[pre] = np.minimum((np.arange(len(pre)) * 20) // max(len(pre), 1), 19); b[post] = 20 + np.minimum((np.arange(len(post)) * 20) // max(len(post), 1), 19)
                    q_ref = jp[:, [names.index(x) for x in fk.reference.joint_order]]; rT = make_T(root[0, :3], root[0, 3:])
                    assert np.abs(root - root[:1]).max() < 1e-6
                    palm = np.asarray(fk.reference.fk(q_ref, root_T=rT)[fk.spec["palm_body"]]) @ P0
                    X.append(palm); Q.append(jp[:, [names.index(x) for x in H.jn]]); EP.append(np.full(n, e)); B.append(b); TT.append(np.arange(n))
                q = np.concatenate(Q); qp = np.zeros((len(q), 22), np.float32); qp[:, :q.shape[1]] = q
                for k, v in (("X", np.concatenate(X)), ("q", qp), ("ep", np.concatenate(EP)), ("b", np.concatenate(B)), ("t", np.concatenate(TT))):
                    out[f"{ti}_{hi}_{k}"] = v
                print("extracted", t, h, len(X), "episodes", flush=True)
        np.savez(cache, **out)
    D = np.load(cache); G = {(ti, hi): {k: D[f"{ti}_{hi}_{k}"] for k in ("X", "q", "ep", "b", "t")} for ti in range(4) for hi in range(NH)}
    # fixed grasp point per hand (palm frame): pinch centre at lift onset, mean over tasks and episodes
    gp = []
    for hi, H in enumerate(hands):
        cs = []
        for ti in range(4):
            g = G[(ti, hi)]; idx = np.array([np.nonzero((g["ep"] == e) & (g["b"] == 20))[0][0] for e in np.unique(g["ep"])])
            with torch.no_grad():
                pc = H.features(torch.tensor(g["q"][idx][:, :H.dof]))[0][:, :, :3].double().numpy()
            d = np.linalg.norm(pc[:, 1:] - pc[:, :1], axis=-1); d[:, ~H.valid[1:]] = np.inf; o = d.argmin(1) + 1
            cs.append(0.5 * (pc[:, 0] + pc[np.arange(len(idx)), o]))
        gp.append(np.concatenate(cs).mean(0))
    print("grasp point in the palm frame (mm):", {h: (g * 1e3).round(0).tolist() for h, g in zip(HANDS, gp)}, flush=True)
    res = {}; extra = json.load(open(a.points)) if a.points else {}
    for n, v in extra.items():
        print(f"{n} -> grasp point distance (mm):", {h: round(float(np.linalg.norm(np.array(v[h]) - gp[i]) * 1e3), 1) for i, h in enumerate(HANDS)}, flush=True)
    for ref in ("mount", "grasp", *extra):
        St = {}
        for (ti, hi), g in G.items():
            pt = gp[hi] if ref == "grasp" else np.array(extra[ref][HANDS[hi]]) if ref in extra else None
            Tr = K[hi] if ref == "mount" else np.block([[np.eye(3), pt[:, None]], [np.zeros((1, 3)), 1]])
            X = g["X"] @ Tr; n = len(X); nxt = np.arange(n) + HZ; ok = (nxt < n) & (g["b"] >= 0); ok[ok] &= g["ep"][nxt[ok]] == g["ep"][ok]
            i = np.nonzero(ok)[0]; A, Bn = X[i], X[i + HZ]
            dpw = Bn[:, :3, 3] - A[:, :3, 3]; dRw = Rot.from_matrix(Bn[:, :3, :3] @ A[:, :3, :3].transpose(0, 2, 1)).as_rotvec()
            Db = np.linalg.inv(A) @ Bn; dpb = Db[:, :3, 3]; dRb = Rot.from_matrix(Db[:, :3, :3]).as_rotvec()
            St[(ti, hi)] = {"b": g["b"][i], "p": A[:, :3, 3], "R": A[:, :3, :3], "dpw": dpw, "dRw": dRw, "dpb": dpb, "dRb": dRb}
        out = {}
        for ti, t in enumerate(TASKS):
            acc = {k: [] for k in ("pose_mm", "pose_deg", "world_mm", "world_deg", "body_mm", "body_deg", "size_mm", "size_deg", "within_world_mm", "within_pose_mm")}
            for b in range(NB):
                m = {}
                for hi in range(NH):
                    s = St[(ti, hi)]; k = s["b"] == b
                    if k.sum() < 3:
                        break
                    U, _, Vt = np.linalg.svd(s["R"][k].mean(0)); Rm = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
                    m[hi] = {"p": s["p"][k].mean(0), "R": Rm, "dpw": s["dpw"][k].mean(0), "dRw": s["dRw"][k].mean(0), "dpb": s["dpb"][k].mean(0), "dRb": s["dRb"][k].mean(0),
                             "size": np.linalg.norm(s["dpw"][k], axis=1).mean(), "sizeR": np.linalg.norm(s["dRw"][k], axis=1).mean(),
                             "ww": np.linalg.norm(s["dpw"][k] - s["dpw"][k].mean(0), axis=1).mean(), "wp": np.linalg.norm(s["p"][k] - s["p"][k].mean(0), axis=1).mean()}
                if len(m) < NH:
                    continue
                pr = [(i, j) for i in range(NH) for j in range(i + 1, NH)]
                acc["pose_mm"].append(np.mean([np.linalg.norm(m[i]["p"] - m[j]["p"]) for i, j in pr]) * 1e3)
                acc["pose_deg"].append(np.mean([np.degrees(np.linalg.norm(Rot.from_matrix(m[i]["R"].T @ m[j]["R"]).as_rotvec())) for i, j in pr]))
                for nm, kp, kr in (("world", "dpw", "dRw"), ("body", "dpb", "dRb")):
                    acc[f"{nm}_mm"].append(np.mean([np.linalg.norm(m[i][kp] - m[j][kp]) for i, j in pr]) * 1e3)
                    acc[f"{nm}_deg"].append(np.mean([np.degrees(np.linalg.norm(m[i][kr] - m[j][kr])) for i, j in pr]))
                acc["size_mm"].append(np.mean([m[i]["size"] for i in m]) * 1e3); acc["size_deg"].append(np.degrees(np.mean([m[i]["sizeR"] for i in m])))
                acc["within_world_mm"].append(np.mean([m[i]["ww"] for i in m]) * 1e3); acc["within_pose_mm"].append(np.mean([m[i]["wp"] for i in m]) * 1e3)
            out[t] = {k: {"all": float(np.median(v)), "pre": float(np.median(v[:20])), "post": float(np.median(v[20:]))} for k, v in acc.items()}
        res[ref] = out
        print(f"\n== reference point: {ref}   (hand-to-hand distance of hand means; H = {HZ} steps)")
        for t in TASKS:
            o = out[t]; print(f"  {t[:12]:12s} pose {o['pose_mm']['all']:6.1f} mm / {o['pose_deg']['all']:5.1f} deg | world delta {o['world_mm']['all']:5.1f} mm / {o['world_deg']['all']:4.1f} deg (pre {o['world_mm']['pre']:.1f}, post {o['world_mm']['post']:.1f})"
                              f" | body delta {o['body_mm']['all']:5.1f} mm / {o['body_deg']['all']:4.1f} deg | motion size {o['size_mm']['all']:5.1f} mm / {o['size_deg']['all']:4.1f} deg (pre {o['size_mm']['pre']:.1f}, post {o['size_mm']['post']:.1f})"
                              f" | within-hand: delta {o['within_world_mm']['all']:.1f} mm, pose {o['within_pose_mm']['all']:.1f} mm")
    json.dump({"hands": HANDS, "horizon": HZ, "grasp_point_palm_m": [g.tolist() for g in gp], "result": res}, open(f"{a.out}/rel_motion.json", "w"), indent=1)


if __name__ == "__main__":
    main()
