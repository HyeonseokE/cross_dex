"""Wrist offset f trained on the TASK demos themselves (upper bound) vs pair-data f (RSS2027, 2026-11-25).

Six hands x tasks, teleop pickles (50 demos each). Per step: mounting-face wrist pose in the object frame (the colleague's
reference FK of the recorded joints on the recorded root pose, palm_body o palm_transform, origin moved by mount_K) and the
finger joints. Demos of different hands are not paired, so they are aligned by task and phase: t_lift = first step (>= 15) the
object is 1 cm above its height at step 10 for 5 steps; "pre" = the 40 steps before t_lift, "post" = t_lift .. end, 20 bins each.
  training   pseudo-scenes: a task and a bin, one random frame per hand from episodes 0-39; the colleague's loss and optimiser
             (pd2.train_f.train: pairwise distance of EE_common = wrist o f(q)^-1 + mean-zero term), unchanged
  test       episodes 40-49 (never used for fitting): per task and bin the SE(3) mean of EE_common per hand; distance between
             the hands' means (mean over hand pairs, median over bins; mm / deg) and the spread inside one hand
  methods    raw, per-hand constant fitted on the training episodes (all tasks), f_task (this), pair-data f checkpoints (--f)

  python task_f.py --xwo <repo> --pkl <teleop_pkl root> --mount mount_flange.json --inspire inspire_bridge.json --out <dir> --f name=ckpt ...
"""
import argparse
import glob
import json
import os
import pickle

import numpy as np
import torch

import train_f_cmp as T

TASKS = ["Dexverse-GraspKettle-v0", "Dexverse-GraspBleach-v0", "Dexverse-GraspPan-v0", "Dexverse-FunctionalHammerStrike-v0"]
NB = 40


def main():
    ap = argparse.ArgumentParser()
    for k in ("xwo", "pkl", "mount", "inspire", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--f", nargs="*", default=[]); ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--scenes", type=int, default=200000)
    ap.add_argument("--variants", type=int, default=4); ap.add_argument("--device", default="cpu"); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); a.xwo = os.path.abspath(a.xwo); C, tf = T.load_pd2(a.xwo)
    from xhand_latent.kinematics import palm_transform
    from xhand_latent.reference_kin import make_T
    from xwo_inspire.coupling import couple
    bridge = json.load(open(a.inspire)); bridge["mimic"] = {k: tuple(v) for k, v in bridge["mimic"].items()}; HANDS = list(C.HANDS) + ["inspire"]; NH = len(HANDS)
    hands = [C.Hand(h, "cpu") for h in HANDS]; couple(hands[-1].fk, bridge["mimic"]); K = T.mount_K(a.mount, hands, C, HANDS, bridge)
    cache = f"{a.out}/task_wrist.npz"
    if not os.path.exists(cache):
        out = {}
        for ti, t in enumerate(TASKS):
            for hi, (h, H) in enumerate(zip(HANDS, hands)):
                f = max(glob.glob(f"{a.pkl}/*/{t}/{t}_*_floating_{h}_right.pkl"), key=os.path.getsize); d = pickle.load(open(f, "rb"))
                names = d["action_layout"]["robot_joint_names"]; fk = H.fk; P = palm_transform(fk.spec) @ K[hi]; W, Q, EP, B = [], [], [], []
                for e, ep in enumerate(d["episodes"]):
                    S = ep["states"]; st = lambda k1, k2, k3: np.stack([np.asarray(s[k1][k2][k3])[0] for s in S]).astype(np.float64)   # noqa: E731
                    jp, root, obj = st("articulation", "robot", "joint_position"), st("articulation", "robot", "root_pose"), st("rigid_object", "object", "root_pose")
                    z = obj[:, 2]; up = z > z[min(10, len(z) - 1)] + 0.01; up[:15] = False; run = np.convolve(up, np.ones(5), "valid") == 5
                    if not run.any():
                        continue
                    tl = int(np.argmax(run)); pre = np.arange(max(tl - 40, 0), tl); post = np.arange(tl, len(S)); sel = np.concatenate([pre, post])
                    b = np.concatenate([np.minimum((np.arange(len(pre)) * 20) // max(len(pre), 1), 19), 20 + np.minimum((np.arange(len(post)) * 20) // max(len(post), 1), 19)])
                    q_ref = jp[:, [names.index(n) for n in fk.reference.joint_order]]
                    rT = np.stack([make_T(x[:3], x[3:]) for x in root]); oT = np.stack([make_T(x[:3], x[3:]) for x in obj])
                    palm = np.stack([np.asarray(fk.reference.fk(q_ref[i:i + 1], root_T=rT[i])[fk.spec["palm_body"]])[0] for i in sel])
                    W.append(np.linalg.inv(oT[sel]) @ palm @ P); Q.append(jp[sel][:, [names.index(n) for n in H.jn]]); EP.append(np.full(len(sel), e)); B.append(b)
                q = np.concatenate(Q); qp = np.zeros((len(q), 22), np.float32); qp[:, :q.shape[1]] = q
                out[f"{ti}_{hi}_W"], out[f"{ti}_{hi}_q"], out[f"{ti}_{hi}_ep"], out[f"{ti}_{hi}_b"] = np.concatenate(W).astype(np.float32), qp, np.concatenate(EP), np.concatenate(B)
                print("extracted", t, h, "episodes with lift", len(W), "of", len(d["episodes"]), "steps", len(qp), flush=True)
        np.savez(cache, **out)
    D = np.load(cache); rng = np.random.default_rng(a.seed); dev = a.device
    G = {(ti, hi): {k: D[f"{ti}_{hi}_{k}"] for k in ("W", "q", "ep", "b")} for ti in range(len(TASKS)) for hi in range(NH)}
    # pseudo-scenes from the training episodes
    W = np.zeros((a.scenes, NH, 4, 4), np.float32); Q = np.zeros((a.scenes, NH, 22), np.float32); tb = np.stack([rng.integers(len(TASKS), size=a.scenes), rng.integers(NB, size=a.scenes)], 1)
    pools = {(ti, hi, b): np.nonzero((g["ep"] < 40) & (g["b"] == b))[0] for (ti, hi), g in G.items() for b in range(NB)}
    ok = np.ones(a.scenes, bool)
    for hi in range(NH):
        for ti in range(len(TASKS)):
            for b in range(NB):
                m = np.nonzero((tb[:, 0] == ti) & (tb[:, 1] == b))[0]; p = pools[(ti, hi, b)]
                if len(p) == 0:
                    ok[m] = False; continue
                pick = p[rng.integers(len(p), size=len(m))]; W[m, hi] = G[(ti, hi)]["W"][pick]; Q[m, hi] = G[(ti, hi)]["q"][pick]
    hands_d = [C.Hand(h, dev) for h in HANDS] if dev != "cpu" else hands
    if dev != "cpu":
        couple(hands_d[-1].fk, bridge["mimic"])
    src = T.Src("task", W[ok], Q[ok], hands_d, dev, a.seed); src.cache(tf.SIGMA, a.variants); logf = open(f"{a.out}/train_log.txt", "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(f"pseudo-scenes {src.S} (tasks {len(TASKS)}, bins {NB}, hands {HANDS})")
    ft = tf.train(src, list(range(NH)), np.arange(src.S), a.steps, a.seed, log); torch.save(ft.state_dict(), f"{a.out}/f_task.pt"); ft = ft.cpu().eval()
    models = {"f_task (task demos, upper bound)": ft}
    for spec in a.f:
        n, p = spec.split("=", 1); m = tf.F(); m.load_state_dict(torch.load(p, map_location="cpu")); models[n] = m.eval()
    Wt = {k: torch.tensor(g["W"]) for k, g in G.items()}; E = {"raw": Wt}
    with torch.no_grad():
        off = {n: {(ti, hi): m(*hands[hi].features(torch.tensor(G[(ti, hi)]["q"][:, :hands[hi].dof]))) for (ti, hi) in G} for n, m in models.items()}

    def binmeans(X, test):
        M = torch.full((len(TASKS), NH, NB, 4, 4), float("nan")); wp, wr = [], []
        for (ti, hi), g in G.items():
            for b in range(NB):
                m = (g["b"] == b) & ((g["ep"] >= 40) if test else (g["ep"] < 40))
                if m.sum() == 0:
                    continue
                x = X[(ti, hi)][torch.as_tensor(m)]; mu = tf.se3_mean(x, 0); M[ti, hi, b] = mu
                wp.append(float((x[:, :3, 3] - mu[:3, 3]).norm(dim=-1).mean() * 1e3)); wr.append(float(torch.rad2deg(tf.angle(x[:, :3, :3], mu[:3, :3])).mean()))
        return M, float(np.mean(wp)), float(np.mean(wr))

    def metric(X):
        M, wp, wr = binmeans(X, True); out = {"within_mm": wp, "within_deg": wr}; allp, allr = [], []
        for ti, t in enumerate(TASKS):
            P, Rr = [], []
            for b in range(NB):
                dp, dr = [], []
                for i in range(NH):
                    for j in range(i + 1, NH):
                        if torch.isnan(M[ti, i, b]).any() or torch.isnan(M[ti, j, b]).any():
                            continue
                        dp.append(float((M[ti, i, b, :3, 3] - M[ti, j, b, :3, 3]).norm() * 1e3)); dr.append(float(torch.rad2deg(tf.angle(M[ti, i, b, :3, :3], M[ti, j, b, :3, :3]))))
                if dp:
                    P.append(np.mean(dp)); Rr.append(np.mean(dr))
            P, Rr = np.array(P), np.array(Rr); out[t] = {"pair_mm": float(np.median(P)), "pair_deg": float(np.median(Rr)), "pre_mm": float(np.median(P[:20])), "post_mm": float(np.median(P[20:]))}
            allp.append(out[t]["pair_mm"]); allr.append(out[t]["pair_deg"])
        out["pair_mm"], out["pair_deg"] = float(np.mean(allp)), float(np.mean(allr)); return out
    # per-hand constant on the training episodes: hand's bin mean relative to the across-hand bin mean, averaged over tasks and bins
    Mtr, _, _ = binmeans(Wt, False); Cc = []
    for hi in range(NH):
        rel = [tf.inv(tf.se3_mean(Mtr[ti, :, b], 0)) @ Mtr[ti, hi, b] for ti in range(len(TASKS)) for b in range(NB) if not torch.isnan(Mtr[ti, :, b]).any()]
        Cc.append(tf.se3_mean(torch.stack(rel), 0))
    E["per-hand constant (task demos)"] = {k: Wt[k] @ tf.inv(Cc[k[1]]) for k in G}
    for n in models:
        E[n] = {k: Wt[k] @ tf.inv(off[n][k]) for k in G}
    res = {n: metric(X) for n, X in E.items()}
    for n, r in res.items():
        log(f"{n:42s} pair {r['pair_mm']:6.1f} mm / {r['pair_deg']:5.1f} deg | within-hand {r['within_mm']:5.1f} mm / {r['within_deg']:4.1f} deg | " +
            "  ".join(f"{t[9:-3][:6]} {r[t]['pair_mm']:.0f} (pre {r[t]['pre_mm']:.0f}, post {r[t]['post_mm']:.0f})" for t in TASKS))
    json.dump({"hands": HANDS, "tasks": TASKS, "methods": res}, open(f"{a.out}/metrics.json", "w"), indent=1); log("DONE")


if __name__ == "__main__":
    main()
