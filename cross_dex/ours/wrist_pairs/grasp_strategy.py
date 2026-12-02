"""How differently do the hands grasp the same object in the teleop demos (RSS2027, 2026-11-25).

Input: task_f.py's cache (task_wrist.npz: per task x hand, mounting-face wrist pose in the object frame, finger joints, episode,
phase bin; lift onset = first frame of bin 20). Per episode at lift onset, in the OBJECT frame:
  centre   midpoint of the thumb pad centre and the pad centre of the finger nearest to it (the pinch actually closed)
  normal   palmar outward normal of the hand (approach direction of the palm)
  axis     unit vector thumb pad -> that finger's pad
  finger   which finger opposes the thumb; "closed" fingers = pad centre within 45 mm of the centre (proxy, no contact data in the pickles)
Per task: hand means, hand-to-hand distance of the mean centres (mm) and angles between mean normals / axes (deg), and the
spread inside one hand (episodes) as the baseline. Pad centres / palm normal: the colleague's hand model (pd2.common.Hand).

  python grasp_strategy.py --xwo <repo> --cache task_f6/task_wrist.npz --mount mount_flange.json --inspire inspire_bridge.json --out <dir>
"""
import argparse
import json
import os

import numpy as np
import torch

import train_f_cmp as T

TASKS = ["GraspKettle", "GraspBleach", "GraspPan", "FunctionalHammerStrike"]
FN = ["thumb", "index", "middle", "ring", "little"]


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip((unit(a) * unit(b)).sum(-1), -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    for k in ("xwo", "cache", "mount", "inspire", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); C, tf = T.load_pd2(os.path.abspath(a.xwo))
    from xwo_inspire.coupling import couple
    bridge = json.load(open(a.inspire)); bridge["mimic"] = {k: tuple(v) for k, v in bridge["mimic"].items()}; HANDS = list(C.HANDS) + ["inspire"]
    hands = [C.Hand(h, "cpu") for h in HANDS]; couple(hands[-1].fk, bridge["mimic"]); K = T.mount_K(a.mount, hands, C, HANDS, bridge)
    D = np.load(a.cache); R = {"hands": HANDS, "tasks": {}}; pts = {}
    for ti, t in enumerate(TASKS):
        per = {}
        for hi, (h, H) in enumerate(zip(HANDS, hands)):
            W, q, ep, b = (D[f"{ti}_{hi}_{k}"] for k in ("W", "q", "ep", "b"))
            idx = np.array([np.nonzero((ep == e) & (b == 20))[0][0] for e in np.unique(ep) if ((ep == e) & (b == 20)).any()])
            P = W[idx].astype(np.float64) @ np.linalg.inv(K[hi])                       # canonical palm frame in the object frame
            with torch.no_grad():
                fing, mask, _ = H.features(torch.tensor(q[idx][:, :H.dof]))
            pc = fing[:, :, :3].double().numpy(); valid = H.valid.copy()
            pw = np.einsum("nij,nfj->nfi", P[:, :3, :3], pc) + P[:, None, :3, 3]       # pad centres in the object frame
            d = np.linalg.norm(pw[:, 1:] - pw[:, :1], axis=-1); d[:, ~valid[1:]] = np.inf; opp = d.argmin(1) + 1
            c = 0.5 * (pw[:, 0] + pw[np.arange(len(idx)), opp]); ax = unit(pw[np.arange(len(idx)), opp] - pw[:, 0])
            n = np.einsum("nij,j->ni", P[:, :3, :3], H.palm_n.astype(np.float64))
            closed = (np.linalg.norm(pw - c[:, None], axis=-1) < 0.045) & valid[None]
            per[h] = {"c": c, "n": n, "ax": ax, "opp": opp, "closed": closed, "aperture": d[np.arange(len(idx)), opp - 1]}
        pts[t] = per; S = {}
        for h, p in per.items():
            cm, nm, am = p["c"].mean(0), unit(p["n"].mean(0)), unit(p["ax"].mean(0))
            S[h] = {"episodes": len(p["c"]), "centre_mm": (cm * 1e3).round(1).tolist(), "normal": nm.round(3).tolist(), "axis": am.round(3).tolist(),
                    "within_centre_mm": float(np.linalg.norm(p["c"] - cm, axis=1).mean() * 1e3),
                    "within_normal_deg": float(np.mean([ang(x, nm) for x in p["n"]])), "within_axis_deg": float(np.mean([ang(x, am) for x in p["ax"]])),
                    "opposing_finger": {FN[f]: int((p["opp"] == f).sum()) for f in range(1, 5) if (p["opp"] == f).any()},
                    "closed_fingers_mean": float(p["closed"].sum(1).mean()), "closed_rate": {FN[f]: round(float(p["closed"][:, f].mean()), 2) for f in range(5)},
                    "aperture_mm": float(p["aperture"].mean() * 1e3)}
        M = {k: np.zeros((len(HANDS), len(HANDS))) for k in ("centre_mm", "normal_deg", "axis_deg")}
        for i, hi_ in enumerate(HANDS):
            for j, hj in enumerate(HANDS):
                M["centre_mm"][i, j] = np.linalg.norm(np.array(S[hi_]["centre_mm"]) - np.array(S[hj]["centre_mm"]))
                M["normal_deg"][i, j] = ang(np.array(S[hi_]["normal"]), np.array(S[hj]["normal"])); M["axis_deg"][i, j] = ang(np.array(S[hi_]["axis"]), np.array(S[hj]["axis"]))
        iu = np.triu_indices(len(HANDS), 1)
        R["tasks"][t] = {"hands": S, "pair": {k: v.round(1).tolist() for k, v in M.items()},
                         "between": {k: float(v[iu].mean()) for k, v in M.items()},
                         "within": {"centre_mm": float(np.mean([s["within_centre_mm"] for s in S.values()])), "normal_deg": float(np.mean([s["within_normal_deg"] for s in S.values()])),
                                    "axis_deg": float(np.mean([s["within_axis_deg"] for s in S.values()]))}}
        r = R["tasks"][t]; print(f"\n== {t}: between hands centre {r['between']['centre_mm']:.1f} mm, palm normal {r['between']['normal_deg']:.1f} deg, pinch axis {r['between']['axis_deg']:.1f} deg"
                                 f" | within a hand {r['within']['centre_mm']:.1f} mm, {r['within']['normal_deg']:.1f} deg, {r['within']['axis_deg']:.1f} deg")
        for h in HANDS:
            s = S[h]; print(f"   {h:8s} centre {s['centre_mm']}  normal {s['normal']}  opposing {s['opposing_finger']}  closed {s['closed_fingers_mean']:.1f}  aperture {s['aperture_mm']:.0f} mm  within {s['within_centre_mm']:.0f} mm / {s['within_normal_deg']:.0f} deg")
        print("   centre distance (mm):"); [print("   " + h[:7].ljust(8) + " ".join(f"{x:6.0f}" for x in row)) for h, row in zip(HANDS, M["centre_mm"])]
        print("   palm normal angle (deg):"); [print("   " + h[:7].ljust(8) + " ".join(f"{x:6.0f}" for x in row)) for h, row in zip(HANDS, M["normal_deg"])]
    json.dump(R, open(f"{a.out}/grasp_strategy.json", "w"), indent=1)
    np.savez(f"{a.out}/grasp_points.npz", **{f"{t}|{h}|{k}": v[k] for t, per in pts.items() for h, v in per.items() for k in ("c", "n", "ax")})


if __name__ == "__main__":
    main()
