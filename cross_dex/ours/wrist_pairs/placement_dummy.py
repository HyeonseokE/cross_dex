"""Dummy test: same finger posture, same contacts, different hand placement -> what happens to each wrist reference? (RSS2027, 2026-11-25)

Real teleop frames (task_f.py cache: wrist in the object frame, finger joints). For ONE hand, every frame is re-placed by a rotation
of theta about a line fixed in the hand that passes through its own contacts: (a) the pinch axis (thumb pad centre -> nearest
finger pad centre; both pads stay exactly where they were on the object), (b) the palm normal through the pinch centre.
Finger joints are untouched, so f(q) is unchanged. The other five hands are untouched. Reported per theta: distance between the
re-placed hand and the mean of the other five (test episodes, per bin, median over bins; mm) for the wrist references
mount (no correction), mount + f (pair-data model), old pinch point, demo grasp point. Also the lever arm of each reference
= its distance to the pinch centre / to the pinch axis (lift onset frames).

  python placement_dummy.py --xwo <repo> --cache task_f6/task_wrist.npz --mount mount_flange.json --inspire <bridge> --f <ckpt> --points pinch_points.json --grasp rel_motion/rel_motion.json
"""
import argparse
import json
import os

import numpy as np
import torch

import train_f_cmp as T

TASKS = ["GraspKettle", "GraspBleach", "GraspPan", "FunctionalHammerStrike"]
NB = 40


def axis_rot(c, u, th):      # [N,3] point on the axis, [N,3] unit axis, angle -> [N,4,4] rotation about that line
    Kx = torch.zeros(len(u), 3, 3); Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 0], Kx[:, 1, 2], Kx[:, 2, 0], Kx[:, 2, 1] = -u[:, 2], u[:, 1], u[:, 2], -u[:, 0], -u[:, 1], u[:, 0]
    R = torch.eye(3)[None] + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
    M = torch.eye(4).repeat(len(u), 1, 1); M[:, :3, :3] = R; M[:, :3, 3] = c - torch.einsum("nij,nj->ni", R, c)
    return M


def main():
    ap = argparse.ArgumentParser()
    for k in ("xwo", "cache", "mount", "inspire", "f", "points", "grasp"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--hand", default="shadow"); ap.add_argument("--out", default="")
    a = ap.parse_args(); C, tf = T.load_pd2(os.path.abspath(a.xwo))
    from xwo_inspire.coupling import couple
    bridge = json.load(open(a.inspire)); bridge["mimic"] = {k: tuple(v) for k, v in bridge["mimic"].items()}; HANDS = list(C.HANDS) + ["inspire"]; NH = len(HANDS)
    hands = [C.Hand(h, "cpu") for h in HANDS]; couple(hands[-1].fk, bridge["mimic"]); K = torch.tensor(T.mount_K(a.mount, hands, C, HANDS, bridge), dtype=torch.float32)
    f = tf.F(); f.load_state_dict(torch.load(a.f, map_location="cpu")); f.eval()
    pp = json.load(open(a.points))["pinch"]; gp = json.load(open(a.grasp))["grasp_point_palm_m"]; D = np.load(a.cache)
    G = {(t, h): {k: D[f"{t}_{h}_{k}"] for k in ("W", "ep", "b", "q")} for t in range(4) for h in range(NH)}

    def sh(p):
        M = torch.eye(4); M[:3, 3] = torch.tensor(p, dtype=torch.float32); return M
    P, OFF, PAD = {}, {}, {}
    with torch.no_grad():
        for (t, h), g in G.items():
            P[(t, h)] = torch.tensor(g["W"]) @ tf.inv(K[h])                      # palm frame in the object frame
            feat = hands[h].features(torch.tensor(g["q"][:, :hands[h].dof])); OFF[(t, h)] = f(*feat); pc = feat[0][:, :, :3]
            d = (pc[:, 1:] - pc[:, :1]).norm(dim=-1); d[:, ~torch.as_tensor(hands[h].valid[1:])] = 1e9; o = d.argmin(1) + 1
            PAD[(t, h)] = (pc[:, 0], pc[torch.arange(len(pc)), o])
    REF = {"mount (no correction)": lambda t, h: K[h].expand(len(P[(t, h)]), 4, 4), "mount + f": lambda t, h: K[h] @ tf.inv(OFF[(t, h)]),
           "old pinch point": lambda t, h: sh(pp[HANDS[h]]).expand(len(P[(t, h)]), 4, 4), "demo grasp point": lambda t, h: sh(gp[h]).expand(len(P[(t, h)]), 4, 4)}
    # lever arms at lift onset
    print("lever arm of each reference (mm): distance to the pinch centre / to the pinch axis, mean over hands and tasks")
    for name, fn in REF.items():
        dc, da = [], []
        for (t, h), g in G.items():
            k = torch.as_tensor(g["b"] == 20); o = fn(t, h)[k][:, :3, 3]; p0, p1 = PAD[(t, h)][0][k], PAD[(t, h)][1][k]; c = 0.5 * (p0 + p1); u = torch.nn.functional.normalize(p1 - p0, dim=-1)
            r = o - c; dc.append(float(r.norm(dim=-1).mean() * 1e3)); da.append(float((r - (r * u).sum(-1, keepdim=True) * u).norm(dim=-1).mean() * 1e3))
        print(f"  {name:24s} {np.mean(dc):6.1f} / {np.mean(da):6.1f}")
    h0 = HANDS.index(a.hand); res = {}
    for kind in ("pinch axis", "palm normal through the pinch centre"):
        print(f"\nre-placed hand: {a.hand}, rotation about the {kind}; distance to the mean of the other five hands (mm), per task GK GB GP FH and mean")
        for deg in (0, 15, 30, 60, 90):
            row = {}
            for name, fn in REF.items():
                per = []
                for t in range(4):
                    p0, p1 = PAD[(t, h0)]; c = 0.5 * (p0 + p1)
                    u = torch.nn.functional.normalize(p1 - p0, dim=-1) if kind == "pinch axis" else torch.tensor(hands[h0].palm_n).expand(len(c), 3)
                    X = {h: P[(t, h)] @ (axis_rot(c, u, np.radians(deg)) if h == h0 else torch.eye(4)) @ fn(t, h) for h in range(NH)}
                    d = []
                    for b in range(NB):
                        m = [X[h][torch.as_tensor((G[(t, h)]["b"] == b) & (G[(t, h)]["ep"] >= 40))][:, :3, 3].mean(0) for h in range(NH)]
                        d.append(float((m[h0] - torch.stack([m[h] for h in range(NH) if h != h0]).mean(0)).norm() * 1e3))
                    per.append(float(np.median(d)))
                row[name] = per
            res[f"{kind}|{deg}"] = row
            print(f"  theta {deg:3d}: " + " | ".join(f"{n.split(' (')[0]:16s} {np.mean(v):6.1f} {[round(x) for x in v]}" for n, v in row.items()))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
