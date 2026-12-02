"""ours: hand mount offset of the goal-directed M2 by forward kinematics instead of a demo average (RSS2027, 2026-11-28).

The grasp affordance (c pinch centre, n palm normal, ax pinch axis; grasp_points.npz of wrist_pairs/grasp_strategy.py) is
defined on the colleague's hand model (pd2): pad centres of the thumb and the nearest finger in the canonical palm frame.
The goal wrist of a hand with finger joints q follows from the same model:
  palm frame pads(q) -> c_P(q), ax_P(q), n_P (fixed)        F_P = [n_P, ax_P orthogonalised, n_P x ax_P]
  goal palm  = grasp frame (c, Rg) composed with (c_P, F_P)^-1
  goal wrist = goal palm o T_h                                T_h = canonical palm -> dataset wrist (pi0.5 canonical wrist)
  offset in the grasp frame: R_off = F_P^T T_R,  p_off = F_P^T (T_p - c_P)
T_h is a rigid constant of the robot (two frames on the same hand): it is read off the recorded FK at lift onset and
must be the same in every episode of every task (checked; spread printed, error if not constant).
q for the goal = D_h(z_g) (the E-h decoder, joint angles), so training rows use their own grasp latent and a held-out cell
the other hands' mean grasp latent. No demo statistic of the held-out cell enters.

  dexlatent python fk_offset.py --xwo <repo> --cache task_wrist.npz --table ep_table.npz --mount mount_flange.json
      --inspire inspire_bridge.json --latent <E-h model.pt> --out fk_offsets.npz
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

WP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wrist_pairs")
sys.path.insert(0, WP)
CACHE_TASKS = ["GraspKettle", "GraspBleach", "GraspPan", "FunctionalHammerStrike"]   # task_f.py / grasp_strategy.py order


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def frame(n, ax):
    n = unit(n); ax = unit(ax - (ax * n).sum(-1, keepdims=True) * n)
    return np.stack([n, ax, np.cross(n, ax)], -1)


def rot_mean(Rs):
    U, _, Vt = np.linalg.svd(Rs.mean(0))
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def ang(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", Ra, Rb) - 1) / 2, -1, 1)))


def main():
    ap = argparse.ArgumentParser()
    for k in ("xwo", "cache", "table", "mount", "inspire", "latent", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    import train_f_cmp as T
    C, _ = T.load_pd2(os.path.abspath(a.xwo))
    from xwo_inspire.coupling import couple
    bridge = json.load(open(a.inspire)); bridge["mimic"] = {k: tuple(v) for k, v in bridge["mimic"].items()}
    PH = list(C.HANDS) + ["inspire"]; hands = [C.Hand(h, "cpu") for h in PH]; couple(hands[-1].fk, bridge["mimic"])
    K = T.mount_K(a.mount, hands, C, PH, bridge)
    from dexverse_xlvla.eval_latent import dec, load
    from dexverse_xlvla.replay import action_names
    tr = load(a.latent)
    for m in tr.autoencoders.values():
        m.eval()
    D, E = np.load(a.cache), np.load(a.table)
    EH, ET = [str(h) for h in E["hands"]], [str(t) for t in E["tasks"]]

    def pads(H, q):
        with torch.no_grad():
            fing, _, _ = H.features(torch.tensor(np.asarray(q, np.float32)[:, :H.dof]))
        pc = fing[:, :, :3].double().numpy(); d = np.linalg.norm(pc[:, 1:] - pc[:, :1], axis=-1); d[:, ~H.valid[1:]] = np.inf
        opp = d.argmin(1) + 1; r = np.arange(len(pc))
        return 0.5 * (pc[:, 0] + pc[r, opp]), unit(pc[r, opp] - pc[:, 0]), np.tile(H.palm_n.astype(np.float64), (len(pc), 1))

    def joints(task, h, H, z):   # E-h latent -> pd2 joint order (= dexverse_xlvla.pi05.eval_policy act())
        m = tr.hand_models[h]; names = action_names(f"Dexverse-{task}-v0", h); idx = m.data_index(names)
        with torch.no_grad():
            qn = dec(tr, h, torch.tensor(np.asarray(z), dtype=torch.float32)).clamp(-1, 1)
        lo, hi = m._lower, m._upper; act = np.zeros((len(z), len(names)))
        act[:, idx] = ((qn + 1) * 0.5 * (hi - lo) + lo).numpy()
        out = np.zeros((len(z), len(H.jn)))   # joints not in the action (inspire mimic joints) are set by couple() inside the FK
        for j, n in enumerate(H.jn):
            if n in names:
                out[:, j] = act[:, names.index(n)]
        return out

    # palm (pd2, at lift onset = grasp_strategy.py rows) and dataset wrist of the same episodes -> T_h
    rows = {}
    for t in ET:
        for h in EH:
            tc, hc = CACHE_TASKS.index(t), PH.index(h)
            W, q, ep, b = (D[f"{tc}_{hc}_{k}"] for k in ("W", "q", "ep", "b"))
            idx = np.array([np.nonzero((ep == e) & (b == 20))[0][0] for e in np.unique(ep) if ((ep == e) & (b == 20)).any()])
            P = W[idx].astype(np.float64) @ np.linalg.inv(K[hc])
            m = np.flatnonzero((E["task"] == ET.index(t)) & (E["hand"] == EH.index(h))); m = m[np.argsort(E["ep"][m])]
            assert len(idx) == len(m) == 50, (t, h, len(idx), len(m))
            rows[t, h] = (m, P, q[idx].astype(np.float64))
    Th = {}
    for h in EH:
        Ts = np.concatenate([np.linalg.inv(rows[t, h][1]) @ E["W"][rows[t, h][0]] for t in ET])
        R0, p0 = rot_mean(Ts[:, :3, :3]), np.median(Ts[:, :3, 3], 0)
        sr, sp = ang(Ts[:, :3, :3], np.tile(R0, (len(Ts), 1, 1))), np.linalg.norm(Ts[:, :3, 3] - p0, axis=1) * 1000
        print(f"T_{h} (canonical palm -> dataset wrist): spread over {len(Ts)} episodes, 4 tasks: rotation median {np.median(sr):.3f} "
              f"max {sr.max():.3f} deg, translation median {np.median(sp):.2f} p99 {np.percentile(sp, 99):.2f} max {sp.max():.2f} mm", flush=True)
        assert np.percentile(sr, 99) < 1.0 and np.percentile(sp, 99) < 2.0, f"T_{h} is not a constant: the frames do not match"
        Th[h] = np.eye(4); Th[h][:3, :3], Th[h][:3, 3] = R0, p0

    def offset(h, H, q):
        c, ax, n = pads(H, q); F = frame(n, ax)
        Ro = np.einsum("nji,jk->nik", F, Th[h][:3, :3]); po = np.einsum("nji,nj->ni", F, Th[h][:3, 3] - c)
        return po, Ro, (c, ax, n)

    off_p = np.zeros((len(E["task"]), 3)); off_r = np.zeros((len(E["task"]), 3, 3))
    held_p = np.zeros((len(ET), 3)); held_r = np.zeros((len(ET), 3, 3))
    for ti, t in enumerate(ET):
        for h in EH:
            H = hands[PH.index(h)]; m, P, q_on = rows[t, h]
            # check A: recorded joints -> goal wrist from the episode's own pinch frame = recorded wrist (frames consistent)
            pa, Ra, (c, ax, n) = offset(h, H, q_on)
            Rg = np.einsum("nij,njk->nik", P[:, :3, :3], frame(n, ax)); cw = np.einsum("nij,nj->ni", P[:, :3, :3], c) + P[:, :3, 3]
            gw_R = np.einsum("nij,njk->nik", Rg, Ra); gw_p = cw + np.einsum("nij,nj->ni", Rg, pa)
            eA = np.linalg.norm(gw_p - E["W"][m][:, :3, 3], axis=1) * 1000; rA = ang(gw_R, E["W"][m][:, :3, :3])
            # decoded own grasp latent (what training rows use)
            qd = joints(t, h, H, E["zg"][m]); pd_, Rd, _ = offset(h, H, qd); off_p[m], off_r[m] = pd_, Rd
            gd_p = cw + np.einsum("nij,nj->ni", Rg, pd_); gd_R = np.einsum("nij,njk->nik", Rg, Rd)
            eB = np.linalg.norm(gd_p - E["W"][m][:, :3, 3], axis=1) * 1000; rB = ang(gd_R, E["W"][m][:, :3, :3])
            print(f"{t:22s} {h:8s} recorded joints: {np.median(eA):5.1f} mm {np.median(rA):5.2f} deg | decoded z_g: "
                  f"{np.median(eB):5.1f} mm {np.median(rB):5.1f} deg  (goal wrist vs recorded wrist, own pinch frame)", flush=True)
        hh = str(E["held"][ti]); H = hands[PH.index(hh)]
        qp = joints(t, hh, H, E["pool_zg"][ti][None]); pp, Rp, _ = offset(hh, H, qp); held_p[ti], held_r[ti] = pp[0], Rp[0]
    np.savez(a.out, off_p=off_p, off_r=off_r, held_off_p=held_p, held_off_r=held_r, task=E["task"], hand=E["hand"], ep=E["ep"],
             T=np.stack([Th[h] for h in EH]), hands=np.array(EH), tasks=np.array(ET))
    print("FK OFFSETS DONE ->", a.out)


if __name__ == "__main__":
    main()
