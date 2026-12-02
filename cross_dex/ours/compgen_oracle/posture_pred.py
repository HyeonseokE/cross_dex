"""ours: predict a hand's grasp posture z_g in a (task, hand) cell it never saw, then its pinch point in the wrist frame by
FK (RSS2027 compgen, 2026-11-28).

Why: the pinch point in the wrist frame is fixed by (hand kinematics, grasp posture) - FK of the episode's own z_g gives it
within ~5 mm - but the other hands' mean z_g is not this hand's posture (27 mm, worse than a hand constant). So the open
part is the grasp posture of the target hand for the target task. Predictors of a held-out cell's z_g (cells = episode
means at lift onset; nothing of a held-out cell is fitted):
  task-based   mean z_g of the other hands on the task (= what M2 uses now)
  hand-based   mean z_g of the hand over its other tasks
  additive     z(t, h) = mu + a_h + b_t fitted on the 20 training cells (least squares; the compositional baseline)
  mlp          MLP(hand descriptor (hand_feats.py), task features from the other hands: mean z_g, mean pinch aperture) on
               the training episodes (task features of a training row exclude its own hand and the task's held-out hand)
Errors: z RMS (E-h latent) and the pinch point in the wrist frame by FK of D_h(z) (mm), against each episode's record.

  dexlatent python posture_pred.py --xwo <repo> --table ep_table.npz --grasp grasp_points.npz --strategy grasp_strategy.json
      --fk fk_offsets.npz --hand_feats hand_feats.npz --mount mount_flange.json --inspire inspire_bridge.json --latent <E-h model.pt>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fk_offset import frame, unit  # noqa: E402

WP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wrist_pairs")
sys.path.insert(0, WP)


def main():
    ap = argparse.ArgumentParser()
    for k in ("xwo", "table", "grasp", "strategy", "fk", "hand_feats", "mount", "inspire", "latent"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    import train_f_cmp as T
    C, _ = T.load_pd2(os.path.abspath(a.xwo))
    from xwo_inspire.coupling import couple
    bridge = json.load(open(a.inspire)); bridge["mimic"] = {k: tuple(v) for k, v in bridge["mimic"].items()}
    PH = list(C.HANDS) + ["inspire"]; hands = [C.Hand(h, "cpu") for h in PH]; couple(hands[-1].fk, bridge["mimic"])
    from dexverse_xlvla.eval_latent import dec, load
    from dexverse_xlvla.replay import action_names
    tr_ = load(a.latent)
    for m in tr_.autoencoders.values():
        m.eval()
    E, Fk, Gp, HF = np.load(a.table), np.load(a.fk), np.load(a.grasp), np.load(a.hand_feats)
    ST = json.load(open(a.strategy))["tasks"]
    EH, ET, HELD = [str(h) for h in E["hands"]], [str(t) for t in E["tasks"]], [str(h) for h in E["held"]]
    Th = {h: Fk["T"][i] for i, h in enumerate(EH)}
    hf = HF["feats"][[ [str(x) for x in HF["hands"]].index(h) for h in EH]]
    n = len(E["task"]); tk, hd, sp = E["task"], E["hand"], E["split"]
    is_held = np.array([HELD[t] == EH[h] for t, h in zip(tk, hd)])
    act = np.zeros((n, 3))
    for i in range(n):
        W = E["W"][i]; c = Gp[f"{ET[tk[i]]}|{EH[hd[i]]}|c"][E["ep"][i]]; act[i] = W[:3, :3].T @ (c - W[:3, 3])

    def pinch_in_wrist(t, h, z):   # FK of D_h(z) -> pinch point (grasp-frame origin) in the dataset wrist frame (m)
        H = hands[PH.index(h)]; m = tr_.hand_models[h]; names = action_names(f"Dexverse-{t}-v0", h); idx = m.data_index(names)
        with torch.no_grad():
            qn = dec(tr_, h, torch.tensor(np.asarray(z), dtype=torch.float32)).clamp(-1, 1)
        lo, hi = m._lower, m._upper; aq = np.zeros((len(z), len(names))); aq[:, idx] = ((qn + 1) * 0.5 * (hi - lo) + lo).numpy()
        q = np.zeros((len(z), len(H.jn)))
        for j, nm in enumerate(H.jn):
            if nm in names:
                q[:, j] = aq[:, names.index(nm)]
        with torch.no_grad():
            fing, _, _ = H.features(torch.tensor(q.astype(np.float32)))
        pc = fing[:, :, :3].double().numpy(); d = np.linalg.norm(pc[:, 1:] - pc[:, :1], axis=-1); d[:, ~H.valid[1:]] = np.inf
        opp = d.argmin(1) + 1; r = np.arange(len(pc)); c = 0.5 * (pc[:, 0] + pc[r, opp])
        Tw = Th[h]   # palm -> wrist: point in wrist = R^T (c - p)
        return np.einsum("ji,nj->ni", Tw[:3, :3], c - Tw[:3, 3])

    cellz = {(t, h): E["zg"][(tk == t) & (hd == h) & (sp == "train")].mean(0) for t in range(len(ET)) for h in range(len(EH))
             if not HELD[t] == EH[h]}
    apert = {(t, h): ST[ET[t]]["hands"][EH[h]]["aperture_mm"] / 1000 for t in range(len(ET)) for h in range(len(EH))}
    trainc = list(cellz)

    def task_feat(t, excl):
        hs = [h for h in range(len(EH)) if h not in excl and (t, h) in cellz]
        return np.r_[np.mean([cellz[t, h] for h in hs], 0), np.mean([apert[t, h] for h in hs])]

    preds = {}
    for t in range(len(ET)):
        h = EH.index(HELD[t])
        preds[t, "task-based"] = np.mean([cellz[t, o] for o in range(len(EH)) if (t, o) in cellz], 0)
        preds[t, "hand-based"] = np.mean([cellz[u, h] for u in range(len(ET)) if (u, h) in cellz], 0)
    # additive two-way model on the 20 training cell means
    X = np.zeros((len(trainc), 1 + len(EH) + len(ET))); Y = np.stack([cellz[k] for k in trainc])
    for r, (t, h) in enumerate(trainc):
        X[r, 0] = 1; X[r, 1 + h] = 1; X[r, 1 + len(EH) + t] = 1
    B = np.linalg.lstsq(X, Y, rcond=None)[0]
    for t in range(len(ET)):
        h = EH.index(HELD[t]); x = np.zeros(X.shape[1]); x[0] = 1; x[1 + h] = 1; x[1 + len(EH) + t] = 1; preds[t, "additive"] = x @ B
    # MLP on training episodes
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    rows = np.flatnonzero((sp == "train") & ~is_held)
    Xi = np.stack([np.r_[hf[hd[i]], task_feat(tk[i], {hd[i], EH.index(HELD[tk[i]])})] for i in rows]); Yi = E["zg"][rows]
    xm, xs = Xi.mean(0), Xi.std(0) + 1e-6; ym, ys = Yi.mean(0), Yi.std(0) + 1e-6
    vr = np.random.rand(len(rows)) < 0.1
    net = torch.nn.Sequential(torch.nn.Linear(Xi.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 256),
                              torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 32))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    xt = torch.tensor((Xi - xm) / xs, dtype=torch.float32); yt = torch.tensor((Yi - ym) / ys, dtype=torch.float32)
    best = (1e9, None)
    for step in range(3000):
        b = torch.tensor(np.random.choice(np.flatnonzero(~vr), 512))
        loss = ((net(xt[b]) - yt[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 99:
            net.eval()
            with torch.no_grad():
                lv = float(((net(xt[vr]) - yt[vr]) ** 2).mean())
            net.train()
            if lv < best[0]:
                best = (lv, {k: v.clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1]); net.eval()
    for t in range(len(ET)):
        h = EH.index(HELD[t]); x = np.r_[hf[h], task_feat(t, {h})]
        with torch.no_grad():
            preds[t, "mlp"] = net(torch.tensor(((x - xm) / xs)[None], dtype=torch.float32)).numpy()[0] * ys + ym
    methods = ["task-based", "hand-based", "additive", "mlp"]
    print("held-out cells: grasp posture z_g RMS / pinch point in the wrist by FK of D_h(z) (mm), medians over the 50 episodes")
    print("  cell                  " + "  ".join(f"{m:>18s}" for m in methods) + "   own z_g (FK floor)")
    tot = {m: [] for m in methods}
    for t in range(len(ET)):
        h = EH.index(HELD[t]); msk = (tk == t) & (hd == h); zt = E["zg"][msk]; pt = act[msk]
        cells = []
        for m in methods:
            ez = float(np.median(np.sqrt(((zt - preds[t, m]) ** 2).mean(1))))
            ep = float(np.median(np.linalg.norm(pt - pinch_in_wrist(ET[t], EH[h], preds[t, m][None])[0], axis=1)) * 1000)
            tot[m].append((ez, ep)); cells.append(f"{ez:7.3f} / {ep:6.1f} mm")
        own = float(np.median(np.linalg.norm(pt - pinch_in_wrist(ET[t], EH[h], zt), axis=1)) * 1000)
        print(f"  {ET[t][:12]:12s}:{EH[h]:8s} " + "  ".join(f"{c:>18s}" for c in cells) + f"   {own:6.1f} mm")
    print("  mean                  " + "  ".join(f"{np.mean([x[0] for x in tot[m]]):7.3f} / {np.mean([x[1] for x in tot[m]]):6.1f} mm" for m in methods))
    print("POSTURE PRED DONE")


if __name__ == "__main__":
    main()
