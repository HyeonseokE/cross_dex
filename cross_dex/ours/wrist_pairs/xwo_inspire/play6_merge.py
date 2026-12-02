"""Six-hand play data: the colleague's play_data2 dataset (5 hands) + Inspire simulated on the same scenes (RSS2027, 2026-11-25).

The 5-hand results are kept as they are (dataset.npz); Inspire rows come from play6_sim.py output (sim/inspire_bXXXX.npz).
Inspire's per-scene ok = success & plan_ok & action-point rule, the rule of pd2.assemble (pinch / tripod: action point < 15 mm
from the target; power: axial < 30 mm and radial < r_palm + 15 mm). Kept scenes = their kept (all 5 hands ok) & Inspire ok.
Hand axis order of the output: sharpa, allegro, leap, shadow, wuji, inspire.
  python play6_merge.py --dataset <pilot_v0/dataset.npz> --scenes scenes.npz --sim sim --out dataset6.npz
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

PER = ("q", "q_close_target", "T_WP", "T_WO", "T_OP", "T_OP_plan", "T_WO_init", "contact_force", "contact_pos", "action_point_w", "target_w", "ap_dist",
       "init_disp", "init_force", "close_disp", "slip", "slip_rot", "rise", "success", "plan_ok")


def main():
    ap = argparse.ArgumentParser()
    for k in ("dataset", "scenes", "sim", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    D = dict(np.load(a.dataset, allow_pickle=False)); S = dict(np.load(a.scenes, allow_pickle=False)); meta = json.loads(str(D["meta"]))
    files = {int(Path(f).stem.split("_b")[1]): f for f in glob.glob(f"{a.sim}/inspire_b*.npz")}; rows = {}
    for b in sorted(files):
        d = dict(np.load(files[b], allow_pickle=False)); jn, bn = d["joint_names"].tolist(), d["body_names"].tolist()
        for k in (*PER, "scene"):
            rows.setdefault(k, []).append(d[k])
    r = {k: np.concatenate(v) for k, v in rows.items()}; o = np.argsort(r["scene"]); r = {k: v[o] for k, v in r.items()}
    sid = D["scene"]; pos = {int(s): i for i, s in enumerate(r["scene"])}; have = np.array([int(s) in pos for s in sid]); ix = np.array([pos.get(int(s), 0) for s in sid])
    print("inspire scenes simulated", len(r["scene"]), "of", len(sid), "| batches", sorted(files))
    is_pow = S["grasp"][sid] == "power"; x = {k: v[ix] for k, v in r.items()}
    a_W = np.einsum("nij,nj->ni", x["T_WO"][:, :3, :3], S["T_OG"][sid][:, :3, 0]); dv = x["action_point_w"] - x["target_w"]
    ax = np.abs((dv * a_W).sum(-1)); rad = np.linalg.norm(dv - (dv * a_W).sum(-1, keepdims=True) * a_W, axis=-1)
    ap_ok = np.where(is_pow, (ax < 0.030) & (rad < S["r_palm"][sid] + 0.015), x["ap_dist"] < 0.015)
    ok = have & x["success"] & x["plan_ok"] & ap_ok; kept6 = D["kept"] & ok
    out = dict(D); out["kept5"] = D["kept"]; out["kept"] = kept6; out["hand_ok"] = np.concatenate([D["hand_ok"], ok[:, None]], 1)
    for k in PER:
        v, old = x[k], D[k]
        if k in ("q", "q_close_target"):
            w = max(old.shape[2], v.shape[1]); old = np.pad(old, ((0, 0), (0, 0), (0, w - old.shape[2]))); v = np.pad(v, ((0, 0), (0, w - v.shape[1])))
        if k in ("contact_force", "contact_pos"):
            w = max(old.shape[2], v.shape[1]); old = np.pad(old, ((0, 0), (0, 0), (0, w - old.shape[2]), (0, 0))); v = np.pad(v, ((0, 0), (0, w - v.shape[1]), (0, 0)))
        out[k] = np.concatenate([old, v[:, None].astype(old.dtype)], 1)
    meta["hands"] = list(meta["hands"]) + ["inspire"]; meta["joint_names"]["inspire"] = jn; meta["body_names"]["inspire"] = bn
    meta["inspire_added"] = "cross_dex/ours/wrist_pairs/xwo_inspire (2026-11-25): same scenes, coupled planner, pd2.sim_gen unchanged"
    out["meta"] = json.dumps(meta); np.savez_compressed(a.out, **out); G = S["grasp"][sid]
    summ = {"attempted": int(len(sid)), "kept5": int(D["kept"].sum()), "kept6": int(kept6.sum()), "inspire_ok": float(ok.mean()), "inspire_success": float((have & x["success"]).mean()),
            "inspire_plan_ok": float((have & x["plan_ok"]).mean()), "inspire_ap_ok": float((have & ap_ok).mean()),
            "inspire_ok_per_grasp": {g: float(ok[G == g].mean()) for g in ("pinch", "tripod", "power")},
            "kept6_per_grasp": {g: int(kept6[G == g].sum()) for g in ("pinch", "tripod", "power")}, "kept5_per_grasp": {g: int(D["kept"][G == g].sum()) for g in ("pinch", "tripod", "power")}}
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summ, indent=2)); print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
