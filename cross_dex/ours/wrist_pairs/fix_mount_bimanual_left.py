"""Correct the left-hand mounting-face wrist files of the bimanual sets where the z-mirror assumption of
code/wrist_export_bimanual.py (c_left = diag(1, 1, -1) c_right) misses the left hand's real mounting face (2026-11-26).

Input: the report of verify_mount_bimanual_usd.py (per task x hand x side: the root-link point the file uses and the USD point =
the right hand's mount point carried to the left hand by the left/right geometry mirror of the bimanual USD).
For a failing left file the origin is moved by the constant root-link offset d = usd_point - file_point. The canonical wrist
frame R (rot6d of the vector) is fixed to the root link, so the move is a constant e in the canonical frame:
new = old + R e (state and action alike; same rule as the exporter, i.e. c_left_new = c_left_old - e). e is computed from the
FK of the verify run (e = R^T B R_root d, averaged; its spread is reported) and must be the same for every task of a hand.
Only the origin changes; rot6d, index, episode_index and frame_index are copied.

  python fix_mount_bimanual_left.py --report verify.json --usd <robot_agents> --demos <dv-demos-v0> --mount <cross-dex-hand-mount>
         --hands inspire,leap --out <dir>    # writes <dir>/wrist/<env>/<hand>_left.{parquet,meta.json}
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pxr import Usd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_mount_bimanual_usd as V   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True); ap.add_argument("--usd", required=True); ap.add_argument("--demos", required=True)
    ap.add_argument("--mount", required=True); ap.add_argument("--hands", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep = {(r["task"], r["hand"], r["side"]): r for r in json.load(open(a.report))}
    for h in a.hands.split(","):
        stage = Usd.Stage.Open(f"{a.usd}/{V.USD_BI[h]}"); J = V.joints(stage)
        es = []
        for t, (cat, env) in V.TASKS.items():
            r = rep[(t, h, "left")]
            d = np.array(r["usd_point_root_m"]) - np.array(r["file_point_root_m"])
            src = glob.glob(f"{a.demos}/v0/teleop_lerobot/{cat}/{env}/floating_{h}_bimanual")[0]
            names_all = json.load(open(f"{src}/meta/info.json"))["features"]["observation.state"]["names"]
            st = pd.concat([pd.read_parquet(f, columns=["index", "observation.state"]) for f in sorted(glob.glob(f"{src}/data/*/*.parquet"))]).sort_values("index")
            meta = json.load(open(f"{a.mount}/wrist/{env}/{h}_left.meta.json")); wn = meta["wrist_joint_names"]
            w = pd.read_parquet(f"{a.mount}/wrist/{env}/{h}_left.parquet").sort_values("index")
            assert (w["index"].to_numpy() == st["index"].to_numpy()).all()
            S = np.stack(st["observation.state"].to_numpy()).astype(np.float64); q = S[:, [names_all.index(n) for n in wn]]
            X = np.stack(w["observation.state.wrist_mount"].to_numpy()).astype(np.float64)
            order = V.chain_order(J, wn); last = J[order[-1]]["b1"]
            fr = V.fixed_from(J, last); root = [b for b in fr if b.split("/")[-1] == r["root"]][0]
            sel = np.linspace(0, len(q) - 1, min(3000, len(q))).astype(int)
            Ms = V.fk(J, order, wn, q[sel]) @ fr[root]
            P = np.einsum("tij,j->ti", Ms[:, :3, :3], np.array(r["file_point_root_m"])) + Ms[:, :3, 3]
            B, _ = V.rigid(P, X[sel, :3])
            Rc = V.r6(X[sel, 3:])
            e_t = np.einsum("tji,tj->ti", Rc, np.einsum("ij,tjk,k->ti", B, Ms[:, :3, :3], d))
            e = e_t.mean(0); spread = float(np.abs(e_t - e).max())
            es.append(e)
            out = {}
            for col in ("observation.state.wrist_mount", "action.wrist_mount"):
                v = np.stack(w[col].to_numpy()).astype(np.float64)
                v[:, :3] = v[:, :3] + np.einsum("nij,j->ni", V.r6(v[:, 3:]), e)
                out[col] = v.astype(np.float32)
            os.makedirs(f"{a.out}/wrist/{env}", exist_ok=True)
            tb = pa.table({"index": pa.array(w["index"].to_numpy().astype(np.int64)), "episode_index": pa.array(w["episode_index"].to_numpy().astype(np.int64)),
                           "frame_index": pa.array(w["frame_index"].to_numpy().astype(np.int64)),
                           "observation.state.wrist_mount": pa.array(list(out["observation.state.wrist_mount"]), type=pa.list_(pa.float32())),
                           "action.wrist_mount": pa.array(list(out["action.wrist_mount"]), type=pa.list_(pa.float32()))})
            pq.write_table(tb, f"{a.out}/wrist/{env}/{h}_left.parquet")
            ns, na = out["observation.state.wrist_mount"], out["action.wrist_mount"]
            ep = w["episode_index"].to_numpy(); ok = np.r_[ep[1:] == ep[:-1], False]
            old_c = np.array(meta["c_canonical_frame_m"])
            meta["c_canonical_frame_m_before_fix"] = meta["c_canonical_frame_m"]
            meta["c_canonical_frame_m"] = [round(float(x), 6) for x in old_c - e]
            meta["method"] += ("; 2026-11-26 fix (cross_dex/ours/wrist_pairs/fix_mount_bimanual_left.py): the z-mirror missed this hand's "
                               "left mounting face, origin moved by e (canonical frame) so that it is the right hand's mount point carried "
                               "to the left hand by the left/right geometry mirror of the bimanual USD")
            meta["fix_2026_11_26"] = dict(e_canonical_m=[round(float(x), 6) for x in e], e_spread_mm=round(spread * 1e3, 4),
                                          root_link=r["root"], usd_point_root_m=r["usd_point_root_m"], previous_point_root_m=r["file_point_root_m"],
                                          move_mm=round(float(np.linalg.norm(d) * 1e3), 2))
            meta["check"].update({"action_t_vs_state_t+1_mm_median": float(np.median(np.linalg.norm(na[:-1][ok[:-1], :3] - ns[1:][ok[:-1], :3], axis=1)) * 1e3),
                                  "action_t_vs_state_t_mm_median": float(np.median(np.linalg.norm(na[:, :3] - ns[:, :3], axis=1)) * 1e3),
                                  "origin_travel_mm": [round(float(x), 1) for x in (ns[:, :3].max(0) - ns[:, :3].min(0)) * 1e3],
                                  "state_mean_xyz": [round(float(x), 4) for x in ns[:, :3].mean(0)],
                                  "origin_shift_vs_pinch_mm": round(float(np.linalg.norm(old_c - e) * 1e3), 2)})
            json.dump(meta, open(f"{a.out}/wrist/{env}/{h}_left.meta.json", "w"), indent=1)
            print(f"{env:32s} {h:8s} left: move {np.linalg.norm(d)*1e3:.2f} mm, e {np.round(e*1e3,3).tolist()} mm (spread {spread*1e3:.4f})", flush=True)
        E = np.array(es); print(f"{h}: e across tasks max deviation {np.abs(E - E.mean(0)).max()*1e3:.4f} mm", flush=True)
    print("FIX_DONE")


if __name__ == "__main__":
    main()
