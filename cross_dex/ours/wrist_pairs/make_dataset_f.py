"""ours: pi0.5 training sets whose wrist is the f-common wrist (f_common.FCommon) on the arm mounting face (RSS2027, 2026-11-25).

Same sets as dexverse_xlvla.make_dataset (called unchanged per cell with XLVLA_WRIST_MOUNT = --mount: [mounting-face wrist 9 |
finger latent 32]); then the first 9 dims of observation.state / action of every cell are replaced by
EE_common = X o A_h o f(finger angles of the same vector)^-1 and the per-episode / dataset stats are recomputed. Finger angles
= the same clamped joint values the finger latent is encoded from (state: joint positions, action: joint targets).
<out>/<task>/<hand> per cell, <out>/all = all cells, <out>/all-diag = without --exclude cells. Videos are hard-linked.

  python make_dataset_f.py --ckpt <latent.pt> --wrist <calib dir> --out <root> --xwo <repo> --f <f ckpt> --bridge <inspire_bridge.json> \
      --mount <mount_flange.json> [--task t1,t2,..] [--hands ...] [--exclude <task>:<hand>,...]
"""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TASKS = "Dexverse-GraspBleach-v0,Dexverse-GraspPan-v0,Dexverse-GraspKettle-v0,Dexverse-FunctionalHammerStrike-v0"
DIAG = "Dexverse-GraspBleach-v0:shadow,Dexverse-GraspPan-v0:inspire,Dexverse-GraspKettle-v0:sharpa,Dexverse-FunctionalHammerStrike-v0:wuji"


class _LinkShutil:
    """shutil for make_dataset: video files are hard-linked instead of copied (never modified afterwards)."""
    def __getattr__(self, k):
        return getattr(shutil, k)

    @staticmethod
    def copytree(src, dst, **kw):
        if os.path.basename(src) == "videos":
            return shutil.copytree(src, dst, copy_function=os.link, **kw)
        return shutil.copytree(src, dst, **kw)

    @staticmethod
    def copy(src, dst):
        if src.endswith(".mp4"):
            return os.link(src, dst)
        return shutil.copy(src, dst)


def patch(MD, fc, m, hand, src, dst):
    """Replace the wrist dims of one converted cell by the f-common wrist; returns the largest round-trip error (m)."""
    info = json.load(open(f"{src}/meta/info.json")); per_ep = {}; rt = 0.0
    for f in sorted(glob.glob(f"{src}/data/*/*.parquet")):
        s, rel = pd.read_parquet(f), os.path.relpath(f, src); d = pd.read_parquet(f"{dst}/{rel}")
        assert (s["index"].to_numpy() == d["index"].to_numpy()).all()
        new = {}
        for key in ("action", "observation.state"):
            q = np.stack(s[key].to_numpy()).astype(np.float64); v = np.stack(d[key].to_numpy()).astype(np.float64)
            qn = m.angles_to_normalized(torch.tensor(q[:, m.data_index(MD.names(info, key))], dtype=torch.float32)).clamp(-1, 1)
            ang = fc.angles(hand, qn); ee = fc.to_common(hand, v[:, :9], ang)
            rt = max(rt, float(np.abs(fc.from_common(hand, ee, ang)[:, :3] - v[:, :3]).max()))
            v[:, :9] = ee; new[key] = v.astype(np.float32); d[key] = list(new[key])
        d.to_parquet(f"{dst}/{rel}")
        for ep in np.unique(d["episode_index"]):
            k = d["episode_index"].to_numpy() == ep; per_ep[int(ep)] = (new["action"][k], new["observation.state"][k])
    for f in sorted(glob.glob(f"{dst}/meta/episodes/*/*.parquet")):
        df = pd.read_parquet(f); rows = [per_ep[int(e)] for e in df["episode_index"]]
        for j, key in ((0, "action"), (1, "observation.state")):
            per_row = [MD.stats(r[j]) for r in rows]
            for st in per_row[0]:
                df[f"stats/{key}/{st}"] = [p[st] for p in per_row]
        df.to_parquet(f)
    allstats = json.load(open(f"{dst}/meta/stats.json"))
    for j, key in ((0, "action"), (1, "observation.state")):
        allstats[key] = {k: v.tolist() for k, v in MD.stats(np.concatenate([v[j] for v in per_ep.values()])).items()}
    json.dump(allstats, open(f"{dst}/meta/stats.json", "w"), indent=4)
    return rt


def main():
    ap = argparse.ArgumentParser()
    for k in ("ckpt", "wrist", "out", "xwo", "f", "bridge", "mount"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--task", default=TASKS); ap.add_argument("--hands", default="shadow,allegro,inspire,leap,sharpa,wuji"); ap.add_argument("--exclude", default=DIAG)
    a = ap.parse_args(); os.environ["XLVLA_WRIST_MOUNT"] = a.mount
    import dexverse_xlvla.make_dataset as MD
    from dexverse_xlvla.check_hands import dataset_dir
    from dexverse_xlvla.eval_latent import load
    from dexverse_xlvla.wrist import load_wrists
    from f_common import FCommon
    MD.shutil = _LinkShutil()
    tasks, hands = a.task.split(","), a.hands.split(","); excl = {tuple(c.split(":")) for c in a.exclude.split(",") if c}
    tr = load(a.ckpt)
    for ae in tr.autoencoders.values():
        ae.eval()
    wf = {"xwo": a.xwo, "f": a.f, "bridge": a.bridge, "mount": a.mount}; fc = FCommon(wf, {h: tr.hand_models[h] for h in hands})
    print("[f] frame fit:", json.dumps(fc.fit), flush=True); log = {}
    for t in tasks:
        wrists = load_wrists(f"{a.wrist}/wrist_calib_{t}.json", {h: tr.hand_models[h] for h in hands})
        for h in hands:
            dst = f"{a.out}/{t}/{h}"
            if not os.path.exists(f"{dst}/.done"):
                MD.convert(tr, wrists, h, dataset_dir(t, h), dst)
                rt = patch(MD, fc, tr.hand_models[h], h, dataset_dir(t, h), dst); json.dump({"round_trip_m": rt}, open(f"{dst}/.done", "w"))
            log[f"{t}:{h}"] = json.load(open(f"{dst}/.done"))["round_trip_m"]; print(f"[f] {t} {h}: round trip {log[f'{t}:{h}'] * 1e3:.5f} mm", flush=True)
    cells = [(t, h) for t in tasks for h in hands]
    for name, cs, ex in (("all", cells, []), ("all-diag", [c for c in cells if c not in excl], sorted(map(list, excl)))):
        if name == "all-diag" and not excl:
            continue
        MD.merge([f"{a.out}/{t}/{h}" for t, h in cs], f"{a.out}/{name}")
        json.dump({"tasks": tasks, "hands": hands, "excluded": ex, "task_onehot": False, "cells": [list(c) for c in cs], "wrist_f": wf,
                   "wrist_mount": a.mount, "frame_fit": fc.fit, "round_trip_m": log}, open(f"{a.out}/{name}/meta/xlvla_cells.json", "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
