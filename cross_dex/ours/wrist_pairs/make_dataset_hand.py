"""ours: a merged pi0.5 training set whose prompts name the hand (RSS2027, 2026-11-25, wrist adaptation ablation).

From the per-cell sets of an existing make_dataset output (<src>/<task>/<hand>): the cell is linked into <out>/<task>/<hand>
(videos and data hard-linked, meta copied), its task string becomes "<task string> | hand=<hand>" (meta/tasks.parquet and the
episode table), then dexverse_xlvla.make_dataset.merge builds <out>/all (and <out>/all-diag without --exclude cells).
dexverse_xlvla.pi05.v3_dataset.task_prompt turns such a string into "<task sentence> with the <hand> hand".
States and actions are not touched: with <src> = the demo-grasp-point sets the wrist position is shared (grasp point) and the
wrist orientation stays the hand's own, which the policy can now output per hand.

  python make_dataset_hand.py --src <make_dataset out> --out <new root> [--exclude <task>:<hand>,...]
"""
import argparse
import glob
import json
import os
import shutil
import subprocess

import pandas as pd

DIAG = "Dexverse-GraspBleach-v0:shadow,Dexverse-GraspPan-v0:inspire,Dexverse-GraspKettle-v0:sharpa,Dexverse-FunctionalHammerStrike-v0:wuji"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True); ap.add_argument("--exclude", default=DIAG)
    a = ap.parse_args()
    import dexverse_xlvla.make_dataset as MD
    from dexverse_xlvla.pi05.v3_dataset import HAND_TAG, task_prompt
    cj = json.load(open(f"{a.src}/all/meta/xlvla_cells.json")); cells = [tuple(c) for c in cj["cells"]]; excl = {tuple(c.split(":")) for c in a.exclude.split(",") if c}
    for t, h in cells:
        s, d = f"{a.src}/{t}/{h}", f"{a.out}/{t}/{h}"
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d); shutil.copytree(f"{s}/meta", f"{d}/meta")
        for sub in ("videos", "data"):
            subprocess.run(["cp", "-al", f"{s}/{sub}", f"{d}/{sub}"], check=True)
        tk = pd.read_parquet(f"{d}/meta/tasks.parquet"); ren = {x: f"{x}{HAND_TAG}{h}" for x in tk.index}
        tk.index = pd.Index([ren[x] for x in tk.index], name=tk.index.name); tk.to_parquet(f"{d}/meta/tasks.parquet")
        for f in sorted(glob.glob(f"{d}/meta/episodes/*/*.parquet")):
            e = pd.read_parquet(f)
            if "tasks" in e:
                e["tasks"] = [[ren[str(x)] for x in v] for v in e["tasks"]]; e.to_parquet(f)
        print(t, h, {k: task_prompt(k) for k in tk.index}, flush=True)

    class _Link:
        def __getattr__(self, k):
            return getattr(shutil, k)

        @staticmethod
        def copy(src, dst):
            return os.link(src, dst) if src.endswith(".mp4") else shutil.copy(src, dst)
    MD.shutil = _Link()
    for name, cs in (("all", cells), ("all-diag", [c for c in cells if c not in excl])):
        MD.merge([f"{a.out}/{t}/{h}" for t, h in cs], f"{a.out}/{name}")
        json.dump(dict(cj, cells=[list(c) for c in cs], excluded=sorted(map(list, excl)) if name == "all-diag" else [], hand_prompt=True, source=os.path.abspath(a.src)),
                  open(f"{a.out}/{name}/meta/xlvla_cells.json", "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
