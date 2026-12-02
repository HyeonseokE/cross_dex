"""Affordance labels (make_labels.py) re-indexed to a merged LeRobot training set (RSS2027 affordance-guided, 2026-11-27).

The training sets replay the pickles, so 24 of 1,200 episodes end 1-16 frames earlier or later than the recording. Dataset frame i
of an episode takes the label of recorded state i; a dataset episode longer than the recording repeats the last recorded state.
Cells follow meta/xlvla_cells.json (50 episodes each, in order); the order is checked by the episode lengths.

  python align_labels.py [--labels <dir>] [--dataset <.../all>] [--out <npz>]
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

WS = os.environ.get("WORKSPACE", "/workspace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=f"{WS}/datasets/dexverse/affordance_labels")
    ap.add_argument("--dataset", default=f"{WS}/datasets/dexverse/ours_latent/pi05-6hand-mt-goal-eh/all")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(); out = a.out or f"{a.labels}/aligned_6hand-mt.npz"
    cells = json.load(open(f"{a.dataset}/meta/xlvla_cells.json"))["cells"]
    E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.dataset}/meta/episodes/**/*.parquet", recursive=True))]).sort_values("episode_index")
    L = E["length"].to_numpy(); start = E["dataset_from_index"].to_numpy(); assert len(L) == 50 * len(cells), (len(L), len(cells))
    keys = ("subtask", "obj_pose", "contact_pt", "contact_pt_loo", "tool_pt", "target_pt"); A = {k: [] for k in keys}; A["index"] = []; A["cell"] = []; same = cut = pad = moved = 0
    for ci, (task, hand) in enumerate(cells):
        z = np.load(f"{a.labels}/{task.replace('Dexverse-', '').replace('-v0', '')}_{hand}.npz"); ep = z["episode"]
        for e in range(50):
            m = np.nonzero(ep == e)[0]; n = L[ci * 50 + e]; d = n - (len(m) - 1)                  # recorded states = actions + 1
            assert abs(d) <= 20, (task, hand, e, n, len(m))                                       # a larger gap means the cell order is wrong
            same += d == 0; cut += max(-d, 0); pad += max(d, 0); moved += d != 0
            idx = m[np.minimum(np.arange(n), len(m) - 1)]
            for k in keys:
                A[k].append(z[k][idx])
            A["index"].append(start[ci * 50 + e] + np.arange(n)); A["cell"].append(np.full(n, ci))
    A = {k: np.concatenate(v) for k, v in A.items()}; assert (A["index"] == np.arange(len(A["index"]))).all()
    np.savez_compressed(out, cells=np.array(["|".join(c) for c in cells]), **A)
    print(f"frames {len(A['index'])} episodes {len(L)} same length {same} changed {moved} (frames cut {cut}, repeated {pad}) nan {int(sum(np.isnan(A[k]).sum() for k in keys if A[k].dtype.kind == 'f'))} -> {out}")


if __name__ == "__main__":
    main()
