"""Open-loop probe of a pi0.5 latent policy on demo observations (2026-11-25, composition failure diagnosis; openpi venv).

Question: a composition (diagonal) policy fails on its held-out (task, hand) cells in rollouts, and the videos show the wrist
not reaching the grasp pose. Does the policy already output a wrong wrist when it is fed the DEMO observations of that cell
(no simulator, no error accumulation)? For sampled demo frames of every cell the policy's action chunk is compared with the
recorded one: wrist position error (mm), wrist rotation error (deg), finger-latent error (per-dim std units).
Read with a second run of the multitask policy (trained on all cells) on the same frames: a cell that the diagonal policy
did not see but the multitask policy did should differ only there.
Caveat: the frames of the seen cells are training frames of the policy, so "seen" errors are fit errors, not held-out ones.

Frames come from the FULL multitask set (<...>/pi05-6hand-mt-goal-<tag>/all, which still has the held-out cells); the cell
of an episode = its position in the merge order of meta/xlvla_cells.json ("cells", or "sources" of subset_v3 sets). Action / state layout:
[wrist x, y, z, r6d (6) | finger latent z (32)], the wrist being the world pose of the hand-common wrist frame (wrist.py).

  cd <DexLatent> && PYTHONPATH=<DexLatent>:<cross_dex> XLA_PYTHON_CLIENT_PREALLOCATE=false <openpi python> -m \
     cross_dex.ours.diag.pi05_openloop --ckpt <step dir> --run <run> --repo_id <id> --root <full set>/all --out <json>
"""
import argparse
import json
import os
import pathlib
import sys

import numpy as np


def r6_to_rot(x):
    a, b = x[..., :3], x[..., 3:6]
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (a * b).sum(-1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], -1)          # columns = the frame's axes


def rot_deg(p, g):
    r = np.einsum("...ji,...jk->...ik", r6_to_rot(p), r6_to_rot(g))
    return np.degrees(np.arccos(np.clip((np.trace(r, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--repo_id", required=True)
    ap.add_argument("--action_dim", type=int, default=41)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--root", required=True, help="full multitask set (all cells), <...>/all")
    ap.add_argument("--cells", default="", help="comma list <task>:<hand>; default = all cells of the set")
    ap.add_argument("--episodes", type=int, default=6, help="episodes per cell (evenly spaced)")
    ap.add_argument("--frames", type=int, default=10, help="frames per episode (evenly spaced)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, os.environ.get("OPENPI_ROOT", "/workspace/codes/dexverse/openpi"))
    from openpi.policies import policy_config
    from dexverse_xlvla.pi05.openpi_train import make_config
    from dexverse_xlvla.pi05.v3_dataset import V3Dataset

    cfg_args = argparse.Namespace(run=a.run, exp="eval", action_dim=a.action_dim, horizon=a.horizon, repo_id=a.repo_id, max_token_len=None,
                                  batch=1, accum=1, workers=0, warmup=1, lr=1e-4, steps=1, decay_lr=1e-6, ema=0, seed=42,
                                  log_interval=1, save_interval=1, overwrite=False, resume=False, fsdp=1)       # as pi05/serve.py
    policy = policy_config.create_trained_policy(make_config(cfg_args), pathlib.Path(a.ckpt))
    ds = V3Dataset(a.root, a.horizon)
    cj = json.load(open(f"{a.root}/meta/xlvla_cells.json")); ep_ids = ds.eps.index.to_numpy()
    if "sources" in cj:      # sets written by pi05/subset_v3 or the joint / bimanual builders: per-cell episode counts
        keys = list(cj["sources"]); counts = [cj["sources"][k]["episodes"] for k in keys]
    else:                    # make_dataset: "cells" = [[task, hand], ...] in merge order, the same number of episodes each
        keys = [f"{t}:{h}" for t, h in cj["cells"]]; per, rem = divmod(len(ep_ids), len(keys))
        assert rem == 0, (len(ep_ids), len(keys)); counts = [per] * len(keys)
    assert sum(counts) == len(ep_ids), "episode table and xlvla_cells.json disagree"
    cell_of_ep = dict(zip(ep_ids, np.repeat(np.arange(len(keys)), counts)))
    from dexverse_xlvla.pi05.v3_dataset import PROMPTS
    first = {int(e): int(i) for i, e in zip(range(len(ds.ep) - 1, -1, -1), ds.ep[::-1])}      # first frame of each episode
    for e in ep_ids:         # the episode's task sentence must be its cell's task
        assert ds.prompts[int(ds.task[first[int(e)]])] == PROMPTS[keys[cell_of_ep[e]].split(":")[0]], (int(e), keys[cell_of_ep[e]])
    zstd = ds.action[:, 9:].std(0) + 1e-8
    want = [c for c in a.cells.split(",") if c] or keys
    assert not set(want) - set(keys), sorted(set(want) - set(keys))
    frames, cells = [], {}
    for c in want:
        ci = keys.index(c); eps = [e for e in ep_ids if cell_of_ep[e] == ci]
        rec = []
        for e in [eps[i] for i in np.unique(np.linspace(0, len(eps) - 1, a.episodes).round().astype(int))]:
            idx = np.flatnonzero(ds.ep == e)
            for j in np.unique(np.linspace(0, len(idx) - 1, a.frames).round().astype(int)):
                s = ds[int(idx[j])]
                pred = np.asarray(policy.infer({"image": s["image"], "wrist_image": s["wrist_image"], "state": s["state"], "prompt": s["prompt"]})["actions"], np.float32)
                gt = s["actions"]; n = min(len(pred), len(gt)); pred, gt = pred[:n, :a.action_dim], gt[:n]
                pos = np.linalg.norm(pred[:, :3] - gt[:, :3], axis=-1) * 1000
                r = {"cell": c, "episode": int(e), "frac": float(j / max(len(idx) - 1, 1)),
                     "wrist_pos_mm": float(pos.mean()), "wrist_pos_mm_last": float(pos[-1]),
                     "wrist_rot_deg": float(rot_deg(pred[:, 3:9], gt[:, 3:9]).mean()),
                     "z_err_std": float((np.abs(pred[:, 9:] - gt[:, 9:]) / zstd).mean()),
                     "gt_move_mm": float(np.linalg.norm(gt[-1, :3] - s["state"][:3]) * 1000),
                     "pred_move_mm": float(np.linalg.norm(pred[-1, :3] - s["state"][:3]) * 1000)}
                rec.append(r)
        frames += rec
        m = lambda k, rs: float(np.mean([x[k] for x in rs])) if rs else None
        ph = {"early": [x for x in rec if x["frac"] < 1 / 3], "mid": [x for x in rec if 1 / 3 <= x["frac"] < 2 / 3], "late": [x for x in rec if x["frac"] >= 2 / 3]}
        cells[c] = {"n": len(rec), **{k: m(k, rec) for k in ("wrist_pos_mm", "wrist_pos_mm_last", "wrist_rot_deg", "z_err_std", "gt_move_mm", "pred_move_mm")},
                    "by_phase": {p: {k: m(k, rs) for k in ("wrist_pos_mm", "wrist_rot_deg", "z_err_std")} for p, rs in ph.items()}}
        print(c, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in cells[c].items() if k != "by_phase"}), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"ckpt": a.ckpt, "run": a.run, "repo_id": a.repo_id, "root": a.root, "episodes": a.episodes, "frames": a.frames,
               "cells": cells, "frame_records": frames}, open(a.out, "w"), indent=1)
    print("ALL DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
