"""Frames + projected affordance labels of one episode per (task, hand) cell, as one JSON for a web viewer (RSS2027, 2026-11-27).

Same camera model as viz_labels.py. Per cell: --frames frames (half before lift onset, half after), each a JPEG (base64) of the
third-person training video plus the image coordinates of the tool point and target point and of the surface points of the
affordance maps (make_maps.py: contact and functional channel; points facing the camera with a score above --min).

  python export_viz.py --out viz.json [--episode 0] [--frames 10] [--width 480]
"""
import argparse
import base64
import glob
import io
import json
import os

import av
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

WS = os.environ.get("WORKSPACE", "/workspace")
CAM_POS = np.array([-1.5, 0.0, 1.5]); CAM_R = Rotation.from_quat([0.0, 0.175, 0.0, 0.985]).as_matrix(); FOCAL, APERTURE = 24.0, 20.955


def project(p, w, h):
    c = (p - CAM_POS) @ CAM_R; f = w * FOCAL / APERTURE
    return [float(w / 2 - f * c[1] / c[0]), float(h / 2 - f * c[2] / c[0]), float(f / c[0])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=f"{WS}/datasets/dexverse/affordance_labels")
    ap.add_argument("--dataset", default=f"{WS}/datasets/dexverse/ours_latent/pi05-6hand-mt-goal-eh/all")
    ap.add_argument("--episode", type=int, default=0); ap.add_argument("--frames", type=int, default=10); ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--quality", type=int, default=70); ap.add_argument("--min", type=float, default=0.08); ap.add_argument("--two_sided", action="store_true"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); Z = np.load(f"{a.labels}/aligned_6hand-mt.npz"); M = json.load(open(f"{a.labels}/meta.json"))["tasks"]
    E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.dataset}/meta/episodes/**/*.parquet", recursive=True))]).sort_values("episode_index")
    key = "observation.images.third_person"; fps = json.load(open(f"{a.dataset}/meta/info.json"))["fps"]; R = {"cells": []}
    MAP = {t: np.load(f"{a.labels}/map_{t}.npz") for t in M}; MM = json.load(open(f"{a.labels}/maps_meta.json"))["tasks"]
    for ci, cell in enumerate(Z["cells"]):
        task, hand = cell.split("|"); t = task.replace("Dexverse-", "").replace("-v0", ""); e = E.iloc[ci * 50 + a.episode]; s0, n = int(e["dataset_from_index"]), int(e["length"])
        sub = Z["subtask"][s0:s0 + n]; L = int(np.argmax(sub)); h1 = a.frames // 2
        pick = sorted(set(np.linspace(0, L - 1, h1).astype(int).tolist()) | set(np.linspace(L, n - 1, a.frames - h1).astype(int).tolist()))
        path = f"{a.dataset}/videos/{key}/chunk-{int(e[f'videos/{key}/chunk_index']):03d}/file-{int(e[f'videos/{key}/file_index']):03d}.mp4"
        t0 = float(e[f"videos/{key}/from_timestamp"]); want = {int(round(t0 * fps)) + i: i for i in pick}; fr_out = []
        with av.open(path) as c:
            st = c.streams.video[0]; c.seek(int(max(t0 - 1, 0) / st.time_base), stream=st)
            for fr in c.decode(st):
                k = int(round(float(fr.pts * st.time_base) * fps))
                if k in want:
                    i = want.pop(k); im = fr.to_image().convert("RGB"); w, h = im.size; s = a.width / w; im = im.resize((a.width, int(round(h * s)))); b = io.BytesIO(); im.save(b, "JPEG", quality=a.quality)
                    P = {k2: project(Z[k2][s0 + i], w, h) for k2 in ("contact_pt", "tool_pt", "target_pt")}
                    q = Z["obj_pose"][s0 + i]; Ro = Rotation.from_quat(q[[4, 5, 6, 3]]).as_matrix(); pw = MAP[t]["points"] @ Ro.T + q[:3]; nw = MAP[t]["normals"] @ Ro.T
                    c = (pw - CAM_POS) @ CAM_R; f = w * FOCAL / APERTURE; uv = np.stack([w / 2 - f * c[:, 1] / c[:, 0], h / 2 - f * c[:, 2] / c[:, 0]], 1) * s
                    front = np.abs(((pw - CAM_POS) * nw).sum(1)) >= 0 if a.two_sided else ((pw - CAM_POS) * nw).sum(1) < 0
                    maps = {}                                                    # the pan's underside faces away from the camera: draw it anyway
                    for ch in ("contact", "functional"):
                        sc = MAP[t][ch]; m = (front | (t == "GraspPan" and ch == "functional")) & (sc > a.min); maps[ch] = np.c_[np.round(uv[m]).astype(int), np.round(sc[m] * 100).astype(int)].reshape(-1).tolist()
                    fr_out.append({"i": int(i), "sub": int(sub[i]), "img": base64.b64encode(b.getvalue()).decode(), "maps": maps, "px_per_m": float(P["contact_pt"][2] * s),
                                   "contact": [P["contact_pt"][0] * s, P["contact_pt"][1] * s, M[t]["contact_radius_m"] * P["contact_pt"][2] * s],
                                   "tool": [P["tool_pt"][0] * s, P["tool_pt"][1] * s], "target": [P["target_pt"][0] * s, P["target_pt"][1] * s],
                                   "dist_mm": float(np.linalg.norm(Z["tool_pt"][s0 + i] - Z["target_pt"][s0 + i]) * 1e3),
                                   "w3": {k2: np.round(Z[k2][s0 + i], 3).tolist() for k2 in ("contact_pt", "tool_pt", "target_pt")}})
                if not want:
                    break
        fr_out.sort(key=lambda x: x["i"]); R["cells"].append({"task": t, "hand": hand, "n": n, "lift": L, "subtasks": M[t]["subtasks"], "radius_mm": M[t]["contact_radius_m"] * 1e3,
                                                               "threshold_mm": M[t]["success_threshold_m"] * 1e3, "func_source": MM[t]["functional_source"], "hand_iou": MM[t]["hand_vs_rest_iou_at_0.3"].get(hand), "loo_iou": MM[t]["loo_iou_at_0.3"].get(hand), "w": a.width, "h": int(round(h * s)), "frames": fr_out})
        print(t, hand, "frames", len(fr_out), "of", n, "lift", L, flush=True)
    json.dump(R, open(a.out, "w")); print("size MB", os.path.getsize(a.out) / 1e6)


if __name__ == "__main__":
    main()
