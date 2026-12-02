"""Affordance labels drawn on the third-person training video of one episode (RSS2027 affordance-guided, 2026-11-27).

Camera = DexVerse baseline_v1 third_person_camera (pos (-1.5, 0, 1.5), rot wxyz (0.985, 0, 0.175, 0), "world" convention:
forward +X, up +Z; focal 24 mm, horizontal aperture 20.955 mm). Red = contact region (grasp here), blue = tool point,
green = target point, white line = tool -> target. The picture itself is the check that the labels and the camera model agree.

  python viz_labels.py --task Dexverse-GraspKettle-v0 --hand shadow --episode 0 --out kettle.png
"""
import argparse
import glob
import json
import os

import av
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

WS = os.environ.get("WORKSPACE", "/workspace")
CAM_POS = np.array([-1.5, 0.0, 1.5]); CAM_R = Rotation.from_quat([0.0, 0.175, 0.0, 0.985]).as_matrix(); FOCAL, APERTURE = 24.0, 20.955


def project(p, w, h):
    c = (p - CAM_POS) @ CAM_R; f = w * FOCAL / APERTURE                       # camera axes: x forward, y left, z up
    return np.stack([w / 2 - f * c[..., 1] / c[..., 0], h / 2 - f * c[..., 2] / c[..., 0]], -1), f / c[..., 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=f"{WS}/datasets/dexverse/affordance_labels")
    ap.add_argument("--dataset", default=f"{WS}/datasets/dexverse/ours_latent/pi05-6hand-mt-goal-eh/all")
    ap.add_argument("--task", default="Dexverse-GraspKettle-v0"); ap.add_argument("--hand", default="shadow"); ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--frames", type=int, default=6); ap.add_argument("--out", required=True)
    a = ap.parse_args(); Z = np.load(f"{a.labels}/aligned_6hand-mt.npz"); M = json.load(open(f"{a.labels}/meta.json"))["tasks"][a.task.replace("Dexverse-", "").replace("-v0", "")]
    ci = list(Z["cells"]).index(f"{a.task}|{a.hand}"); gi = ci * 50 + a.episode
    E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.dataset}/meta/episodes/**/*.parquet", recursive=True))]).sort_values("episode_index").iloc[gi]
    key = "observation.images.third_person"; s0, n = int(E["dataset_from_index"]), int(E["length"])
    path = f"{a.dataset}/videos/{key}/chunk-{int(E[f'videos/{key}/chunk_index']):03d}/file-{int(E[f'videos/{key}/file_index']):03d}.mp4"
    sub = Z["subtask"][s0:s0 + n]; L = int(np.argmax(sub)); pick = sorted(set(np.linspace(0, L - 1, a.frames // 2).astype(int)) | set(np.linspace(L, n - 1, a.frames - a.frames // 2).astype(int)))
    t0 = float(E[f"videos/{key}/from_timestamp"]); fps = json.load(open(f"{a.dataset}/meta/info.json"))["fps"]; want = {int(round(t0 * fps)) + i: i for i in pick}; tiles = []
    with av.open(path) as c:
        st = c.streams.video[0]; c.seek(int(max(t0 - 1, 0) / st.time_base), stream=st)
        for fr in c.decode(st):
            k = int(round(float(fr.pts * st.time_base) * fps))
            if k in want:
                i = want.pop(k); im = fr.to_image().convert("RGB"); w, h = im.size; S = 3; im = im.resize((w * S, h * S), Image.LANCZOS); d = ImageDraw.Draw(im)
                P = {k2: project(Z[k2][s0 + i], w, h) for k2 in ("contact_pt", "tool_pt", "target_pt")}
                (u, v), z = P["contact_pt"]; r = M["contact_radius_m"] * z * S; d.ellipse([u * S - r, v * S - r, u * S + r, v * S + r], outline=(255, 40, 40), width=3)
                (tu, tv), _ = P["tool_pt"]; (gu, gv), _ = P["target_pt"]
                if sub[i]:
                    d.line([tu * S, tv * S, gu * S, gv * S], fill=(255, 255, 255), width=2)
                for (x, y), col in (((tu, tv), (40, 120, 255)), ((gu, gv), (40, 220, 80))):
                    d.ellipse([x * S - 7, y * S - 7, x * S + 7, y * S + 7], fill=col, outline=(255, 255, 255))
                d.rectangle([0, 0, w * S, 26], fill=(0, 0, 0)); d.text((6, 6), f"frame {i}/{n}  subtask {sub[i]}: {M['subtasks'][sub[i]]}", fill=(255, 255, 255)); tiles.append((i, im))
            if not want:
                break
    tiles = [t for _, t in sorted(tiles, key=lambda x: x[0])]; w, h = tiles[0].size; cols = (len(tiles) + 1) // 2; sheet = Image.new("RGB", (w * cols, h * 2))
    for j, t in enumerate(tiles):
        sheet.paste(t, ((j % cols) * w, (j // cols) * h))
    sheet.save(a.out); print(a.task, a.hand, "episode", a.episode, "frames", n, "lift at", L, "picked", pick, "image", tiles[0].size, "->", a.out)


if __name__ == "__main__":
    main()
