"""Alignment check: frames of the new per-episode files vs the same frames decoded from the v3 concatenated file
(PSNR at offset 0 must beat offsets -1/+1). usage: python check_align.py <v3 merged> <v2 out> <n episodes> [max ep]"""
import glob, os, random, subprocess, sys
import numpy as np, pandas as pd

FF = os.path.join(os.environ["FFMPEG_BIN"], "ffmpeg") if os.environ.get("FFMPEG_BIN") else "ffmpeg"   # was a fixed home path


def frames(path, ss=None, n=None, size=256):
    cmd = [FF, "-v", "error"] + (["-ss", f"{ss:.6f}"] if ss is not None else []) + ["-i", path]
    cmd += (["-frames:v", str(n)] if n else []) + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    b = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(b, np.uint8).reshape(-1, size, size, 3).astype(np.float32)


def psnr(a, b):
    return 10 * np.log10(255 ** 2 / max(float(((a - b) ** 2).mean()), 1e-9))


src, out, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
mx = int(sys.argv[4]) if len(sys.argv) > 4 else None
E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{src}/meta/episodes/*/*.parquet"))]).sort_values("episode_index")
if mx:
    E = E.head(mx)
cams = [c.split("/")[1] for c in E.columns if c.endswith("/from_timestamp")]
random.seed(0)
bad = 0
for ei in sorted(random.sample(list(E.episode_index), min(k, len(E)))):
    e = E[E.episode_index == ei].iloc[0]
    n = int(e["length"])
    for c in cams:
        f0 = float(e[f"videos/{c}/from_timestamp"])
        ck, fk = int(e[f"videos/{c}/chunk_index"]), int(e[f"videos/{c}/file_index"])
        s = f"{src}/videos/{c}/chunk-{ck:03d}/file-{fk:03d}.mp4"
        st = max(0.0, f0 - 1.0)
        ref = frames(s, st, n + 40)
        off0 = int(round((f0 - st) * 20))
        new = frames(f"{out}/videos/chunk-{ei // 1000:03d}/{c}/episode_{ei:06d}.mp4")
        idx = [0, n // 2, n - 1]
        p = {d: np.mean([psnr(new[i], ref[off0 + i + d]) for i in idx if 0 <= off0 + i + d < len(ref)]) for d in (-1, 0, 1)}
        ok = p[0] > max(p[-1], p[1]) and len(new) == n
        bad += not ok
        print(f"ep {ei:4d} {c.split('.')[-1]:12s} n {n} new {len(new)} psnr -1 {p[-1]:.1f} 0 {p[0]:.1f} +1 {p[1]:.1f} {'OK' if ok else 'BAD'}")
print("ALIGN_OK" if bad == 0 else f"ALIGN_BAD {bad}")
