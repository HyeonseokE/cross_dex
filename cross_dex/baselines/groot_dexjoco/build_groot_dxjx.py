"""Build GR00T-LeRobot (v2.1 + meta/modality.json) datasets from the DexJoCo-X LeRobot v3.0 sets used for the pi0.5 runs
(data/lerobot_dxjx/<group>/merged: 7 hands x 3 tasks x 50 demos, 20 fps, 256x256 H.264, pre-normalized labels).
Same state/action/prompt/cameras as pi0.5: single = native[0:32] (right), bimanual = 64-D [right native 0:32 | left 40:72].
Per episode: rows dataset_from_index..to_index -> one parquet; each camera segment [from_timestamp, to_timestamp) of the
concatenated v3 file -> its own H.264 file (frame-accurate re-encode, exact frame count checked).
usage: python build_groot_dxjx.py <single|bimanual> <v3 merged dir> <out dir> [--workers N] [--limit-eps K]
       [--holdout task:hand,... --contracts <DexJoCo-X>/evaluation/contracts.json]

Changes from the colleague's version (colleague_original/, HF CSI-Dex/groot-n17-dexjoco-x-*, 2026-12-02 user: "학습 및 평가시에
임바디먼트 정보가 제공되면 안됌"):
  - meta/tasks.jsonl / episodes.jsonl carry the task sentence only: "Embodiment: <hand>. " removed and every string checked for
    hand names by baselines/lerobot_pi05/dexjoco_prompt.py (the same function as the SmolVLA / pi0.5 training and serving).
    task_index (one per (task, hand)) is kept, so several indices share one sentence.
  - --holdout drops the episodes of (task, hand) cells for the composition-generalization runs (hand from the source prompt,
    task from the instruction in the benchmark's contracts.json).
  - ffmpeg from FFMPEG_BIN (directory) or PATH instead of a fixed home path."""
import argparse, glob, json, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lerobot_pi05"))
import dexjoco_prompt  # noqa: E402

FF = os.environ.get("FFMPEG_BIN", "")
FF = FF if FF else os.path.dirname(subprocess.run(["which", "ffmpeg"], capture_output=True, text=True).stdout.strip() or "ffmpeg")
FPS = 20
G = {"single": dict(cams=["front", "wrist_right"], dim=32, parts={"right": (0, 32)}),
     "bimanual": dict(cams=["front", "wrist_right", "wrist_left"], dim=64, parts={"right": (0, 32), "left": (32, 64)})}


def count_frames(path):
    r = subprocess.run([f"{FF}/ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                        "stream=nb_read_packets", "-of", "csv=p=0", path], capture_output=True, text=True)
    try:
        return int(r.stdout.strip())
    except ValueError:
        return -1


def encode(job):
    src, dst, start, n = job
    if os.path.exists(dst) and count_frames(dst) == n:
        return dst, n, "skip"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp.mp4"
    ss = max(0.0, start - 0.25 / FPS)  # accurate seek: first frame with pts >= ss is the episode's first frame
    cmd = [f"{FF}/ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-threads", "2", "-ss", f"{ss:.6f}", "-i", src,
           "-frames:v", str(n), "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p", "-g", "30",
           "-r", str(FPS), "-an", "-movflags", "+faststart", tmp]
    r = subprocess.run(cmd, capture_output=True, text=True)
    got = count_frames(tmp) if r.returncode == 0 else -1
    if got != n:
        return dst, n, f"FAIL rc={r.returncode} frames={got} {r.stderr[-300:]}"
    os.replace(tmp, dst)
    return dst, n, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group"); ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=32); ap.add_argument("--limit-eps", type=int, default=0)
    ap.add_argument("--holdout", default="", help="task:hand,... cells left out of training (composition generalization)")
    ap.add_argument("--contracts", default="", help="<DexJoCo-X>/evaluation/contracts.json (needed with --holdout)")
    a = ap.parse_args()
    cfg, src, out = G[a.group], a.src, a.out
    info3 = json.load(open(f"{src}/meta/info.json"))
    assert info3["fps"] == FPS and info3["features"]["action"]["shape"] == [cfg["dim"]]
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{src}/data/*/*.parquet"))]).sort_values("index")
    d = d.reset_index(drop=True)
    assert (d["index"].to_numpy() == np.arange(len(d))).all()
    S = np.stack(d["observation.state"].to_numpy()).astype(np.float32)
    A = np.stack(d["action"].to_numpy()).astype(np.float32)
    E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{src}/meta/episodes/*/*.parquet"))]).sort_values("episode_index")
    T = pd.read_parquet(f"{src}/meta/tasks.parquet").reset_index().rename(columns={"index": "task"}).sort_values("task_index")
    # (task, hand) of every task_index from the source prompt "Embodiment: <hand>. <instruction>", then the hand-free sentence
    hand_of = {int(r.task_index): r.task.split("Embodiment:", 1)[1].split(".", 1)[0].strip() for r in T.itertuples()}
    T["task"] = [dexjoco_prompt.clean(s, "GR00T training") for s in T["task"]]
    if a.holdout:
        instr = {v["instruction"].strip(): k.split("/")[0] for k, v in json.load(open(a.contracts)).items()}
        cell = {ti: (instr[s.strip()], hand_of[ti]) for ti, s in zip(T["task_index"].astype(int), T["task"])}
        hold = {tuple(x.split(":")) for x in a.holdout.split(",") if x}
        drop = {ti for ti, c in cell.items() if c in hold}
        assert len(drop) == len(hold), f"holdout {sorted(hold)} matched task_index {sorted(drop)}"
        first = d.groupby("episode_index")["task_index"].first()
        E = E[~E["episode_index"].map(first).isin(drop)]
        print(f"holdout {sorted(hold)}: task_index {sorted(drop)} left out, {len(E)} episodes kept", flush=True)
    print("prompts:", sorted(set(T["task"])), flush=True)
    if a.limit_eps:
        E = E.head(a.limit_eps)
    os.makedirs(f"{out}/meta", exist_ok=True)
    jobs, ep_rows, total, t0 = [], [], 0, time.time()
    for _, e in E.iterrows():
        ei, n, lo, hi = int(e["episode_index"]), int(e["length"]), int(e["dataset_from_index"]), int(e["dataset_to_index"])
        assert hi - lo == n and (d["episode_index"].iloc[lo:hi] == ei).all()
        assert (d["frame_index"].iloc[lo:hi].to_numpy() == np.arange(n)).all()
        ti = int(d["task_index"].iloc[lo]); chunk = ei // 1000; fi = np.arange(n)
        tbl = pa.table({
            "observation.state": pa.array(list(S[lo:hi]), type=pa.list_(pa.float32())),
            "action": pa.array(list(A[lo:hi]), type=pa.list_(pa.float32())),
            "timestamp": pa.array((fi / FPS).astype(np.float32)),
            "frame_index": pa.array(fi.astype(np.int64)),
            "episode_index": pa.array(np.full(n, ei, np.int64)),
            "index": pa.array(np.arange(lo, hi, dtype=np.int64)),
            "task_index": pa.array(np.full(n, ti, np.int64)),
            "annotation.human.task_description": pa.array(np.full(n, ti, np.int64)),
            "next.reward": pa.array(np.zeros(n, np.float32)),
            "next.done": pa.array(fi == n - 1)})
        os.makedirs(f"{out}/data/chunk-{chunk:03d}", exist_ok=True)
        pq.write_table(tbl, f"{out}/data/chunk-{chunk:03d}/episode_{ei:06d}.parquet")
        for c in cfg["cams"]:
            k = f"observation.images.{c}"
            ck, fk = int(e[f"videos/{k}/chunk_index"]), int(e[f"videos/{k}/file_index"])
            f0, f1 = float(e[f"videos/{k}/from_timestamp"]), float(e[f"videos/{k}/to_timestamp"])
            assert abs((f1 - f0) * FPS - n) < 0.5, (ei, c, f0, f1, n)
            jobs.append((f"{src}/videos/{k}/chunk-{ck:03d}/file-{fk:03d}.mp4",
                         f"{out}/videos/chunk-{chunk:03d}/{k}/episode_{ei:06d}.mp4", f0, n))
        ep_rows.append({"episode_index": ei, "tasks": [T.loc[T.task_index == ti, "task"].item()], "length": n})
        total += n
    with open(f"{out}/meta/tasks.jsonl", "w") as f:
        for _, r in T.iterrows():
            f.write(json.dumps({"task_index": int(r["task_index"]), "task": r["task"]}) + "\n")
    with open(f"{out}/meta/episodes.jsonl", "w") as f:
        for r in ep_rows:
            f.write(json.dumps(r) + "\n")
    sa = {k: {"start": s, "end": t} for k, (s, t) in cfg["parts"].items()}
    json.dump({"state": sa, "action": json.loads(json.dumps(sa)),
               "video": {c: {"original_key": f"observation.images.{c}"} for c in cfg["cams"]},
               "annotation": {"human.task_description": {"original_key": "task_index"}}},
              open(f"{out}/meta/modality.json", "w"), indent=4)
    vid = {"dtype": "video", "shape": [256, 256, 3], "names": ["height", "width", "channels"],
           "info": {"video.height": 256, "video.width": 256, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False, "video.fps": FPS, "video.channels": 3, "has_audio": False}}
    sc = lambda dt: {"dtype": dt, "shape": [1], "names": None}
    nm = info3["features"]["action"].get("names")
    nE = len(ep_rows)
    info = {"codebase_version": "v2.1", "robot_type": f"dexjocox_{a.group}{cfg['dim']}", "total_episodes": nE,
            "total_frames": total, "total_tasks": len(T), "total_videos": nE * len(cfg["cams"]),
            "total_chunks": int(E["episode_index"].max()) // 1000 + 1, "chunks_size": 1000, "fps": FPS,
            "splits": {"train": f"0:{nE}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": {"action": {"dtype": "float32", "shape": [cfg["dim"]], "names": nm},
                         "observation.state": {"dtype": "float32", "shape": [cfg["dim"]], "names": nm},
                         **{f"observation.images.{c}": vid for c in cfg["cams"]},
                         "timestamp": sc("float32"), "frame_index": sc("int64"), "episode_index": sc("int64"),
                         "index": sc("int64"), "task_index": sc("int64"),
                         "annotation.human.task_description": sc("int64"), "next.reward": sc("float32"),
                         "next.done": sc("bool")}}
    json.dump(info, open(f"{out}/meta/info.json", "w"), indent=4)
    print(f"META_DONE eps {nE} frames {total} videos {len(jobs)} ({time.time()-t0:.0f}s)", flush=True)
    bad = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (dst, n, st) in enumerate(ex.map(encode, jobs, chunksize=4)):
            if st not in ("ok", "skip"):
                bad += 1
                print(f"  {st} {dst}", flush=True)
            if (i + 1) % 300 == 0 or i + 1 == len(jobs):
                print(f"  videos {i+1}/{len(jobs)} bad {bad} ({time.time()-t0:.0f}s)", flush=True)
    print(("BUILD_DONE" if bad == 0 else f"BUILD_FAILED bad={bad}"), a.group, flush=True)


if __name__ == "__main__":
    main()
