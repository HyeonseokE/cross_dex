"""Finished HandsOn cross-hand set (author layout, LeRobot v2.1) -> LeRobot v3.0 -> its own private HF dataset repo in the
Collection "HandsOn teleop demos v0". Same layout as "DexVerse teleop demos v0" (codes/_setup/bs1_pipeline/upload_set.py):
  Dexverse-CSI/teleop_handson_<Task>_<hand>-<right|bimanual>   root = LeRobot v3 (meta/ data/ videos/), raw/ = states + manifests.
  python upload_set.py build <set_dir> [--work DIR]            convert + check, no network
  echo <token> | python upload_set.py push <set_dir> [--work DIR]   upload what `build` checked (BUILD_OK.json)
Changed against the source: task_index -> 0, dimension names, image/scalar statistics. State, action and video pixels stay as is.
Needs the lerobot env (0.4.x)."""
import argparse, json, os, shutil, sys, tempfile
from pathlib import Path

ORG, TITLE = "Dexverse-CSI", "HandsOn teleop demos v0"
DESC = "Per-hand HandsOn tool-use demos in PhysX (scripted skills, not VR teleop); one LeRobot v3 set per task x hand."
TASKS = {"t37_scrub_bottle": "ScrubBottle-t37", "t43_squeeze_scissors": "SqueezeScissors-t43", "t45_stir_pot": "StirPot-t45",
         "t47_trigger_drill_on_block": "TriggerDrill-t47", "t50_water_plant": "WaterPlant-t50"}
NOTES = {"t37_scrub_bottle": "**Success check.** The HandsOn checker of this task hard-codes the fingertip points of Wuji Hand 1. These demonstrations were judged with this hand's own fingertip points; all conditions, thresholds and time limits are unchanged. Counts under the original points are in `raw/known_differences.json`.\n\n"}
RAW = ("source_manifest.jsonl", "known_differences.json", "layouts.json", "slots.json", "confirmed_indices.json", "language")
jl = lambda p: [json.loads(x) for x in open(p)]


def describe(src):
    info, man = json.load(open(src / "meta/info.json")), jl(src / "source_manifest.jsonl")
    hand = info["robot_type"].replace("rokae_", "")
    sides = {tuple(sorted(m["active_sides"])) for m in man}
    assert len(sides) == 1 and len({m["core_task"] for m in man}) == 1, "mixed sets"
    side = "bimanual" if len(next(iter(sides))) == 2 else next(iter(sides))[0]
    short = TASKS[man[0]["core_task"]]
    return dict(info=info, man=man, hand=hand, side=side, short=short, repo=f"{ORG}/teleop_handson_{short}_{hand}-{side}")


def build(src, work):
    import numpy as np, pandas as pd, av
    from lerobot.datasets.v30 import convert_dataset_v21_to_v30 as C
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    d = describe(src); info = d["info"]; name = d["repo"].split("/")[1]
    stage, out = work / (name + "_v21"), work / name
    for p in (stage, out):
        if p.exists(): shutil.rmtree(p)
    (stage / "meta").mkdir(parents=True); (stage / "data/chunk-000").mkdir(parents=True)
    n = info["total_episodes"]; eps = jl(src / "meta/episodes.jsonl")
    cams = sorted(k for k, v in info["features"].items() if v["dtype"] == "video")
    assert len(cams) == 3, f"videos missing: {cams}"
    assert [e["episode_index"] for e in eps] == list(range(n)) and sum(e["length"] for e in eps) == info["total_frames"]
    os.symlink(src / "videos", stage / "videos")
    joints = info["hand_control_joint_names"]
    names = [f"{s}_{x}" if x.startswith("palm") else x for s in ("right", "left")
             for x in ["palm_x", "palm_y", "palm_z", "palm_rx", "palm_ry", "palm_rz", *joints[s]]]
    assert len(names) == 52 and len(set(names)) == 52
    for k in ("observation.state", "action"): info["features"][k]["names"] = names
    # LeRobot keeps channels last in v2.1 metadata; the loader permutes from `names`
    json.dump(info, open(stage / "meta/info.json", "w"), indent=1)
    tasks = jl(src / "meta/tasks.jsonl"); assert len(tasks) == 1
    json.dump({"task_index": 0, "task": tasks[0]["task"]}, open(stage / "meta/tasks.jsonl", "w"))
    shutil.copy(src / "meta/episodes.jsonl", stage / "meta/episodes.jsonl")
    st = lambda a: dict(mean=a.mean(0).tolist(), std=a.std(0).tolist(), min=a.min(0).tolist(), max=a.max(0).tolist(), count=[len(a)])
    with open(stage / "meta/episodes_stats.jsonl", "w") as f:
        for e in eps:
            i, L = e["episode_index"], e["length"]
            df = pd.read_parquet(src / f"data/chunk-000/episode_{i:06d}.parquet"); assert len(df) == L
            df["task_index"] = 0; df.to_parquet(stage / f"data/chunk-000/episode_{i:06d}.parquet", index=False)
            s = {k: st(np.stack([np.atleast_1d(x) for x in df[k]]).astype(np.float64)) for k in df.columns}
            for c in cams:
                pick, px, cnt = set(range(0, L, 10)), [], 0
                with av.open(str(src / f"videos/chunk-000/{c}/episode_{i:06d}.mp4")) as v:
                    for j, fr in enumerate(v.decode(video=0)):
                        cnt += 1
                        if j in pick: px.append(fr.to_ndarray(format="rgb24")[::4, ::4] / 255.0)
                assert cnt == L, f"{c} ep{i}: {cnt} video frames, {L} rows"
                a = np.stack(px).reshape(-1, 3); q = st(a)
                s[c] = {k: ([[[x]] for x in v] if k != "count" else [len(px)]) for k, v in q.items()}
            f.write(json.dumps({"episode_index": i, "stats": s}) + "\n")
    C.convert_info(stage, out, 100, 200); C.convert_tasks(stage, out)
    dm = C.convert_data(stage, out, 100); vm = C.convert_videos(stage, out, 200); C.convert_episodes_metadata(stage, out, dm, vm)
    # check through the normal loader against the source files
    ds = LeRobotDataset(d["repo"], root=out); assert ds.num_episodes == n and len(ds) == info["total_frames"]
    allq = np.stack(ds.hf_dataset.with_format("numpy")["action"][:]), np.stack(ds.hf_dataset.with_format("numpy")["observation.state"][:])
    start, worst = 0, 0.0
    for e in eps:
        i, L = e["episode_index"], e["length"]
        df = pd.read_parquet(src / f"data/chunk-000/episode_{i:06d}.parquet")
        for a, k in zip(allq, ("action", "observation.state")): assert np.array_equal(a[start:start + L], np.stack(df[k])), (i, k)
        if i % 9 == 0 or i == n - 1:
            for c in cams:
                with av.open(str(src / f"videos/chunk-000/{c}/episode_{i:06d}.mp4")) as v:
                    fr = [x.to_ndarray(format="rgb24") for x in v.decode(video=0)]
                for j in (0, 1, L // 2, L - 1):
                    got = ds[start + j][c].numpy().transpose(1, 2, 0) * 255
                    err = [float(np.abs(got - fr[q]).mean()) for q in range(max(0, j - 1), min(L, j + 2))]
                    here = err[j - max(0, j - 1)]; worst = max(worst, here)
                    assert here <= min(err) + 1e-3, f"{c} ep{i} frame{j}: neighbour fits better {err}"
        start += L
    assert worst < 3, worst
    raw = out / "raw"; raw.mkdir()
    for r in RAW:
        if (src / r).is_dir(): shutil.copytree(src / r, raw / r)
        elif (src / r).exists(): shutil.copy(src / r, raw / r)
    sd = src / f"physx_{d['hand']}_states"; shutil.copytree(sd, raw / "states")
    assert len(list((raw / "states").glob("*.npz"))) == n
    shutil.copytree(src / "meta", raw / "meta_v21"); (out / "README.md").write_text(readme(d, tasks[0]["task"], cams))
    shutil.rmtree(stage)
    ok = dict(repo=d["repo"], source=str(src), episodes=n, frames=info["total_frames"], worst_pixel_diff=round(worst, 3))
    json.dump(ok, open(work / (name + ".BUILD_OK.json"), "w")); print("BUILT", ok, flush=True)


def second(man):
    """Sentence on repeated author layouts, counted from the manifest."""
    n = len(man) - len({m["reference_wuji1_episode"] for m in man if m.get("reference_wuji1_episode") is not None})
    return f"**Layouts.** {len(man) - n} different author layouts; {n} episodes are second demonstrations of one of them.\n\n" if 0 < n < len(man) else ""


def readme(d, prompt, cams):
    i = d["info"]
    return f"""---
license: mit
task_categories:
- robotics
tags:
- LeRobot
- handson
- physx
- {d['short']}
- {d['hand']}
- {d['side']}
configs:
- config_name: default
  data_files: data/*/*.parquet
---

# {d['short']} / {d['hand']} / {d['side']}  (HandsOn)

Successful demonstrations of a HandsOn Core task on this hand, made in PhysX (Isaac Sim) by **scripted skills that follow the HandsOn Wuji1 demos**. They are not VR teleoperation recordings.

| field | value |
|---|---|
| task | `{d['man'][0]['core_task']}` (HandsOn source task `{d['man'][0]['source_task']}`) |
| instruction | {prompt} |
| robot_type | `{i['robot_type']}` (two ROKAE arms) |
| moving hand | {d['side']} |
| episodes / frames / fps | {i['total_episodes']} / {i['total_frames']} / {i['fps']} |
| LeRobot codebase_version | v3.0 |
| cameras | {', '.join(f'`{c}`' for c in cams)} |
| state, action | 52 = right then left: palm position (3, m), palm rotation vector (3, rad), 20 hand joints (rad), simulation world frame. State = measured; action = absolute command. A side that does not move holds its measured pose. |

{NOTES.get(d['man'][0]['core_task'], '')}{second(d['man'])}## Layout

- `meta/`, `data/`, `videos/`: LeRobot v3 dataset at the repo root, so `LeRobotDataset("{d['repo']}")` opens it without a subfolder.
- `raw/states/`: recorded simulator states per episode. `raw/source_manifest.jsonl`: per-episode author layout, seeds and skill values. `raw/known_differences.json`: selection limits and known differences from the author demos. `raw/meta_v21/`: metadata before the v3 conversion.

Videos are rendered afterwards by playing back the recorded states, without physics.

Based on [HandsOn](https://arxiv.org/abs/2610.26765) ([data](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets), MIT). Part of the Collection *{TITLE}*.
"""


def push(src, work, tok):
    from huggingface_hub import HfApi
    d = describe(src); name = d["repo"].split("/")[1]; out = work / name
    ok = json.load(open(work / (name + ".BUILD_OK.json"))); assert ok["source"] == str(src) and ok["frames"] == d["info"]["total_frames"]
    api = HfApi(token=tok)
    col = next((c for c in api.list_collections(owner=ORG, limit=100) if c.title == TITLE), None) or \
        api.create_collection(TITLE, namespace=ORG, description=DESC, private=True)
    api.create_repo(d["repo"], repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=d["repo"], repo_type="dataset", folder_path=str(out), ignore_patterns=[".cache/**"],
                      commit_message=f"LeRobot v3 + raw: {d['short']} {d['hand']} ({ok['episodes']} ep, {ok['frames']} frames)")
    # LeRobotDataset resolves the revision from the version tag
    api.create_tag(d["repo"], tag="v3.0", repo_type="dataset", exist_ok=True)
    api.add_collection_item(col.slug, item_id=d["repo"], item_type="dataset", note=f"{d['short']} / {d['hand']} / {d['side']}", exists_ok=True)
    remote = {s.rfilename: s.size for s in api.dataset_info(d["repo"], files_metadata=True).siblings}
    local = {str(p.relative_to(out)): p.stat().st_size for p in out.rglob("*") if p.is_file() and ".cache" not in p.parts}
    bad = [k for k, v in local.items() if remote.get(k) != v]; assert not bad, bad[:5]
    print("UPLOADED", d["repo"], len(local), "files", sum(local.values()) >> 20, "MB", "private", api.dataset_info(d["repo"]).private, "| collection", col.slug, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("cmd", choices=["build", "push"]); a.add_argument("src", type=Path, nargs="+")
    a.add_argument("--work", type=Path, default=Path("/workspace/datasets/handson/hf_v30")); a = a.parse_args()
    a.work.mkdir(parents=True, exist_ok=True); tok = sys.stdin.readline().strip() if a.cmd == "push" else None
    for s in a.src: build(s.resolve(), a.work) if a.cmd == "build" else push(s.resolve(), a.work, tok)
