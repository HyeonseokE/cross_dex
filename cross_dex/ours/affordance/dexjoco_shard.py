#!/usr/bin/env python
"""ours: run only the episode indices [a, b) of one DexJoCo-X (task, hand) pair with the official evaluator, unchanged (2026-11-28).

Why: one worker per pair leaves most workers idle at the end of an evaluation (the slowest pairs run alone). Splitting a pair
into index ranges lets every worker stay busy. Results do not change: the scene seed and the policy seed of an episode come from
the protocol by its index, the flow-noise generator and the Runtime are created per episode (see baselines/lerobot_pi05/
dexjoco_resume.py), so episode i gives the same outcome in whichever process runs it.

How: the official module is imported and two names are replaced, as in dexjoco_resume.py:
  indices outside [a, b)            -> Runtime stub + placeholder outcome; their files are deleted after main() returns
  indices in [a, b) found in --prev -> Runtime stub + the stored outcome (resume of a stopped shard)
  other indices in [a, b)           -> run exactly as by evaluation/evaluate.py
main()'s summary.json covers placeholders too, so it is removed; shard.json lists the indices this directory holds.
The shards of a pair are then merged by dexjoco_resume.py --prev <shard dirs> (every episode reused), which makes the official
main() write all rows and summary.json of the whole pair.

  cd <DexJoCo-X> && python dexjoco_shard.py --range 0:10 [--prev <dir>,...] -- --server ws://... --layout arm40_v1 \
      --representation native --task <t> --hand <h> --episodes 50 --diagnostic --action-horizon 25 --execution-horizon 8 --output <dir>
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROW_KEYS = {"task", "hand", "index", "repeat", "scene_seed", "policy_seed", "seconds", "layout", "representation", "server_metadata",
            "environment_manifest_sha256", "environment_manifest_file", "protocol_sha256", "numerical_environment_file",
            "numerical_environment_sha256", "diagnostic_only", "provenance", "action_horizon", "execution_horizon"}
PLACEHOLDER = dict(success=False, terminated=False, truncated=False, steps=0, clipped_coordinates=0, hold_steps=0,
                   inference_requests=0, inference_latencies=[], execution_mode="shard_placeholder", execution_contract_sha256="")


def main():
    cut = sys.argv.index("--")
    pre = argparse.ArgumentParser(); pre.add_argument("--range", required=True); pre.add_argument("--prev", default="")
    pa = pre.parse_args(sys.argv[1:cut])
    lo, hi = (int(x) for x in pa.range.split(":"))
    prev = [Path(p) for p in pa.prev.split(",") if p]
    sys.path.insert(0, os.path.join(os.getcwd(), "evaluation"))
    import evaluate as E
    p = argparse.ArgumentParser()   # the arguments of evaluation/evaluate.py (its parser lives under __main__)
    p.add_argument("--server", default="ws://127.0.0.1:8200")
    p.add_argument("--layout", choices=["grouped80_v1", "arm40_v1"], required=True)
    p.add_argument("--representation", choices=["native", "faas", "dexlatent"], required=True)
    p.add_argument("--task", choices=E.PROTOCOL["tasks"], required=True)
    p.add_argument("--hand", choices=E.PROTOCOL["hands"], required=True)
    p.add_argument("--episodes", type=int, default=150)
    p.add_argument("--output", required=True); p.add_argument("--video", action="store_true")
    p.add_argument("--diagnostic", action="store_true"); p.add_argument("--max-steps", type=int)
    p.add_argument("--action-horizon", type=int); p.add_argument("--execution-horizon", type=int)
    a = p.parse_args(sys.argv[cut + 1:])
    assert 0 <= lo < hi <= a.episodes, (lo, hi, a.episodes)
    if a.video:
        sys.exit("shard: --video is not supported")
    ah = int(E.PROTOCOL["action_horizon"] if a.action_horizon is None else a.action_horizon)
    ex = int(E.PROTOCOL["execution_horizon"] if a.execution_horizon is None else a.execution_horizon)
    done = {}
    for d in prev:   # same reuse test as dexjoco_resume.py
        for f in sorted(d.glob(f"{a.task}__{a.hand}__[0-9][0-9][0-9].json")):
            r = json.loads(f.read_text()); i = r["index"]
            ok = (r["task"], r["hand"], r["layout"], r["representation"], r["action_horizon"], r["execution_horizon"]) == \
                 (a.task, a.hand, a.layout, a.representation, ah, ex) and lo <= i < hi \
                 and (not r["diagnostic_only"] or (a.diagnostic and a.max_steps is None and r.get("steps", 0) > 16)) \
                 and r["scene_seed"] == E.PROTOCOL["test_scene_seeds"][a.task][i] and r["policy_seed"] == E.PROTOCOL["policy_seeds"][a.task][i]
            if ok:
                done[i] = {k: v for k, v in r.items() if k not in ROW_KEYS}
    print(f"[shard] {a.task} {a.hand} [{lo},{hi}): {len(done)} episodes reused", flush=True)

    RealRuntime, real_rollout, count = E.Runtime, E.rollout, {"i": -1}

    class Stub:   # what main() touches around rollout: contract limit, finite state check, close()
        def __init__(self, index):
            self.index = index
            self.e = type("E", (), {"contract": {"max_episode_steps": 1}})()
            self.d = type("D", (), {"qpos": np.zeros(1), "qvel": np.zeros(1)})()

        def close(self):
            pass

    def runtime(task, hand, seed, layout, representation):   # main() builds exactly one Runtime per index, in index order
        count["i"] += 1
        i = count["i"]
        assert seed == E.PROTOCOL["test_scene_seeds"][task][i], "episode order changed in evaluate.py"
        return Stub(i) if (i < lo or i >= hi or i in done) else RealRuntime(task, hand, seed, layout, representation)

    def rollout(rt, infer, rng, limit, writer=None, action_horizon=30, execute=8):
        if isinstance(rt, Stub):
            return dict(done.get(rt.index, PLACEHOLDER))
        return real_rollout(rt, infer, rng, limit, writer, action_horizon, execute)

    E.Runtime, E.rollout = runtime, rollout
    E.main(a)
    out = Path(a.output)
    for i in range(a.episodes):
        if not lo <= i < hi:
            (out / f"{a.task}__{a.hand}__{i:03}.json").unlink()
    (out / "summary.json").unlink()
    held = sorted(int(f.stem[-3:]) for f in out.glob(f"{a.task}__{a.hand}__[0-9][0-9][0-9].json"))
    assert held == list(range(lo, hi)), held
    (out / "shard.json").write_text(json.dumps(dict(range=[lo, hi], episodes=a.episodes, reused=sorted(done),
                                                    successes=sum(json.loads((out / f"{a.task}__{a.hand}__{i:03}.json").read_text())["success"] for i in held)), indent=1) + "\n")


if __name__ == "__main__":
    main()
