#!/usr/bin/env python
"""Resume a stopped DexJoCo-X evaluation of one (task, hand) pair with the official evaluator, unchanged (2026-11-26).

The official evaluation/evaluate.py wants a fresh output directory and always runs episodes 0..149; it has no start index.
A row of a formal run may be reused in a shorter --diagnostic run (e.g. --episodes 50 = the first repeat); a diagnostic row
is reused only by a diagnostic run without --max-steps (short smoke rows, <= 16 steps, are never reused).
Its episodes are independent: scene seed and policy seed come from the protocol by episode index, the flow noise generator is
created per episode from the policy seed, and a new Runtime is built per episode. So a finished episode does not have to be run
again. This wrapper imports the official module and replaces two names in it for the finished indices only:
  Runtime -> a stub (no simulator), rollout -> returns the outcome stored in the earlier episode file.
The official main() then writes all 150 rows and summary.json itself; unfinished indices run exactly as before.
What differs from an uninterrupted run, recorded in <output>/resume.json: for the reused rows `seconds` is ~0 and
`server_metadata` is the one of the resuming server; the earlier episode files stay in the --prev directories.

  cd <DexJoCo-X> && python dexjoco_resume.py --prev <dir>[,<dir>...] -- --server ws://... --layout arm40_v1 --representation native
        --task <t> --hand <h> --episodes 150 --action-horizon 25 --execution-horizon 8 --output <fresh dir>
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


def main():
    cut = sys.argv.index("--")
    pre = argparse.ArgumentParser(); pre.add_argument("--prev", required=True)
    prev = [Path(p) for p in pre.parse_args(sys.argv[1:cut]).prev.split(",") if p]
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
    if a.video:
        sys.exit("resume: --video is not supported (the earlier videos are not copied)")
    ah = int(E.PROTOCOL["action_horizon"] if a.action_horizon is None else a.action_horizon)
    ex = int(E.PROTOCOL["execution_horizon"] if a.execution_horizon is None else a.execution_horizon)
    done = {}
    for d in prev:   # a later directory wins; a row is reused only if it is the same episode under the same settings
        for f in sorted(d.glob(f"{a.task}__{a.hand}__[0-9][0-9][0-9].json")):
            r = json.loads(f.read_text()); i = r["index"]
            ok = (r["task"], r["hand"], r["layout"], r["representation"], r["action_horizon"], r["execution_horizon"]) == \
                 (a.task, a.hand, a.layout, a.representation, ah, ex) and 0 <= i < a.episodes \
                 and (not r["diagnostic_only"] or (a.diagnostic and a.max_steps is None and r.get("steps", 0) > 16)) \
                 and r["scene_seed"] == E.PROTOCOL["test_scene_seeds"][a.task][i] and r["policy_seed"] == E.PROTOCOL["policy_seeds"][a.task][i]
            if ok:
                done[i] = (str(f), {k: v for k, v in r.items() if k not in ROW_KEYS})
    print(f"[resume] {a.task} {a.hand}: {len(done)} finished episodes reused from {[str(d) for d in prev]}", flush=True)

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
        return Stub(i) if i in done else RealRuntime(task, hand, seed, layout, representation)

    def rollout(rt, infer, rng, limit, writer=None, action_horizon=30, execute=8):
        if isinstance(rt, Stub):
            return dict(done[rt.index][1])
        return real_rollout(rt, infer, rng, limit, writer, action_horizon, execute)

    E.Runtime, E.rollout = runtime, rollout
    E.main(a)
    out = Path(a.output)
    (out / "resume.json").write_text(json.dumps(dict(
        note="episodes listed in `reused` were not run again: their outcome was read from the earlier file; their `seconds` and "
             "`server_metadata` in this directory are those of the resuming run", reused={str(i): done[i][0] for i in sorted(done)}), indent=1) + "\n")


if __name__ == "__main__":
    main()
