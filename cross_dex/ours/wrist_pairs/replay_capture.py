"""Replay chosen episodes of a teleop pickle and keep the camera video also when the episode FAILS (RSS2027, 2026-11-25).

The common replay (scripts/record_demos.py --replay_demos) drops an episode that does not reach success, so a failure cannot
be looked at. This launcher runs the unchanged record_demos.py and only wraps dexverse.teleop_utils.replay_teleop.ReplayDemoDevice:
  * keeps the episodes --episodes (0-based index in the pickle; the replay log counts from 1)
  * every step: RGB of all scene cameras, robot joint positions, object root pose
  * at the end of each episode: <out>/ep<idx>_<camera>.mp4 (every --stride-th frame) and ep<idx>.npz
    (joint_pos, object pose, the pickle's recorded joint_pos / object pose of the same steps, failed flag)

  python replay_capture.py --episodes 23 --out <dir> [--stride 2] -- <record_demos.py arguments ...>
  (run from the DexVerse checkout, e.g. ... -- --task <T> --robot_type <R> --replay_demos <pkl> --dataset_file <tmp.pkl>
   --num_demos 0 --headless --datasets_dir <tmp> --lerobot_root <tmp>/set --no_spool_writer)
"""
import builtins
import os
import runpy
import sys

import numpy as np

k = sys.argv.index("--"); own, rest = sys.argv[1:k], sys.argv[k + 1:]
EPS = [int(x) for x in own[own.index("--episodes") + 1].split(",")]; OUT = own[own.index("--out") + 1]
STRIDE = int(own[own.index("--stride") + 1]) if "--stride" in own else 2
os.makedirs(OUT, exist_ok=True)
_imp = builtins.__import__; _done = [False]


def _patch(RT):
    C = RT.ReplayDemoDevice; init0, reset0, adv0 = C.__init__, C.reset, C.advance

    def flush(self):
        b = getattr(self, "_cap", None)
        if not b or not b["q"]:
            return
        import imageio
        i = b["idx"]; ep = b["ep"]; S = ep.get("states") or []
        g = lambda f: np.stack([np.asarray(f(s))[0] for s in S]) if S else np.zeros(0)   # noqa: E731
        np.savez(f"{OUT}/ep{i:03d}.npz", q=np.stack(b["q"]), obj=np.stack(b["obj"]), failed=bool(self._reset_requested), n_actions=len(ep["actions"]),
                 q_rec=g(lambda s: s["articulation"]["robot"]["joint_position"]), obj_rec=g(lambda s: s["rigid_object"]["object"]["root_pose"]),
                 joint_names=np.array(list(self.env.scene["robot"].joint_names)))
        for name, fr in b["rgb"].items():
            w = imageio.get_writer(f"{OUT}/ep{i:03d}_{name}.mp4", fps=60 // STRIDE, codec="libx264", quality=7, macro_block_size=8)
            for f in fr:
                w.append_data(f)
            w.close()
        print(f"[capture] episode index {i}: {len(b['q'])} steps, failed={bool(self._reset_requested)} -> {OUT}", flush=True)
        self._cap = None

    def init(self, *a, **kw):
        init0(self, *a, **kw); self._cap_idx = [i for i in EPS if i < len(self.episodes)]
        self.episodes = [self.episodes[i] for i in self._cap_idx]; self._cap = None

    def reset(self):
        flush(self); reset0(self)
        if self.current_episode is not None:
            self._cap = {"idx": self._cap_idx[self._ep_idx], "ep": self.current_episode, "q": [], "obj": [], "rgb": {}}

    def advance(self):
        b = self._cap
        if b is not None and self.current_episode is not None:
            sc = self.env.scene; b["q"].append(sc["robot"].data.joint_pos[0].cpu().numpy().copy())
            o = sc["object"].data; b["obj"].append(np.concatenate([(o.root_pos_w[0] - sc.env_origins[0]).cpu().numpy(), o.root_quat_w[0].cpu().numpy()]))
            if len(b["q"]) % STRIDE == 1 or STRIDE == 1:
                for name, s in sc.sensors.items():
                    out = getattr(getattr(s, "data", None), "output", None)
                    if out is not None and "rgb" in out:
                        b["rgb"].setdefault(name, []).append(out["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8).copy())
        return adv0(self)

    C.__init__, C.reset, C.advance = init, reset, advance
    print(f"[capture] ReplayDemoDevice wrapped: episodes {EPS} -> {OUT}", flush=True)


def _hook(name, *a, **kw):
    m = _imp(name, *a, **kw)
    if not _done[0]:
        RT = sys.modules.get("dexverse.teleop_utils.replay_teleop")
        if RT is not None and hasattr(RT, "ReplayDemoDevice"):
            _done[0] = True; _patch(RT)
    return m


builtins.__import__ = _hook
sys.argv = ["scripts/record_demos.py", *rest]
runpy.run_path("scripts/record_demos.py", run_name="__main__")
