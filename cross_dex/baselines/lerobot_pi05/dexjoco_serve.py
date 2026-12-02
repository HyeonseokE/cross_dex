#!/usr/bin/env python
"""Serve a LeRobot 0.4.4 pi0.5 checkpoint trained on DexJoCo-X Training v1 to the official DexJoCo-X evaluator (2026-11-26).

For checkpoints like HF CSI-Dex/pi05-dexjoco-x-single3task-7hand (LeRobot PI05Policy, action layout single_right32: action =
native200[0:32], 25 physical steps = 25 tokens, labels pre-normalized -> IDENTITY normalization in the model). The official
example serves RLinf weights (examples/pi05/serve_training_v1.py); this file is its LeRobot counterpart and reuses the official
pieces unchanged (DexJoCo-X is imported, not modified):
  state    examples.pi05.training_v1.TrainingV1Codec.state  (Native200PolicyAdapter with the frozen Training v1 statistics) -> [0:32]
  images   examples.pi05.adapter.images  (front -> base_0_rgb, wrist_left -> left_wrist_0_rgb, wrist_right -> right_wrist_0_rgb)
  noise    the evaluator's explicit flow noise (25 x 80) -> Native32.noise -> 25 x 32 tokens
  actions  TrainingV1Codec.actions  (frozen decoder -> 25 x 80 physical commands, float64)
  server   evaluation/serve80.handler_for  (WebSocket, schema benchmark7_eval80_h25_async_v2)
The model side is the checkpoint's own LeRobot pipeline: policy_preprocessor (state bins + prompt -> tokens) ->
PI05Policy.predict_action_chunk(noise=...) -> policy_postprocessor (IDENTITY).
Prompt = the task string of the training set (prepared/lerobot_final_v3/train/<task>/<hand>/meta/tasks.parquet, read at start-up
for every hand/task of --tasks x --hands), so it is exactly the string the model was trained with.
Cameras the simulator does not have (image_mask False): --absent omit (default) = the feature is left out and the policy fills
the slot with -1 and mask 0. This is what training saw: the single-arm sets have no wrist_left video (only front, wrist_right),
so LeRobot's PI05Policy padded left_wrist_0_rgb the same way. --absent zeros = a black image with mask 1 (for other checkpoints).
Batching (2026-11-26): the evaluators of one GPU share this server. Requests that arrive while the model is busy are run
together as one batch (up to --max-batch; the first run had no batching: 10 evaluators waited in line for 0.33 s inferences,
3.3 s per request, GPU 24-65 % busy). Each request keeps its own explicit noise, so a batched result is the single result up
to float rounding. --max-batch 1 = the old behaviour. Every --stats-every requests one line reports where the time goes
(prepare = state + images on the request thread, wait = in the queue, forward = model per batch, decode = tokens -> commands).

XL-VLA fingers (2026-11-27): --fingers xlvla --layout single_right38|ego_interleave38: state / tokens are 38-D per arm (arm 6
labels + XL-VLA latent 32, dexjoco_xlvla.TokenLayout); the latent is decoded to actuator targets on this side.

  python dexjoco_serve.py --dexjoco <DexJoCo-X repo> --data-root <training_v1 root> --ckpt <LeRobot checkpoint dir> --port 8200
         [--stats beingh_final_v3] [--absent omit] [--tasks hammer_nail,pick_bucket,single_hand_hanoi] [--device cuda] [--max-batch 16]
"""
import argparse
import hashlib
import json
import os
import sys
import queue
import threading
import time
from pathlib import Path

import numpy as np

HANDS = "allegro,inspire,leap,linkerhand_l20,sharpa_wave,wuji,xhand"


class LerobotDexjocoPolicy:
    def __init__(self, a):
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from dataset.tools.adapters import load_training_stats
        from examples.pi05.adapter import images
        from examples.pi05.training_v1 import TrainingV1Codec

        self.torch, self.images, self.a = torch, images, a
        self.tasks, self.hands = a.tasks.split(","), a.hands.split(",")
        root = Path(a.data_root)
        groups = load_training_stats(root, a.stats)
        xl = a.fingers == "xlvla"
        base_mode = a.layout if not xl else ("ego_interleave32" if a.layout.startswith("ego") else "single_right32")
        self.codec = TrainingV1Codec({f"{t}/{h}": groups[f"{t}/{h}"] for t in self.tasks for h in self.hands}, base_mode, a.horizon)
        self.layout = self.codec.layout
        if xl:   # XL-VLA fingers (dexjoco_xlvla.py): 38-D arms, latent statistics stored with the checkpoint
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import dexjoco_xlvla
            fingers = dexjoco_xlvla.load(a.xlvla_space, os.path.join(a.dexjoco, "evaluation/contracts.json"),
                                         a.latent_stats or os.path.join(a.ckpt, "latent_stats.json"))
            self.layout = dexjoco_xlvla.TokenLayout(a.layout, a.horizon, fingers, self.codec.native)
        import pyarrow.parquet as pq
        self.prompts = {}
        for t in self.tasks:
            for h in self.hands:
                names = pq.read_table(root / "prepared/lerobot_final_v3/train" / t / h / "meta/tasks.parquet").to_pandas().index.tolist()
                if len(names) != 1:
                    raise ValueError(f"{t}/{h}: expected one task string, got {names}")
                self.prompts[t, h] = names[0]
        import dexjoco_prompt   # always without "Embodiment: <hand>. " (2026-12-02 user), checked: a hand name left stops the server
        self.prompts = {k: dexjoco_prompt.clean(v, 'evaluation') for k, v in self.prompts.items()}
        self._check_prompt = dexjoco_prompt.check
        self.policy = PI05Policy.from_pretrained(a.ckpt)
        self.policy.to(a.device).eval()
        cfg = self.policy.config
        # the official ego layout reports state_dim 80 (native state); the LeRobot bimanual checkpoints use the 64-D state of this
        # file (native[0:32] + [40:72]), so only the XL-VLA token layout is asked for its own state_dim (2026-11-27 fix: the 60K
        # bimanual checkpoint was rejected with "state dim 64 do not match layout ego_interleave32")
        sdim = self.layout.state_dim if xl else (32 if self.layout.mode == "single_right32" else 64)
        width = getattr(self.layout, "width", 32)
        if cfg.chunk_size != self.layout.token_horizon or cfg.max_action_dim != width or cfg.max_state_dim != sdim:
            raise ValueError(f"checkpoint chunk {cfg.chunk_size} / action dim {cfg.max_action_dim} / state dim {cfg.max_state_dim} do not match layout {a.layout}")
        tok = a.tokenizer or os.path.join(a.ckpt, "paligemma_tokenizer_hf")
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=a.ckpt,
            preprocessor_overrides={"device_processor": {"device": a.device}, "tokenizer_processor": {"tokenizer_name": tok}})
        self.seen, self.q = set(), queue.Queue()
        self.stat = dict(n=0, batches=0, prepare=0.0, wait=0.0, forward=0.0, decode=0.0, t0=time.time())
        self.slock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()
        print(f"[dexjoco-lerobot] {a.ckpt}: chunk {cfg.chunk_size}, steps {cfg.num_inference_steps}, layout {a.layout}, "
              f"absent cameras -> {a.absent}, {len(self.prompts)} hand/task prompts, e.g. {next(iter(self.prompts.values()))!r}", flush=True)

    def _forward(self, items):
        """one model call for requests with the same camera set -> item["out"] = predicted tokens (25 x 32)"""
        torch = self.torch
        batch = {"observation.state": torch.as_tensor(np.stack([i["state"] for i in items]), dtype=torch.float32),
                 "task": [self._check_prompt(i["prompt"], "evaluation") for i in items]}
        for name in items[0]["rgb"]:   # HWC uint8 -> CHW float [0, 1] (as LeRobot datasets deliver video frames)
            batch[f"observation.images.{name}"] = torch.as_tensor(np.stack([i["rgb"][name] for i in items])).permute(0, 3, 1, 2).float() / 255.0
        tokens = torch.as_tensor(np.stack([i["tokens"] for i in items])).to(self.a.device)
        with torch.no_grad():
            x = self.pre(batch)
            out = self.post(self.policy.predict_action_chunk(x, noise=tokens)).float().cpu().numpy()
        for i, o in zip(items, out):
            i["out"] = o

    def _loop(self):
        while True:
            items = [self.q.get()]
            end = time.time() + self.a.gather_ms / 1000.0
            while len(items) < self.a.max_batch:
                try:
                    items.append(self.q.get(timeout=max(end - time.time(), 0)) if time.time() < end else self.q.get_nowait())
                except queue.Empty:
                    break
            t = time.time()
            groups = {}
            for i in items:   # requests with different camera sets cannot share a batch
                groups.setdefault(tuple((k, v.shape) for k, v in i["rgb"].items()), []).append(i)
            for g in groups.values():
                try:
                    self._forward(g)
                except Exception as e:   # the waiting request threads raise it
                    for i in g:
                        i["err"] = e
            with self.slock:
                self.stat["batches"] += len(groups); self.stat["forward"] += time.time() - t
                self.stat["wait"] += sum(t - i["t"] for i in items)
            for i in items:
                i["ev"].set()

    def state(self, observation):
        """model state = what the checkpoint trained on. single_right32: native[0:32] (= the official codec). ego_interleave32:
        native[0:32] ++ native[40:72] (64-D, right ++ left; CSI-Dex training/derive_merge.py), while the official codec returns
        native[0:80] -- so take the same normalized native state and select those coordinates."""
        if hasattr(self.layout, "fingers"):
            return self.layout.state(observation)
        if self.layout.mode == "single_right32":
            return self.codec.state(observation)
        self.layout.masks(observation)
        full, _ = self.codec.native.state(observation)
        return np.asarray(full)[np.r_[0:32, 40:72]]

    def infer(self, observation, noise):
        t0 = time.time()
        key = (observation["task"], observation["hand"])
        if key not in self.prompts:
            raise ValueError("Hand/task is outside the checkpoint training scope")
        state = self.state(observation)
        rgb, mask = self.images(observation)
        item = dict(state=np.asarray(state, np.float32), prompt=self.prompts[key], ev=threading.Event(), t=time.time(),
                    rgb={n: np.ascontiguousarray(im) for n, im in rgb.items() if mask[n] or self.a.absent == "zeros"},
                    tokens=np.asarray(self.layout.noise(noise), np.float32))
        self.q.put(item)
        item["ev"].wait()
        if "err" in item:
            raise item["err"]
        predicted = item["out"]
        t1 = time.time()
        actions = (self.layout.actions(predicted, observation) if hasattr(self.layout, "fingers")
                   else self.codec.actions(predicted, observation))
        with self.slock:
            st = self.stat
            st["n"] += 1; st["prepare"] += item["t"] - t0; st["decode"] += time.time() - t1
            if key not in self.seen:
                self.seen.add(key)
                print(f"[dexjoco-lerobot] first request {key}: state min {state.min():.2f} max {state.max():.2f} "
                      f"(|x|>1: {int((np.abs(state) > 1).sum())}/{state.size}), cameras {[k for k, v in mask.items() if v]}, "
                      f"prompt {self.prompts[key]!r}, tokens min {predicted.min():.2f} max {predicted.max():.2f}", flush=True)
                print(f"[dexjoco-lerobot] first state {key}: {np.round(state, 3).tolist()}", flush=True)
            if st["n"] >= self.a.stats_every:
                n, dt = st["n"], time.time() - st["t0"]
                print(f"[dexjoco-lerobot] stats: {n / dt:.1f} requests/s, batch {n / max(st['batches'], 1):.1f}, per request ms: "
                      f"prepare {1e3 * st['prepare'] / n:.0f}, wait {1e3 * st['wait'] / n:.0f}, decode {1e3 * st['decode'] / n:.0f}; "
                      f"forward {1e3 * st['forward'] / max(st['batches'], 1):.0f} ms per batch, model busy {100 * st['forward'] / dt:.0f} %", flush=True)
                self.stat = dict(n=0, batches=0, prepare=0.0, wait=0.0, forward=0.0, decode=0.0, t0=time.time())
        return {"actions": actions}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dexjoco", default="/workspace/codes/dexjoco/DexJoCo-X")
    ap.add_argument("--data-root", required=True, help="extracted Training v1 package (bundle/, prepared/)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--stats", default="beingh_final_v3", help="prepared/<stats>_train_stats.json (the frozen decoder statistics)")
    ap.add_argument("--layout", default="single_right32")
    ap.add_argument("--horizon", type=int, default=25)
    ap.add_argument("--fingers", choices=("native", "xlvla"), default="native",
                    help="xlvla: XL-VLA finger latents (layouts single_right38 / ego_interleave38, dexjoco_xlvla.py)")
    ap.add_argument("--xlvla-space", default="/workspace/checkpoints/dexjoco/xlvla_space", help="dir with right-7hand/, left-7hand/")
    ap.add_argument("--latent-stats", default=None, help="latent_stats.json of the training set (default <ckpt>/latent_stats.json)")
    ap.add_argument("--tasks", default="hammer_nail,pick_bucket,single_hand_hanoi")
    ap.add_argument("--hands", default=HANDS)
    ap.add_argument("--absent", choices=("zeros", "omit"), default="omit")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-batch", type=int, default=16, help="requests run as one model call (1 = no batching)")
    ap.add_argument("--gather-ms", type=float, default=3.0, help="wait this long for more requests before a model call")
    ap.add_argument("--stats-every", type=int, default=500)
    ap.add_argument("--port", type=int, default=8200)
    ap.add_argument("--bind", default="127.0.0.1")
    a = ap.parse_args()
    sys.path.insert(0, a.dexjoco)
    sys.path.insert(0, os.path.join(a.dexjoco, "evaluation"))
    policy = LerobotDexjocoPolicy(a)
    from serve80 import handler_for
    from websockets.sync.server import serve
    package = json.loads((Path(a.dexjoco) / "dataset/PACKAGES.json").read_text())
    meta = dict(policy_kind="pi05_lerobot_training_v1", token_layout=a.layout, trained_hands=policy.hands, trained_tasks=policy.tasks,
                diagnostic_only=False, training_dataset_version=package["dataset_version"], training_archive_sha256=package["sha256"],
                checkpoint=a.ckpt, checkpoint_config_sha256=sha256(os.path.join(a.ckpt, "config.json")),
                statistics=a.stats, absent_cameras=a.absent, fingers=a.fingers, backend="lerobot 0.4.4 PI05Policy")
    with serve(handler_for(policy, "arm40_v1", "native", policy.layout.horizon, meta), a.bind, a.port,
               compression=None, max_size=None) as server:
        print(f"[dexjoco-lerobot] listening on {a.bind}:{a.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
