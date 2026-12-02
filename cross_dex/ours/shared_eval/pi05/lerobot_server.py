#!/usr/bin/env python
"""ours: one LeRobot pi0.5 model (PI05Policy, PyTorch) shared by several evaluation sessions on one GPU (lerobot-pi05 venv).

The LeRobot counterpart of openpi_server.py, for checkpoints trained with LeRobot instead of openpi (2026-11-26: comparison
group 1 of the wrist adaptation ablation, HF Dexverse-CSI/pi05-cross-dex-hand-mount-single-20k). Same request protocol, so the
baseline's Isaac-side class (Pi05PolicyServer in pi05_joint mode, run by session_server.py) talks to it unchanged:
  ("infer", {"image", "wrist_image": HWC uint8, "state": (D,), "prompt": str}) -> (H, D) float32
  ("reset", {"episode": int}) -> "ok"          ("close", None)
Per request the checkpoint's own pipeline is used: policy_preprocessor (QUANTILES state normalization, state tokens in the
prompt, tokenizer) -> PI05Policy.predict_action_chunk -> policy_postprocessor (action unnormalization). Images go in as float
[0, 1] CHW under the checkpoint's camera names (--cams: request key -> feature; default = the training mapping of
build_lerobot_dv.py: third_person -> base_0_rgb, eye_in_hand -> left_wrist_0_rgb); a camera feature of the config that is not
given (right_wrist_0_rgb) is masked by the policy, as in training. All waiting requests run as one batch (../batch_server.py);
each row's flow-matching noise comes from its session's generator: --noise episode = torch.Generator(seed * 100000 + episode)
at every episode reset (batch_server.episode_seed), --noise process = one generator (seed 0) per session.
The tokenizer path stored in policy_preprocessor.json is a path on the training machine -> replaced by --tokenizer
(default <ckpt>/paligemma_tokenizer_hf).

  python lerobot_server.py --ckpt <dir with config.json, model.safetensors, policy_*.json> --port <p> --authkey <k>
         [--noise episode --seed 1] [--gather_ms 5] [--max_batch 6] [--log server.jsonl]
"""
import argparse
import os
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # ours/shared_eval (batch_server)
from batch_server import BatchServer, add_server_args, episode_seed, fresh_seed  # noqa: E402


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--cams", default="image=observation.images.base_0_rgb,wrist_image=observation.images.left_wrist_0_rgb")
    ap.add_argument("--noise", choices=("process", "episode"), default="process")
    ap.add_argument("--seed", type=int, default=0, help="--noise episode base seed.")
    ap.add_argument("--precompile", type=int, default=0, help="accepted for eval_shared.sh; unused (no compilation)")
    add_server_args(ap, gather_ms=5.0, max_batch=8)
    return ap


class LerobotBackend:
    def __init__(self, a, say=print):
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        self.torch, self.a, self.say = torch, a, say
        self.cams = dict(kv.split("=") for kv in a.cams.split(","))
        self.policy = PI05Policy.from_pretrained(a.ckpt)
        self.policy.to("cuda").eval()
        cfg = self.policy.config
        tok = a.tokenizer or os.path.join(a.ckpt, "paligemma_tokenizer_hf")
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=a.ckpt,
            preprocessor_overrides={"device_processor": {"device": "cuda"}, "tokenizer_processor": {"tokenizer_name": tok}})
        self.dim = cfg.output_features["action"].shape[0]
        self.shape = (cfg.chunk_size, cfg.max_action_dim)
        missing = [k for k in cfg.image_features if k not in self.cams.values()]
        say(f"state/action dim {self.dim}, chunk {cfg.chunk_size}, steps {cfg.num_inference_steps}, cameras {self.cams}, "
            f"masked (not given) {missing}, tokenizer {tok}")
        self.first = True

    def _generator(self, seed):
        return self.torch.Generator(device="cpu").manual_seed(int(seed) % (1 << 63))

    def opened(self, s):
        s.gen, s.obs, s.actions = self._generator(0), None, None

    def reset(self, s, message):
        if self.a.noise == "episode":
            ep = message.get("episode") if isinstance(message, dict) else None
            s.gen = self._generator(episode_seed(self.a.seed, ep) if ep is not None else fresh_seed())
        return "ok"

    def observe(self, s, message):
        s.obs = message
        return True

    def forward(self, sessions):
        torch = self.torch
        batch = {"observation.state": torch.stack([torch.as_tensor(np.asarray(s.obs["state"], np.float32)) for s in sessions]),
                 "task": [str(s.obs["prompt"]) for s in sessions]}
        for key, feat in self.cams.items():   # HWC uint8 -> CHW float [0, 1] (as LeRobot datasets deliver video frames)
            batch[feat] = torch.stack([torch.as_tensor(np.ascontiguousarray(s.obs[key])).permute(2, 0, 1).float() / 255.0
                                       for s in sessions])
        noise = torch.stack([torch.randn(self.shape, generator=s.gen) for s in sessions]).to("cuda")
        with torch.no_grad():
            x = self.pre(batch)
            if self.first:
                st = x["observation.state"].float().cpu().numpy()
                self.say(f"first batch: normalized state min {st.min():.2f} max {st.max():.2f} "
                         f"|x|>1.5 in {int((np.abs(st) > 1.5).sum())} of {st.size} values; "
                         f"image {tuple(batch[next(iter(self.cams.values()))].shape)}; prompt {batch['task'][0]!r}")
                self.first = False
            chunk = self.policy.predict_action_chunk(x, noise=noise)          # (B, chunk, action dim), normalized
            out = self.post(chunk)
        out = np.asarray(out.float().cpu().numpy(), np.float32)[:, :, :self.dim]
        for s, o in zip(sessions, out):
            s.actions, s.obs = o, None

    def reply(self, s):
        return s.actions

    def synchronize(self):
        self.torch.cuda.synchronize()

    def memory(self):
        return {"peak_mb": self.torch.cuda.max_memory_allocated() / 2**20}


def main():
    a = build_parser().parse_args()
    t0 = time.time()
    server = BatchServer(None, a, tag="pi05-lerobot")
    server.backend = LerobotBackend(a, server.say)
    print(f"[pi05-lerobot] loaded {a.ckpt} in {time.time() - t0:.0f} s, noise {a.noise}, gather {a.gather_ms} ms, "
          f"max batch {a.max_batch}", flush=True)
    server.serve()


if __name__ == "__main__":
    main()
