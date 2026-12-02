#!/usr/bin/env python
"""ours: policy server of the goal-directed M2 (m2_policy.py) for one evaluation cell (DexLatent venv), started by eval_m2.py
in place of the common evaluator's policy_server.py. Same loop and protocol as shared_eval/pi05/session_server.py.

The DexVerse <-> state-space conversion is the pi0.5 E-h baseline class, unchanged (dexverse_xlvla.pi05.eval_policy.
Pi05PolicyServer: joint_pos -> [canonical wrist 9 | E_h(fingers) 32], action -> wrist IK + D_h(z) (+ f_h(z) with residual_fix)).
Only the chunk source changes: instead of pi0.5 (images + prompt) the M2 MLP gets the state and the privileged scene
observation eval_m2.py adds (object pose, functional target, subtask) and returns H actions; the first `replan` run open loop.

server.json = the pi0.5 keys (mode pi05_latent, hand, task, latent_ckpt, wrist, replan, residual_fix, log_dir) +
  "m2_model": model_goal.pt, "m2_assets": m2_assets.npz

  python m2_server.py --ckpt <cell folder with server.json> --port <p> --authkey <k>
"""
import argparse
import json
import os
import sys
from multiprocessing.connection import Listener
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = os.environ.get("SESSION_THREADS", "1")

import numpy as np
import torch

torch.set_num_threads(int(os.environ.get("SESSION_THREADS", "1")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2_policy import M2Policy  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--authkey", required=True)
args, _ = parser.parse_known_args()
cfg = json.loads((Path(args.ckpt) / "server.json").read_text())
assert cfg["mode"] == "pi05_latent", cfg["mode"]

from dexverse_xlvla.pi05.eval_policy import Pi05PolicyServer  # noqa: E402

if cfg.get("residual_fix"):   # = session_server.py: fingers = D_h(z) + f_h(z)
    import dexverse_xlvla.eval_latent as _EL

    def _mlp(n):
        return torch.nn.Sequential(torch.nn.Linear(32, 512), torch.nn.SiLU(), torch.nn.Linear(512, 512), torch.nn.SiLU(),
                                   torch.nn.Linear(512, n))

    _F = torch.load(cfg["residual_fix"], map_location="cpu", weights_only=False)
    _fix = _mlp(_F["dof"][cfg["hand"]]); _fix.load_state_dict(_F["state_dicts"][cfg["hand"]]); _fix.eval()
    _dec0 = _EL.dec

    def _dec_fix(tr, hand, z):
        with torch.no_grad():
            return _dec0(tr, hand, z) + _fix(z.float())

    _EL.dec = _dec_fix
    print(f"[m2] residual_fix {cfg['residual_fix']} ({cfg['hand']})", flush=True)


def _arr(message, key):
    shape, dtype, data = message[key]
    return np.frombuffer(data, dtype=dtype).reshape(shape).astype(np.float64)


class M2Session(Pi05PolicyServer):
    def _spawn(self, c):   # no openpi process: the chunk comes from M2
        self.m2 = M2Policy(c["m2_model"], c["m2_assets"], c["task"], c["hand"])
        self.proc, self.conn = None, None
        self.ep, self.log, self.queue = -1, None, []
        print(f"[m2] {c['task']} {c['hand']}: M2 {c['m2_model']} replan {self.replan}", flush=True)

    def reset(self):
        super().reset()
        self.log.update(privileged=[], state=[])

    def act(self, message):
        q = _arr(message, "observation.state")
        new_chunk = not self.queue
        if new_chunk:
            s = self._state(q)
            obj, target, sub = (_arr(message, f"privileged.{k}") for k in ("object_pose", "target", "subtask"))
            self.queue = list(self.m2.chunk(s, obj, target, float(sub[0]))[: self.replan])
            self.log["privileged"].append(np.r_[obj, target, sub]); self.log["state"].append(s)
        out = np.asarray(self.queue.pop(0), np.float64)
        act = np.zeros(len(self.names))
        act[:6] = self.wrist.actions_from_vec(out[None, :9], q_init=q[:6])[0]
        from dexverse_xlvla.eval_latent import dec
        with torch.no_grad():
            qn = dec(self.tr, self.hand, torch.tensor(out[None, 9:41], dtype=torch.float32))[0].clamp(-1, 1)
        lo, hi = self.m._lower, self.m._upper
        act[self.idx] = ((qn + 1) * 0.5 * (hi - lo) + lo).numpy()
        self.log["policy_out"].append(out); self.log["action"].append(act); self.log["new_chunk"].append(new_chunk)
        return act.astype(np.float32)

    def close(self):
        self._flush()


policy = M2Session(cfg)
with Listener(("127.0.0.1", args.port), authkey=args.authkey.encode()) as listener, listener.accept() as conn:
    while True:  # = dexverse_xlvla/server.py
        kind, message = conn.recv()
        if kind == "close":
            policy.close()
            break
        if kind == "reset":
            policy.reset()
            conn.send("ok")
            continue
        conn.send(np.asarray(policy.act(message), dtype=np.float32).tobytes())
