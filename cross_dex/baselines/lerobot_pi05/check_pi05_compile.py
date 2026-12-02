"""torch.compile and gradient checkpointing for LeRobot PI05Policy training: speed, memory, same loss/gradients?

Same setup as check_pi05_sdpa.py (bf16 autocast, language model frozen, padded tokens, a missing camera).
  python check_pi05_compile.py --ckpt <dir> --batch 4 [--modes default,max-autotune] [--steps 5]
For each (gradient checkpointing off/on) x (no compile, each compile mode): compile time, ms/step, samples/s, peak memory,
and for compiled runs loss/gradient difference against the uncompiled run with the same checkpointing setting.
"""
import argparse
import time

import torch

from check_pi05_sdpa import grads, make_inputs, run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--modes", default="default,max-autotune")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--ckpt_modes", default="off,on")
    a = ap.parse_args()
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    dev = "cuda"
    policy = PI05Policy.from_pretrained(a.ckpt).to(dev)
    policy.train()
    model, cfg = policy.model, policy.config
    pwe = model.paligemma_with_expert
    for mod in (pwe.paligemma.model.language_model, pwe.paligemma.lm_head):
        for p in mod.parameters():
            p.requires_grad = False
    inp = make_inputs(cfg, a.batch, dev, seed=1)
    eager_forward = model.forward
    for ck in a.ckpt_modes.split(","):
        (model.gradient_checkpointing_enable if ck == "on" else model.gradient_checkpointing_disable)()
        ref = None
        for mode in ["none"] + a.modes.split(","):
            torch._dynamo.reset()
            model.forward = eager_forward if mode == "none" else torch.compile(eager_forward, mode=mode)
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            try:
                t0 = time.time()
                ls, loss = run(model, inp); torch.cuda.synchronize()
                first = time.time() - t0
                g = grads(model)
                for _ in range(2):
                    run(model, inp)
                torch.cuda.synchronize(); t0 = time.time()
                for _ in range(a.steps):
                    run(model, inp)
                torch.cuda.synchronize()
                dt = (time.time() - t0) / a.steps
                line = (f"[speed] batch {a.batch}, grad ckpt {ck:3s}, compile {mode:12s}: first step {first:6.1f} s, "
                        f"{dt * 1000:.0f} ms/step = {a.batch / dt:.1f} samples/s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
                if ref is None:
                    ref = (loss, g)
                else:
                    num = sum((ref[1][n] * g[n]).sum() for n in g)
                    den = (sum((ref[1][n] ** 2).sum() for n in g) * sum((g[n] ** 2).sum() for n in g)).sqrt()
                    dn = (sum(((ref[1][n] - g[n]) ** 2).sum() for n in g) / sum((ref[1][n] ** 2).sum() for n in g)).sqrt()
                    fin = all(torch.isfinite(x).all() for x in g.values())
                    line += f"; vs no compile: loss rel {abs(loss - ref[0]) / abs(ref[0]):.1e}, grad cos {(num / den).item():.6f}, rel {dn.item():.1e}, finite {fin}"
                print(line, flush=True)
                del g
            except torch.cuda.OutOfMemoryError:
                print(f"[speed] batch {a.batch}, grad ckpt {ck}, compile {mode}: OOM", flush=True)
            except Exception as e:  # compile failures are a result too
                print(f"[speed] batch {a.batch}, grad ckpt {ck}, compile {mode}: FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
            model.zero_grad(set_to_none=True)
        model.forward = eager_forward
    print("CHECK_DONE", flush=True)


if __name__ == "__main__":
    main()
