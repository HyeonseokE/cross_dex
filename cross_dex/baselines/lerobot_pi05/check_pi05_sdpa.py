"""Eager vs SDPA attention for LeRobot PI05Policy training: same loss/gradients? how much faster? (pi05_sdpa.py)

Same model, same inputs (fixed noise and time), bf16 autocast and the language model frozen as in train_dexjoco_pi05.py.
Inputs include padded language tokens and a missing camera (the cases with fully masked query rows).
  python check_pi05_sdpa.py --ckpt <PI05 checkpoint dir> [--batch 4] [--time_batch 8] [--steps 6]
Prints: loss eager/sdpa, max |diff| of per-element losses, gradient cosine and relative norm difference (trainable params),
NaN/Inf checks, then fwd+bwd time and peak memory for eager/sdpa x gradient checkpointing off/on.
"""
import argparse
import time

import torch

import pi05_sdpa


def make_inputs(cfg, B, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    n_img = 3
    images = [torch.rand(B, 3, 224, 224, generator=g).to(device) * 2 - 1 for _ in range(n_img)]
    img_masks = [torch.ones(B, dtype=torch.bool, device=device) for _ in range(n_img)]
    img_masks[1][: B // 2] = False                                     # missing camera in half the batch
    L = cfg.tokenizer_max_length
    tokens = torch.randint(0, 250000, (B, L), generator=g).to(device)
    masks = torch.ones(B, L, dtype=torch.bool, device=device)
    for b in range(B):                                                 # padded language tokens
        masks[b, int(L * (0.3 + 0.5 * b / max(B - 1, 1))):] = False
    T, D = cfg.chunk_size, cfg.max_action_dim
    actions = torch.randn(B, T, D, generator=g).to(device)
    noise = torch.randn(B, T, D, generator=g).to(device)
    t = torch.rand(B, generator=g).to(device) * 0.98 + 0.01
    return images, img_masks, tokens, masks, actions, noise, t


def run(model, inp, backward=True):
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        losses = model(*inp)
    loss = losses.float().mean()
    if backward:
        loss.backward()
    return losses.detach().float(), loss.item()


def grads(model):
    return {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--time_batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=6)
    a = ap.parse_args()
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    dev = "cuda"
    policy = PI05Policy.from_pretrained(a.ckpt).to(dev)
    policy.train()
    model, cfg = policy.model, policy.config
    pwe = model.paligemma_with_expert
    for mod in (pwe.paligemma.model.language_model, pwe.paligemma.lm_head):   # DXJX_FREEZE_LANGUAGE=1
        for p in mod.parameters():
            p.requires_grad = False
    print(f"chunk {cfg.chunk_size}, action {cfg.max_action_dim}, tokens {cfg.tokenizer_max_length}, "
          f"trainable {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.0f}M", flush=True)

    # 1. equivalence (gradient checkpointing off)
    inp = make_inputs(cfg, a.batch, dev)
    pi05_sdpa.disable()
    le, loss_e = run(model, inp)
    ge = grads(model)
    pi05_sdpa.enable()
    ls, loss_s = run(model, inp)
    gs = grads(model)
    pi05_sdpa.disable()
    num = sum((ge[n] * gs[n]).sum() for n in ge)
    den = (sum((ge[n] ** 2).sum() for n in ge) * sum((gs[n] ** 2).sum() for n in gs)).sqrt()
    dn = (sum(((ge[n] - gs[n]) ** 2).sum() for n in ge) / sum((ge[n] ** 2).sum() for n in ge)).sqrt()
    worst = sorted(((((ge[n] - gs[n]).norm() / ge[n].norm().clamp_min(1e-12)).item(), n) for n in ge), reverse=True)[:3]
    print(f"[equiv] loss eager {loss_e:.6f} sdpa {loss_s:.6f} rel diff {abs(loss_e - loss_s) / abs(loss_e):.2e}; "
          f"per-element max |diff| {(le - ls).abs().max().item():.3e} (mean |loss| {le.abs().mean().item():.3e})", flush=True)
    print(f"[equiv] grads: cosine {(num / den).item():.6f}, relative norm diff {dn.item():.3e}, worst params "
          + ", ".join(f"{n} {v:.2e}" for v, n in worst), flush=True)
    bad = any(not torch.isfinite(x).all() for x in [ls] + list(gs.values()))
    print(f"[equiv] NaN/Inf in sdpa loss or grads: {bad}", flush=True)
    # reference: eager vs eager with a different noise seed is not the point; repeat eager once to see run-to-run noise
    le2, loss_e2 = run(model, inp)
    ge2 = grads(model)
    dn2 = (sum(((ge[n] - ge2[n]) ** 2).sum() for n in ge) / sum((ge[n] ** 2).sum() for n in ge)).sqrt()
    print(f"[equiv] eager vs eager (same inputs) loss diff {abs(loss_e - loss_e2):.2e}, grad rel norm diff {dn2.item():.3e}", flush=True)
    del ge, gs, ge2

    # 2. speed and memory
    inp = make_inputs(cfg, a.time_batch, dev, seed=1)
    for ckpt_on in (False, True):
        (model.gradient_checkpointing_enable if ckpt_on else model.gradient_checkpointing_disable)()
        for attn in ("eager", "sdpa"):
            (pi05_sdpa.enable if attn == "sdpa" else pi05_sdpa.disable)()
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            try:
                run(model, inp); torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(a.steps):
                    run(model, inp)
                torch.cuda.synchronize()
                dt = (time.time() - t0) / a.steps
                print(f"[speed] batch {a.time_batch}, grad ckpt {'on ' if ckpt_on else 'off'}, {attn:5s}: "
                      f"{dt * 1000:.0f} ms/step, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
            except torch.cuda.OutOfMemoryError:
                print(f"[speed] batch {a.time_batch}, grad ckpt {'on ' if ckpt_on else 'off'}, {attn:5s}: OOM", flush=True)
                model.zero_grad(set_to_none=True); torch.cuda.empty_cache()
    pi05_sdpa.disable()
    print("CHECK_DONE", flush=True)


if __name__ == "__main__":
    main()
