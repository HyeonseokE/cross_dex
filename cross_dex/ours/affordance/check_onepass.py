"""ours: check that DXJX_AFF_ONEPASS=1 (one VLM pass) gives the same losses and gradients as the two-pass training forward
(2026-11-28). Same batch, same noise and time, full fine-tuning config (VLM trainable), fp32.
  python check_onepass.py --ckpt <aff pretrained_model or base> --data <set>/merged --masks <masks.npz>
"""
import argparse
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / 'baselines' / 'lerobot_pi05'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--data', required=True); ap.add_argument('--masks', required=True)
    ap.add_argument('--batch', type=int, default=4)
    a = ap.parse_args()
    os.environ.update(DXJX_AFF_MASKS=a.masks, DXJX_AFF_DATA=a.data, DXJX_LAYOUT='single_right38',
                      DXJX_VALID_MASK=str(Path(a.data).parent / 'valid_mask_by_task_index.json'))
    import train_dexjoco_pi05 as base
    import smolvla_aff as A
    A.install(base.layout_targets, True)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.configs.policies import PreTrainedConfig
    cfg = PreTrainedConfig.from_pretrained(a.ckpt); cfg.train_expert_only = False; cfg.freeze_vision_encoder = False
    assert isinstance(cfg, SmolVLAConfig)
    torch.manual_seed(0)
    pol = SmolVLAPolicy.from_pretrained(a.ckpt, config=cfg).cuda().float().train()
    pol.model.vlm_with_expert.train_expert_only = False; pol.model.vlm_with_expert.freeze_vision_encoder = False
    pol.model.vlm_with_expert.set_requires_grad(); pol.train()
    n = sum(p.numel() for p in pol.parameters() if p.requires_grad)
    print(f'trainable {n / 1e6:.0f}M', flush=True)
    pre, _ = make_pre_post_processors(pol.config, pretrained_path=a.ckpt, preprocessor_overrides={'device_processor': {'device': 'cuda'}})
    fps = LeRobotDataset('dxjx/single', root=a.data).fps
    ds = LeRobotDataset('dxjx/single', root=a.data, delta_timestamps={'action': [i / fps for i in range(pol.config.chunk_size)]})
    batch = pre(next(iter(torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True))))
    B = batch['index'].shape[0]
    noise = torch.randn(B, pol.config.chunk_size, pol.config.max_action_dim, device='cuda')
    time = torch.rand(B, device='cuda') * 0.9 + 0.05
    res = {}
    for mode in ('0', '1'):
        os.environ['DXJX_AFF_ONEPASS'] = mode
        pol.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        loss, d = pol.forward(batch, noise=noise, time=time)
        loss.backward()
        g = {n: p.grad.detach().clone() for n, p in pol.named_parameters() if p.grad is not None}
        res[mode] = (d, g, torch.cuda.max_memory_allocated() / 2**30)
    (d0, g0, m0), (d1, g1, m1) = res['0'], res['1']
    print('two-pass', {k: round(v, 6) for k, v in d0.items()}, f'peak {m0:.1f} GiB')
    print('one-pass', {k: round(v, 6) for k, v in d1.items()}, f'peak {m1:.1f} GiB')
    assert g0.keys() == g1.keys(), (set(g0) ^ set(g1))
    # attention key biases get a zero gradient in exact arithmetic (softmax is shift-invariant): only rounding noise, left out
    key_bias = [n for n in g0 if n.endswith('k_proj.bias')]
    print('k_proj.bias grad norms (exact value 0):', f"{max(float(g0[n].norm()) for n in key_bias):.1e}" if key_bias else '-')
    tot = sum(float(g0[n].norm()) ** 2 for n in g0) ** 0.5
    print(f'global relative grad diff {sum(float((g0[n] - g1[n]).norm()) ** 2 for n in g0) ** 0.5 / tot:.2e}')
    names = [n for n in g0 if n not in key_bias]
    rel = max(float((g0[n] - g1[n]).norm() / g0[n].norm().clamp_min(1e-12)) for n in names)
    worst = max(names, key=lambda n: float((g0[n] - g1[n]).norm() / g0[n].norm().clamp_min(1e-12)))
    dl = max(abs(d0[k] - d1[k]) for k in ('loss', 'act', 'aff_bce'))
    print(f'grad tensors {len(g0)}, max relative grad diff {rel:.2e} ({worst}), max loss diff {dl:.2e}')
    print('ONEPASS_CHECK', 'OK' if rel < 1e-3 and dl < 1e-5 else 'MISMATCH', flush=True)


if __name__ == '__main__':
    main()
