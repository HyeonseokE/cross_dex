"""LeRobot 0.4.4 lerobot-train + DexJoCo-X token layout and masked flow loss for pi0.5 (2026-11-27).

The joint-space baseline (HF CSI-Dex/pi05-dexjoco-x-*3task-7hand, training/train_lerobot_dxjx.py by a colleague, run with
the colleague's fastload data cache) generalized to the per-arm width W of the action representation:

  DXJX_LAYOUT=single_right<W>   : dataset action = W-D right arm; one token per physical step (chunk 25)
  DXJX_LAYOUT=ego_interleave<W> : dataset action = right W ++ left W; each physical step = two W-D tokens [left, right]
                                  (chunk 50 = 25 physical steps), max_action_dim = W
  W = 32: native layouts of the baseline (native[0:32] per arm). W = 38: XL-VLA fingers (dexjoco_xlvla.py: arm 6 + latent 32).
Loss = mean over (token not past the episode end) x (coordinate active for this task), mask table DXJX_VALID_MASK
(json written by the dataset builder). DXJX_FREEZE_LANGUAGE=1 freezes the PaliGemma language model (as the baseline).
Data loading: stock LeRobot (the colleague's fastload cache is not available); this changes speed, not the samples.

usage: accelerate launch --num_processes N train_dexjoco_pi05.py <lerobot-train args>
"""
import json
import os
import re

import torch

from lerobot.policies.pi05 import modeling_pi05 as m
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

# prompts without "Embodiment: <hand>. ", always (2026-12-02 user: no embodiment information in training or evaluation; dexjoco_prompt.py)
if os.environ.get('DXJX_NOEMB', '1') != '1':
    raise SystemExit('DXJX_NOEMB=0 is not allowed (2026-12-02): DexJoCo-X prompts must not carry the hand')
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dexjoco_prompt  # noqa: E402
dexjoco_prompt.install_training()

HORIZON = 25
_TABLE = None
_REPORTED = False


def parse_layout(layout):
    k = re.fullmatch(r"(single_right|ego_interleave)(\d+)", layout)
    if not k:
        raise ValueError(f"unknown DXJX_LAYOUT {layout}")
    return k.group(1), int(k.group(2))


def _table(device):
    global _TABLE
    if _TABLE is None:
        raw = json.loads(open(os.environ['DXJX_VALID_MASK']).read())
        t = torch.zeros(max(int(k) for k in raw) + 1, len(next(iter(raw.values()))), dtype=torch.bool)
        for k, v in raw.items():
            t[int(k)] = torch.tensor(v, dtype=torch.bool)
        _TABLE = t
    return _TABLE.to(device)


def layout_targets(batch, layout):
    """-> (tokens [B,T,W], token mask [B,T,W])"""
    kind, W = parse_layout(layout)
    action = batch['action']                                   # B, chunk, D
    pad = batch['action_is_pad'].bool()                         # B, chunk
    valid = _table(action.device)[batch['task_index'].long().view(-1)]  # B, D
    if kind == 'single_right':
        assert action.shape[1] == HORIZON and action.shape[2] == W, action.shape
        return action, valid[:, None, :] & ~pad[:, :, None]
    assert action.shape[2] == 2 * W and action.shape[1] >= HORIZON, action.shape
    a, p = action[:, :HORIZON], pad[:, :HORIZON]
    B = a.shape[0]
    tokens = a.new_empty(B, 2 * HORIZON, W)
    tokens[:, 0::2], tokens[:, 1::2] = a[..., W:2 * W], a[..., 0:W]       # left, right
    vt = valid.new_empty(B, 2 * HORIZON, W)
    vt[:, 0::2], vt[:, 1::2] = valid[:, None, W:2 * W], valid[:, None, 0:W]
    return tokens, vt & ~p.repeat_interleave(2, dim=1)[:, :, None]


def masked_forward(self, batch, reduction='mean'):
    global _REPORTED
    layout = os.environ['DXJX_LAYOUT']
    _, W = parse_layout(layout)
    images, img_masks = self._preprocess_images(batch)
    tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
    targets, mask = layout_targets(batch, layout)
    if targets.shape[1] != self.config.chunk_size or self.config.max_action_dim != W:
        raise ValueError(f'layout {layout} needs chunk_size={targets.shape[1]} and max_action_dim={W}')
    losses = self.model.forward(images, img_masks, tokens, masks, targets)   # B, T, W
    mask = mask.to(losses.dtype)
    loss = (losses * mask).sum() / mask.sum().clamp_min(1)
    per_sample = (losses * mask).sum(dim=(1, 2)) / mask.sum(dim=(1, 2)).clamp_min(1)
    if not _REPORTED and int(os.environ.get('LOCAL_RANK', 0)) == 0:
        print(f'[dxjx] layout {layout}: tokens {tuple(targets.shape)}, loss mask frac {mask.mean().item():.3f}, '
              f'unmasked mean {losses.mean().item():.4f}, masked {loss.item():.4f}', flush=True)
        _REPORTED = True
    loss_dict = {'loss_per_dim': ((losses * mask).sum(dim=(0, 1)) / mask.sum(dim=(0, 1)).clamp_min(1))
                 .detach().cpu().numpy().tolist()}
    if reduction == 'none':
        loss_dict['loss'] = per_sample.mean().item()
        return per_sample, loss_dict
    loss_dict['loss'] = loss.item()
    return loss, loss_dict


if os.environ.get('DXJX_LAYOUT'):
    m.PI05Policy.forward = masked_forward

_orig_set_requires_grad = m.PaliGemmaWithExpertModel._set_requires_grad


def _set_requires_grad(self):
    _orig_set_requires_grad(self)
    if os.environ.get('DXJX_FREEZE_LANGUAGE') == '1':
        frozen = 0
        for mod in (self.paligemma.model.language_model, self.paligemma.lm_head):
            for p in mod.parameters():
                p.requires_grad = False
                frozen += p.numel()
        if int(os.environ.get('LOCAL_RANK', 0)) == 0:
            print(f'[dxjx] froze language model: {frozen / 1e6:.0f}M params', flush=True)


m.PaliGemmaWithExpertModel._set_requires_grad = _set_requires_grad

if __name__ == '__main__':
    from lerobot.scripts.lerobot_train import main
    main()
