"""ours: Afford-VLA style internalized affordance for LeRobot 0.4.4 pi0.5 on DexJoCo-X (RSS2027 affordance-guided, 2026-11-27).

Afford-VLA (arXiv 2605.24203, no public code; re-implemented from the paper) on top of the DexJoCo-X pi0.5 recipe
(cross_dex/baselines/lerobot_pi05/train_dexjoco_pi05.py, imported unchanged):
  1. K=4 learnable <AFF> query embeddings are appended to the VLM prefix (images + language) as a new attention block (they see the
     prefix, the prefix does not see them) and run through PaliGemma (pass 1).
  2. Affordance head: two two-way attention layers (width 256, 8 heads) between the <AFF> outputs and the front camera's 256 patch
     embeddings -> one logit per 16 x 16 patch. Loss: BCE against the hand-agnostic mask of the current subtask (dexjoco_aff_masks.py).
  3. Top-16 patches by logit, mean of their embeddings (straight-through: hard top-k forward, softmax(logits) gradient), projected
     to the action expert width = one extra token in front of the action tokens (pass 2 = the unchanged pi0.5 joint forward).
  4. Inference: pass 1 (no cache) for the token, then the unchanged pi0.5 sampling; nothing but images, prompt and state needed.
Different from the paper: pi0.5 / PaliGemma instead of Qwen3-VL + DiT; the region token joins the action expert's sequence
(pi0.5 has no separate conditioning input); patch features = the projected SigLIP embeddings fed to PaliGemma; one stage
(no 4K-step warm-up of the affordance branch); the language model stays frozen as in the DexJoCo-X recipe, so the <AFF> queries
learn through it like prompt tokens. Pass 1 uses pi0.5's own layer function with one gradient checkpoint per layer (the
prefix-only path keeps every activation: 174 GB per B200 at batch 64).
Enabled by DXJX_AFF=1 (else nothing is changed). DXJX_AFF_MASKS = masks npz (frame-aligned with the training set),
DXJX_AFF_WEIGHT (1.0), DXJX_AFF_VIEW (observation.images.base_0_rgb).
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lerobot.policies.pi05 import modeling_pi05 as m
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

K_TOK, GRID, TOPK, D = 4, 16, 16, 256
ON = os.environ.get('DXJX_AFF') == '1'
_MASKS = None
_STEP = [0]


def rank0():
    return int(os.environ.get('LOCAL_RANK', 0)) == 0


class TwoWay(nn.Module):
    def __init__(self, d=D, h=8):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, h, batch_first=True)
        self.t2p = nn.MultiheadAttention(d, h, batch_first=True)
        self.p2t = nn.MultiheadAttention(d, h, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n = nn.ModuleList([nn.LayerNorm(d) for _ in range(4)])

    def forward(self, t, p):
        t = self.n[0](t + self.sa(t, t, t, need_weights=False)[0])
        t = self.n[1](t + self.t2p(t, p, p, need_weights=False)[0])
        t = self.n[2](t + self.mlp(t))
        p = self.n[3](p + self.p2t(p, t, t, need_weights=False)[0])
        return t, p


class AffHead(nn.Module):
    def __init__(self, vlm, act):
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(K_TOK, vlm))
        self.pos = nn.Parameter(torch.zeros(GRID * GRID, D))
        self.q_in = nn.Sequential(nn.LayerNorm(vlm), nn.Linear(vlm, D))
        self.p_in = nn.Sequential(nn.LayerNorm(vlm), nn.Linear(vlm, D))
        self.layers = nn.ModuleList([TwoWay(), TwoWay()])
        self.t_out, self.p_out = nn.Linear(D, D), nn.Linear(D, D)
        self.region = nn.Sequential(nn.LayerNorm(vlm), nn.Linear(vlm, act))

    def logits(self, hid, patches):
        t, p = self.q_in(hid.float()), self.p_in(patches.float()) + self.pos
        for layer in self.layers:
            t, p = layer(t, p)
        return (self.p_out(p) @ self.t_out(t).mean(1, keepdim=True).transpose(1, 2)).squeeze(-1) / math.sqrt(D)

    def pool(self, logits, patches, tau=1.0):
        idx = logits.topk(TOPK, dim=1).indices
        hard = torch.zeros_like(logits).scatter(1, idx, 1.0 / TOPK)
        soft = torch.softmax(logits / tau, dim=1)
        w = hard + soft - soft.detach()                                   # forward: hard top-k mean, backward: softmax
        return self.region((w[..., None] * patches.float()).sum(1))[:, None]


def aff_pass(model, images, img_masks, tokens, masks, view):
    """pass 1 -> (patch logits [B, 256], region token [B, 1, expert width])"""
    prefix, pad, att = model.embed_prefix(images, img_masks, tokens, masks)
    B, n_img = prefix.shape[0], prefix.shape[1] - tokens.shape[1]
    per = n_img // len(images); assert per == GRID * GRID, (per, len(images))
    q = model.aff.queries.to(prefix.dtype)[None].expand(B, -1, -1)
    emb = torch.cat([prefix, q], 1)
    pad2 = torch.cat([pad, torch.ones(B, K_TOK, dtype=torch.bool, device=pad.device)], 1)
    att2 = torch.cat([att, torch.tensor([1] + [0] * (K_TOK - 1), dtype=torch.bool, device=att.device)[None].expand(B, -1)], 1)
    a4 = model._prepare_attention_masks_4d(m.make_att_2d_masks(pad2, att2))
    pos = torch.cumsum(pad2, dim=1) - 1
    if model.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
        emb = emb.to(torch.bfloat16)
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = 'eager'   # as pi0.5 sampling does
    pwe = model.paligemma_with_expert; h = [emb]
    for li in range(pwe.paligemma.config.text_config.num_hidden_layers):   # pi0.5's own layer function, one layer per checkpoint:
        if torch.is_grad_enabled():                                       # the prefix-only path of pi0.5 keeps every activation
            h = torch.utils.checkpoint.checkpoint(m.compute_layer_complete, li, h, a4, pos, [None], use_reentrant=False,
                                                  preserve_rng_state=False, paligemma=pwe.paligemma, gemma_expert=pwe.gemma_expert)
        else:
            h = m.compute_layer_complete(li, h, a4, pos, [None], paligemma=pwe.paligemma, gemma_expert=pwe.gemma_expert)
    out, _ = pwe.paligemma.language_model.norm(h[0], cond=None)
    patches = prefix[:, view * per:(view + 1) * per]
    logits = model.aff.logits(out[:, -K_TOK:], patches)
    return logits, model.aff.pool(logits, patches)


def view_index(policy, batch):
    key = os.environ.get('DXJX_AFF_VIEW', 'observation.images.base_0_rgb')
    present = [k for k in policy.config.image_features if k in batch]
    return present.index(key)


_EP_OF = None


def masks_for(index, device, episode_index=None):
    """label rows by the dataset's absolute frame index; on the first batches also check that index -> episode agrees with the batch"""
    global _MASKS, _EP_OF
    if _MASKS is None:
        z = np.load(os.environ['DXJX_AFF_MASKS'])
        _MASKS = torch.from_numpy(z['masks']); _EP_OF = torch.from_numpy(np.repeat(np.arange(len(z['episode_length'])), z['episode_length']))
    i = index.detach().cpu().long().view(-1)
    if episode_index is not None and _STEP[0] < 5:
        e = episode_index.detach().cpu().long().view(-1)
        if not torch.equal(_EP_OF[i], e):
            print(f'[aff] FATAL: frame index -> episode mismatch {_EP_OF[i][:5].tolist()} vs {e[:5].tolist()}', flush=True)
            raise SystemExit(3)
    return _MASKS[i].to(device).float() / 255.0


# ---------------------------------------------------------------- patches
_orig_init = m.PI05Pytorch.__init__
_orig_embed_suffix = m.PI05Pytorch.embed_suffix
_orig_sample = m.PI05Pytorch.sample_actions
_orig_predict = m.PI05Policy.predict_action_chunk
_orig_lsd = nn.Module.load_state_dict


def _init(self, config, rtc_processor=None):
    _orig_init(self, config, rtc_processor)
    self._aff_r, self._aff_view = None, 0
    self.aff = AffHead(self.paligemma_with_expert.paligemma.config.text_config.hidden_size, self.action_in_proj.out_features)


def _embed_suffix(self, noisy_actions, timestep):
    embs, pad, att, cond = _orig_embed_suffix(self, noisy_actions, timestep)
    r = getattr(self, '_aff_r', None)
    if r is None:
        return embs, pad, att, cond
    B = embs.shape[0]
    embs = torch.cat([r.to(embs.dtype), embs], 1)
    pad = torch.cat([torch.ones(B, 1, dtype=pad.dtype, device=pad.device), pad], 1)
    att = torch.cat([torch.ones_like(att[:, :1]), torch.zeros_like(att[:, :1]), att[:, 1:]], 1)   # region token opens the block, actions join it
    return embs, pad, att, cond


@torch.no_grad()
def _sample(self, images, img_masks, tokens, masks, noise=None, num_steps=None, **kw):
    _, self._aff_r = aff_pass(self, images, img_masks, tokens, masks, self._aff_view)
    try:
        return _orig_sample(self, images, img_masks, tokens, masks, noise=noise, num_steps=num_steps, **kw)
    finally:
        self._aff_r = None


@torch.no_grad()
def _predict(self, batch, **kw):
    self.model._aff_view = view_index(self, batch)
    return _orig_predict(self, batch, **kw)


def _load_state_dict(self, sd, strict=True, assign=False):
    if isinstance(self, m.PI05Policy) and not any(k.startswith('model.aff.') for k in sd):
        res = _orig_lsd(self, sd, strict=False, assign=assign)
        # the checkpoint stores the tied PaliGemma embedding once (lm_head); the recipe's own strict load reports it too and
        # from_pretrained continues after loading every other tensor, so the same key is allowed here
        bad = [k for k in res.missing_keys if not k.startswith('model.aff.') and not k.endswith('language_model.embed_tokens.weight')]
        if bad or res.unexpected_keys:
            print(f'[aff] FATAL: base checkpoint keys do not match: missing {bad[:5]} unexpected {res.unexpected_keys[:5]}', flush=True)
            raise SystemExit(3)                                           # not swallowed by from_pretrained's `except Exception`
        with torch.no_grad():
            emb = self.model.paligemma_with_expert.paligemma.language_model.embed_tokens.weight
            g = torch.Generator().manual_seed(42); std = float(emb.float().std()) * math.sqrt(emb.shape[1])
            self.model.aff.queries.copy_(torch.randn(self.model.aff.queries.shape, generator=g) * std)
        if rank0():
            print(f'[aff] base checkpoint without the affordance head: {len(res.missing_keys)} head tensors initialized '
                  f'({sum(p.numel() for p in self.model.aff.parameters()) / 1e6:.1f}M params, query std {std:.2f})', flush=True)
        return res
    return _orig_lsd(self, sd, strict=strict, assign=assign)


def make_forward(base_forward, layout_targets):
    def forward(self, batch, reduction='mean'):
        layout = os.environ['DXJX_LAYOUT']
        images, img_masks = self._preprocess_images(batch)
        tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        targets, mask = layout_targets(batch, layout)
        logits, r = aff_pass(self.model, images, img_masks, tokens, masks, view_index(self, batch))
        gt = masks_for(batch['index'], logits.device, batch.get('episode_index'))
        l_aff = F.binary_cross_entropy_with_logits(logits.float(), gt)
        self.model._aff_r = r
        try:
            losses = self.model.forward(images, img_masks, tokens, masks, targets)
        finally:
            self.model._aff_r = None
        mask = mask.to(losses.dtype)
        l_act = (losses * mask).sum() / mask.sum().clamp_min(1)
        w = float(os.environ.get('DXJX_AFF_WEIGHT', '1.0'))
        loss = l_act + w * l_aff
        with torch.no_grad():
            top = logits.topk(TOPK, dim=1).indices
            prec = (gt.gather(1, top) > 0.3).float().mean().item()            # share of the 16 chosen patches inside the label region
            has = (gt.max(1).values > 0.3).float().mean().item()
        _STEP[0] += 1
        if rank0() and (_STEP[0] <= 3 or _STEP[0] % 100 == 0):
            print(f'[aff] step {_STEP[0]} act {l_act.item():.4f} aff_bce {l_aff.item():.4f} top16_in_region {prec:.3f} '
                  f'frames_with_region {has:.2f} region_token_norm {r.float().norm(dim=-1).mean().item():.2f}', flush=True)
        d = {'loss': loss.item(), 'act': l_act.item(), 'aff_bce': l_aff.item(), 'top16_in_region': prec}
        if reduction == 'none':
            per = (losses * mask).sum(dim=(1, 2)) / mask.sum(dim=(1, 2)).clamp_min(1)
            return per + w * F.binary_cross_entropy_with_logits(logits.float(), gt, reduction='none').mean(1), d
        return loss, d
    return forward


def check_alignment(dataset_root, masks_path):
    """the masks follow the training set frame by frame (same episode lengths in the same order)"""
    import glob
    import pyarrow.parquet as pq
    E = sorted(glob.glob(f'{dataset_root}/meta/episodes/*/*.parquet'))
    import pandas as pd
    lens = pd.concat([pq.read_table(f).to_pandas() for f in E]).sort_values('episode_index')['length'].to_numpy()
    z = np.load(masks_path)
    if not np.array_equal(lens, z['episode_length']):
        print(f'[aff] FATAL: mask file does not follow the dataset ({len(lens)} vs {len(z["episode_length"])} episodes)', flush=True)
        raise SystemExit(3)
    if rank0():
        print(f'[aff] masks aligned: {len(lens)} episodes, {int(lens.sum())} frames, frames with a region '
              f'{float((z["masks"].max(1) > 76).mean()):.3f}', flush=True)


def install(base_module):
    """base_module = the imported cross_dex/baselines/lerobot_pi05/train_dexjoco_pi05 (its patches stay; ours go on top)"""
    if not ON:
        return
    check_alignment(os.environ['DXJX_AFF_DATA'], os.environ['DXJX_AFF_MASKS'])
    m.PI05Pytorch.__init__ = _init
    m.PI05Pytorch.embed_suffix = _embed_suffix
    m.PI05Pytorch.sample_actions = _sample
    m.PI05Policy.predict_action_chunk = _predict
    m.PI05Policy.load_state_dict = _load_state_dict
    m.PI05Policy.forward = make_forward(base_module.masked_forward, base_module.layout_targets)


def install_inference():
    """serving: the model parts only (no masks needed)"""
    m.PI05Pytorch.__init__ = _init
    m.PI05Pytorch.embed_suffix = _embed_suffix
    m.PI05Pytorch.sample_actions = _sample
    m.PI05Policy.predict_action_chunk = _predict
    m.PI05Policy.load_state_dict = _load_state_dict
