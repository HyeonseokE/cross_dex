"""ours: SmolVLA on DexJoCo-X with the DexJoCo-X recipe's loss, plus the Afford-VLA style affordance (2026-11-27).

Development model of the affordance-guided composition-generalization study (pi0.5 = the final model, pi05_aff.py; SmolVLA trains
the action expert only, so a run takes hours instead of days). Same pieces as pi05_aff.py:
  loss          masked flow loss of the DexJoCo-X recipe (baselines/lerobot_pi05/train_dexjoco_pi05.layout_targets: tokens past the
                episode end and coordinates inactive for the task are left out). Stock SmolVLA reads a misspelled pad key
                ('actions_id_pad') and so trains on padded steps; this replaces it for both arms of the comparison.
  DXJX_AFF=1    K=4 <AFF> query embeddings appended to the VLM prefix as a new block (pass 1, VLM frozen as in SmolVLA's
                default train_expert_only, gradients reach the queries); affordance head = two two-way attention layers between the
                <AFF> outputs and the front camera's image tokens (SmolVLM: 64 per image = 8 x 8 grid) -> 64 logits, BCE against the
                16 x 16 mask max-pooled to 8 x 8; top-K (K=4 of 64 cells, the paper's 16 of 256) image tokens, straight-through,
                projected to the expert width = one token in front of the action tokens; inference: pass 1, then stock sampling.
"""
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lerobot.policies.smolvla import modeling_smolvla as m
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

K_TOK, GRID, TOPK, D = 4, 8, 4, 256
_MASKS = None
_EP_OF = None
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
        w = hard + soft - soft.detach()
        return self.region((w[..., None] * patches.float()).sum(1))[:, None]


def aff_pass(model, images, img_masks, lang, lang_masks, state, view):
    prefix, pad, att = model.embed_prefix(images, img_masks, lang, lang_masks, state=state)
    B = prefix.shape[0]
    q = model.aff.queries.to(prefix.dtype)[None].expand(B, -1, -1)
    emb = torch.cat([prefix, q], 1)
    pad2 = torch.cat([pad, torch.ones(B, K_TOK, dtype=torch.bool, device=pad.device)], 1)
    att2 = torch.cat([att, torch.tensor([1] + [0] * (K_TOK - 1), dtype=torch.bool, device=att.device)[None].expand(B, -1)], 1)
    (out, _), _ = model.vlm_with_expert.forward(attention_mask=m.make_att_2d_masks(pad2, att2), position_ids=torch.cumsum(pad2, 1) - 1,
                                                past_key_values=None, inputs_embeds=[emb, None], use_cache=False, fill_kv_cache=True)
    patches = model.vlm_with_expert.embed_image(images[view])
    patches = patches * math.sqrt(patches.shape[-1])                       # as embed_prefix scales them
    assert patches.shape[1] == GRID * GRID, patches.shape
    logits = model.aff.logits(out[:, -K_TOK:], patches)
    return logits, model.aff.pool(logits, patches)


def onepass_forward(model, images, img_masks, lang, lang_masks, state, view, actions, noise=None, time=None):
    """DXJX_AFF_ONEPASS=1 (2026-11-28, user chose "B안" for the full fine-tuning run): the same computation as aff_pass + the stock
    training forward, with the VLM run once instead of twice. Pass 1 = prefix + <AFF> queries (the queries' own block: prefix
    tokens never see them), its key/value cache kept with gradients; the image patches of the head = the view's tokens of that
    prefix (embed_prefix already scaled them as aff_pass does); pass 2 = the expert on the region token + noisy actions over
    the cache with the query positions masked out = SmolVLA's own inference path (sample_actions / denoise_step). The prefix's
    outputs do not depend on the queries or the suffix (block-causal mask), so the loss equals the two-pass one; only the
    activation memory of a second VLM pass (and of a second vision-encoder pass) is saved."""
    if noise is None:
        noise = model.sample_noise(actions.shape, actions.device)
    if time is None:
        time = model.sample_time(actions.shape[0], actions.device)
    t = time[:, None, None]
    x_t, u_t = t * noise + (1 - t) * actions, noise - actions
    prefix, pad, att = model.embed_prefix(images, img_masks, lang, lang_masks, state=state)
    B, P = prefix.shape[:2]
    q = model.aff.queries.to(prefix.dtype)[None].expand(B, -1, -1)
    pad2 = torch.cat([pad, torch.ones(B, K_TOK, dtype=torch.bool, device=pad.device)], 1)
    att2 = torch.cat([att, torch.tensor([1] + [0] * (K_TOK - 1), dtype=torch.bool, device=att.device)[None].expand(B, -1)], 1)
    (out, _), kv = model.vlm_with_expert.forward(attention_mask=m.make_att_2d_masks(pad2, att2), position_ids=torch.cumsum(pad2, 1) - 1,
                                                 past_key_values=None, inputs_embeds=[torch.cat([prefix, q], 1), None],
                                                 use_cache=True, fill_kv_cache=True)
    per = GRID * GRID + (2 if model.add_image_special_tokens else 0)
    s = view * per + (1 if model.add_image_special_tokens else 0)
    patches = prefix[:, s:s + GRID * GRID]
    logits = model.aff.logits(out[:, -K_TOK:], patches)
    model._aff_r = model.aff.pool(logits, patches)
    try:
        suf, spad, satt = model.embed_suffix(x_t, time)
    finally:
        model._aff_r = None
    L = suf.shape[1]
    seen = torch.cat([pad, torch.zeros(B, K_TOK, dtype=torch.bool, device=pad.device)], 1)       # the suffix never sees the queries
    mask = torch.cat([seen[:, None, :].expand(B, L, P + K_TOK), m.make_att_2d_masks(spad, satt)], 2)
    pos = pad.sum(-1)[:, None] + torch.cumsum(spad, 1) - 1
    (_, sout), _ = model.vlm_with_expert.forward(attention_mask=mask, position_ids=pos, past_key_values=kv, inputs_embeds=[None, suf],
                                                 use_cache=True, fill_kv_cache=False)
    v_t = model.action_out_proj(sout[:, -model.config.chunk_size:].to(torch.float32))
    return F.mse_loss(u_t, v_t, reduction='none'), logits


def view_index(policy, batch):
    key = os.environ.get('DXJX_AFF_VIEW', 'observation.images.front')
    return [k for k in policy.config.image_features if k in batch].index(key)


def masks_for(index, device, episode_index=None):
    global _MASKS, _EP_OF
    if _MASKS is None:
        z = np.load(os.environ['DXJX_AFF_MASKS'])
        x = torch.from_numpy(z['masks']).view(-1, 16, 16)
        _MASKS = x.view(-1, GRID, 16 // GRID, GRID, 16 // GRID).amax(dim=(2, 4)).reshape(-1, GRID * GRID)   # 16x16 -> 8x8 (max)
        _EP_OF = torch.from_numpy(np.repeat(np.arange(len(z['episode_length'])), z['episode_length']))
    i = index.detach().cpu().long().view(-1)
    if episode_index is not None and _STEP[0] < 5 and not torch.equal(_EP_OF[i], episode_index.detach().cpu().long().view(-1)):
        print('[aff] FATAL: frame index -> episode mismatch', flush=True)
        raise SystemExit(3)
    return _MASKS[i].to(device).float() / 255.0


_orig_init = m.VLAFlowMatching.__init__
_orig_embed_suffix = m.VLAFlowMatching.embed_suffix
_orig_sample = m.VLAFlowMatching.sample_actions
_orig_get_chunk = m.SmolVLAPolicy._get_action_chunk
_orig_lsd = nn.Module.load_state_dict


def _init(self, config, rtc_processor=None):
    _orig_init(self, config, rtc_processor)
    self._aff_r, self._aff_view = None, 0
    self.aff = AffHead(self.vlm_with_expert.config.text_config.hidden_size, self.vlm_with_expert.expert_hidden_size)


def _embed_suffix(self, noisy_actions, timestep):
    embs, pad, att = _orig_embed_suffix(self, noisy_actions, timestep)
    r = getattr(self, '_aff_r', None)
    if r is None:
        return embs, pad, att
    B = embs.shape[0]
    return (torch.cat([r.to(embs.dtype), embs], 1), torch.cat([torch.ones(B, 1, dtype=pad.dtype, device=pad.device), pad], 1),
            torch.cat([torch.ones_like(att[:, :1]), att], 1))                # region token: its own block before the actions


@torch.no_grad()
def _sample(self, images, img_masks, lang, lang_masks, state, noise=None, **kw):
    logits, self._aff_r = aff_pass(self, images, img_masks, lang, lang_masks, state, self._aff_view)
    ablate = os.environ.get('DXJX_AFF_ABLATE', '')        # inference-only ablation of the region token (2026-11-28 diagnosis)
    if ablate == 'random':                                  # TOPK random cells of the same image instead of the predicted ones
        patches = self.vlm_with_expert.embed_image(images[self._aff_view])
        patches = patches * math.sqrt(patches.shape[-1])
        self._aff_r = self.aff.pool(torch.rand_like(logits.float()), patches)
    elif ablate == 'zero':
        self._aff_r = torch.zeros_like(self._aff_r)
    elif ablate:
        raise ValueError(f'DXJX_AFF_ABLATE={ablate}?')
    try:
        return _orig_sample(self, images, img_masks, lang, lang_masks, state, noise=noise, **kw)
    finally:
        self._aff_r = None


def _get_chunk(self, batch, noise=None, **kw):
    if hasattr(self.model, 'aff'):
        self.model._aff_view = view_index(self, batch)
    return _orig_get_chunk(self, batch, noise, **kw)


def _load_state_dict(self, sd, strict=True, assign=False):
    if isinstance(self, m.SmolVLAPolicy) and hasattr(self.model, 'aff') and not any(k.startswith('model.aff.') for k in sd):
        res = _orig_lsd(self, sd, strict=False, assign=assign)
        bad = [k for k in res.missing_keys if not k.startswith('model.aff.')]
        if bad or res.unexpected_keys:
            print(f'[aff] FATAL: base keys do not match: missing {bad[:5]} unexpected {res.unexpected_keys[:5]}', flush=True)
            raise SystemExit(3)
        with torch.no_grad():
            emb = self.model.vlm_with_expert.get_vlm_model().text_model.get_input_embeddings().weight
            g = torch.Generator().manual_seed(42); std = float(emb.float().std()) * math.sqrt(emb.shape[1])
            self.model.aff.queries.copy_(torch.randn(self.model.aff.queries.shape, generator=g) * std)
        if rank0():
            print(f'[aff] base without the affordance head: {len(res.missing_keys)} tensors initialized '
                  f'({sum(p.numel() for p in self.model.aff.parameters()) / 1e6:.1f}M params, query std {std:.2f})', flush=True)
        return res
    return _orig_lsd(self, sd, strict=strict, assign=assign)


def make_forward(layout_targets):
    def forward(self, batch, noise=None, time=None, reduction='mean'):
        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        lang, lang_masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        targets, mask = layout_targets(batch, os.environ['DXJX_LAYOUT'])
        d = {}
        l_aff = 0.0
        onepass = hasattr(self.model, 'aff') and os.environ.get('DXJX_AFF_ONEPASS') == '1'
        if onepass:
            losses, logits = onepass_forward(self.model, images, img_masks, lang, lang_masks, state, view_index(self, batch), targets, noise, time)
            gt = masks_for(batch['index'], logits.device, batch.get('episode_index'))
            l_aff = F.binary_cross_entropy_with_logits(logits.float(), gt)
            with torch.no_grad():
                prec = (gt.gather(1, logits.topk(TOPK, dim=1).indices) > 0.3).float().mean().item()
            d.update(aff_bce=l_aff.item(), top_in_region=prec)
        elif hasattr(self.model, 'aff'):
            logits, r = aff_pass(self.model, images, img_masks, lang, lang_masks, state, view_index(self, batch))
            gt = masks_for(batch['index'], logits.device, batch.get('episode_index'))
            l_aff = F.binary_cross_entropy_with_logits(logits.float(), gt)
            self.model._aff_r = r
            with torch.no_grad():
                prec = (gt.gather(1, logits.topk(TOPK, dim=1).indices) > 0.3).float().mean().item()
            d.update(aff_bce=l_aff.item(), top_in_region=prec)
        if not onepass:
            try:
                losses = self.model.forward(images, img_masks, lang, lang_masks, state, targets, noise, time)
            finally:
                self.model._aff_r = None
        mask = mask.to(losses.dtype)
        l_act = (losses * mask).sum() / mask.sum().clamp_min(1)
        loss = l_act + float(os.environ.get('DXJX_AFF_WEIGHT', '1.0')) * l_aff
        _STEP[0] += 1
        if rank0() and (_STEP[0] <= 3 or _STEP[0] % 200 == 0):
            print(f"[smolvla] step {_STEP[0]} act {l_act.item():.4f} " + ' '.join(f'{k} {v:.4f}' for k, v in d.items()), flush=True)
        d.update(loss=loss.item(), act=l_act.item())
        if reduction == 'none':
            return (losses * mask).sum(dim=(1, 2)) / mask.sum(dim=(1, 2)).clamp_min(1), d
        return loss, d
    return forward


def check_alignment(dataset_root, masks_path):
    import glob
    import pandas as pd
    import pyarrow.parquet as pq
    lens = pd.concat([pq.read_table(f).to_pandas() for f in sorted(glob.glob(f'{dataset_root}/meta/episodes/*/*.parquet'))]).sort_values('episode_index')['length'].to_numpy()
    if not np.array_equal(lens, np.load(masks_path)['episode_length']):
        print('[aff] FATAL: mask file does not follow the dataset', flush=True)
        raise SystemExit(3)


def install(layout_targets, aff):
    m.SmolVLAPolicy.forward = make_forward(layout_targets)
    if aff:
        check_alignment(os.environ['DXJX_AFF_DATA'], os.environ['DXJX_AFF_MASKS'])
        install_inference()


def install_inference():
    m.VLAFlowMatching.__init__ = _init
    m.VLAFlowMatching.embed_suffix = _embed_suffix
    m.VLAFlowMatching.sample_actions = _sample
    m.SmolVLAPolicy._get_action_chunk = _get_chunk
    m.SmolVLAPolicy.load_state_dict = _load_state_dict
