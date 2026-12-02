"""Fused attention (torch SDPA) for LeRobot 0.4.4 PI05Policy, same math as the stock eager attention.

LeRobot's pi0.5 forces `_attn_implementation = "eager"` and its training layer (`modeling_pi05.compute_layer_complete`) calls
`transformers...modeling_gemma.eager_attention_forward`: QK^T + additive mask -> float32 softmax -> @V, with the full
(batch, heads, L, L) score matrix in memory. `enable()` replaces that module function with
`torch.nn.functional.scaled_dot_product_attention` on the same inputs:
  * the same additive float mask (0 / -2.38e38), cast to the query dtype; NOT a boolean mask: pi0.5 has query rows whose
    keys are all masked (padded language tokens), where a boolean mask makes SDPA return NaN and the NaN then reaches
    the next layer through those positions' keys/values. With the finite additive mask such rows give a uniform average,
    exactly like eager.
  * grouped KV heads expanded as in eager (repeat_kv), the module's own scaling, dropout only in training (pi0.5: 0).
Returns (attn_output [B, L, H, D], None) like eager (no attention weights).
Opt-in (stock behaviour unchanged): call enable() before training, e.g. DXJX_ATTN=sdpa in train_dexjoco_pi05.py.
Check against eager on your inputs: check_pi05_sdpa.py.
"""
import torch
import torch.nn.functional as F

_ORIG = None


def sdpa_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    from transformers.models.gemma.modeling_gemma import repeat_kv
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    mask = None
    if attention_mask is not None:
        mask = attention_mask[:, :, :, : key.shape[-2]].to(query.dtype)
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, scale=scaling,
                                         dropout_p=dropout if module.training else 0.0)
    return out.transpose(1, 2).contiguous(), None


def enable():
    global _ORIG
    from transformers.models.gemma import modeling_gemma
    if _ORIG is None:
        _ORIG = modeling_gemma.eager_attention_forward
    modeling_gemma.eager_attention_forward = sdpa_attention_forward


def disable():
    from transformers.models.gemma import modeling_gemma
    if _ORIG is not None:
        modeling_gemma.eager_attention_forward = _ORIG
