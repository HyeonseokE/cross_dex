"""LeRobot 0.4.4 pi0.5 base dir for DexJoCo-X from lerobot/pi05_base (2026-11-27), as the joint-space baseline's
training/make_base.py (HF CSI-Dex/pi05-dexjoco-x-*3task-7hand) but for any per-arm width W:

* config: max_action_dim = W (token width), max_state_dim = S (W single, 2W bimanual), state/action feature shapes,
  tokenizer_max_length, normalization IDENTITY (labels are pre-normalized), device cuda.
* model: W = 32 -> hard link of the original weights (= the baseline). W > 32 -> action_in_proj gets zero columns for
  the extra inputs, action_out_proj rows / bias for the extra outputs are copied from the first W-32 rows (the baseline's
  code path for a wider head), everything else unchanged.
* processors written for LeRobot 0.4.4; tokenizer = the HF PaliGemma tokenizer dir shipped with the baseline checkpoint
  (paligemma_tokenizer_hf/, the hub repo is gated).

  python make_base_dexjoco_pi05.py --src <lerobot/pi05_base dir> --dst <dir> --width 38 --state-dim 38 \
         --tokenizer-max-length 256 --tokenizer-dir <ckpt>/paligemma_tokenizer_hf
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

p = argparse.ArgumentParser()
p.add_argument('--src', required=True)
p.add_argument('--dst', required=True)
p.add_argument('--width', type=int, required=True, help='token width W (= max_action_dim)')
p.add_argument('--state-dim', type=int, required=True)
p.add_argument('--action-dim', type=int, default=None, help='dataset action dim (default: state dim)')
p.add_argument('--tokenizer-max-length', type=int, required=True)
p.add_argument('--tokenizer-dir', required=True)
a = p.parse_args()
src, dst = Path(a.src), Path(a.dst)
dst.mkdir(parents=True, exist_ok=True)
tok = dst / 'paligemma_tokenizer_hf'
if not tok.exists():
    shutil.copytree(a.tokenizer_dir, tok)

cfg = json.loads((src / 'config.json').read_text())
cfg.update(max_action_dim=a.width, max_state_dim=a.state_dim, tokenizer_max_length=a.tokenizer_max_length,
           device='cuda', normalization_mapping={'VISUAL': 'IDENTITY', 'STATE': 'IDENTITY', 'ACTION': 'IDENTITY'})
cfg['input_features']['observation.state']['shape'] = [a.state_dim]
cfg['output_features']['action']['shape'] = [a.action_dim or a.state_dim]
(dst / 'config.json').write_text(json.dumps(cfg, indent=4))

if a.width == 32:
    if not (dst / 'model.safetensors').exists():
        os.link(src / 'model.safetensors', dst / 'model.safetensors')
else:
    w = load_file(str(src / 'model.safetensors'))
    key = lambda s: next(k for k in w if k.endswith(s))
    k = a.width - 32
    ki, ko, kb = key('action_in_proj.weight'), key('action_out_proj.weight'), key('action_out_proj.bias')
    wi = w[ki]                                            # [1024, 32]
    w[ki] = torch.cat([wi, torch.zeros(wi.shape[0], k, dtype=wi.dtype)], 1)
    wo, bo = w[ko], w[kb]                                 # [32, 1024], [32]
    w[ko] = torch.cat([wo, wo[:k]], 0)
    w[kb] = torch.cat([bo, bo[:k]], 0)
    save_file(w, str(dst / 'model.safetensors'), metadata={'format': 'pt'})
    print('expanded', ki, tuple(w[ki].shape), ko, tuple(w[ko].shape))

norm = {'VISUAL': 'IDENTITY', 'STATE': 'IDENTITY', 'ACTION': 'IDENTITY'}
pre = {'name': 'policy_preprocessor', 'steps': [
    {'registry_name': 'rename_observations_processor', 'config': {'rename_map': {}}},
    {'registry_name': 'to_batch_processor', 'config': {}},
    {'registry_name': 'normalizer_processor', 'config': {'eps': 1e-08, 'features': {}, 'norm_map': norm}},
    {'registry_name': 'pi05_prepare_state_tokenizer_processor_step', 'config': {'max_state_dim': a.state_dim}},
    {'registry_name': 'tokenizer_processor', 'config': {
        'max_length': a.tokenizer_max_length, 'task_key': 'task', 'padding_side': 'right',
        'padding': 'max_length', 'truncation': True, 'tokenizer_name': str(tok.resolve())}},
    {'registry_name': 'device_processor', 'config': {'device': 'cuda', 'float_dtype': None}},
]}
post = {'name': 'policy_postprocessor', 'steps': [
    {'registry_name': 'unnormalizer_processor', 'config': {'eps': 1e-08, 'features': {}, 'norm_map': norm}},
    {'registry_name': 'device_processor', 'config': {'device': 'cpu', 'float_dtype': None}},
]}
(dst / 'policy_preprocessor.json').write_text(json.dumps(pre, indent=2))
(dst / 'policy_postprocessor.json').write_text(json.dumps(post, indent=2))
print('BASE_DONE', dst)
