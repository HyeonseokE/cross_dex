"""SmolVLA base dir for the DexJoCo-X single-arm XL-VLA set (RSS2027 affordance-guided, 2026-11-27).

lerobot/smolvla_base (SmolVLM2-500M, 16 VLM layers, action expert; flow matching) adapted like the pi0.5 base
(baselines/lerobot_pi05/make_base_dexjoco_pi05.py): features = front + wrist_right 256 px images, state / action 38-D
(single_right38: arm 6 + XL-VLA latent 32), chunk 25 (the DexJoCo-X recipe), normalization IDENTITY (labels are pre-normalized).
Weights: state_proj / action_in_proj get zero columns for inputs 33..38, action_out_proj rows / bias 33..38 are copies of rows
1..6 (as the pi0.5 base). Processors written for LeRobot 0.4.4 (same steps as lerobot's make_smolvla_pre_post_processors).
Downloads lerobot/smolvla_base and HuggingFaceTB/SmolVLM2-500M-Video-Instruct (public) into HF_HOME.

  HF_HOME=<ws>/.cache/huggingface python make_base_smolvla_dexjoco.py --dst <dir> [--dim 38 --chunk 25]
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

p = argparse.ArgumentParser()
p.add_argument('--dst', required=True); p.add_argument('--dim', type=int, default=38); p.add_argument('--chunk', type=int, default=25)
a = p.parse_args(); dst = Path(a.dst); dst.mkdir(parents=True, exist_ok=True)
src = Path(snapshot_download('lerobot/smolvla_base'))
cfg = json.loads((src / 'config.json').read_text())
snapshot_download(cfg.get('vlm_model_name', 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct'))
img = {'type': 'VISUAL', 'shape': [3, 256, 256]}
cfg.update(max_state_dim=a.dim, max_action_dim=a.dim, chunk_size=a.chunk, n_action_steps=a.chunk, device='cuda',
           normalization_mapping={'VISUAL': 'IDENTITY', 'STATE': 'IDENTITY', 'ACTION': 'IDENTITY'},
           input_features={'observation.images.front': img, 'observation.images.wrist_right': img,
                           'observation.state': {'type': 'STATE', 'shape': [a.dim]}},
           output_features={'action': {'type': 'ACTION', 'shape': [a.dim]}})
(dst / 'config.json').write_text(json.dumps(cfg, indent=4))
w = load_file(str(src / 'model.safetensors')); key = lambda s: next(k for k in w if k.endswith(s))
for name in ('state_proj.weight', 'action_in_proj.weight'):
    k = key(name); x = w[k]; n = a.dim - x.shape[1]; w[k] = torch.cat([x, torch.zeros(x.shape[0], n, dtype=x.dtype)], 1); print(k, tuple(w[k].shape))
for name in ('action_out_proj.weight', 'action_out_proj.bias'):
    k = key(name); x = w[k]; n = a.dim - x.shape[0]; w[k] = torch.cat([x, x[:n]], 0); print(k, tuple(w[k].shape))
save_file(w, str(dst / 'model.safetensors'), metadata={'format': 'pt'})
norm = cfg['normalization_mapping']
pre = {'name': 'policy_preprocessor', 'steps': [
    {'registry_name': 'rename_observations_processor', 'config': {'rename_map': {}}},
    {'registry_name': 'to_batch_processor', 'config': {}},
    {'registry_name': 'smolvla_new_line_processor', 'config': {}},
    {'registry_name': 'tokenizer_processor', 'config': {'max_length': cfg.get('tokenizer_max_length', 48), 'task_key': 'task',
     'padding_side': 'right', 'padding': cfg.get('pad_language_to', 'longest'), 'truncation': True, 'tokenizer_name': cfg['vlm_model_name']}},
    {'registry_name': 'device_processor', 'config': {'device': 'cuda', 'float_dtype': None}},
    {'registry_name': 'normalizer_processor', 'config': {'eps': 1e-08, 'features': {}, 'norm_map': norm}},
]}
post = {'name': 'policy_postprocessor', 'steps': [
    {'registry_name': 'unnormalizer_processor', 'config': {'eps': 1e-08, 'features': {}, 'norm_map': norm}},
    {'registry_name': 'device_processor', 'config': {'device': 'cpu', 'float_dtype': None}},
]}
(dst / 'policy_preprocessor.json').write_text(json.dumps(pre, indent=2)); (dst / 'policy_postprocessor.json').write_text(json.dumps(post, indent=2))
print('BASE_DONE', dst, {k: cfg[k] for k in ('vlm_model_name', 'num_vlm_layers', 'train_expert_only', 'freeze_vision_encoder', 'load_vlm_weights', 'attention_mode', 'tokenizer_max_length')})
