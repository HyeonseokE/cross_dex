#!/usr/bin/env python
"""ours: serve a SmolVLA checkpoint of the affordance study (train_smolvla_aff.sh) to the official DexJoCo-X evaluator (2026-11-28).

Reuses baselines/lerobot_pi05/dexjoco_serve.py unchanged (state / images / noise / XL-VLA latent decoding / batching / WebSocket) and
only swaps the policy class: PI05Policy -> SmolVLAPolicy. A checkpoint with the affordance head (model.aff.* tensors) gets the
inference patch of smolvla_aff.py (pass 1 -> region token in front of the action tokens); a checkpoint without it runs stock SmolVLA.
Same arguments as dexjoco_serve.py; --tokenizer defaults to the checkpoint's vlm_model_name (SmolVLM2, from HF_HOME).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '../../baselines/lerobot_pi05')))


def ckpt_arg():
    return sys.argv[sys.argv.index('--ckpt') + 1]


def main():
    import lerobot.policies.pi05.modeling_pi05 as pi05
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors import safe_open
    import smolvla_aff

    ck = ckpt_arg()
    with safe_open(os.path.join(ck, 'model.safetensors'), 'pt') as f:
        aff = any(k.startswith('model.aff.') for k in f.keys())
    if aff:
        smolvla_aff.install_inference()
    SmolVLAConfig.num_inference_steps = property(lambda s: s.num_steps)   # dexjoco_serve prints the pi0.5 name
    pi05.PI05Policy = SmolVLAPolicy                                         # dexjoco_serve imports it at policy construction
    if '--tokenizer' not in sys.argv:
        sys.argv += ['--tokenizer', json.load(open(os.path.join(ck, 'config.json')))['vlm_model_name']]
    print(f'[smolvla-serve] {ck}: affordance head {aff}, region token ablation {os.environ.get("DXJX_AFF_ABLATE") or "none"}', flush=True)
    import dexjoco_serve
    # the official adapter names cameras the pi0.5 way (base_0_rgb, ...); the SmolVLA checkpoints keep the dataset names
    ren = {'base_0_rgb': 'front', 'right_wrist_0_rgb': 'wrist_right', 'left_wrist_0_rgb': 'wrist_left'}
    orig_init = dexjoco_serve.LerobotDexjocoPolicy.__init__


    def init(self, a):
        orig_init(self, a)
        f, seen = self.images, []

        def images(obs):
            rgb, mask = f(obs)
            if not seen:
                seen.append(1)
                print(f'[smolvla-serve] cameras {[(ren.get(k, k), v.shape, mask[k]) for k, v in rgb.items()]}', flush=True)
            return {ren.get(k, k): v for k, v in rgb.items()}, {ren.get(k, k): v for k, v in mask.items()}
        self.images = images
    dexjoco_serve.LerobotDexjocoPolicy.__init__ = init
    dexjoco_serve.main()


if __name__ == '__main__':
    main()
