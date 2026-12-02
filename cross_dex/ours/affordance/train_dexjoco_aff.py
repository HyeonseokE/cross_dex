"""Training entry: DexJoCo-X pi0.5 recipe (baselines/lerobot_pi05/train_dexjoco_pi05.py, imported unchanged) + ours: Afford-VLA style
affordance (pi05_aff.py, only with DXJX_AFF=1). usage: accelerate launch ... train_dexjoco_aff.py <lerobot-train args>"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / 'baselines' / 'lerobot_pi05'))
import train_dexjoco_pi05 as base  # noqa: E402  (applies the recipe's patches: token layout, masked loss, frozen language model)
import pi05_aff  # noqa: E402

pi05_aff.install(base)
if int(os.environ.get('LOCAL_RANK', 0)) == 0:
    print(f"[aff] DXJX_AFF={os.environ.get('DXJX_AFF', '0')} masks={os.environ.get('DXJX_AFF_MASKS')}", flush=True)

if __name__ == '__main__':
    from lerobot.scripts.lerobot_train import main
    main()
