"""Training entry: SmolVLA on DexJoCo-X (single_right38, the recipe's masked loss) +/- the Afford-VLA style affordance (smolvla_aff.py)."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / 'baselines' / 'lerobot_pi05'))
import train_dexjoco_pi05 as base  # noqa: E402  (layout_targets / valid mask; its pi0.5 patches do not touch SmolVLA)
import smolvla_aff  # noqa: E402

smolvla_aff.install(base.layout_targets, os.environ.get('DXJX_AFF') == '1')
if os.environ.get('DXJX_FASTLOAD'):   # video frames pre-decoded into RAM (fastload.py)
    import fastload  # noqa: E402
    fastload.install(os.environ['DXJX_AFF_DATA'], os.environ['DXJX_FASTLOAD'])
if int(os.environ.get('LOCAL_RANK', 0)) == 0:
    print(f"[smolvla] DXJX_AFF={os.environ.get('DXJX_AFF', '0')} masks={os.environ.get('DXJX_AFF_MASKS')} "
          f"noemb={os.environ.get('DXJX_NOEMB', '1')}", flush=True)


def keep_last_checkpoint_only(lt):
    """2026-11-30 user: keep only the last checkpoint (weights + optimizer state); evaluation and resume read checkpoints/last.
    After each save (main process only) the older step folders are removed. DXJX_KEEP_ALL_CKPT=1 keeps them."""
    import shutil
    orig = lt.update_last_checkpoint

    def update_last(checkpoint_dir):
        r = orig(checkpoint_dir)
        for d in checkpoint_dir.parent.iterdir():
            if d.name.isdigit() and d.is_dir() and not d.is_symlink() and d.name != checkpoint_dir.name:
                shutil.rmtree(d)
                print(f"[smolvla] removed older checkpoint {d.name} (kept {checkpoint_dir.name})", flush=True)
        return r
    lt.update_last_checkpoint = update_last


if __name__ == '__main__':
    import lerobot.scripts.lerobot_train as lt
    if os.environ.get('DXJX_KEEP_ALL_CKPT') != '1':
        keep_last_checkpoint_only(lt)
    lt.main()
