# GR00T N1.7 on DexJoCo-X (baseline)

Source: the colleague's scripts shipped with the HF checkpoints `CSI-Dex/groot-n17-dexjoco-x-{single,bimanual}3task-7hand[-60k]`
(`training/`), kept unchanged in `colleague_original/`. They drive the official [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)
trainer (commit 708617f) with `nvidia/GR00T-N1.7-3B`, full fine-tune (LLM + vision + projector + DiT), embodiment tag
`NEW_EMBODIMENT` for every hand.

| file | what |
|---|---|
| `build_groot_dxjx.py` | DexJoCo-X LeRobot v3 merged set -> GR00T LeRobot v2.1 (+ `meta/modality.json`), frame-exact re-encode |
| `check_align.py` | checks the re-encoded frames against the v3 source |
| `dexjocox_{single,bimanual}_config.py` | modality configs (single: right 32-D, cameras front + wrist_right; bimanual: right 32 + left 32, + wrist_left) |
| `run_groot_dxjx.sh` | launch (`GROOT_ROOT=<dir with Isaac-GR00T/> run_groot_dxjx.sh <single\|bimanual> <dataset> <out> <steps>`) |

## Differences from the colleague's version (2026-12-02)

- **No embodiment in the prompt.** The source sets store `"Embodiment: <hand>. <instruction>"`, the DexJoCo-X authors' format, and
  the colleague's build copied it into `tasks.jsonl`. `build_groot_dxjx.py` now writes the instruction only, through
  `../lerobot_pi05/dexjoco_prompt.clean()`, the same function the SmolVLA and pi0.5 training and serving use. A hand name or
  "Embodiment" left over stops the build. `run_groot_dxjx.sh` checks the dataset's prompts again before launching.
- **Composition generalization.** `--holdout task:hand,... --contracts <DexJoCo-X>/evaluation/contracts.json` leaves those
  cells' episodes out. Tested on the single-arm set: 1050 -> 900 episodes, 21 prompts -> 3 hand-free sentences.
- **Paths.** ffmpeg comes from `FFMPEG_BIN` or `PATH`, Isaac-GR00T from `GROOT_ROOT`, the configs from this folder. No home paths.
- **Batch.** The global batch default is 128 (RSS2027 retrain spec); the colleague used 256 (`GBS` overrides).
- **Checkpoints.** Only the last checkpoint is kept (`SAVE_LIMIT`, default 1).

## Not here yet

- **Evaluation server.** A GR00T policy server for the official DexJoCo-X evaluator (`evaluation/serve80` WebSocket) is still
  missing. It must send `dexjoco_prompt.clean(...)` prompts, like `../lerobot_pi05/dexjoco_serve.py`.
- **XL-VLA action space.** It needs a 38-D-per-arm build source and modality config.
- **Untested.** No run of the full build or of `launch_finetune.py` with a `--holdout` set, whose episode indices are not
  contiguous.
