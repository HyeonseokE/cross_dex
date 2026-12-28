# cross_dex.handson: HandsOn for Wuji Hand 2 and Sharpa Wave

[HandsOn](https://github.com/TsinghuaC3I/HandsOn) (arXiv 2610.26765, MIT) releases PhysX demonstrations for Wuji Hand 1 only.
This folder holds what we add to it: scripted demonstrations of five Core tasks for two more hands, evaluation, rendering and dataset upload.
The authors' code stays in its own clone next to `cross_dex`; it is not copied here.

| task | sides | collection program |
|---|---|---|
| `t37_scrub_bottle` | both hands | `scripted/t37_aspire.py` |
| `t43_squeeze_scissors` | right | `scripted/t43_skill.py` (Wuji2), `scripted/t43_aspire.py` (Sharpa) |
| `t45_stir_pot` | both hands | `scripted/t45_paired.py`, `scripted/t45_collect.py` |
| `t47_trigger_drill_on_block` | right | `scripted/t47_aspire.py`, `scripted/t47_paired.py` |
| `t50_water_plant` | right | `scripted/t50_skill.py`, `scripted/t50_paired.py`, `scripted/t50_demos.py` |

The demonstrations come from closed-loop programs that follow the authors' Wuji1 demonstrations and read simulator state. They are not teleoperation.

## Setup

```
codes/
  handson/      git clone https://github.com/TsinghuaC3I/HandsOn.git   (tested at 4930e48)
  cross_dex/    this repository
```

1. Let the authors' code accept the two hands (names, joint order, robot models; no change of physics, success checks or time limits):
   `cd codes/handson && git apply ../cross_dex/cross_dex/handson/patches/handson_other_hands.patch`
2. Sharpa Wave meshes (47 MB, Apache-2.0, not in this repository): copy the files listed in `assets/sharpa_w02/SOURCE.json` from
   [sharpa-urdf-usd-xml](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) to `codes/handson/crosshand/assets/sharpa_w02/`.
   The patched robot models read them there.
3. Install the authors' PhysX environment, then `export PYTHONPATH=codes/cross_dex`. Shell scripts expect `$WORKSPACE/codes` and `$WORKSPACE/envs/handson/physx`.

## Evaluation

```
CROSSHAND_HAND_TYPE=wuji2 python -m cross_dex.handson.eval <options of python -m handson.evaluation>      # wuji1 | wuji2 | sharpa
```

**Use this entry, not `python -m handson.evaluation`, for `t37_scrub_bottle`.** The authors' checker decides whether the brush is held from
fingertip points written for Wuji1. On the other hands these points lie 19-25 mm outside the fingers, with a tolerance of 12 mm.
The wrapper replaces only these points with those of the evaluated hand (`eval/t37_tips_<hand>.json`); conditions, thresholds, order and time limit are the authors'.
`RESULT.json` holds `success` (this hand's points), `orig_success` (the authors' points, an approximation) and the sha256 of the points used.
Wuji1 and the other four tasks are judged exactly as by the authors.

**For Wuji Hand 2 and Sharpa Wave use this entry for every task.** The authors' evaluator draws the robot for Wuji1: on other hands some tasks get Wuji1 surfaces (`t43`),
the others an arm without its surfaces, and coloured site markers stay visible. The entry draws the robot as in our demonstration videos (`eval/look.py`): the hand's own model, the authors'
arm surfaces, no markers. The wrist pictures hide the wrist hardware of both arms, as in all demonstration videos (the authors' evaluator hides only the camera's own side). Pictures only; physics, success checks and time limits do not change, and Wuji1 is drawn as by the authors.

Instructions: by default the authors' draw (20 % the canonical sentence, 80 % one of 32 paraphrases). `CROSSHAND_PROMPT=canonical` always gives the canonical sentence, for policies trained on it alone.

## Folders

| folder | content |
|---|---|
| `eval/` | evaluation entry, judge of t37, robot surfaces of the other hands (`look.py`), checks of the judge |
| `skills/`, `skills/paired/` | shared skills: kinematics, contact IK, collision, following an author demonstration, checks of hand shape (`natural.py`) and camera clearance (`camera_room.py`) |
| `scripted/` | collection programs, selection and conversion per task |
| `retarget_skill/` | Wuji1 to other hand references, environment helpers |
| `render/` | videos from recorded states, without physics |
| `hf/` | LeRobot v3.0 conversion, checks and upload |
| `newton_steel/`, `replay_*.py` | replays of the authors' recordings |
| `patches/` | changes to the authors' code |

`scripted/` keeps the programs as they were used while the data was collected, probes included. Settings of each demonstration are in the dataset
(`raw/source_manifest.jsonl`), known differences from the authors' demonstrations in `raw/known_differences.json`.
