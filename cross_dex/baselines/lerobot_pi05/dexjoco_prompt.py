"""Hand-free prompts for DexJoCo-X (2026-11-30, user: "embodiment에 대한 내용이 자연어로 전달되지 않도록").
2026-12-02 user: "학습 및 평가시에 임바디먼트 정보가 제공되면 안됌" -> no longer optional: the prefix is always removed and every prompt
that reaches a policy is checked (check()); a hand name or "Embodiment" left in it stops the run.

DexJoCo-X prompts are "Embodiment: <hand>. <instruction>": the authors' released LeRobot sets store them that way
(training_v1/prepared/lerobot_final_v3/*/meta/tasks.parquet, in the release's SHA256SUMS; the raw bundle contract.json has the
instruction only) and the official server adds it again (examples/pi05/serve.py). DexVerse prompts carry no hand (task sentence
only, as XL-VLA). The prefix is removed where the text is read, so the datasets and task_index (the per-(task, hand) loss mask,
never a policy input) stay as released:
  training  install_training() (train_dexjoco_pi05.py imports it, so also the affordance / SmolVLA / hxt entries)
  serving   dexjoco_serve.py (and dexjoco_serve_smolvla.py, which reuses it) strips and checks its prompts at start-up and per request
Difference from the DexJoCo-X recipe: the benchmark's own pi0.5 / GR00T baselines put the hand name in the prompt."""
import re

_PRE = re.compile(r'^\s*Embodiment:\s*[^.]*\.\s*')
# DexJoCo-X hands (evaluation/contracts.json) + the prefix word; matched as words, any case
_LEAK = re.compile(r'\b(embodiment|allegro|inspire|leap|linkerhand\w*|sharpa\w*|wuji|xhand|shadow)\b', re.I)


def strip(s: str) -> str:
    return _PRE.sub('', s)


def check(s: str, where: str) -> str:
    """the prompt a policy will see: raises if any hand name / 'Embodiment' is still in it"""
    m = _LEAK.search(s)
    if m:
        raise RuntimeError(f'[dexjoco-prompt] embodiment information in the {where} prompt ({m.group(0)!r}): {s!r}')
    return s


def clean(s: str, where: str) -> str:
    return check(strip(s), where)


def install_training():
    """wraps LeRobotDataset.__getitem__: item['task'] without the embodiment prefix, checked for every sample"""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    if getattr(LeRobotDataset.__getitem__, '_noemb', False):
        return
    orig = LeRobotDataset.__getitem__

    shown = []

    def getitem(self, idx):
        item = orig(self, idx)
        if isinstance(item.get('task'), str):
            t = clean(item['task'], 'training')
            if not shown:
                shown.append(1)
                print(f'[dexjoco-prompt] training prompt {item["task"]!r} -> {t!r}', flush=True)
            item['task'] = t
        return item
    getitem._noemb = True
    LeRobotDataset.__getitem__ = getitem
