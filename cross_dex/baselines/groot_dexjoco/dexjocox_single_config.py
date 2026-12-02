"""GR00T N1.7 modality config: DexJoCo-X one hand (pi0.5 single_right32 representation: native[0:32], pre-normalized).
Same as the pi0.5 DexJoCo-X runs: absolute actions, 20 fps, cameras front + wrist_right, task sentence prompt
without the hand (build_groot_dxjx.py removes "Embodiment: <hand>. ", 2026-12-02). ACTION_HORIZON env var (default 25 = pi0.5 chunk) sets the predicted chunk length."""
import os

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

H = int(os.environ.get("ACTION_HORIZON", "25"))
KEYS = ["right"]
ABS = ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)

config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["front", "wrist_right"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=KEYS),
    "action": ModalityConfig(delta_indices=list(range(H)), modality_keys=KEYS, action_configs=[ABS] * len(KEYS)),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}
register_modality_config(config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
