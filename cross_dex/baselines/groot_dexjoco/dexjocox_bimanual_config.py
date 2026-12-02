"""GR00T N1.7 modality config: DexJoCo-X two hands, 64-D [right native 0:32 | left native 40:72] (same vectors as the
pi0.5 bimanual run, which fed them as ego_interleave32 tokens; GR00T takes the 64-D vector directly, max 132).
Absolute actions, 20 fps, cameras front + wrist_right + wrist_left, task sentence prompt without the hand
(build_groot_dxjx.py removes "Embodiment: <hand>. ", 2026-12-02).
ACTION_HORIZON env var (default 25 = pi0.5 physical chunk) sets the predicted chunk length."""
import os

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

H = int(os.environ.get("ACTION_HORIZON", "25"))
KEYS = ["right", "left"]
ABS = ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)

config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["front", "wrist_right", "wrist_left"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=KEYS),
    "action": ModalityConfig(delta_indices=list(range(H)), modality_keys=KEYS, action_configs=[ABS] * len(KEYS)),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}
register_modality_config(config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
