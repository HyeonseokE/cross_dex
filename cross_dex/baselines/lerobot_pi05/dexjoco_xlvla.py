"""XL-VLA finger latent for the DexJoCo-X LeRobot pi0.5 baseline (2026-11-27).

Same policy recipe as the joint-space baseline (HF CSI-Dex/pi05-dexjoco-x-*3task-7hand, layouts single_right32 /
ego_interleave32), only the finger representation differs: per arm the native200 slots

    [b : b+6]      arm (TCP position + rotation vector), DexJoCo-X pre-normalized labels, unchanged
    [b+6 : b+6+n]  finger joints (state: qpos of the hand joints, action: actuator targets), pre-normalized labels

become a 38-D arm vector  [arm 6 (same labels) | XL-VLA latent 32 (quantile-normalized, see LatentStats)].
b = 0 (right), 40 (left). Layouts: single_right38 (state 38, 25 tokens of 38) and ego_interleave38 (state 76 = right ++
left, 50 tokens of 38: even = left, odd = right), i.e. the joint layouts with 38 instead of 32 per arm.

XL-VLA space: HF Dexverse-CSI/shared-action-spaces dexjoco/xlvla/{right,left}-7hand (model.pt = checkpoint 30000,
hands.json). Model input = finger joint angles in hands.json dof_joints order, normalized to [-1, 1] by its URDF limits.
Joints are matched BY NAME: action = actuator targets, actuator k drives joint dexjoco_actuator_joints.json[hand/side][k]
(read from MuJoCo actuator_trnid); state = qpos, joint order of contracts.json joint_names. dof_joints follows the qpos
order, which differs from the actuator order for LEAP (both sides) and the left Allegro (2026-11-27 check), so the
targets are permuted, never fed "as is". Passive joints (e.g. Inspire intermediate links) are not model inputs.

Encoder: posterior mean (deterministic). Decoder output (tanh, [-1, 1]) -> URDF limits -> actuator targets.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

HAND_KEY = {"allegro": "allegro", "inspire": "inspire", "leap": "leap", "linkerhand_l20": "linkerhand",
            "sharpa_wave": "sharpa", "wuji": "wuji", "xhand": "xhand"}
SIDES = ("right", "left")
BASE = {"right": 0, "left": 40}
LATENT = 32
ARM = 6
PER_ARM = ARM + LATENT          # 38


def _mlp(sd, prefix, n_hidden):
    """state-dict MLP of HandLatent.model.HandAutoencoder._make_mlp: (Linear, LayerNorm, ReLU) x n_hidden [+ Linear + Tanh]"""
    def linear(i):
        w = sd[f"{prefix}.{i}.weight"]
        lin = torch.nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data, lin.bias.data = w.float(), sd[f"{prefix}.{i}.bias"].float()
        return lin

    layers, i = [], 0
    for _ in range(n_hidden):
        lin = linear(i)
        ln = torch.nn.LayerNorm(lin.out_features)
        ln.weight.data, ln.bias.data = sd[f"{prefix}.{i + 1}.weight"].float(), sd[f"{prefix}.{i + 1}.bias"].float()
        layers += [lin, ln, torch.nn.ReLU()]
        i += 3
    if f"{prefix}.{i}.weight" in sd:           # decoder: output Linear + Tanh
        layers += [linear(i), torch.nn.Tanh()]
    n_params = sum(1 for k in sd if k.startswith(prefix + "."))
    if n_params != sum(1 for _ in torch.nn.Sequential(*layers).state_dict()):
        raise ValueError(f"{prefix}: unexpected layers in the checkpoint")
    return torch.nn.Sequential(*layers).eval()


class Space:
    """One side's XL-VLA hand latent (7 hands)."""

    def __init__(self, space_dir: str | Path, side: str):
        d = Path(space_dir)
        payload = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
        meta = json.loads((d / "hands.json").read_text())
        if meta["side"] != side:
            raise ValueError(f"{d}: hands.json side {meta['side']} != {side}")
        n_hidden = len(payload["config"]["hand_hidden_dims"])
        sd = payload["autoencoders"]
        self.side, self.hands = side, {}
        for hand, key in HAND_KEY.items():
            name = f"dj_{key}" + ("_left" if side == "left" else "")
            h = meta["hands"][name]
            enc = _mlp(sd, f"{name}.hand_encoder_backbone", n_hidden)
            w = sd[f"{name}.hand_mean_head.weight"]
            mean = torch.nn.Linear(w.shape[1], w.shape[0])
            mean.weight.data, mean.bias.data = w.float(), sd[f"{name}.hand_mean_head.bias"].float()
            dec = _mlp(sd, f"{name}.hand_decoder", n_hidden)
            self.hands[hand] = dict(joints=h["dof_joints"], lo=np.asarray(h["lower"], np.float64),
                                    hi=np.asarray(h["upper"], np.float64), enc=enc, mean=mean.eval(), dec=dec)
        self.source = str(d)

    @torch.no_grad()
    def encode(self, hand: str, q: np.ndarray) -> np.ndarray:
        """joint angles [N, n] (actuator order) -> latent [N, 32] (posterior mean). Inputs clipped to the URDF limits."""
        h = self.hands[hand]
        x = np.clip(2 * (np.asarray(q, np.float64) - h["lo"]) / (h["hi"] - h["lo"]) - 1, -1, 1)
        t = torch.as_tensor(x, dtype=torch.float32)
        return h["mean"](h["enc"](t)).numpy().astype(np.float32)

    @torch.no_grad()
    def decode(self, hand: str, z: np.ndarray) -> np.ndarray:
        """latent [N, 32] -> joint angles [N, n] (actuator order, inside the URDF limits)"""
        h = self.hands[hand]
        x = h["dec"](torch.as_tensor(np.asarray(z, np.float32))).numpy().astype(np.float64)
        return (x + 1) * 0.5 * (h["hi"] - h["lo"]) + h["lo"]


def _strip(names, side):
    pre = f"benchhand_{side}_native_"
    return [n[len(pre):] if n.startswith(pre) else n for n in names]


class LatentStats:
    """per-side quantile affine of the latent (q01 -> -1, q99 -> 1, no clipping), from the training actions of all
    hands / tasks of the training group (written by dexjoco_xlvla_data.py, stored with the dataset and the checkpoint)."""

    def __init__(self, stats: dict):
        self.q = {s: (np.asarray(v["q01"], np.float64), np.asarray(v["q99"], np.float64)) for s, v in stats.items()}

    def norm(self, side, z):
        lo, hi = self.q[side]
        return (2 * (np.asarray(z, np.float64) - lo) / (hi - lo) - 1).astype(np.float32)

    def denorm(self, side, zn):
        lo, hi = self.q[side]
        return (np.asarray(zn, np.float64) + 1) * 0.5 * (hi - lo) + lo


class XLVLAFingers:
    """native finger coordinates <-> XL-VLA latent for every task / hand / side (contracts + actuator joint table)."""

    def __init__(self, spaces: dict, contracts: dict, act_joints: dict, stats: "LatentStats | None"):
        self.spaces, self.contracts, self.act_joints, self.stats = spaces, contracts, act_joints, stats
        self._perm = {}

    def sides(self, task, hand):
        return [s for s in SIDES if self.contracts[f"{task}/{hand}"]["actuator_names"].get(s)]

    def perm(self, task, hand, side):
        """(state index per model joint, actuator index per model joint, model index per actuator, n_state, n_act)"""
        key = (task, hand, side)
        if key not in self._perm:
            dof = self.spaces[side].hands[hand]["joints"]
            act = self.act_joints[f"{hand}/{side}"]
            st = _strip(self.contracts[f"{task}/{hand}"]["joint_names"][side], side)
            if len(act) != len(self.contracts[f"{task}/{hand}"]["actuator_names"][side]) or sorted(act) != sorted(dof):
                raise ValueError(f"{task}/{hand}/{side}: actuator joints {act} do not match the model joints {dof}")
            self._perm[key] = ([st.index(j) for j in dof], [act.index(j) for j in dof], [dof.index(j) for j in act],
                               len(st), len(act))
        return self._perm[key]

    def latent_from_raw(self, task, hand, side, raw, kind):
        """raw native values [N, >=80] (denormalized) -> latent [N, 32]. kind: state (hand qpos) | action (targets)"""
        b = BASE[side]
        s_idx, a_idx, _, n_s, n_a = self.perm(task, hand, side)
        if kind == "state":
            q = raw[:, b + ARM: b + ARM + n_s][:, s_idx]
        else:
            q = raw[:, b + ARM: b + ARM + n_a][:, a_idx]
        return self.spaces[side].encode(hand, q)

    def targets_from_latent(self, task, hand, side, z):
        """latent [N, 32] (not normalized) -> actuator targets [N, n_act] in actuator order"""
        _, _, m_idx, _, _ = self.perm(task, hand, side)
        return self.spaces[side].decode(hand, z)[:, m_idx]

    def raw_fingers(self, task, hand, side, zn):
        """normalized latent [N, 32] -> actuator targets [N, n_act]"""
        return self.targets_from_latent(task, hand, side, self.stats.denorm(side, zn))


ACT_JOINTS = Path(__file__).resolve().parent / "dexjoco_actuator_joints.json"


def load(space_root: str, contracts_path: str, stats_path: "str | None", act_joints: str = str(ACT_JOINTS)) -> XLVLAFingers:
    """space_root/<side>-7hand/{model.pt,hands.json}; stats_path = latent_stats.json of the training dataset"""
    spaces = {s: Space(os.path.join(space_root, f"{s}-7hand"), s) for s in SIDES}
    contracts = json.loads(Path(contracts_path).read_text())
    stats = LatentStats(json.loads(Path(stats_path).read_text())["latent"]) if stats_path else None
    return XLVLAFingers(spaces, contracts, json.loads(Path(act_joints).read_text()), stats)


class TokenLayout:
    """Serving-side token layout for the 38-D XL-VLA arms (single_right38 / ego_interleave38), the counterpart of the
    official examples.pi05.adapter.Native32 for the native layouts. `native` = the frozen Native200PolicyAdapter."""

    def __init__(self, mode: str, horizon: int, fingers: XLVLAFingers, native):
        kind, width = mode.rstrip("0123456789"), int(mode[len(mode.rstrip("0123456789")):])
        if kind not in ("single_right", "ego_interleave") or width != PER_ARM:
            raise ValueError(f"XL-VLA layouts are single_right{PER_ARM} / ego_interleave{PER_ARM}, not {mode}")
        if fingers.stats is None:
            raise ValueError("latent statistics are required")
        self.mode, self.horizon, self.width = mode, horizon, width
        self.bimanual = kind == "ego_interleave"
        self.token_horizon = 2 * horizon if self.bimanual else horizon
        self.sides = ["right", "left"] if self.bimanual else ["right"]
        self.state_dim = width * len(self.sides)
        self.fingers, self.native = fingers, native

    def state(self, observation):
        task, hand = observation["task"], observation["hand"]
        full, _ = self.native.state(observation)                      # normalized native200 (the baseline's state)
        raw = np.asarray(observation["state"], np.float64)[None]
        smask = np.asarray(observation["state_mask"], bool)
        present = self.fingers.sides(task, hand)
        parts = []
        for side in self.sides:
            v = np.zeros(self.width, np.float32)
            if side in present:
                b = BASE[side]
                v[:ARM] = np.where(smask[b:b + ARM], full[b:b + ARM], 0)
                v[ARM:] = self.fingers.stats.norm(side, self.fingers.latent_from_raw(task, hand, side, raw, "state"))[0]
            parts.append(v)
        return np.concatenate(parts)

    def noise(self, value):
        value = np.asarray(value, np.float32)
        if value.shape != (self.horizon, 80):
            raise ValueError("Wrong physical flow noise shape")
        if not self.bimanual:
            return value[:, :self.width].copy()
        tokens = np.empty((self.token_horizon, self.width), np.float32)
        tokens[0::2], tokens[1::2] = value[:, 40:40 + self.width], value[:, :self.width]
        return tokens

    def actions(self, tokens, observation):
        """model tokens -> [horizon, 80] physical commands (float64): arm labels through the frozen DexJoCo-X decoder,
        fingers through the XL-VLA decoder"""
        tokens = np.asarray(tokens, np.float32)
        if tokens.shape != (self.token_horizon, self.width) or not np.isfinite(tokens).all():
            raise ValueError("Wrong model action token shape")
        task, hand = observation["task"], observation["hand"]
        vec = {"right": tokens} if not self.bimanual else {"left": tokens[0::2], "right": tokens[1::2]}
        labels = np.zeros((self.horizon, 200), np.float32)
        present = self.fingers.sides(task, hand)
        for side in present:
            labels[:, BASE[side]:BASE[side] + ARM] = vec[side][:, :ARM]
        phys = np.array(self.native.actions(labels, observation), np.float64)
        for side in present:
            q = self.fingers.raw_fingers(task, hand, side, vec[side][:, ARM:])
            b = BASE[side]
            phys[:, b + ARM:b + ARM + q.shape[1]] = q
        return phys
