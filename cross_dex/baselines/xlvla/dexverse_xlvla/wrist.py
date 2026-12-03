"""Hand-common wrist representation: world pose of the hand's CANONICAL frame (dexverse_xlvla.hands).

XLVLA_WRIST_CONVENTION=v1 (2026-12-02): the DexVerse common wrist convention instead (wrist_v1.json; DexVerse
docs/wrist_convention.md): frame W = arm mounting face, x fingertips, z palm side, the vector is [W world position - home
position, 6D of home rotation^-1 * W rotation], i.e. the dataset columns *.wrist_v1_rot6d. Use it for every new run.

Two spaces per hand, both in the action-term joint order (= LeRobot ``observation.state`` / ``action`` names):
  joints  q: the six virtual wrist joint positions (``observation.state[:6]``),
  actions a: the env's absolute joint-position action terms, q = offset + scale * a (``action[:6]``; DexVerse uses the
             joint default as offset and its own joint order per hand, e.g. Shadow rotation is [z, y, x]).
Joints -> root link pose T(q) = exp(S_1 q_1)...exp(S_6 q_6) M in kinematic-chain order (screws, M and the action map
measured in the simulator by measure_wrist.py) -> canonical frame pose T(q) inv(C), C = root -> canonical transform of
the hand model. With a mount file (load_wrists(mount=...)) the origin of that frame is moved to the hand's arm mounting face
(a fixed point of the root link, axes unchanged). The inverse is damped Gauss-Newton, warm-started from the previous step.
Policy-side vector: [x, y, z, r6d_0..r6d_5] (first two columns of the rotation matrix).
"""

from __future__ import annotations

import json
import os

import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation


def _se3(w, v):
    m = np.zeros((4, 4))
    m[:3, :3] = [[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]
    m[:3, 3] = v
    return m


def rot6d(r: np.ndarray) -> np.ndarray:
    return np.concatenate([r[..., :, 0], r[..., :, 1]], -1)


def from_rot6d(x: np.ndarray) -> np.ndarray:
    a, b = x[..., :3], x[..., 3:6]
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (a * b).sum(-1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], -1)


class Wrist:
    def __init__(self, calib: dict, canon_root_to_canonical: np.ndarray, mount_point=None, v1: dict | None = None):
        if "action_joints" not in calib:
            raise ValueError("old wrist calibration without the action map; re-run measure_wrist.py")
        self.S = [_se3(np.asarray(w), np.asarray(v)) for w, v in calib["screws"]]          # chain order
        self.M = np.asarray(calib["M"])
        self.Cinv = np.linalg.inv(np.asarray(canon_root_to_canonical, dtype=np.float64))
        if mount_point is not None:   # wrist origin = this point of the root-link frame (arm mounting face), axes stay canonical
            self.Cinv[:3, 3] = np.asarray(mount_point, dtype=np.float64)
        self.home = None
        if v1 is not None:   # DexVerse common wrist convention v1: frame W of the root link, pose relative to the home pose
            self.Cinv = np.eye(4)
            w, x, y, z = v1["rot"]
            self.Cinv[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
            self.Cinv[:3, 3] = np.asarray(v1["point"], dtype=np.float64)
            w, x, y, z = v1["home_rot"]
            self.home = (np.asarray(v1["home_pos"], dtype=np.float64), Rotation.from_quat([x, y, z, w]).as_matrix())
        self.perm = [calib["chain_joints"].index(n) for n in calib["action_joints"]]       # action dim -> chain index
        self.scale = np.asarray(calib["action_scale"], dtype=np.float64)
        self.offset = np.asarray(calib["action_offset"], dtype=np.float64)

    def pose(self, q: np.ndarray) -> np.ndarray:
        """Canonical frame pose for joints q (action-term order)."""
        qc = np.zeros(6)
        qc[self.perm] = q
        t = np.eye(4)
        for s, x in zip(self.S, qc):
            t = t @ expm(s * x)
        t = t @ self.M @ self.Cinv
        if self.home is not None:   # wrist value: world position - home position, home rotation^-1 * world rotation
            t[:3, 3] = t[:3, 3] - self.home[0]
            t[:3, :3] = self.home[1].T @ t[:3, :3]
        return t

    def joints(self, a: np.ndarray) -> np.ndarray:
        return self.offset + self.scale * np.asarray(a, dtype=np.float64)

    def actions(self, q: np.ndarray) -> np.ndarray:
        return (np.asarray(q, dtype=np.float64) - self.offset) / self.scale

    def vec_from_joints(self, q: np.ndarray) -> np.ndarray:
        """(T, 6) wrist joints -> (T, 9) canonical-frame pose vectors."""
        out = []
        for row in np.atleast_2d(q):
            t = self.pose(row)
            out.append(np.concatenate([t[:3, 3], rot6d(t[:3, :3])]))
        return np.asarray(out)

    def vec_from_actions(self, a: np.ndarray) -> np.ndarray:
        return self.vec_from_joints(self.joints(np.atleast_2d(a)))

    def joints_from_vec(self, vec: np.ndarray, q_init: np.ndarray, iters: int = 30) -> np.ndarray:
        """(T, 9) pose vectors -> (T, 6) wrist joints, each step warm-started from the previous solution."""
        q, out = np.asarray(q_init, dtype=np.float64).copy(), []
        for row in np.atleast_2d(vec):
            target = np.eye(4)
            target[:3, :3] = from_rot6d(row[3:9])
            target[:3, 3] = row[:3]
            for _ in range(iters):
                err = self._err(self.pose(q), target)
                if np.linalg.norm(err) < 1e-7:
                    break
                jac = np.stack([(self._err(self.pose(q + d), target) - err) / 1e-5
                                for d in np.eye(6) * 1e-5], 1)
                q = q - np.linalg.solve(jac.T @ jac + 1e-6 * np.eye(6), jac.T @ err)
            out.append(q.copy())
        return np.asarray(out)

    def actions_from_vec(self, vec: np.ndarray, q_init: np.ndarray) -> np.ndarray:
        """(T, 9) pose vectors -> (T, 6) wrist actions; q_init = current wrist joints."""
        return self.actions(self.joints_from_vec(vec, q_init))

    @staticmethod
    def _err(t, target):
        w = Rotation.from_matrix(t[:3, :3] @ target[:3, :3].T).as_rotvec()
        return np.concatenate([t[:3, 3] - target[:3, 3], w])


def v1_enabled() -> bool:
    return os.environ.get("XLVLA_WRIST_CONVENTION", "") == "v1"


def v1_bimanual(hand: str, side: str, calib_side: dict) -> dict:
    """Wrist v1 data (Wrist(..., v1=...)) of one hand of floating_<hand>_bimanual: W in the root-link frame of that side's
    calibration (measure_wrist_bimanual.py), from W in the calibration's simulator body (wrist_v1.json "bimanual")."""
    tab = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wrist_v1.json")))
    bodies = tab["bimanual"][hand][side]["bodies"]
    body = calib_side["body"]
    if body not in bodies:
        raise KeyError(f"{hand} {side}: wrist_v1.json has no W for the calibration body {body} (has {sorted(bodies)})")
    t = np.eye(4)
    w, x, y, z = bodies[body]["rot"]
    t[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    t[:3, 3] = bodies[body]["point"]
    t = np.asarray(calib_side["body_from_root"], dtype=np.float64) @ t          # root link -> W
    q = Rotation.from_matrix(t[:3, :3]).as_quat()
    return {"point": t[:3, 3].tolist(), "rot": [float(q[3]), float(q[0]), float(q[1]), float(q[2])],
            "home_pos": tab["_home_pos"], "home_rot": tab["_home_rot"]}


def load_wrists(calib_json: str, models: dict, mount: str = "") -> dict:
    """mount: json {hand: {"point": [x, y, z] in the root-link frame, ...}}; empty = pinch-point origin of the canonical frame.
    XLVLA_WRIST_MOUNT=<json> sets it for every caller (dataset build, policy server, replay) so one run cannot mix the two origins."""
    mount = mount or os.environ.get("XLVLA_WRIST_MOUNT", "")
    if mount:
        print(f"[wrist] origin = arm mounting face ({mount})", flush=True)
    calib = json.load(open(calib_json))
    if os.environ.get("XLVLA_WRIST_CONVENTION", "") == "v1":
        # DexVerse common wrist convention v1 (wrist_v1.json, DexVerse docs/wrist_convention.md): the same numbers as the
        # dataset columns action.wrist_v1_rot6d / observation.state.wrist_v1_rot6d, computed here from the raw wrist joints
        # with the measured calibration, so datasets recorded before those columns existed can be used as they are.
        if mount:
            raise ValueError("XLVLA_WRIST_CONVENTION=v1 and a wrist mount file are two different wrist origins; set one")
        tab = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wrist_v1.json")))
        print("[wrist] DexVerse common wrist convention v1 (W = arm mounting face, x fingertips, z palm side; relative to home)", flush=True)
        return {h: Wrist(calib[h], models[h].canon.numpy(),
                         v1={**tab[h], "home_pos": tab["_home_pos"], "home_rot": tab["_home_rot"]})
                for h in models if h in calib}
    mp = {h: v["point"] for h, v in json.load(open(mount)).items() if not h.startswith("_")} if mount else {}
    return {h: Wrist(calib[h], models[h].canon.numpy(), mp[h] if mount else None) for h in models if h in calib}
