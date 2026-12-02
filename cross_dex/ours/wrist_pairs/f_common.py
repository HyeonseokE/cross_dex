"""ours: hand-common wrist through the wrist offset model f, for TRAINING data and inference (RSS2027, 2026-11-25).

Policy wrist vector = EE_common = X_h o A_h o f(geometry of hand h at finger angles q)^-1, and back X_h = EE_common o f(q) o A_h^-1.
  X_h   our wrist pose with the origin on the hand's arm mounting face (dexverse_xlvla.wrist with XLVLA_WRIST_MOUNT: axes of
        our canonical frame, origin = mount_flange.json point)
  f     the colleague's offset model (pd2.train_f.F, six hands incl. Inspire: train_f_cmp.py --inspire --mount), trained on
        their canonical palm frame moved to the same mounting-face point (train_f_cmp.mount_K)
  A_h   constant: their mounting-face frame in ours. Same origin by construction, so A_h is a rotation; it is fitted on
        fingertips of both hand models (their palm frame in our canonical frame, residual < 1 mm) and the translation that is
        left is asserted < 1 mm.
Finger angles: our hand model's DoF order (m.dof_joints, rad). Inspire: the six driver joints, the other six by the mimic
coupling (xwo_inspire/coupling.py).

cfg = {"xwo": <xhand-wrist-offset-f repo with metadata/{hands,raw_kin}/inspire.json>, "f": <ckpt>, "bridge": <inspire_bridge.json>,
       "mount": <mount_flange.json>}
"""
import json
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def _vec_T(v):
    from dexverse_xlvla.wrist import from_rot6d
    v = np.asarray(v, np.float64); T = np.tile(np.eye(4), (len(v), 1, 1)); T[:, :3, :3] = from_rot6d(v[:, 3:9]); T[:, :3, 3] = v[:, :3]
    return T


def _T_vec(T):
    from dexverse_xlvla.wrist import rot6d
    return np.concatenate([T[:, :3, 3], rot6d(T[:, :3, :3])], 1)


class FCommon:
    def __init__(self, cfg, models):
        """models: {hand: our CanonicalHandModel}."""
        import train_f_cmp as T
        from xwo_inspire.coupling import couple, expand
        self.cfg = cfg; C, tf = T.load_pd2(os.path.abspath(cfg["xwo"])); self._expand = expand
        self.bridge = json.load(open(cfg["bridge"])); self.bridge["mimic"] = {k: tuple(v) for k, v in self.bridge["mimic"].items()}
        self.f = tf.F(); self.f.load_state_dict(torch.load(cfg["f"], map_location="cpu")); self.f.eval()
        mp = {h: np.asarray(v["point"], np.float64) for h, v in json.load(open(cfg["mount"])).items() if not h.startswith("_")}
        self.m, self.H, self.A, self.fit = dict(models), {}, {}, {}
        for h, m in self.m.items():
            H = self.H[h] = C.Hand(h, "cpu")
            if h == "inspire":
                couple(H.fk, self.bridge["mimic"])
            K = T.mount_K(cfg["mount"], [H], C, [h], self.bridge)[0]
            torch.manual_seed(0); qn = torch.rand(128, len(m.dof_joints)) * 2 - 1
            with torch.no_grad():
                ours = m._forward_internal(qn)[0].double().numpy()                                  # [N, F, 3] our canonical frame
            theirs = np.asarray(H.tips(self._x(h, self._ang(h, qn)).numpy()), np.float64)[:, [f for f in range(5) if H.valid[f]]]
            a, b = theirs.reshape(-1, 3), ours.reshape(-1, 3); ca, cb = a.mean(0), b.mean(0)
            U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb)); R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
            B = np.eye(4); B[:3, :3] = R; B[:3, 3] = cb - R @ ca                                    # their palm frame in our canonical frame
            res = float(np.linalg.norm(a @ R.T + B[:3, 3] - b, axis=1).max() * 1e3)
            Tm = np.eye(4); Tm[:3, 3] = (m.canon.double().numpy() @ np.append(mp[h], 1.0))[:3]       # our mounting-face frame in our canonical frame
            A = np.linalg.inv(Tm) @ B @ K; gap = float(np.linalg.norm(A[:3, 3]) * 1e3)
            assert res < 1.0 and gap < 1.0, (h, res, gap)
            self.fit[h] = {"tip_fit_mm": res, "origin_gap_mm": gap}; A[:3, 3] = 0.0; self.A[h] = A

    def _ang(self, h, qn):        # normalized [-1, 1] (model DoF order) -> rad
        m = self.m[h]
        return (qn + 1) * 0.5 * (m._upper - m._lower) + m._lower

    def angles(self, h, qn):
        return self._ang(h, torch.as_tensor(qn, dtype=torch.float32)).double().numpy()

    def _x(self, h, ang):         # [N, n] rad in m.dof_joints order -> [N, dof] in their joint order
        H = self.H[h]; ang = torch.as_tensor(np.asarray(ang), dtype=torch.float32); nm = [n.replace(".", "_") for n in self.m[h].dof_joints]
        if h == "inspire":
            return self._expand(ang, nm, H.fk, self.bridge["mimic"])
        x = torch.zeros(len(ang), H.dof)
        for n in H.jn:
            x[:, H.fk.qidx[n]] = ang[:, nm.index(n)]
        return x

    def G(self, h, ang):          # EE_common = X_h @ G ; [N, 4, 4]
        with torch.no_grad():
            off = self.f(*self.H[h].features(self._x(h, ang))).double().numpy()
        return self.A[h] @ np.linalg.inv(off)

    def to_common(self, h, vec, ang):        # [N, 9] mounting-face wrist vectors + finger angles -> [N, 9] EE_common
        return _T_vec(_vec_T(vec) @ self.G(h, ang))

    def from_common(self, h, vec, ang):
        return _T_vec(_vec_T(vec) @ np.linalg.inv(self.G(h, ang)))
