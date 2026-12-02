"""ours: the goal-directed hand module M2 of offline_oracle.py ("goal") as a closed-loop policy (RSS2027, 2026-11-28).

Rebuilds, from one observation, exactly the input offline_oracle.py gave a held-out cell (X["goal"], GOAL["pool"]):
  state 41 (canonical wrist pos 3 | rot6d 6 | E-h z 32, as the pi0.5 E-h datasets), object root pose (pos, quat wxyz, the
  pickle state frame), functional target point, subtask (0 approach / 1 after lift onset), task, hand
-> the other hands' grasp affordance of the task (m2_assets.npz), the hand's mount offset, the tool point -> features
-> MLP (model_goal.pt) -> per-step progress + residual -> next H actions, returned as ABSOLUTE state-space vectors.
No images, no language. The held-out cell's own demos are not used (offline_oracle.py builds the assets without them).

  python m2_policy.py --check <m2_check.npz> --assets <m2_assets.npz> --model <model_goal.pt>   (feature + error check)
"""
import argparse

import numpy as np
import torch


def rot6d_to_R(x):  # = offline_oracle.rot6d_to_R (columns a, b, a x b)
    a6, b6 = x[..., :3], x[..., 3:6]
    a6 = a6 / np.linalg.norm(a6, axis=-1, keepdims=True)
    b6 = b6 - (a6 * b6).sum(-1, keepdims=True) * a6
    b6 = b6 / np.linalg.norm(b6, axis=-1, keepdims=True)
    return np.stack([a6, b6, np.cross(a6, b6)], -1)


def R_to_rot6d(R):
    return np.concatenate([R[..., :, 0], R[..., :, 1]], -1)


def quat_to_R(q, order="wxyz"):
    q = np.asarray(q, np.float64).reshape(-1, 4)
    w, x, y, z = (q[:, 0], q[:, 1], q[:, 2], q[:, 3]) if order == "wxyz" else (q[:, 3], q[:, 0], q[:, 1], q[:, 2])
    n = np.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


class M2Policy:
    def __init__(self, model_pt, assets_npz, task, hand):
        A = np.load(assets_npz, allow_pickle=False)
        self.hands, self.tasks = [str(h) for h in A["hands"]], [str(t) for t in A["tasks"]]
        self.ti, self.hi = self.tasks.index(task), self.hands.index(hand)
        self.H, self.order = int(A["H"]), str(A["quat_order"])
        ti = self.ti
        self.c, self.n, self.ax, self.zg, self.tool = (A[f"{ti}_{k}"].astype(np.float64) for k in ("c", "n", "ax", "zg", "tool"))
        self.op, self.orr = A["off_p"][self.hi].astype(np.float64), A["off_r"][self.hi].astype(np.float64)
        if "cell_off_p" in A.files:   # forward-kinematics mount offset of this task's held-out hand (fk_offset.py)
            assert self.hands[self.hi] == str(A["held"][ti]), "FK assets hold the held-out hand's offset only"
            self.op, self.orr = A["cell_off_p"][ti].astype(np.float64), A["cell_off_r"][ti].astype(np.float64)
        ck = torch.load(model_pt, map_location="cpu", weights_only=False)
        assert ck["inputs"] == "goal", ck["inputs"]
        self.xm, self.xs, self.ym, self.ys = (np.asarray(ck[k], np.float64) for k in ("xm", "xs", "ym", "ys"))
        sd = {k.removeprefix("body."): v for k, v in ck["state_dict"].items()}
        W = sd["0.weight"].shape[0]; nin = sd["0.weight"].shape[1]; nout = sd["9.weight"].shape[0]
        self.body = torch.nn.Sequential(torch.nn.Linear(nin, W), torch.nn.GELU(), torch.nn.Dropout(0), torch.nn.Linear(W, W),
                                        torch.nn.GELU(), torch.nn.Dropout(0), torch.nn.Linear(W, W), torch.nn.GELU(),
                                        torch.nn.Dropout(0), torch.nn.Linear(W, nout))
        self.body.load_state_dict(sd); self.body.eval()
        assert nout == 3 * self.H + 41 * self.H, nout

    def inputs(self, state, obj, target, sub):
        """batch (n, ...) -> features (n, F) and goal tuple, the same as offline_oracle.py for a held-out row"""
        state, obj, target = (np.asarray(v, np.float64).reshape(len(state), -1) for v in (state, obj, target))
        sub = np.asarray(sub, np.float64).reshape(-1)
        n = len(state); p = state[:, :3]; R = rot6d_to_R(state[:, 3:9]); z = state[:, 9:41]
        Ro = quat_to_R(obj[:, 3:7], self.order); op = obj[:, :3]

        def rel(x):
            return np.einsum("nji,nj->ni", R, x - p)

        tool = np.einsum("nij,j->ni", Ro, self.tool) + op
        eye_h = np.tile(np.eye(len(self.hands))[self.hi], (n, 1))
        objrot = R_to_rot6d(np.einsum("nji,njk->nik", R, Ro))
        base = np.concatenate([z, eye_h, sub[:, None], rel(tool), rel(target), objrot], 1)
        cw = np.einsum("nij,j->ni", Ro, self.c) + op
        g = np.concatenate([rel(cw), np.einsum("nji,njk,k->ni", R, Ro, self.n), np.einsum("nji,njk,k->ni", R, Ro, self.ax)], 1)
        zg = np.tile(self.zg, (n, 1))
        # goal wrist (offline_oracle.goal_frame / goal_wrist)
        nw = np.einsum("nij,j->ni", Ro, self.n); nw /= np.linalg.norm(nw, axis=1, keepdims=True)
        aw = np.einsum("nij,j->ni", Ro, self.ax); aw -= (aw * nw).sum(1, keepdims=True) * nw; aw /= np.linalg.norm(aw, axis=1, keepdims=True)
        Rg = np.stack([nw, aw, np.cross(nw, aw)], -1)
        pg = cw + np.einsum("nij,j->ni", Rg, self.op); Rgw = np.einsum("nij,jk->nik", Rg, self.orr)
        post = sub == 1
        pg[post] = p[post] + (target - tool)[post]; Rgw[post] = R[post]
        gp, gr = rel(pg), R_to_rot6d(np.einsum("nji,njk->nik", R, Rgw))
        x = np.concatenate([base, g, zg, gp, gr, zg - z], 1)
        return x, (gp, gr, z, zg)

    @torch.no_grad()
    def predict_rel(self, state, obj, target, sub):
        """-> (n, H, 41): wrist pos / rot6d in the CURRENT wrist frame, z absolute (= offline targets Y)"""
        x, (gp, gr, z, zg) = self.inputs(state, obj, target, sub)
        out = self.body(torch.tensor((x - self.xm) / self.xs, dtype=torch.float32)).double().numpy()
        H = self.H; co = out[:, :3 * H].reshape(-1, H, 3); r = out[:, 3 * H:].reshape(-1, H, 41) * self.ys.reshape(H, 41)
        I6 = R_to_rot6d(np.eye(3))
        pos = co[..., 0:1] * gp[:, None] + r[..., :3]
        rot = I6 + co[..., 1:2] * (gr - I6)[:, None] + r[..., 3:9]
        zz = z[:, None] + co[..., 2:3] * (zg - z)[:, None] + r[..., 9:]
        return np.concatenate([pos, rot, zz], -1)

    def chunk(self, state, obj, target, sub):
        """one observation -> (H, 41) absolute actions in the state space (canonical wrist pos | rot6d | z)"""
        state = np.asarray(state, np.float64).reshape(1, -1)
        y = self.predict_rel(state, np.asarray(obj).reshape(1, -1), np.asarray(target).reshape(1, -1), [sub])[0]
        p = state[0, :3]; R = rot6d_to_R(state[0, 3:9])
        pos = p + y[:, :3] @ R.T
        rot = R_to_rot6d(np.einsum("ij,kjl->kil", R, rot6d_to_R(y[:, 3:9])))
        return np.concatenate([pos, rot, y[:, 9:]], 1)


def check(a):
    C = np.load(a.check)
    errs = {}
    for ti in np.unique(C["task"]):
        A = np.load(a.assets); task, hand = str(A["tasks"][ti]), str(A["held"][ti])
        pol = M2Policy(a.model, a.assets, task, hand); m = C["task"] == ti
        assert (C["hand"][m] == pol.hi).all()
        x, gl = pol.inputs(C["S"][m], C["obj"][m], C["target"][m], C["sub"][m])
        dx = np.abs(x - C["X"][m]).max(); dg = max(np.abs(g - C[f"goal{i}"][m]).max() for i, g in enumerate(gl))
        y = pol.predict_rel(C["S"][m], C["obj"][m], C["target"][m], C["sub"][m]); T = C["Y"][m].reshape(-1, pol.H, 41)
        pe = np.linalg.norm(y[:, -1, :3] - T[:, -1, :3], axis=-1).mean() * 1000
        zr = np.sqrt(((y[..., 9:] - T[..., 9:]) ** 2).mean())
        ab = pol.chunk(C["S"][m][0], C["obj"][m][0], C["target"][m][0], C["sub"][m][0])
        errs[f"{task}:{hand}"] = (dx, dg, pe, zr)
        print(f"{task}:{hand}: rows {m.sum()}, max |feature diff| {dx:.2e}, max |goal diff| {dg:.2e}, "
              f"pos_end {pe:.1f} mm, z RMSE {zr:.3f}, first chunk wrist step {np.linalg.norm(ab[0, :3] - C['S'][m][0, :3])*1000:.1f} mm")
    assert max(e[0] for e in errs.values()) < 1e-6 and max(e[1] for e in errs.values()) < 1e-6, "features differ from offline_oracle.py"
    print("M2 CHECK OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", required=True); ap.add_argument("--assets", required=True); ap.add_argument("--model", required=True)
    check(ap.parse_args())
