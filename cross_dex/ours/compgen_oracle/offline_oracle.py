#!/usr/bin/env python
"""ours: offline oracle of the task/hand factored policy for compositional generalization (RSS2027 affordance-guided, 2026-11-27).

Question: can a task-agnostic hand module M2 that sees only hand-agnostic affordance points + its own hand state (no images,
no language, no task id) predict the actions of a (task, hand) cell it never saw, when the affordance comes from the OTHER hands?
Offline proxy (no simulator): action-chunk prediction error on the held-out diagonal cells.

Data (read only): the E-h multitask training set (state = action = [wrist pos 3 | wrist rot6d 6 | E-h latent z 32], 60 Hz) and the
frame-aligned affordance labels of cross_dex/ours/affordance (make_labels.py -> align_labels.py). Every point is in the world frame.
  contact point  per task: meta.json contact_centre_loo_obj_m[held-out hand of the task] (grasp-region centre pooled over the hands
                 WITHOUT the held-out cell) moved with the object pose. The same point for every frame of the task, so no frame
                 carries held-out data. (aligned contact_pt pools all six hands = includes the held-out cell, not used.)
  tool / target  tool_pt (benchmark function point on the held object), target_pt (benchmark target): task geometry, hand-free.
Split: the 20 training cells, episodes 0-44 = train, 45-49 = val; the 4 held-out cells (GB:shadow, GK:sharpa, GP:inspire,
FH:wuji), all 50 episodes = test. Nothing of a held-out cell is used for fitting or normalisation.
Frame: everything is expressed in the CURRENT wrist frame (position R_t^T (x - p_t), rotation R_t^T R). Targets = the next H actions
(relative wrist pose, absolute z). Inputs per variant:
  hand_only   z_t, hand one-hot, subtask                          (no task information)
  task_id     z_t, hand, subtask, task one-hot, object pose       (entangled: what a policy that memorises cells gets)
  task_scene  task_id + target point                              (same scene geometry as aff, but task as an id)
  aff         z_t, hand, subtask, contact / tool / target points  (oracle M2, task-agnostic by construction)
  aff_task    aff + task one-hot                                  (does a task id on top hurt the held-out cells?)
  aff_rot     aff + object rotation                               (same geometry as task_scene; only the task id differs)
  aff_rot_pose / task_scene_pose   + shared latent hand pose z* (task's mean grasp z over the other hands' train episodes)
  aff_rot_pose_self                aff_rot + the held-out cell's OWN mean grasp z (leaks; upper bound for a perfect z*)
  ep_aff / ep_aff_pose  teacher-forced M2: tool, target, object rotation + THIS episode's grasp centre / palm normal / pinch
                        axis (+ grasp latent z_g) in training; held-out rows get the other hands' mean (M1 stand-in). Also
                        evaluated with the held-out rows' own episode values ("test_own", leaks = perfect-M1 upper bound).
  goal / goal_r0 / goal_r1   ep_aff_pose inputs + explicit goal; goal-directed output (see "goal-directed M2" below), residual
                        L2 0.1 / 0 / 1
  goal2                 goal + grasp frame chosen on the train cells (pinch axis or gravity roll) + shared finger path z_ref(progress)
                        from the other hands as a 4th progress term
plus "static" (no motion, z stays) as the scale. MLP (dropout), MSE on normalised targets, same budget for every variant; the
weights of the step with the lowest val loss (checked every --eval_every steps) are kept (the 45 demos per cell overfit).
Actions are commands: they lead the observed wrist by about 10 steps (A[t] is nearest to S[t+10], 16 mm median), so even the
first action of a chunk is centimetres away from the current wrist.

  WORKSPACE=<ws> python offline_oracle.py --out <run dir> [--steps 15000] [--threads 16] [--git_commit <sha>]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

TASKS = ["Dexverse-GraspBleach-v0", "Dexverse-GraspPan-v0", "Dexverse-GraspKettle-v0", "Dexverse-FunctionalHammerStrike-v0"]
SHORT = {"Dexverse-GraspBleach-v0": "GraspBleach", "Dexverse-GraspPan-v0": "GraspPan", "Dexverse-GraspKettle-v0": "GraspKettle",
         "Dexverse-FunctionalHammerStrike-v0": "FunctionalHammerStrike"}
HANDS = ["shadow", "allegro", "inspire", "leap", "sharpa", "wuji"]
HELD = {"Dexverse-GraspBleach-v0": "shadow", "Dexverse-GraspKettle-v0": "sharpa", "Dexverse-GraspPan-v0": "inspire",
        "Dexverse-FunctionalHammerStrike-v0": "wuji"}
VARIANTS = ["hand_only", "task_id", "task_scene", "aff", "aff_task", "aff_rot", "aff_rot_pose", "task_scene_pose", "aff_rot_pose_self",
            "ep_aff", "ep_aff_pose", "goal", "goal_r0", "goal_r1", "goal2", "goal_rel", "goal_rel_coup", "goal_rel_coup_hf"]

WS = os.environ.get("WORKSPACE", "/workspace")
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default=f"{WS}/datasets/dexverse/ours_latent/pi05-6hand-mt-goal-eh/all")
ap.add_argument("--labels", default=f"{WS}/datasets/dexverse/affordance_labels")
ap.add_argument("--grasp", default=f"{WS}/datasets/dexverse/grasp_taxonomy/dexonomy/_work/grasp_strategy/grasp_points.npz")
ap.add_argument("--out", required=True)
ap.add_argument("--horizon", type=int, default=10)
ap.add_argument("--steps", type=int, default=10000)
ap.add_argument("--batch", type=int, default=1024)
ap.add_argument("--width", type=int, default=512)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--dropout", type=float, default=0.1)
ap.add_argument("--wd", type=float, default=1e-2)
ap.add_argument("--eval_every", type=int, default=500)
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--variants", default=",".join(VARIANTS))
ap.add_argument("--git_commit", default="")
ap.add_argument("--seed", type=int, default=None, help="default: seed_control DEFAULT_SEED (42); 43 / 44 only for mean / std")
ap.add_argument("--check_only", action="store_true", help="load, build features, run the frame checks, then stop")
ap.add_argument("--hand_feats", default="", help="hand_feats.py output: URDF / pad-mesh hand descriptor (goal_rel_coup_hf)")
ap.add_argument("--fk_offsets", default="", help="fk_offset.py output: mount offset by FK of the goal finger pose (goal variants)")
ap.add_argument("--usage_window", type=float, nargs="*", default=[1.0, 2.0], help="seconds before lift onset for --usage_check")
ap.add_argument("--usage_check", action="store_true", help="extract the (2) hand usage curves from the demos and compare hand- vs task-based prediction, then stop")
ap.add_argument("--export_m2", default="", help="dir: write m2_assets.npz + m2_check.npz for m2_policy.py (sim evaluation)")
a = ap.parse_args()

import torch  # noqa: E402

torch.set_num_threads(a.threads)
sys.path.insert(0, f"{WS}/experiments")
from seed_control import DEFAULT_SEED, seed_everything  # noqa: E402

SEED = DEFAULT_SEED if a.seed is None else a.seed

os.makedirs(a.out, exist_ok=True)
T0 = time.time()


def log(*x):
    print(f"[oracle {time.time() - T0:7.1f}s]", *x, flush=True)


def rot6d_to_R(x):  # = dexverse_xlvla.wrist.from_rot6d (columns a, b, a x b)
    a6, b6 = x[..., :3], x[..., 3:6]
    a6 = a6 / np.linalg.norm(a6, axis=-1, keepdims=True)
    b6 = b6 - (a6 * b6).sum(-1, keepdims=True) * a6
    b6 = b6 / np.linalg.norm(b6, axis=-1, keepdims=True)
    return np.stack([a6, b6, np.cross(a6, b6)], -1)


def R_to_rot6d(R):
    return np.concatenate([R[..., :, 0], R[..., :, 1]], -1)


def quat_to_R(q, order):
    w, x, y, z = (q[:, 0], q[:, 1], q[:, 2], q[:, 3]) if order == "wxyz" else (q[:, 3], q[:, 0], q[:, 1], q[:, 2])
    n = np.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


# ---------------------------------------------------------------- data
import pandas as pd  # noqa: E402

files = sorted(glob.glob(f"{a.dataset}/data/chunk-*/file-*.parquet"))
df = pd.concat([pd.read_parquet(f, columns=["observation.state", "action", "episode_index", "frame_index", "index"]) for f in files])
df = df.sort_values("index").reset_index(drop=True)
S = np.stack(df["observation.state"].to_numpy()).astype(np.float64)
A = np.stack(df["action"].to_numpy()).astype(np.float64)
EP = df["episode_index"].to_numpy(); FI = df["frame_index"].to_numpy(); IDX = df["index"].to_numpy()
log(f"dataset {a.dataset}: {len(df)} frames, {len(np.unique(EP))} episodes, state {S.shape[1]}")

L = np.load(f"{a.labels}/aligned_6hand-mt.npz")
assert np.array_equal(L["index"], IDX), "label index != dataset index"
cells = [str(c).split("|") for c in L["cells"]]
cell = L["cell"].astype(int)
task_of = np.array([TASKS.index(cells[c][0]) for c in cell]); hand_of = np.array([HANDS.index(cells[c][1]) for c in cell])
meta = json.load(open(f"{a.labels}/meta.json"))
obj = L["obj_pose"].astype(np.float64)

# quaternion order: reproduce the label file's own contact_pt_loo of each hand from meta.json
err = {}
for order in ("wxyz", "xyzw"):
    Ro = quat_to_R(obj[:, 3:7], order); e = []
    for c, (t, h) in enumerate(cells):
        m = cell == c
        ctr = np.asarray(meta["tasks"][SHORT[t]]["contact_centre_loo_obj_m"][h])
        e.append(np.abs(np.einsum("nij,j->ni", Ro[m], ctr) + obj[m, :3] - L["contact_pt_loo"][m]).max())
    err[order] = max(e)
order = min(err, key=err.get)
log(f"object quaternion order {order} (max error vs contact_pt_loo: {err})")
assert err[order] < 1e-4, err
Ro = quat_to_R(obj[:, 3:7], order)
contact = np.zeros((len(df), 3))
for ti, t in enumerate(TASKS):
    m = task_of == ti
    ctr = np.asarray(meta["tasks"][SHORT[t]]["contact_centre_loo_obj_m"][HELD[t]])
    contact[m] = np.einsum("nij,j->ni", Ro[m], ctr) + obj[m, :3]
tool = L["tool_pt"].astype(np.float64); target = L["target_pt"].astype(np.float64); sub = L["subtask"].astype(np.float64)

# ---------------------------------------------------------------- frames and targets (current wrist frame)
p = S[:, :3]; R = rot6d_to_R(S[:, 3:9]); z = S[:, 9:41]


def rel(x):
    return np.einsum("nji,nj->ni", R, x - p)


aff = np.concatenate([rel(contact), rel(tool), rel(target)], 1)
objrel = np.concatenate([rel(obj[:, :3]), R_to_rot6d(np.einsum("nji,njk->nik", R, Ro))], 1)
# sanity: at lift onset the wrist must be near the grasp point (cm scale), else frames disagree
onset = np.r_[False, (sub[1:] == 1) & (sub[:-1] == 0) & (EP[1:] == EP[:-1])]
d = np.linalg.norm(contact[onset] - p[onset], axis=1)
log(f"wrist-to-contact distance at lift onset: median {np.median(d)*1000:.1f} mm, 90% {np.percentile(d, 90)*1000:.1f} mm "
    f"({onset.sum()} onsets)")
assert np.median(d) < 0.25, "wrist and labels are not in the same frame"

H = a.horizon
start = np.r_[0, np.flatnonzero(EP[1:] != EP[:-1]) + 1]; end = np.r_[start[1:], len(df)]
last = np.empty(len(df), int)
for s0, e0 in zip(start, end):
    last[s0:e0] = e0 - 1
fut = np.minimum(np.arange(len(df))[:, None] + np.arange(H)[None], last[:, None])        # n x H, padded with the last frame
Ap = A[fut, :3]; AR = rot6d_to_R(A[fut, 3:9]); Az = A[fut, 9:41]
Y_pos = np.einsum("nji,nkj->nki", R, Ap - p[:, None])                                     # n x H x 3 (m, wrist frame)
Y_rot = R_to_rot6d(np.einsum("nji,nkjl->nkil", R, AR))                                    # n x H x 6
Y = np.concatenate([Y_pos, Y_rot, Az], 2).reshape(len(df), -1)

eye_h = np.eye(6)[hand_of]; eye_t = np.eye(4)[task_of]
X = {"hand_only": np.concatenate([z, eye_h, sub[:, None]], 1),
     "task_id": np.concatenate([z, eye_h, sub[:, None], eye_t, objrel], 1),
     "task_scene": np.concatenate([z, eye_h, sub[:, None], eye_t, objrel, rel(target)], 1),
     "aff": np.concatenate([z, eye_h, sub[:, None], aff], 1),
     "aff_task": np.concatenate([z, eye_h, sub[:, None], aff, eye_t], 1),
     "aff_rot": np.concatenate([z, eye_h, sub[:, None], aff, objrel[:, 3:]], 1)}

ep_in_cell = FI * 0
for c in range(len(cells)):  # episode number inside its cell (cells hold 50 episodes in order, align_labels.py)
    m = cell == c
    eps = np.unique(EP[m]); assert len(eps) == 50, (cells[c], len(eps))
    ep_in_cell[m] = np.searchsorted(eps, EP[m])
held = np.array([HELD[TASKS[t]] == HANDS[h] for t, h in zip(task_of, hand_of)])
split = np.where(held, "test", np.where(ep_in_cell < 45, "train", "val"))
log({s: int((split == s).sum()) for s in ("train", "val", "test")}, "frames;",
    "held-out cells:", sorted({f"{SHORT[TASKS[t]]}:{HANDS[h]}" for t, h in zip(task_of[held], hand_of[held])}))

# shared latent hand pose z*: per task, the mean E-h latent at lift onset over the TRAIN episodes of the other hands
# (the held-out cell never enters). "_self" variants use the held-out cell's own mean instead = leaking upper bound.
zstar = np.zeros((len(df), 32)); zself = np.zeros((len(df), 32))
for ti, t in enumerate(TASKS):
    mt = task_of == ti
    pool = onset & mt & (split == "train")
    zstar[mt] = z[pool].mean(0)
    for hi in range(len(HANDS)):
        mc = mt & (hand_of == hi)
        own = onset & mc & ((split == "train") | (split == "test"))
        zself[mc] = z[own].mean(0)
    hc = mt & held
    log(f"z* {SHORT[t]}:{HELD[t]}: RMSE(z*, held cell's own grasp z) {np.sqrt(((zstar[hc][0] - zself[hc][0]) ** 2).mean()):.3f}, "
        f"spread of the training hands' grasp z around z* {np.sqrt(((z[pool] - zstar[hc][0]) ** 2).mean()):.3f}")

# per-episode (hindsight) affordance, the teacher-forced M2 input: what THIS episode actually did at lift onset.
#   grasp centre c, palm normal n, pinch axis ax (object frame, wrist_pairs/grasp_strategy.py grasp_points.npz, 50 per cell in
#   episode order) and the grasp latent z_g (z at lift onset). Train / val rows get their own episode's values; held-out rows get
#   the M1 stand-in: the mean over the OTHER hands' train episodes (each hand counts once). "own" evaluation = held-out rows with
#   their own episode values (leaks; upper bound for a perfect M1).
Gp = np.load(a.grasp)
ep_c, ep_n, ep_ax = (np.zeros((len(df), 3)) for _ in range(3)); ep_zg = np.zeros((len(df), 32))
pool_c, pool_n, pool_ax = (np.zeros((len(df), 3)) for _ in range(3)); pool_zg = np.zeros((len(df), 32))
on_of_ep = {EP[i]: i for i in np.flatnonzero(onset)}
for ti, t in enumerate(TASKS):
    mt = task_of == ti; hm = {}
    for hi, h in enumerate(HANDS):
        mc = mt & (hand_of == hi); k = ep_in_cell[mc]
        c3, n3, a3 = (Gp[f"{SHORT[t]}|{h}|{q}"] for q in ("c", "n", "ax"))
        ep_c[mc], ep_n[mc], ep_ax[mc] = c3[k], n3[k], a3[k]
        eps = np.unique(EP[mc]); zg = np.stack([z[on_of_ep[e]] for e in eps]); ep_zg[mc] = zg[k]
        tr_k = np.arange(45)                                                               # train episodes of this cell
        hm[h] = (c3[tr_k].mean(0), n3[tr_k].mean(0), a3[tr_k].mean(0), zg[tr_k].mean(0))
    others = [hm[h] for h in HANDS if h != HELD[t]]
    pc, pn, pa, pz = (np.mean([o[j] for o in others], 0) for j in range(4))
    pool_c[mt], pool_n[mt], pool_ax[mt], pool_zg[mt] = pc, pn / np.linalg.norm(pn), pa / np.linalg.norm(pa), pz
# order check: the per-episode grasp centre must sit nearer to the wrist at lift onset than another episode's centre
on_i = np.flatnonzero(onset)
cw = np.einsum("nij,nj->ni", Ro[on_i], ep_c[on_i]) + obj[on_i, :3]
d_own = np.linalg.norm(cw - p[on_i], axis=1)
d_shift = np.linalg.norm(np.roll(cw, 1, 0) - p[on_i], axis=1)
log(f"per-episode grasp centre vs wrist at lift onset: own episode median {np.median(d_own)*1000:.1f} mm, "
    f"neighbouring episode {np.median(d_shift)*1000:.1f} mm")
assert np.median(d_own) < 0.15, "grasp_points episode order does not match the dataset"


def ep_feats(c3, n3, a3, zg):
    cw = np.einsum("nij,nj->ni", Ro, c3) + obj[:, :3]
    return np.concatenate([rel(cw), np.einsum("nji,njk,nk->ni", R, Ro, n3), np.einsum("nji,njk,nk->ni", R, Ro, a3)], 1), zg


base = np.concatenate([z, eye_h, sub[:, None], rel(tool), rel(target), objrel[:, 3:]], 1)
g_own, zg_own = ep_feats(ep_c, ep_n, ep_ax, ep_zg); g_pool, zg_pool = ep_feats(pool_c, pool_n, pool_ax, pool_zg)
X_OWN = {"ep_aff": np.concatenate([base, g_own], 1), "ep_aff_pose": np.concatenate([base, g_own, zg_own], 1)}
X["ep_aff"] = np.where(held[:, None], np.concatenate([base, g_pool], 1), X_OWN["ep_aff"])
X["ep_aff_pose"] = np.where(held[:, None], np.concatenate([base, g_pool, zg_pool], 1), X_OWN["ep_aff_pose"])

# goal-directed M2 (goal*): the goal comes from the affordance, the network only learns progress and a small residual.
#   approach (subtask 0): goal wrist = grasp frame (origin c, axes n, ax orthogonalised, n x ax) composed with the hand's mount
#     offset in that frame. The offset is a HAND-only quantity: the mean over the hand's TRAIN episodes at lift onset (its other
#     tasks for a held-out hand), so the held-out cell's goal = other hands' grasp frame (task) x own hand offset (hand).
#   after lift (subtask 1): goal wrist = current wrist carried by (target - tool point); rotation unchanged.
#   fingers: goal = grasp latent z_g.
#   output: pos_k = b_k * g_pos + r, rot6d_k = I + c_k * (g_rot6d - I) + r, z_k = z_t + a_k * (z_g - z_t) + r,
#   a, b, c = per-step progress (net), r = residual (net, L2 penalty lambda: goal 0.1, goal_r0 0, goal_r1 1).
def goal_frame(c3, n3, a3):
    cwld = np.einsum("nij,nj->ni", Ro, c3) + obj[:, :3]
    nw = np.einsum("nij,nj->ni", Ro, n3); nw /= np.linalg.norm(nw, axis=1, keepdims=True)
    aw = np.einsum("nij,nj->ni", Ro, a3); aw -= (aw * nw).sum(1, keepdims=True) * nw; aw /= np.linalg.norm(aw, axis=1, keepdims=True)
    return cwld, np.stack([nw, aw, np.cross(nw, aw)], -1)


cw_own, Rg_own = goal_frame(ep_c, ep_n, ep_ax); cw_pool, Rg_pool = goal_frame(pool_c, pool_n, pool_ax)
OFF_P = np.zeros((len(HANDS), 3)); OFF_R = np.zeros((len(HANDS), 3, 3))
for hi in range(len(HANDS)):
    m = onset & (hand_of == hi) & (split == "train")
    OFF_P[hi] = np.einsum("nji,nj->ni", Rg_own[m], p[m] - cw_own[m]).mean(0)
    U, _, Vt = np.linalg.svd(np.einsum("nji,njk->nik", Rg_own[m], R[m]).mean(0))
    OFF_R[hi] = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


# --fk_offsets (fk_offset.py): the mount offset by forward kinematics of the goal finger pose instead of the demo average:
# every row gets its episode's offset from D_h(own z_g); held-out rows (pooled goal) get the offset from D_h(other hands' z_g).
ROW_OP, ROW_OR = OFF_P[hand_of], OFF_R[hand_of]                  # demo-average offset (default)
POOL_OP, POOL_OR = ROW_OP.copy(), ROW_OR.copy()
if a.fk_offsets:
    FKO = np.load(a.fk_offsets)
    key = {(int(t), int(h), int(e)): i for i, (t, h, e) in enumerate(zip(FKO["task"], FKO["hand"], FKO["ep"]))}
    ri = np.array([key[int(t), int(h), int(e)] for t, h, e in zip(task_of, hand_of, ep_in_cell)])
    ROW_OP, ROW_OR = FKO["off_p"][ri], FKO["off_r"][ri]
    POOL_OP = np.where(held[:, None], FKO["held_off_p"][task_of], ROW_OP)
    POOL_OR = np.where(held[:, None, None], FKO["held_off_r"][task_of], ROW_OR)
    log(f"mount offset: forward kinematics ({a.fk_offsets})")


def goal_wrist(cwld, Rg, op=None, orr=None):
    op = ROW_OP if op is None else op; orr = ROW_OR if orr is None else orr
    pg = cwld + np.einsum("nij,nj->ni", Rg, op); Rgw = np.einsum("nij,njk->nik", Rg, orr)
    post = sub == 1
    pg[post] = p[post] + (target - tool)[post]; Rgw[post] = R[post]
    return rel(pg), R_to_rot6d(np.einsum("nji,njk->nik", R, Rgw))


gp_own, gr_own = goal_wrist(cw_own, Rg_own); gp_pool, gr_pool = goal_wrist(cw_pool, Rg_pool, POOL_OP, POOL_OR)
gp_m = np.where(held[:, None], gp_pool, gp_own); gr_m = np.where(held[:, None], gr_pool, gr_own); zg_m = np.where(held[:, None], zg_pool, zg_own)
pre = np.r_[onset[1:], False]                                                              # last approach frame before lift onset
for nm, msk in (("train cells (own episode)", pre & (split == "train")), ("held-out, other hands' grasp", pre & held)):
    log(f"goal wrist vs actual wrist just before lift onset, {nm}: median {np.median(np.linalg.norm(gp_m[msk], axis=1))*1000:.1f} mm, "
        f"{np.median(np.degrees(np.arccos(np.clip((np.einsum('nii->n', rot6d_to_R(gr_m[msk])) - 1) / 2, -1, 1)))):.1f} deg")
log(f"held-out with own episode grasp: median {np.median(np.linalg.norm(gp_own[pre & held], axis=1))*1000:.1f} mm; "
    f"approach start (frame 0) goal distance median {np.median(np.linalg.norm(gp_m[FI == 0], axis=1))*1000:.1f} mm")
GOAL = {"pool": (gp_m, gr_m, z, zg_m), "own": (gp_own, gr_own, z, zg_own)}
LAM = {"goal": 0.1, "goal_r0": 0.0, "goal_r1": 1.0}
for v in LAM:
    X[v] = np.concatenate([X["ep_aff_pose"], gp_m, gr_m, zg_m - z], 1)
    X_OWN[v] = np.concatenate([X_OWN["ep_aff_pose"], gp_own, gr_own, zg_own - z], 1)

# M2 improvements (2026-11-28), same goal and output form as "goal":
#   goal_rel          (1) inputs = goal-relative only: current z, subtask, approach progress s, goal wrist (3 + 6), z_g - z,
#                         hand one-hot. No absolute object / tool / target / pinch-point terms (they let the net identify the cell).
#   goal_rel_coup     (1)+(2) finger progress tied to wrist progress: a_k = b_k + d_k, d_k penalised like the residual
#   goal_rel_coup_hf  (1)+(2)+(3) hand one-hot replaced by the URDF / pad-mesh descriptor of hand_feats.py (--hand_feats)
#   s = 1 - |goal - wrist| / |goal - wrist at the episode's first frame| (approach), 1 after lift onset.
def approach_progress(gpos):
    d = np.linalg.norm(gpos, axis=1); d0 = np.zeros(len(df))
    for s0, e0 in zip(start, end):
        d0[s0:e0] = d[s0]
    return np.where(sub == 1, 1.0, np.clip(1 - d / np.maximum(d0, 1e-3), 0, 1))


s_pg, s_po = approach_progress(gp_m), approach_progress(gp_own)
rel_m = np.concatenate([z, sub[:, None], s_pg[:, None], gp_m, gr_m, zg_m - z], 1)
rel_o = np.concatenate([z, sub[:, None], s_po[:, None], gp_own, gr_own, zg_own - z], 1)
HAND_ID = eye_h
if a.hand_feats:
    HF = np.load(a.hand_feats); order_hf = [str(h) for h in HF["hands"]]
    HAND_ID = HF["feats"][[order_hf.index(h) for h in HANDS]][hand_of]
    log(f"hand descriptor: {HF['feats'].shape[1]} features per hand ({a.hand_feats})")
for v, hid in (("goal_rel", eye_h), ("goal_rel_coup", eye_h), ("goal_rel_coup_hf", HAND_ID)):
    if v == "goal_rel_coup_hf" and not a.hand_feats:
        continue
    LAM[v] = 0.1
    X[v] = np.concatenate([rel_m, hid], 1); X_OWN[v] = np.concatenate([rel_o, hid], 1)
COUPLED = {"goal_rel_coup", "goal_rel_coup_hf"}

# goal2 = goal + (a) a better wrist goal rotation, (b) a shared finger path.
# (a) grasp frame candidates: "ax" (palm normal n + pinch axis, as goal) and "up" (n + world up projected, roll fixed by
#     gravity instead of the finger-dependent pinch axis). The hand offset is refit per frame; the frame with the lower error on
#     the TRAIN cells (own episode, last approach frame) is used - chosen without the held-out cells.
def frame_up(c3, n3):
    cwld = np.einsum("nij,nj->ni", Ro, c3) + obj[:, :3]
    nw = np.einsum("nij,nj->ni", Ro, n3); nw /= np.linalg.norm(nw, axis=1, keepdims=True)
    up = np.tile([0., 0., 1.], (len(nw), 1)); uw = up - (up * nw).sum(1, keepdims=True) * nw
    bad = np.linalg.norm(uw, axis=1) < 1e-3; uw[bad] = np.array([1., 0., 0.]) - nw[bad, :1] * nw[bad]
    uw /= np.linalg.norm(uw, axis=1, keepdims=True)
    return cwld, np.stack([nw, uw, np.cross(nw, uw)], -1)


def fit_offset(cwld, Rg):
    op, orr = np.zeros((len(HANDS), 3)), np.zeros((len(HANDS), 3, 3))
    for hi in range(len(HANDS)):
        m = pre & (hand_of == hi) & (split == "train")
        op[hi] = np.einsum("nji,nj->ni", Rg[m], p[m] - cwld[m]).mean(0)
        U, _, Vt = np.linalg.svd(np.einsum("nji,njk->nik", Rg[m], R[m]).mean(0))
        orr[hi] = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return op, orr


def rot_err(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", Ra, Rb) - 1) / 2, -1, 1)))


FR = {"ax": (goal_frame(ep_c, ep_n, ep_ax), goal_frame(pool_c, pool_n, pool_ax)), "up": (frame_up(ep_c, ep_n), frame_up(pool_c, pool_n))}
fr_err = {}
for k, ((cwo, Rgo), (cwp, Rgp)) in FR.items():
    op, orr = fit_offset(cwo, Rgo); mt_ = pre & (split == "train"); mh = pre & held
    e_tr = rot_err(np.einsum("nij,njk->nik", Rgo[mt_], orr[hand_of[mt_]]), R[mt_])
    e_ho = rot_err(np.einsum("nij,njk->nik", Rgp[mh], orr[hand_of[mh]]), R[mh])
    ptr = np.linalg.norm(cwo[mt_] + np.einsum("nij,nj->ni", Rgo[mt_], op[hand_of[mt_]]) - p[mt_], axis=1)
    pho = np.linalg.norm(cwp[mh] + np.einsum("nij,nj->ni", Rgp[mh], op[hand_of[mh]]) - p[mh], axis=1)
    fr_err[k] = np.median(e_tr)
    log(f"grasp frame '{k}': goal wrist error before lift, train cells {np.median(ptr)*1000:.1f} mm {np.median(e_tr):.1f} deg; "
        f"held-out (other hands) {np.median(pho)*1000:.1f} mm {np.median(e_ho):.1f} deg")
FK = min(fr_err, key=fr_err.get); log(f"goal2 uses grasp frame '{FK}' (lower train-cell rotation error)")
(cwo, Rgo), (cwp, Rgp) = FR[FK]; OP2, OR2 = fit_offset(cwo, Rgo)


def goal_wrist2(cwld, Rg):
    pg = cwld + np.einsum("nij,nj->ni", Rg, OP2[hand_of]); Rgw = np.einsum("nij,njk->nik", Rg, OR2[hand_of])
    post = sub == 1
    pg[post] = p[post] + (target - tool)[post]; Rgw[post] = R[post]
    return rel(pg), R_to_rot6d(np.einsum("nji,njk->nik", R, Rgw)), pg


gp2_own, gr2_own, pgw_own = goal_wrist2(cwo, Rgo); gp2_pool, gr2_pool, pgw_pool = goal_wrist2(cwp, Rgp)
gp2_m = np.where(held[:, None], gp2_pool, gp2_own); gr2_m = np.where(held[:, None], gr2_pool, gr2_own)
pgw_m = np.where(held[:, None], pgw_pool, pgw_own)
# (b) shared finger path: approach progress s = 1 - |goal - wrist| / |goal - wrist at frame 0| (from the goal, no time needed);
#     z_ref(s) = per task, mean over the OTHER hands (non-held training cells, train episodes; each hand once) of z in 20 s bins.
#     The finger goal of step k = z_ref one bin ahead (approach) or z_g (after lift). Every row uses other hands only.
NB = 20


def progress(pgw):
    d = np.linalg.norm(pgw - p, axis=1); d0 = np.zeros(len(df))
    for s0, e0 in zip(start, end):
        d0[s0:e0] = d[s0]
    return np.clip(1 - d / np.maximum(d0, 1e-3), 0, 1)


def zref_of(sprog, own_like):
    b = np.minimum((sprog * NB).astype(int), NB - 1); out = np.zeros((len(df), 32)); ahead = np.minimum(b + 1, NB - 1)
    for ti in range(len(TASKS)):
        mt = task_of == ti; cellmean = {}
        for hi in range(len(HANDS)):
            m = mt & (hand_of == hi) & (split == "train") & (sub == 0)
            if not m.any():
                continue
            zb = np.full((NB, 32), np.nan)
            for k in range(NB):
                if (b[m] == k).any():
                    zb[k] = z[m][b[m] == k].mean(0)
            for k in range(NB):                                     # fill empty bins from the nearest filled one
                if np.isnan(zb[k, 0]):
                    f = np.flatnonzero(~np.isnan(zb[:, 0])); zb[k] = zb[f[np.argmin(np.abs(f - k))]]
            cellmean[hi] = zb
        for hi in range(len(HANDS)):
            m = mt & (hand_of == hi)
            ref = np.mean([cellmean[o] for o in cellmean if o != hi], 0)
            out[m] = ref[ahead[m]]
    return np.where((sub == 1)[:, None], own_like, out)


s_m = progress(pgw_m); s_own = progress(pgw_own)
zr_m = zref_of(s_m, zg_m); zr_own = zref_of(s_own, zg_own)
log(f"finger path: approach progress at lift onset median {np.median(s_m[pre]):.2f}; z_ref vs actual z (approach, held-out) RMSE "
    f"{np.sqrt(((zr_m - z)[held & (sub == 0)] ** 2).mean()):.3f} (z_g: {np.sqrt(((zg_m - z)[held & (sub == 0)] ** 2).mean()):.3f})")
GOAL["pool2"] = (gp2_m, gr2_m, z, zg_m, zr_m); GOAL["own2"] = (gp2_own, gr2_own, z, zg_own, zr_own)
LAM["goal2"] = 0.1
X["goal2"] = np.concatenate([X["ep_aff_pose"], gp2_m, gr2_m, zg_m - z, zr_m - z, s_m[:, None]], 1)
X_OWN["goal2"] = np.concatenate([X_OWN["ep_aff_pose"], gp2_own, gr2_own, zg_own - z, zr_own - z, s_own[:, None]], 1)
X["aff_rot_pose"] = np.concatenate([X["aff_rot"], zstar], 1)
X["task_scene_pose"] = np.concatenate([X["task_scene"], zstar], 1)
X["aff_rot_pose_self"] = np.concatenate([X["aff_rot"], zself], 1)
if a.usage_check:
    # (2) task-agnostic hand usage, extracted from the demos (approach phase, own episode goal = FK goal of the episode):
    #   progress s = 1 - |goal - wrist| / |goal - wrist at frame 0|; per s bin (NB2):
    #   approach direction  unit (wrist - goal) in the goal wrist frame                        (3)
    #   rotation progress   1 - angle(wrist, goal) / angle at frame 0                         (1)  arm coordination
    #   finger closure      1 - |z - z_g| / |z_0 - z_g|                                         (1)  wrist-finger coordination
    # Per cell: mean curve over its train episodes (held-out cells: all 50, used only as the answer). Question: is a hand's
    # curve the same across tasks (task-agnostic)? Compare, for each held-out cell, two predictions of its curve:
    #   hand-based = mean of the same hand over its other tasks (target hand x source tasks)
    #   task-based = mean of the other hands on the same task (source hands x target task)
    NB2 = 10
    M = rot6d_to_R(gr_own); d = np.linalg.norm(gp_own, axis=1)
    ang_ = np.degrees(np.arccos(np.clip((np.einsum("nii->n", M) - 1) / 2, -1, 1)))
    dirg = -np.einsum("nji,nj->ni", M, gp_own); dirg /= np.maximum(np.linalg.norm(dirg, axis=1, keepdims=True), 1e-6)
    zdist = np.linalg.norm(z - zg_own, axis=1)
    curves = {}
    for s0, e0 in zip(start, end):
        ap = np.arange(s0, e0)[sub[s0:e0] == 0]
        if len(ap) < 20 or d[s0] < 0.05:
            continue
        sp = np.clip(1 - d[ap] / d[s0], 0, 1); b = np.minimum((sp * NB2).astype(int), NB2 - 1)
        rp = 1 - ang_[ap] / max(ang_[s0], 1.0); fp = 1 - zdist[ap] / max(zdist[s0], 1e-3)
        cur = np.full((NB2, 5), np.nan)
        for k in range(NB2):
            m = b == k
            if m.any():
                cur[k] = np.r_[dirg[ap][m].mean(0), rp[m].mean(), fp[m].mean()]
        curves[s0] = (task_of[s0], hand_of[s0], split[s0], cur)
    cellc = {}
    for t in range(len(TASKS)):
        for h in range(len(HANDS)):
            cs = [c for (tt, hh, sp_, c) in curves.values() if tt == t and hh == h and sp_ in ("train", "test")]
            if cs:
                cellc[t, h] = (np.nanmean(np.stack(cs), 0), np.nanmean(np.nanstd(np.stack(cs), 0), 0))
    parts = {"approach direction (deg)": slice(0, 3), "rotation progress": slice(3, 4), "finger closure": slice(4, 5)}

    def dist(c1, c2, sl):
        if sl.start == 0:   # angle between mean directions per bin
            u1 = c1[:, sl] / np.linalg.norm(c1[:, sl], axis=1, keepdims=True); u2 = c2[:, sl] / np.linalg.norm(c2[:, sl], axis=1, keepdims=True)
            return float(np.nanmean(np.degrees(np.arccos(np.clip((u1 * u2).sum(1), -1, 1)))))
        return float(np.sqrt(np.nanmean((c1[:, sl] - c2[:, sl]) ** 2)))
    print("\n== (2) hand usage curves: is a hand's curve the same across tasks? (training cells)")
    for nm, sl in parts.items():
        same_hand = [dist(cellc[t1, h][0], cellc[t2, h][0], sl) for h in range(len(HANDS)) for t1 in range(len(TASKS)) for t2 in range(t1 + 1, len(TASKS))
                     if (t1, h) in cellc and (t2, h) in cellc and HELD[TASKS[t1]] != HANDS[h] and HELD[TASKS[t2]] != HANDS[h]]
        same_task = [dist(cellc[t, h1][0], cellc[t, h2][0], sl) for t in range(len(TASKS)) for h1 in range(len(HANDS)) for h2 in range(h1 + 1, len(HANDS))
                     if HELD[TASKS[t]] not in (HANDS[h1], HANDS[h2])]
        print(f"  {nm:26s} same hand, different task {np.mean(same_hand):7.3f} | same task, different hand {np.mean(same_task):7.3f}")
    print("\n== held-out cells: error of the predicted curve (lower = better)")
    print("  cell                      part                       hand-based  task-based")
    for t in range(len(TASKS)):
        h = HANDS.index(HELD[TASKS[t]]); true = cellc[t, h][0]
        hb = np.nanmean(np.stack([cellc[u, h][0] for u in range(len(TASKS)) if u != t]), 0)
        tb = np.nanmean(np.stack([cellc[t, o][0] for o in range(len(HANDS)) if o != h]), 0)
        for nm, sl in parts.items():
            print(f"  {SHORT[TASKS[t]][:12]:12s}:{HELD[TASKS[t]]:8s}   {nm:26s} {dist(hb, true, sl):9.3f}  {dist(tb, true, sl):9.3f}")
    # the last W frames before lift onset only (grasp onset proxy; 60 Hz), time-normalised tau in 10 bins, raw quantities:
    #   approach direction (goal frame), distance to the goal wrist (mm), remaining rotation (deg), finger distance |z - z_g|
    for W_ in a.usage_window:
        Wf = int(round(W_ * 60)); cw2 = {}
        for s0, e0 in zip(start, end):
            on = np.flatnonzero(onset[s0:e0])
            if not len(on) or on[0] < Wf:
                continue
            fr = s0 + on[0] - Wf + np.arange(Wf); b = np.minimum((np.arange(Wf) * NB2) // Wf, NB2 - 1)
            q = np.c_[dirg[fr], d[fr] * 1000, ang_[fr], zdist[fr]]
            cw2.setdefault((task_of[s0], hand_of[s0]), []).append(np.stack([q[b == k].mean(0) for k in range(NB2)]))
        cm = {k: np.mean(np.stack(v), 0) for k, v in cw2.items()}
        prt = {"approach direction (deg)": slice(0, 3), "distance to goal (mm)": slice(3, 4), "remaining rotation (deg)": slice(4, 5),
               "finger distance to z_g": slice(5, 6)}
        print(f"\n== last {W_:.1f} s before lift onset ({Wf} frames): same hand / different task vs same task / different hand (training cells)")
        for nm, sl in prt.items():
            sh = [dist(cm[t1, h], cm[t2, h], sl) for h in range(len(HANDS)) for t1 in range(len(TASKS)) for t2 in range(t1 + 1, len(TASKS))
                  if (t1, h) in cm and (t2, h) in cm and HELD[TASKS[t1]] != HANDS[h] and HELD[TASKS[t2]] != HANDS[h]]
            st = [dist(cm[t, h1], cm[t, h2], sl) for t in range(len(TASKS)) for h1 in range(len(HANDS)) for h2 in range(h1 + 1, len(HANDS))
                  if HELD[TASKS[t]] not in (HANDS[h1], HANDS[h2]) and (t, h1) in cm and (t, h2) in cm]
            print(f"  {nm:26s} same hand {np.mean(sh):8.3f} | same task {np.mean(st):8.3f}")
        print("  held-out cells, error of the predicted curve: hand-based / task-based")
        for t in range(len(TASKS)):
            h = HANDS.index(HELD[TASKS[t]]); true = cm[t, h]
            hb = np.mean(np.stack([cm[u, h] for u in range(len(TASKS)) if u != t and (u, h) in cm]), 0)
            tb = np.mean(np.stack([cm[t, o] for o in range(len(HANDS)) if o != h and (t, o) in cm]), 0)
            print(f"    {SHORT[TASKS[t]][:12]:12s}:{HELD[TASKS[t]]:8s} " + "  ".join(f"{nm.split(' (')[0][:14]:14s} {dist(hb, true, sl):7.2f} / {dist(tb, true, sl):7.2f}" for nm, sl in prt.items()))
    # grasp-centred quantities (user, 2026-11-28): at lift onset and as a function of the distance to the pinch point
    #   grasp posture         z at lift onset (E-h latent; RMS distance)
    #   pinch point in wrist  the episode's pinch point (grasp_points c) in the wrist frame at lift onset (mm; wrist-to-target)
    #   closure vs distance   |z - z_g| per bin of the wrist-to-pinch-point distance (0-150 mm, 15 mm bins), approach phase
    cwp = np.einsum("nij,nj->ni", Ro, ep_c) + obj[:, :3]; pin_w = rel(cwp); dpin = np.linalg.norm(pin_w, axis=1) * 1000
    DB = np.arange(0, 151, 15)
    gq = {}
    for s0, e0 in zip(start, end):
        on = np.flatnonzero(onset[s0:e0])
        if not len(on) or split[s0] not in ("train", "test"):
            continue
        o = s0 + on[0]; ap = np.arange(s0, o)
        cl = np.full(len(DB) - 1, np.nan)
        for k in range(len(DB) - 1):
            m = (dpin[ap] >= DB[k]) & (dpin[ap] < DB[k + 1])
            if m.any():
                cl[k] = zdist[ap][m].mean()
        gq.setdefault((task_of[s0], hand_of[s0]), []).append((z[o], pin_w[o] * 1000, cl))
    G2 = {k: (np.mean([x[0] for x in v], 0), np.mean([x[1] for x in v], 0), np.nanmean(np.stack([x[2] for x in v]), 0),
              np.mean([np.sqrt(((x[0] - np.mean([y[0] for y in v], 0)) ** 2).mean()) for x in v]),
              np.mean([np.linalg.norm(x[1] - np.mean([y[1] for y in v], 0)) for x in v])) for k, v in gq.items()}
    fns = {"grasp posture z (RMS)": lambda A, B: float(np.sqrt(((A[0] - B[0]) ** 2).mean())),
           "pinch point in wrist (mm)": lambda A, B: float(np.linalg.norm(A[1] - B[1])),
           "closure vs distance (|z-z_g|)": lambda A, B: float(np.sqrt(np.nanmean((A[2] - B[2]) ** 2)))}
    print("\n== grasp-centred: same hand / different task vs same task / different hand (training cells); within a cell (episodes)")
    print(f"  within-cell spread: grasp posture {np.mean([v[3] for v in G2.values()]):.3f}, pinch point {np.mean([v[4] for v in G2.values()]):.1f} mm")
    for nm, fn in fns.items():
        sh = [fn(G2[t1, h], G2[t2, h]) for h in range(len(HANDS)) for t1 in range(len(TASKS)) for t2 in range(t1 + 1, len(TASKS))
              if HELD[TASKS[t1]] != HANDS[h] and HELD[TASKS[t2]] != HANDS[h]]
        st = [fn(G2[t, h1], G2[t, h2]) for t in range(len(TASKS)) for h1 in range(len(HANDS)) for h2 in range(h1 + 1, len(HANDS))
              if HELD[TASKS[t]] not in (HANDS[h1], HANDS[h2])]
        print(f"  {nm:30s} same hand {np.mean(sh):8.3f} | same task {np.mean(st):8.3f}")
    print("  held-out cells, error of the prediction: hand-based / task-based")
    for t in range(len(TASKS)):
        h = HANDS.index(HELD[TASKS[t]]); true = G2[t, h]
        hb = [np.mean(np.stack([G2[u, h][j] for u in range(len(TASKS)) if u != t]), 0) if j < 2 else
              np.nanmean(np.stack([G2[u, h][j] for u in range(len(TASKS)) if u != t]), 0) for j in range(3)]
        tb = [np.mean(np.stack([G2[t, o][j] for o in range(len(HANDS)) if o != h]), 0) if j < 2 else
              np.nanmean(np.stack([G2[t, o][j] for o in range(len(HANDS)) if o != h]), 0) for j in range(3)]
        print(f"    {SHORT[TASKS[t]][:12]:12s}:{HELD[TASKS[t]]:8s} " + "  ".join(f"{nm.split(' (')[0][:16]:16s} {fn(hb, true):7.3f} / {fn(tb, true):7.3f}" for nm, fn in fns.items()))
    print("  closure vs distance curve per hand (mean over its training tasks; |z-z_g| at 0-15, 15-30, ... 135-150 mm):")
    for h in range(len(HANDS)):
        cs = np.stack([G2[t, h][2] for t in range(len(TASKS)) if HELD[TASKS[t]] != HANDS[h]])
        print(f"    {HANDS[h]:8s} " + " ".join(f"{x:5.3f}" for x in np.nanmean(cs, 0)) + f"   task spread {np.nanmean(np.nanstd(cs, 0)):.3f}")
    # affordance-relative (user, 2026-11-28): the reference is the hand-agnostic affordance point on the object (`contact`:
    # the task's grasp-region centre pooled over the hands without the task's held-out hand; the same point for every hand),
    # not the hand's own pinch midpoint. Measured: that point in the wrist frame (where the wrist is relative to the target)
    #   at lift onset (mm), over the last 1 s before lift onset (10 time bins, mm), and finger distance |z - z_g| per bin of
    #   the wrist-to-affordance distance (0-200 mm, 20 mm bins; approach phase).
    affw = rel(contact) * 1000; daff = np.linalg.norm(affw, axis=1); DB2 = np.arange(0, 201, 20); W1 = 60
    aq = {}
    for s0, e0 in zip(start, end):
        on = np.flatnonzero(onset[s0:e0])
        if not len(on) or on[0] < W1 or split[s0] not in ("train", "test"):
            continue
        o = s0 + on[0]; ap = np.arange(s0, o); fr = o - W1 + np.arange(W1); bb = (np.arange(W1) * 10) // W1
        cl = np.full(len(DB2) - 1, np.nan)
        for k in range(len(DB2) - 1):
            m = (daff[ap] >= DB2[k]) & (daff[ap] < DB2[k + 1])
            if m.any():
                cl[k] = zdist[ap][m].mean()
        aq.setdefault((task_of[s0], hand_of[s0]), []).append((affw[o], np.stack([affw[fr][bb == k].mean(0) for k in range(10)]), cl))
    A2 = {k: (np.mean([x[0] for x in v], 0), np.mean([x[1] for x in v], 0), np.nanmean(np.stack([x[2] for x in v]), 0),
              np.mean([np.linalg.norm(x[0] - np.mean([y[0] for y in v], 0)) for x in v])) for k, v in aq.items()}
    fa = {"affordance in wrist at onset (mm)": lambda A, B: float(np.linalg.norm(A[0] - B[0])),
          "affordance in wrist, last 1 s (mm)": lambda A, B: float(np.linalg.norm(A[1] - B[1], axis=1).mean()),
          "closure vs affordance distance": lambda A, B: float(np.sqrt(np.nanmean((A[2] - B[2]) ** 2)))}
    print("\n== affordance-relative wrist (reference = the hand-agnostic affordance point of the task)")
    print(f"  within-cell spread at onset: {np.mean([v[3] for v in A2.values()]):.1f} mm")
    for nm, fn in fa.items():
        sh = [fn(A2[t1, h], A2[t2, h]) for h in range(len(HANDS)) for t1 in range(len(TASKS)) for t2 in range(t1 + 1, len(TASKS))
              if HELD[TASKS[t1]] != HANDS[h] and HELD[TASKS[t2]] != HANDS[h]]
        st = [fn(A2[t, h1], A2[t, h2]) for t in range(len(TASKS)) for h1 in range(len(HANDS)) for h2 in range(h1 + 1, len(HANDS))
              if HELD[TASKS[t]] not in (HANDS[h1], HANDS[h2])]
        print(f"  {nm:36s} same hand {np.mean(sh):8.2f} | same task {np.mean(st):8.2f}")
    print("  held-out cells, error of the prediction: hand-based / task-based")
    for t in range(len(TASKS)):
        h = HANDS.index(HELD[TASKS[t]]); true = A2[t, h]
        hb = [np.nanmean(np.stack([A2[u, h][j] for u in range(len(TASKS)) if u != t]), 0) for j in range(3)]
        tb = [np.nanmean(np.stack([A2[t, o][j] for o in range(len(HANDS)) if o != h]), 0) for j in range(3)]
        print(f"    {SHORT[TASKS[t]][:12]:12s}:{HELD[TASKS[t]]:8s} " + "  ".join(f"{nm.split(' (')[0][:22]:22s} {fn(hb, true):7.2f} / {fn(tb, true):7.2f}" for nm, fn in fa.items()))
    print("  affordance point in the wrist frame at onset, per hand (mean over its training tasks, mm) and task spread:")
    for h in range(len(HANDS)):
        P = np.stack([A2[t, h][0] for t in range(len(TASKS)) if HELD[TASKS[t]] != HANDS[h]])
        print(f"    {HANDS[h]:8s} [{P.mean(0)[0]:6.1f} {P.mean(0)[1]:6.1f} {P.mean(0)[2]:6.1f}]  |{np.linalg.norm(P.mean(0)):5.1f}|  spread {np.linalg.norm(P - P.mean(0), axis=1).mean():5.1f}")
    np.savez(f"{a.out}/usage_curves.npz", **{f"{t}_{h}": c[0] for (t, h), c in cellc.items()})
    log("USAGE CHECK DONE")
    sys.exit(0)
if a.export_m2:
    # assets of the goal-directed M2 for the simulator (m2_policy.py): what a held-out cell's policy needs besides its state
    # (other hands' grasp affordance per task, the hand mount offsets, the task tool points), plus check rows: raw inputs,
    # the features this script built and the targets, so m2_policy.py can be verified to rebuild the same inputs.
    os.makedirs(a.export_m2, exist_ok=True)
    A = {"hands": np.array(HANDS), "tasks": np.array(TASKS), "held": np.array([HELD[t] for t in TASKS]), "H": H,
         "off_p": OFF_P, "off_r": OFF_R, "quat_order": order}
    if a.fk_offsets:   # m2_policy.py uses the held-out cell's FK offset when present
        A["cell_off_p"], A["cell_off_r"] = FKO["held_off_p"], FKO["held_off_r"]
    for ti, t in enumerate(TASKS):
        r0 = np.flatnonzero((task_of == ti) & held)[0]
        A[f"{ti}_c"], A[f"{ti}_n"], A[f"{ti}_ax"], A[f"{ti}_zg"] = pool_c[r0], pool_n[r0], pool_ax[r0], pool_zg[r0]
        A[f"{ti}_tool"] = np.asarray(meta["tasks"][SHORT[t]]["tool_pt_obj_m"], np.float64)
    np.savez(f"{a.export_m2}/m2_assets.npz", **A)
    rng = np.random.default_rng(0)
    rows = np.r_[np.flatnonzero(held & (FI == 0)), rng.choice(np.flatnonzero(held), 2000, replace=False)]
    np.savez(f"{a.export_m2}/m2_check.npz", rows=rows, S=S[rows], obj=obj[rows], target=target[rows], sub=sub[rows],
             hand=hand_of[rows], task=task_of[rows], ep=EP[rows], fi=FI[rows], X=X["goal"][rows], Y=Y[rows],
             **{f"goal{i}": q[rows] for i, q in enumerate(GOAL["pool"])})
    # per-episode table at lift onset for fk_offset.py: wrist pose in the object frame, own grasp latent, cell / episode ids
    oi = np.flatnonzero(onset)
    Wo = np.tile(np.eye(4), (len(oi), 1, 1)); Wo[:, :3, :3] = np.einsum("nji,njk->nik", Ro[oi], R[oi])
    Wo[:, :3, 3] = np.einsum("nji,nj->ni", Ro[oi], p[oi] - obj[oi, :3])
    np.savez(f"{a.export_m2}/ep_table.npz", task=task_of[oi], hand=hand_of[oi], ep=ep_in_cell[oi], W=Wo, zg=z[oi],
             split=split[oi], hands=np.array(HANDS), tasks=np.array([SHORT[t] for t in TASKS]),
             pool_zg=np.stack([A[f"{ti}_zg"] for ti in range(len(TASKS))]), held=np.array([HELD[t] for t in TASKS]))
    log(f"exported M2 assets and {len(rows)} check rows -> {a.export_m2}")
if a.check_only:
    sys.exit(0)

# ---------------------------------------------------------------- training
tr = split == "train"
ym, ys = Y[tr].mean(0), Y[tr].std(0) + 1e-6


I6 = torch.tensor(R_to_rot6d(np.eye(3)), dtype=torch.float32)
YM, YS = torch.tensor(ym, dtype=torch.float32).view(H, 41), torch.tensor(ys, dtype=torch.float32).view(H, 41)


class GoalM2(torch.nn.Module):
    """Goal-directed hand-usage module: per-step progress toward the affordance goal + a penalised residual (normalised units)."""

    def __init__(self, body, lam, coupled=False):
        super().__init__(); self.body, self.lam, self.res_pen, self.coupled = body, lam, torch.tensor(0.), coupled

    def forward(self, xb, gpos, grot, zt, zg, zr=None):
        nc = 3 if zr is None else 4
        out = self.body(xb); co = out[:, :nc * H].view(-1, H, nc); rn = out[:, nc * H:].view(-1, H, 41); r = rn * YS
        pos = co[..., 0:1] * gpos[:, None] + r[..., :3]
        rot = I6 + co[..., 1:2] * (grot - I6)[:, None] + r[..., 3:9]
        a_k = co[..., 0:1] + co[..., 2:3] if self.coupled else co[..., 2:3]    # coupled: finger progress = wrist progress + d
        zz = zt[:, None] + a_k * (zg - zt)[:, None] + r[..., 9:]
        if zr is not None:
            zz = zz + co[..., 3:4] * (zr - zt)[:, None]
        self.res_pen = (rn ** 2).mean() + ((co[..., 2] ** 2).mean() if self.coupled else 0.0)
        return ((torch.cat([pos, rot, zz], -1) - YM) / YS).reshape(len(xb), -1)


def evaluate(pred_n, m):
    """pred_n: normalised predictions for rows m -> metrics (wrist pos mm at the chunk end and over the chunk, rot deg, z RMSE)."""
    P = (pred_n * ys + ym).reshape(-1, H, 41); T = Y[m].reshape(-1, H, 41)
    dp = np.linalg.norm(P[..., :3] - T[..., :3], axis=-1) * 1000
    Rp = rot6d_to_R(P[..., 3:9]); Rt = rot6d_to_R(T[..., 3:9])
    cosang = np.clip((np.einsum("nkij,nkij->nk", Rp, Rt) - 1) / 2, -1, 1)
    return {"pos_end_mm": float(dp[:, -1].mean()), "pos_mean_mm": float(dp.mean()),
            "rot_mean_deg": float(np.degrees(np.arccos(cosang)).mean()),
            "z_rmse": float(np.sqrt(((P[..., 9:] - T[..., 9:]) ** 2).mean()))}


def groups():
    g = {"val": split == "val", "test": split == "test"}
    for t in TASKS:
        g[f"test_{SHORT[t]}:{HELD[t]}"] = (split == "test") & (task_of == TASKS.index(t))
    g["test_approach"] = (split == "test") & (sub == 0)
    g["test_after_lift"] = (split == "test") & (sub == 1)
    return g


G = groups()
results = {"static": {}}
static = np.concatenate([np.zeros((len(df), H, 3)), np.tile(R_to_rot6d(np.eye(3)), (len(df), H, 1)),
                         np.repeat(z[:, None], H, 1)], 2).reshape(len(df), -1)
for g, m in G.items():
    results["static"][g] = evaluate((static[m] - ym) / ys, m)

curves = []
for v in a.variants.split(","):
    seed_everything(SEED)
    x = X[v]; xm, xs = x[tr].mean(0), x[tr].std(0) + 1e-6
    xt = torch.tensor((x - xm) / xs, dtype=torch.float32); yt = torch.tensor((Y - ym) / ys, dtype=torch.float32)
    W = a.width
    Dp = a.dropout
    nout = Y.shape[1] + ((4 if v == "goal2" else 3) * H if v in LAM else 0)
    body = torch.nn.Sequential(torch.nn.Linear(x.shape[1], W), torch.nn.GELU(), torch.nn.Dropout(Dp), torch.nn.Linear(W, W),
                               torch.nn.GELU(), torch.nn.Dropout(Dp), torch.nn.Linear(W, W), torch.nn.GELU(), torch.nn.Dropout(Dp),
                               torch.nn.Linear(W, nout))
    net = GoalM2(body, LAM[v], v in COUPLED) if v in LAM else body
    goal_t = {k: tuple(torch.tensor(q, dtype=torch.float32) for q in g4) for k, g4 in GOAL.items()} if v in LAM else None

    def run(xb, rows, which="pool"):
        return net(xb, *(q[rows] for q in goal_t[which + ("2" if v == "goal2" else "")])) if v in LAM else net(xb)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    best = (float("inf"), 0, None)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    tri = torch.tensor(np.flatnonzero(tr)); g = torch.Generator().manual_seed(SEED)
    for step in range(1, a.steps + 1):
        b = tri[torch.randint(len(tri), (a.batch,), generator=g)]
        loss = ((run(xt[b], b) - yt[b]) ** 2).mean() + (net.lam * net.res_pen if v in LAM else 0)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            net.eval()
            with torch.no_grad():
                vm = np.flatnonzero(G["val"]); tm = np.flatnonzero(G["test"])
                lv = float(((run(xt[vm], vm) - yt[vm]) ** 2).mean()); lt = float(((run(xt[tm], tm) - yt[tm]) ** 2).mean())
            net.train()
            curves.append((step, v, float(loss), lv, lt))
            if lv < best[0]:
                best = (lv, step, {k: t.clone() for k, t in net.state_dict().items()})
            if step % 1000 == 0 or step == a.steps:
                log(f"{v:10s} step {step:6d} train {float(loss):.4f} val {lv:.4f} test {lt:.4f}")
    net.load_state_dict(best[2]); log(f"{v:10s} kept step {best[1]} (val {best[0]:.4f})")
    net.eval(); results[v] = {"best_step": {"step": best[1], "val_loss": best[0]}}
    with torch.no_grad():
        for gname, m in G.items():
            results[v][gname] = evaluate(run(xt[np.flatnonzero(m)], np.flatnonzero(m)).numpy(), m)
        if v in X_OWN:   # held-out rows with their own episode affordance (perfect M1, leaks)
            xo = torch.tensor((X_OWN[v] - xm) / xs, dtype=torch.float32)
            for gname in ("test", "test_approach", "test_after_lift") + tuple(f"test_{SHORT[t]}:{HELD[t]}" for t in TASKS):
                m = G[gname]; results[v][gname.replace("test", "test_own", 1)] = evaluate(run(xo[np.flatnonzero(m)], np.flatnonzero(m), "own").numpy(), m)
    torch.save({"state_dict": net.state_dict(), "xm": xm, "xs": xs, "ym": ym, "ys": ys, "inputs": v}, f"{a.out}/model_{v}.pt")

# ---------------------------------------------------------------- outputs
json.dump(results, open(f"{a.out}/results.json", "w"), indent=1)
with open(f"{a.out}/metrics.csv", "w") as f:
    f.write("step,split,metric,value\n")
    for step, v, lo, lv, lt in curves:
        f.write(f"{step},train,{v}/loss,{lo:.6f}\n{step},val,{v}/loss,{lv:.6f}\n{step},test,{v}/loss,{lt:.6f}\n")
    for v, r in results.items():
        st = r.get("best_step", {}).get("step", 0)
        for gname, ms in r.items():
            if gname == "best_step":
                continue
            for k, val in ms.items():
                f.write(f"{st},{gname},{v}/{k},{val:.6f}\n")
cfg = dict(vars(a), seed=SEED, held_out={SHORT[t]: h for t, h in HELD.items()}, quat_order=order,
           frames={s: int((split == s).sum()) for s in ("train", "val", "test")})
json.dump(cfg, open(f"{a.out}/config.json", "w"), indent=1)
hdr = ["variant", "kept step", "val pos_end", "test pos_end", "test pos_mean", "test rot", "test z_rmse", "approach pos_end", "after-lift pos_end"] + [f"{SHORT[t]}:{HELD[t]} pos_end" for t in TASKS]
print("\n" + " | ".join(hdr))
for v, r in results.items():
    print(" | ".join([v, str(r.get("best_step", {}).get("step", "-")), f"{r['val']['pos_end_mm']:.1f}", f"{r['test']['pos_end_mm']:.1f}", f"{r['test']['pos_mean_mm']:.1f}",
                      f"{r['test']['rot_mean_deg']:.2f}", f"{r['test']['z_rmse']:.3f}",
                      f"{r['test_approach']['pos_end_mm']:.1f}", f"{r['test_after_lift']['pos_end_mm']:.1f}"]
                     + [f"{r[f'test_{SHORT[t]}:{HELD[t]}']['pos_end_mm']:.1f}" for t in TASKS]))
for v, r in results.items():
    if "test_own" in r:
        print(f"{v} with the held-out rows' OWN episode affordance: test pos_end {r['test_own']['pos_end_mm']:.1f}, z_rmse "
              f"{r['test_own']['z_rmse']:.3f}, approach {r['test_own_approach']['pos_end_mm']:.1f}, after-lift {r['test_own_after_lift']['pos_end_mm']:.1f}, "
              + ", ".join(f"{SHORT[t]}:{HELD[t]} {r[f'test_own_{SHORT[t]}:{HELD[t]}']['pos_end_mm']:.1f}" for t in TASKS))
log("ALL DONE")
