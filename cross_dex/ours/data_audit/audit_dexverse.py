"""DexVerse teleop data audit for the hand x task factorized design (2026-12-01).
python audit_dexverse.py <teleop_pkl_bs1 root> <out.json>   (lerobot env, numpy/scipy only)

A scene   : same file seed + same reset_id -> same initial object pose across hands?  object pose spread over episodes.
B source  : wrist trajectory distance, same reset_id across hands vs same hand across episodes (independent teleop?).
C phase   : object-move onset (object displaced > 3 cm) as fraction of episode, episode length per cell.
D grasp   : wrist position in object frame at move onset: spread within hand vs across hand means.
"""
import glob
import json
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT, OUT = sys.argv[1], sys.argv[2]
files = [f for r in ROOT.split(',') for f in sorted(glob.glob(f'{r}/*/*/*.pkl')) if '_merged_sources' not in f]   # later roots win
cells = {}
for f in files:
    d = pickle.load(open(f, 'rb'))
    if int(d['num_episodes']) != 50:
        continue
    key = (d['task'], d['robot_type'])
    cells[key] = (f, d)          # later files (sorted by name/date) win
res = {'cells': {f'{t}/{h}': os.path.basename(f) for (t, h), (f, _) in cells.items()}}


def trans_idx(d):
    """indices of the right wrist x/y/z translation joints, by name (joint order differs per robot)."""
    al = d['action_layout']
    al = eval(al) if isinstance(al, str) else al
    names = list(al['robot_joint_names'])
    for cand in (['right_wrist_trans_x', 'right_wrist_trans_y', 'right_wrist_trans_z'], ['right_x_joint', 'right_y_joint', 'right_z_joint'],
                 ['rh_x_translation_joint', 'rh_y_translation_joint', 'rh_z_translation_joint'],
                 ['x_translation_joint', 'y_translation_joint', 'z_translation_joint']):
        if all(c in names for c in cand):
            return [names.index(c) for c in cand]
    raise KeyError(names[:12])


def wpos(st, idx):
    """right wrist position in world: root position + root rotation * translation joints"""
    a = st['articulation']['robot']
    root = np.asarray(a['root_pose'])[0]
    q = np.asarray(a['joint_position'])[0]
    return root[:3] + R.from_quat(root[3:7], scalar_first=True).apply(q[idx])


def opose(st):
    return np.asarray(st['rigid_object']['object']['root_pose'])[0] if 'object' in st['rigid_object'] else None


def resample(x, n=100):
    t = np.linspace(0, 1, len(x)); u = np.linspace(0, 1, n)
    return np.stack([np.interp(u, t, x[:, k]) for k in range(x.shape[1])], 1)


per = {}
for (t, h), (f, d) in cells.items():
    eps = {}
    idx = trans_idx(d)
    roots = set()
    for e in d['episodes']:
        S = e['states']
        w = np.array([wpos(s, idx) for s in S])
        roots.add(tuple(np.round(np.asarray(S[0]['articulation']['robot']['root_pose'])[0], 3)))
        o = np.array([opose(s) for s in S]) if opose(S[0]) is not None else None
        onset = None
        if o is not None and len(o) > 20:
            # object settles after reset (kettle/mug drop onto the table): baseline = pose at frame 15
            base = o[15, :3]
            disp = np.maximum(o[15:, 2] - base[2], 0) + 0 * np.linalg.norm(o[15:, :2] - base[:2], axis=1)
            moved = np.nonzero((o[15:, 2] - base[2] > 0.03) | (np.linalg.norm(o[15:, :2] - base[:2], axis=1) > 0.05))[0]
            onset = int(moved[0]) + 15 if len(moved) else None
        eps[int(e['reset_id'])] = dict(w=resample(w), wraw=w, o0=opose(e['initial_state']) if 'object' in e['initial_state']['rigid_object'] else None,
                                      onset=onset, T=len(S), merged='merged' in f, ob=o)
    per[(t, h)] = eps
    print('loaded', t, h, 'root poses', roots, flush=True)

tasks = sorted({t for t, _ in per})
scene, src, phase, grasp = {}, {}, {}, {}
for t in tasks:
    hands = sorted(h for tt, h in per if tt == t)
    diffs, n_common = [], []
    for i, h1 in enumerate(hands):
        for h2 in hands[i + 1:]:
            common = set(per[(t, h1)]) & set(per[(t, h2)])
            n_common.append(len(common))
            for r in common:
                a, b = per[(t, h1)][r]['o0'], per[(t, h2)][r]['o0']
                if a is not None and b is not None:
                    diffs.append(float(np.linalg.norm(a[:3] - b[:3])))
    # same scene set but different order? nearest initial object pose in the other hand's file
    nn = []
    for i, h1 in enumerate(hands):
        for h2 in hands[i + 1:]:
            A = np.array([e['o0'][:3] for e in per[(t, h1)].values() if e['o0'] is not None])
            B = np.array([e['o0'][:3] for e in per[(t, h2)].values() if e['o0'] is not None])
            if len(A) and len(B):
                nn += np.linalg.norm(A[:, None] - B[None], axis=2).min(1).tolist()
    nn_rep = dict(median=float(np.median(nn)), frac_below_1mm=float(np.mean(np.array(nn) < 1e-3))) if nn else None
    spread = [float(np.linalg.norm(np.array([e['o0'][:3] for e in per[(t, h)].values() if e['o0'] is not None]).std(0)))
              for h in hands if any(e['o0'] is not None for e in per[(t, h)].values())]
    scene[t] = dict(hands=hands, common_reset_ids_per_hand_pair_median=float(np.median(n_common)),
                    obj_init_pos_diff_same_reset_id_cross_hand_m=dict(median=float(np.median(diffs)) if diffs else None,
                                                                     frac_below_1mm=float(np.mean(np.array(diffs) < 1e-3)) if diffs else None),
                    obj_init_pos_nearest_episode_in_other_hand_m=nn_rep,
                    obj_init_pos_std_over_episodes_m=float(np.mean(spread)) if spread else None,
                    merged_files=[h for h in hands if next(iter(per[(t, h)].values()))['merged']])
    # B
    cross, within = [], []
    for i, h1 in enumerate(hands):
        for h2 in hands[i + 1:]:
            for r in set(per[(t, h1)]) & set(per[(t, h2)]):
                cross.append(float(np.linalg.norm(per[(t, h1)][r]['w'] - per[(t, h2)][r]['w'], axis=1).mean()))
    for h in hands:
        ks = sorted(per[(t, h)])[:20]
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                within.append(float(np.linalg.norm(per[(t, h)][ks[i]]['w'] - per[(t, h)][ks[j]]['w'], axis=1).mean()))
    src[t] = dict(wrist_traj_dist_same_reset_cross_hand_m=float(np.median(cross)) if cross else None,
                  wrist_traj_dist_same_hand_cross_episode_m=float(np.median(within)))
    # C
    for h in hands:
        on = [e['onset'] / e['T'] for e in per[(t, h)].values() if e['onset'] is not None]
        Ts = [e['T'] for e in per[(t, h)].values()]
        phase[f'{t}/{h}'] = dict(steps_min_med_max=[int(min(Ts)), int(np.median(Ts)), int(max(Ts))],
                                 move_onset_frac_median=float(np.median(on)) if on else None,
                                 move_onset_frac_iqr=[float(np.percentile(on, 25)), float(np.percentile(on, 75))] if on else None,
                                 eps_without_move=sum(e['onset'] is None for e in per[(t, h)].values()))
    # D wrist position in object frame at onset (Isaac root_pose = xyz + wxyz)
    means, within_sp, by_hand = {}, [], {}
    for h in hands:
        v = []
        for e in per[(t, h)].values():
            if e['onset'] is None:
                continue
            k = max(e['onset'] - 1, 0)
            o = e['ob'][k]
            Rw = R.from_quat(o[3:7], scalar_first=True)
            v.append(Rw.inv().apply(e['wraw'][k] - o[:3]))
        if v:
            v = np.array(v); means[h] = v.mean(0); within_sp.append(float(np.linalg.norm(v - v.mean(0), axis=1).mean()))
            by_hand[h] = np.round(v.mean(0) * 100, 1).tolist()
    if not means:
        continue
    hm = np.array(list(means.values()))
    grasp[t] = dict(wrist_in_obj_frame_within_hand_spread_m=float(np.mean(within_sp)),
                    wrist_in_obj_frame_across_hand_means_spread_m=float(np.linalg.norm(hm - hm.mean(0), axis=1).mean()) if len(hm) > 1 else None,
                    wrist_in_obj_frame_mean_by_hand_cm=by_hand)
# same hand cross task: wrist approach direction (unit vector from wrist to object at onset, world frame)
appr = defaultdict(dict)
for (t, h), eps in per.items():
    v = []
    for e in eps.values():
        if e['onset'] is None:
            continue
        k = max(e['onset'] - 1, 0)
        dvec = e['ob'][k][:3] - e['wraw'][k]
        v.append(dvec / max(np.linalg.norm(dvec), 1e-9))
    if v:
        appr[h][t] = np.mean(v, 0) / max(np.linalg.norm(np.mean(v, 0)), 1e-9)


def angd(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


sh, ch = [], []
for h in appr:
    ts = sorted(appr[h])
    for i in range(len(ts)):
        for j in range(i + 1, len(ts)):
            sh.append(angd(appr[h][ts[i]], appr[h][ts[j]]))
for t in tasks:
    hs = [h for h in appr if t in appr[h]]
    for i in range(len(hs)):
        for j in range(i + 1, len(hs)):
            ch.append(angd(appr[hs[i]][t], appr[hs[j]][t]))
grasp['approach_dir_deg_same_hand_cross_task_median'] = float(np.median(sh))
grasp['approach_dir_deg_cross_hand_same_task_median'] = float(np.median(ch))
res.update(scene=scene, source=src, phase=phase, grasp=grasp)
open(OUT, 'w').write(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float))
