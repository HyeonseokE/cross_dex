"""DexJoCo-X data audit for the hand x task factorized design (2026-12-01, user: "데이터 관련된 모든 점검").
Run from the DexJoCo-X root with envs/dexjoco/main python:  python audit_dexjoco.py <training_v1> <out.json> [n_sim_scenes]

A scene   : same scene_id -> same seed / same initial object poses across hands? object size per hand? scene randomization?
B source  : are hands' wrist (TCP) trajectories in the same scene near-identical (one source demo retargeted) or independent?
C phase   : finger closing/opening events per episode, first-close time, episode length per cell.
D grasp   : at first close, wrist orientation / finger pose / TCP offset in object frame; same-hand-cross-task vs cross-hand-same-task.
E quality : episodes per cell, release VERIFICATION summary.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, 'evaluation')
D = Path(sys.argv[1]); OUT = Path(sys.argv[2]); NSIM = int(sys.argv[3]) if len(sys.argv) > 3 else 10
TASKS = ['hammer_nail', 'pick_bucket', 'single_hand_hanoi', 'bimanual_microwave_cook', 'bimanual_photograph', 'bimanual_unlock_ipad']
HANDS = ['allegro', 'inspire', 'leap', 'linkerhand_l20', 'sharpa_wave', 'wuji', 'xhand']
res = {}
man = {t: json.load(open(D / 'bundle/manifests' / f'{t}.json')) for t in TASKS}

# ---------- E quality + A seeds ----------
cells = {}
for t in TASKS:
    for h in HANDS:
        rows = sorted([r for r in man[t] if r['hand'] == h], key=lambda r: r['scene_id'])
        cells[(t, h)] = rows
res['episodes_per_cell'] = {f'{t}/{h}': len(cells[(t, h)]) for t in TASKS for h in HANDS}
res['steps_per_cell'] = {f'{t}/{h}': [int(np.min([r['steps'] for r in cells[(t, h)]])), int(np.median([r['steps'] for r in cells[(t, h)]])),
                                      int(np.max([r['steps'] for r in cells[(t, h)]]))] for t in TASKS for h in HANDS}
seed_same = {}
for t in TASKS:
    by_scene = defaultdict(set)
    for h in HANDS:
        for r in cells[(t, h)]:
            by_scene[r['scene_id']].add(r['seed'])
    seed_same[t] = dict(scenes=len(by_scene), scenes_same_seed_all_hands=sum(len(v) == 1 for v in by_scene.values()),
                        distinct_seeds=len({s for v in by_scene.values() for s in v}))
res['seed_same_across_hands'] = seed_same
try:
    res['verification'] = json.load(open(D / 'metadata/VERIFICATION.json'))
    if isinstance(res['verification'], dict):
        res['verification'] = {k: v for k, v in res['verification'].items() if not isinstance(v, (list, dict)) or len(json.dumps(v)) < 400}
except Exception as e:
    res['verification'] = str(e)

# ---------- A objects in sim ----------
from runtime import Runtime


def objects(rt):
    M, d = rt.m, rt.d
    out = {}
    for j in range(M.njnt):
        if M.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        b = M.jnt_bodyid[j]; a = M.jnt_qposadr[j]
        name = M.body(b).name
        geoms = [g for g in range(M.ngeom) if M.geom_bodyid[g] == b]
        # object size: bounding radius of its geoms (rbound) max, and total mass
        out[name] = dict(qpos=d.qpos[a:a + 7].copy(), rbound=float(max([M.geom_rbound[g] for g in geoms] or [0])),
                         mass=float(M.body_subtreemass[b]))
    return out


obj = {}   # (t,h,scene) -> objects
for t in TASKS:
    for h in HANDS:
        for r in cells[(t, h)][:NSIM]:
            rt = Runtime(t, h, r['seed'], 'arm40_v1', 'native', render=False)
            obj[(t, h, r['scene_id'])] = objects(rt)
            rt.close()
    print('sim objects', t, flush=True)
scene_rep = {}
for t in TASKS:
    pos_diff, size_rel, names_mismatch, scene_spread = [], defaultdict(list), 0, defaultdict(list)
    scenes = [r['scene_id'] for r in cells[(t, HANDS[0])][:NSIM]]
    for s in scenes:
        ref = obj[(t, HANDS[0], s)]
        for h in HANDS[1:]:
            o = obj.get((t, h, s))
            if o is None:
                continue
            if set(o) != set(ref):
                names_mismatch += 1
                continue
            for n in ref:
                pos_diff.append(float(np.linalg.norm(o[n]['qpos'][:3] - ref[n]['qpos'][:3])))
    for h in HANDS:
        for n in obj[(t, h, scenes[0])]:
            size_rel[n].append(obj[(t, h, scenes[0])][n]['rbound'])
            p = np.array([obj[(t, h, s)][n]['qpos'][:3] for s in scenes if n in obj[(t, h, s)]])
            scene_spread[n].append(float(np.linalg.norm(p.std(0))))
    scene_rep[t] = dict(max_obj_pos_diff_across_hands_m=float(max(pos_diff) if pos_diff else -1),
                        object_name_mismatch=names_mismatch,
                        object_rbound_by_hand={n: dict(zip(HANDS, np.round(v, 4).tolist())) for n, v in size_rel.items()},
                        object_rbound_max_over_min={n: float(max(v) / max(min(v), 1e-9)) for n, v in size_rel.items()},
                        object_pos_std_over_scenes_m={n: float(np.mean(v)) for n, v in scene_spread.items()})
res['scene'] = scene_rep

# ---------- B, C, D from demos ----------
def load(r):
    z = np.load(D / 'bundle' / r['tensor'])
    return z


def ctrl_range(t, h):
    c = json.load(open(D / 'bundle/episodes' / t / h / 'scene_000/contract.json'))
    return {s: np.array(v) for s, v in c['actuator_ranges'].items() if v}


def closure(act, rng):
    q = act[:, 6:6 + len(rng)]
    return ((q - rng[:, 0]) / np.maximum(rng[:, 1] - rng[:, 0], 1e-6)).clip(0, 1)


def events(c, hi=.5, lo=.35):
    """hysteresis close/open events on mean closure; returns list of (frame, 'close'|'open')"""
    m = c.mean(1)
    span = m.max() - m.min()
    if span < 0.1:
        return [], m
    th_hi, th_lo = m.min() + hi * span, m.min() + lo * span
    st, ev = m[0] > th_hi, []
    for i, v in enumerate(m):
        if not st and v > th_hi:
            st = True; ev.append((i, 'close'))
        elif st and v < th_lo:
            st = False; ev.append((i, 'open'))
    return ev, m


def resample(x, n=100):
    t = np.linspace(0, 1, len(x)); u = np.linspace(0, 1, n)
    return np.stack([np.interp(u, t, x[:, k]) for k in range(x.shape[1])], 1)


phase, traj, grasp = {}, {}, {}
for t in TASKS:
    side_arms = [('right', 0), ('left', 1)] if t.startswith('bimanual') else [('right', 0)]
    for h in HANDS:
        rng = ctrl_range(t, h)
        ev_n, first_close, closes = [], [], []
        for r in cells[(t, h)]:
            z = load(r)
            T = len(z['action'])
            for side, arm in side_arms:
                if side not in rng:
                    continue
                c = closure(z['action'][:, arm], rng[side])
                ev, _ = events(c)
                nc = sum(e[1] == 'close' for e in ev)
                closes.append(nc)
                fc = next((e[0] for e in ev if e[1] == 'close'), None)
                if side == 'right':
                    traj[(t, h, r['scene_id'])] = resample(z['state'][:, arm, :3])
                    if fc is not None:
                        first_close.append(fc / T)
                        grasp[(t, h, r['scene_id'])] = dict(pos=z['state'][fc, arm, :3], quat=z['state'][fc, arm, 3:7],
                                                           fing=c[fc], frac=fc / T)
        phase[f'{t}/{h}'] = dict(closes_per_ep_mode=int(np.bincount(closes).argmax()) if closes else -1,
                                 closes_per_ep_hist=np.bincount(closes).tolist() if closes else [],
                                 first_close_frac_median=float(np.median(first_close)) if first_close else -1,
                                 first_close_frac_iqr=[float(np.percentile(first_close, 25)), float(np.percentile(first_close, 75))] if first_close else [])
    print('demos', t, flush=True)
res['phase'] = phase


def mdist(a, b):
    return float(np.linalg.norm(a - b, axis=1).mean())


src = {}
for t in TASKS:
    same_scene_cross_hand, same_hand_cross_scene = [], []
    scenes = [r['scene_id'] for r in cells[(t, HANDS[0])]]
    for s in scenes:
        for i, h1 in enumerate(HANDS):
            for h2 in HANDS[i + 1:]:
                if (t, h1, s) in traj and (t, h2, s) in traj:
                    same_scene_cross_hand.append(mdist(traj[(t, h1, s)], traj[(t, h2, s)]))
    for h in HANDS:
        for i, s1 in enumerate(scenes[:20]):
            for s2 in scenes[i + 1:20]:
                if (t, h, s1) in traj and (t, h, s2) in traj:
                    same_hand_cross_scene.append(mdist(traj[(t, h, s1)], traj[(t, h, s2)]))
    src[t] = dict(tcp_traj_dist_same_scene_cross_hand_m=float(np.median(same_scene_cross_hand)),
                  tcp_traj_dist_same_hand_cross_scene_m=float(np.median(same_hand_cross_scene)),
                  frac_cross_hand_pairs_below_1cm=float(np.mean(np.array(same_scene_cross_hand) < .01)))
res['source'] = src


def ang(q1, q2):
    return float(np.degrees((R.from_quat(q1, scalar_first=True).inv() * R.from_quat(q2, scalar_first=True)).magnitude()))


SINGLE = TASKS[:3]
g = {}
# wrist orientation at first close: same hand diff task (diff scenes ok: orientation is task-driven) vs diff hand same task same scene
same_hand_cross_task, cross_hand_same_task, same_cell = [], [], []
fing_same_cell, fing_cross_task = [], []
for h in HANDS:
    for t in SINGLE:
        ks = [k for k in grasp if k[0] == t and k[1] == h]
        for i in range(min(len(ks), 20)):
            for j in range(i + 1, min(len(ks), 20)):
                same_cell.append(ang(grasp[ks[i]]['quat'], grasp[ks[j]]['quat']))
                fing_same_cell.append(float(np.abs(grasp[ks[i]]['fing'] - grasp[ks[j]]['fing']).mean()))
    for a in range(3):
        for b in range(a + 1, 3):
            ka = [k for k in grasp if k[0] == SINGLE[a] and k[1] == h][:20]
            kb = [k for k in grasp if k[0] == SINGLE[b] and k[1] == h][:20]
            for x in ka:
                for y in kb:
                    same_hand_cross_task.append(ang(grasp[x]['quat'], grasp[y]['quat']))
                    fing_cross_task.append(float(np.abs(grasp[x]['fing'] - grasp[y]['fing']).mean()))
for t in SINGLE:
    for s in [r['scene_id'] for r in cells[(t, HANDS[0])]]:
        for i, h1 in enumerate(HANDS):
            for h2 in HANDS[i + 1:]:
                if (t, h1, s) in grasp and (t, h2, s) in grasp:
                    cross_hand_same_task.append(ang(grasp[(t, h1, s)]['quat'], grasp[(t, h2, s)]['quat']))
g['wrist_deg_same_cell_median'] = float(np.median(same_cell))
g['wrist_deg_same_hand_cross_task_median'] = float(np.median(same_hand_cross_task))
g['wrist_deg_cross_hand_same_task_same_scene_median'] = float(np.median(cross_hand_same_task))
g['finger_closure_absdiff_same_cell'] = float(np.median(fing_same_cell))
g['finger_closure_absdiff_same_hand_cross_task'] = float(np.median(fing_cross_task))
# TCP offset in first-object frame at first close, sim scenes only: cross-hand spread vs within-hand spread
off = defaultdict(dict)
for (t, h, s), o in obj.items():
    if t not in SINGLE or (t, h, s) not in grasp:
        continue
    n = sorted(o, key=lambda k: -o[k]['mass'])[0] if t != 'single_hand_hanoi' else 'hanoi_disk_large'
    q = o[n]['qpos']
    Rw = R.from_quat(q[3:7], scalar_first=True)
    off[t][(h, s)] = Rw.inv().apply(grasp[(t, h, s)]['pos'] - q[:3])
for t in SINGLE:
    per_hand = defaultdict(list)
    for (h, s), v in off[t].items():
        per_hand[h].append(v)
    means = {h: np.mean(v, 0) for h, v in per_hand.items()}
    within = float(np.mean([np.linalg.norm(np.array(v) - means[h], axis=1).mean() for h, v in per_hand.items()]))
    hm = np.array(list(means.values()))
    across = float(np.linalg.norm(hm - hm.mean(0), axis=1).mean())
    g[f'{t}_tcp_offset_obj_frame_within_hand_m'] = within
    g[f'{t}_tcp_offset_obj_frame_across_hand_means_m'] = across
    g[f'{t}_tcp_offset_by_hand_cm'] = {h: np.round(m * 100, 1).tolist() for h, m in means.items()}
res['grasp'] = g

OUT.write_text(json.dumps(res, indent=1, default=float))
print(json.dumps({k: res[k] for k in ['seed_same_across_hands', 'source', 'grasp']}, indent=1, default=float))
print(json.dumps(res['scene'], indent=1, default=float))
