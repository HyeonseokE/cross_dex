"""Pre-grasp hand-usage features, DexVerse teleop (2026-12-01, user: z_H는 파지 직전 ~3초, 목표 물체 대비 상대량으로 다시 잴 것).
python pregrasp_dexverse.py <root1,root2> <out.json>     (lerobot env; later roots win per (task, robot_type); 50-episode files)

The pkl has joint positions and object root poses only (no link poses, no contacts), so:
  event e = object move onset (rigid object: > 1.5 cm from its frame-15 pose; articulated: joint moved > 0.05) -- lags the
            first contact by the closing time.  window = [e-3 s, e] at 60 Hz, sampled at -3, -2, -1, -0.5, 0 s.
  pos   : wrist-object distance (m), elevation of the wrist->object direction (vs gravity), |cos| of that direction with the
          object's root-frame axes (sign-free)
  speed : wrist speed (m/s)
  finger: mean finger closure (each finger joint scaled to 0..1 by that hand's min/max over all its data)
  timing: closure onset relative to e (s)
  posture (per hand only, joint spaces differ): finger joint vector at e, z-scored per hand -> share of its variance
          explained by the task/side unit (between-unit) vs within-unit.
Wrist orientation is not measured (needs forward kinematics of each hand; rotation joint conventions unverified).
Analysis as pregrasp_dexjoco.py: two-way split of the cell-mean variance into hand, unit (task/side), interaction.
"""
import glob
import json
import os
import pickle
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT, OUT = sys.argv[1], sys.argv[2]
HZ = 60
OFFS = [-180, -120, -60, -30, 0]
TRANS = {'right': [['right_wrist_trans_x', 'right_wrist_trans_y', 'right_wrist_trans_z'], ['right_x_joint', 'right_y_joint', 'right_z_joint'],
                   ['rh_x_translation_joint', 'rh_y_translation_joint', 'rh_z_translation_joint'], ['x_translation_joint', 'y_translation_joint', 'z_translation_joint']],
         'left': [['left_wrist_trans_x', 'left_wrist_trans_y', 'left_wrist_trans_z'], ['left_x_joint', 'left_y_joint', 'left_z_joint'],
                  ['lh_x_translation_joint', 'lh_y_translation_joint', 'lh_z_translation_joint']]}
WRIST_WORDS = ('trans', 'rot', '_x_joint', '_y_joint', '_z_joint', 'roll', 'pitch', 'yaw', 'translation', 'rotation')

files = [f for r in ROOT.split(',') for f in sorted(glob.glob(f'{r}/*/*/*.pkl')) if '_merged_sources' not in f]
cells = {}
for f in files:
    d = pickle.load(open(f, 'rb'))
    if int(d['num_episodes']) != 50:
        continue
    cells[(d['task'].replace('Dexverse-', ''), d['robot_type'].replace('floating_', '').replace('_right', '').replace('_bimanual', ''))] = (f, d)


def side_joints(names, side):
    for cand in TRANS[side]:
        if all(c in names for c in cand):
            idx = [names.index(c) for c in cand]
            pre = cand[0].split('_')[0] if side == 'left' or cand[0].startswith(('right', 'rh')) else ''
            fing = [i for i, n in enumerate(names) if not any(w in n.lower() for w in WRIST_WORDS)
                    and (not pre or n.startswith(pre))]
            return idx, fing
    return None, None


def obj_track(S):
    ro = S[0]['rigid_object']
    if 'object' in ro:
        P = np.array([np.asarray(s['rigid_object']['object']['root_pose'])[0] for s in S])
        disp = np.linalg.norm(P[:, :3] - P[min(15, len(P) - 1), :3], axis=1)
        return P, disp, 0.015, 'object'
    arts = [k for k in S[0]['articulation'] if k != 'robot']
    if arts:
        k = arts[0]
        P = np.array([np.asarray(s['articulation'][k]['root_pose'])[0] for s in S])
        q = np.array([np.asarray(s['articulation'][k]['joint_position'])[0] for s in S])
        return P, np.abs(q - q[min(15, len(q) - 1)]).max(1), 0.05, k
    return None, None, None, None


recs, posture = [], {}
for (t, h), (f, d) in sorted(cells.items()):
    al = d['action_layout']; al = eval(al) if isinstance(al, str) else al
    names = list(al['robot_joint_names'])
    sides = ['right', 'left'] if 'bimanual' in d['robot_type'] else ['right']
    for side in sides:
        idx, fing = side_joints(names, side)
        if idx is None:
            print('no wrist joints', t, h, side, names[:10]); continue
        Q = [np.array([np.asarray(s['articulation']['robot']['joint_position'])[0] for s in e['states']]) for e in d['episodes']]
        allq = np.concatenate([q[:, fing] for q in Q])
        lo, hi = np.percentile(allq, 1, 0), np.percentile(allq, 99, 0)
        for e, q in zip(d['episodes'], Q):
            S = e['states']
            P, disp, th, oname = obj_track(S)
            base = dict(task=t, hand=h, side=side, reset_id=int(e['reset_id']))
            if P is None:
                recs.append(dict(base, ok=False, why='no object')); continue
            mv = np.nonzero(disp[15:] > th)[0]
            if not len(mv):
                recs.append(dict(base, ok=False, why='no move')); continue
            c = int(mv[0]) + 15
            if c < HZ:
                recs.append(dict(base, ok=False, why='move < 1 s')); continue
            root = np.array([np.asarray(s['articulation']['robot']['root_pose'])[0] for s in S])
            W = root[:, :3] + R.from_quat(root[:, 3:7], scalar_first=True).apply(q[:, idx])
            clo = ((q[:, fing] - lo) / np.maximum(hi - lo, 1e-6)).clip(0, 1).mean(1)
            Ro = R.from_quat(P[c, 3:7], scalar_first=True).as_matrix()
            feat = {}
            for o in OFFS:
                k = c + o
                if k < 0:
                    continue
                tag = f'{o / HZ:+.1f}s'
                v = P[k, :3] - W[k]; dist = np.linalg.norm(v); u = v / max(dist, 1e-9)
                feat[f'pos/dist_m@{tag}'] = dist
                feat[f'pos/elev@{tag}'] = -u[2]
                for i in range(3):
                    feat[f'pos/dir_cos_ax{i}@{tag}'] = abs(u @ Ro[:, i])
                a, b = max(k - 5, 0), min(k + 5, len(W) - 1)
                feat[f'speed/wrist_mps@{tag}'] = np.linalg.norm(W[b] - W[a]) / max(b - a, 1) * HZ
                feat[f'finger/closure@{tag}'] = clo[k]
            w0 = max(c - 180, 0); w = clo[w0: min(c + 30, len(clo))]
            on = int(np.argmax(w > w.min() + 0.2 * (w.max() - w.min()))) if w.max() - w.min() > 0.05 else None
            feat['timing/closure_onset_rel_move_s'] = (on + w0 - c) / HZ if on is not None else np.nan
            recs.append(dict(base, ok=True, target=oname, move_frame=c, move_frac=c / len(S), feat={k: float(v) for k, v in feat.items()}))
            posture.setdefault(h, []).append((f'{t}/{side}', q[c, fing]))
    print('done', t, h, flush=True)


def twoway(cm, hands, units):
    hs = [h for h in hands if all((h, u) in cm for u in units)]
    X = np.array([[cm[(h, u)] for u in units] for h in hs])
    if len(hs) < 2:
        return None
    g = X.mean(); rh = X.mean(1) - g; cu = X.mean(0) - g
    ss_h = X.shape[1] * (rh ** 2).sum(); ss_u = X.shape[0] * (cu ** 2).sum(); ss_i = ((X - g - rh[:, None] - cu[None]) ** 2).sum()
    tot = ss_h + ss_u + ss_i
    return dict(hand=ss_h / tot, unit=ss_u / tot, interaction=ss_i / tot, hands_used=hs) if tot > 0 else None


good = [o for o in recs if o['ok']]
HANDS = sorted({o['hand'] for o in good})
units = sorted({f"{o['task']}/{o['side']}" for o in good})
res = dict(n_total=len(recs), n_ok=len(good), drop={w: sum(1 for o in recs if not o['ok'] and o['why'] == w) for w in ('no object', 'no move', 'move < 1 s')},
           move_frac_by_unit={u: float(np.median([o['move_frac'] for o in good if f"{o['task']}/{o['side']}" == u])) for u in units})
# two-way on the units every hand has (single-hand tasks and bimanual tasks have different hand sets -> run per group)
per_feat = {}
for grp, us in (('single', [u for u in units if u.endswith('/right') and not any(o['side'] == 'left' and o['task'] == u.split('/')[0] for o in good)]),
                ('bimanual', [u for u in units if any(o['side'] == 'left' and o['task'] == u.split('/')[0] for o in good)])):
    keys = sorted({k for o in good if f"{o['task']}/{o['side']}" in us for k in o['feat']})
    for k in keys:
        sub = [o for o in good if f"{o['task']}/{o['side']}" in us]
        vals = np.array([o['feat'].get(k, np.nan) for o in sub]); m, s = np.nanmean(vals), np.nanstd(vals)
        if not np.isfinite(s) or s < 1e-9:
            continue
        cm, within = {}, []
        for h in HANDS:
            for u in us:
                v = [(o['feat'].get(k, np.nan) - m) / s for o in sub if o['hand'] == h and f"{o['task']}/{o['side']}" == u]
                v = [x for x in v if np.isfinite(x)]
                if len(v) >= 5:
                    cm[(h, u)] = float(np.mean(v)); within.append(float(np.var(v)))
        tw = twoway(cm, HANDS, us)
        if tw:
            tw['within_cell_var_over_total'] = float(np.mean(within)); per_feat[f'{grp}|{k}'] = tw
    res[f'units_{grp}'] = us
for grp in ('single', 'bimanual'):
    fk = {k: v for k, v in per_feat.items() if k.startswith(grp + '|')}
    gs = sorted({k.split('|')[1].split('/')[0] for k in fk})
    res[f'by_group_{grp}'] = {g: {f: float(np.mean([v[f] for k, v in fk.items() if k.split('|')[1].startswith(g + '/')]))
                                  for f in ('hand', 'unit', 'interaction', 'within_cell_var_over_total')} for g in gs}
    tags = sorted({k.split('@')[1] for k in fk if '@' in k})
    res[f'by_time_{grp}'] = {tg: {f: float(np.mean([v[f] for k, v in fk.items() if k.endswith('@' + tg)])) for f in ('hand', 'unit', 'interaction')} for tg in tags}
# finger posture at the event, per hand: how much of it is set by the task
pst = {}
for h, lst in posture.items():
    X = np.array([x for _, x in lst]); X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-6)
    lab = np.array([u for u, _ in lst])
    tot = (X ** 2).sum(1).mean()
    within = np.mean([((X[lab == u] - X[lab == u].mean(0)) ** 2).sum(1).mean() for u in set(lab)])
    pst[h] = dict(between_unit_share=float(1 - within / tot), units=sorted(set(lab)))
res['finger_posture_at_event_per_hand'] = pst
res['per_feature'] = per_feat
res['records'] = recs
open(OUT, 'w').write(json.dumps(res, indent=1, default=float))
print(json.dumps({k: v for k, v in res.items() if k not in ('per_feature', 'records')}, indent=1, default=float))
