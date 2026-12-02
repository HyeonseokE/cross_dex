"""Pre-grasp hand-usage features, DexJoCo-X (2026-12-01, user: z_H는 파지 직전 ~3초, 목표 물체 대비 상대량으로 다시 잴 것).
Run from the DexJoCo-X root with envs/dexjoco/main python:
    python pregrasp_dexjoco.py <training_v1> <out.json> [eps_per_cell=15] [procs=24]

Replay each native demo in MuJoCo (Runtime, no render). Per arm side:
  contact onset c = first frame the hand touches a free (graspable) body for 3 consecutive frames (that body = target);
  if it never does (e.g. a door), the first non-robot, non-table body touched.
  rule order: free body held 3 frames > free body touched once (tap, e.g. photograph button) > any body held 3 frames.
  window = [c-3 s, c] (20 Hz -> 60 frames), sampled at -3, -2, -1, -0.5, 0 s (samples before frame 0 left out; c < 1 s dropped).
Features are relative to the target, in its principal-inertia frame (axes sorted by inertia, sign-free |cos|), sizes / target rbound:
  pos   : palm(TCP)-target distance / rbound, |cos| of the palm->target direction with the 3 target axes, elevation (vs gravity)
  ori   : each TCP axis: |cos| with 3 target axes, cos with the approach direction, cos with gravity
  finger: fingertip spread / rbound, thumb-to-other-tips distance / rbound, mean actuator closure
  timing: closure onset relative to contact (s)
  contact (c .. c + 0.5 s): fraction of finger chains touching the target (finger-only links), palm (hand body + links shared by fingers) touching
Replay check: TCP replay vs recorded state at c must be < 3 cm, else the episode side is dropped.
Analysis: per feature, z-score over all, cell means over (hand, unit=task/side) -> two-way split of the cell-mean variance into
hand main effect, unit main effect, interaction (balanced grid of present cells), plus within-cell / total.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import mujoco

sys.path.insert(0, 'evaluation')
D = Path(sys.argv[1]); OUT = Path(sys.argv[2])
NEP = int(sys.argv[3]) if len(sys.argv) > 3 else 15
NPROC = int(sys.argv[4]) if len(sys.argv) > 4 else 24
TASKS = ['hammer_nail', 'pick_bucket', 'single_hand_hanoi', 'bimanual_microwave_cook', 'bimanual_photograph', 'bimanual_unlock_ipad']
HANDS = ['allegro', 'inspire', 'leap', 'linkerhand_l20', 'sharpa_wave', 'wuji', 'xhand']
HZ = 20
OFFS = [-60, -40, -20, -10, 0]
EXCL = ('table', 'floor', 'ground', 'world')


def descendants(M, root):
    out = {root}
    for b in range(M.nbody):
        p = b
        while p > 0:
            if p == root:
                out.add(b); break
            p = M.body_parentid[p]
    return out


def ctrl_range(t, h):
    c = json.load(open(D / 'bundle/episodes' / t / h / 'scene_000/contract.json'))
    return {s: np.array(v) for s, v in c['actuator_ranges'].items() if v}


def run_cell(arg):
    from runtime import Runtime
    t, h = arg
    man = json.load(open(D / 'bundle/manifests' / f'{t}.json'))
    rows = sorted([r for r in man if r['hand'] == h], key=lambda r: r['scene_id'])[:NEP]
    rng = ctrl_range(t, h)
    sides = [('right', 0), ('left', 1)] if t.startswith('bimanual') else [('right', 0)]
    out = []
    for r in rows:
        z = np.load(D / 'bundle' / r['tensor'])
        A, S = z['action'], z['state']
        rt = Runtime(t, h, r['seed'], 'arm40_v1', 'native', render=False)
        M, d = rt.m, rt.d
        info = {}
        robot = set()
        for side, arm in sides:
            if side not in rt.e._tcp_sites:
                continue
            sid = rt.e._tcp_sites[side]; hb = int(M.site_bodyid[sid])
            hand = descendants(M, hb)
            kids = {int(M.body_parentid[b]) for b in hand if b != hb}
            leaves = sorted(b for b in hand if b not in kids)
            thumb = [b for b in leaves if 'thumb' in M.body(b).name.lower()]
            info[side] = dict(arm=arm, sid=sid, hb=hb, hand=hand, leaves=leaves, thumb=thumb, rec=[])
            robot |= {b for b in range(M.nbody) if M.body_rootid[b] == M.body_rootid[hb]}
        excl = robot | {b for b in range(M.nbody) if b == 0 or any(e in M.body(b).name.lower() for e in EXCL)}
        onset = {s: None for s in info}; anyon = {s: None for s in info}
        free = {int(M.jnt_bodyid[j]) for j in range(M.njnt) if M.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
        T = len(A)
        for f in range(T):
            act = np.zeros(80)
            for arm in range(2):
                act[arm * 40: arm * 40 + 28] = A[f, arm]
            ok, term, trunc, _, _ = rt.step(act)
            for s, I in info.items():
                touched = {}
                for k in range(d.ncon):
                    b1, b2 = int(M.geom_bodyid[d.contact[k].geom1]), int(M.geom_bodyid[d.contact[k].geom2])
                    for hb_, ob in ((b1, b2), (b2, b1)):
                        if hb_ in I['hand'] and ob not in excl:
                            touched.setdefault(ob, set()).add(hb_)
                I['rec'].append(dict(tcp=d.site_xpos[I['sid']].copy(), R=d.site_xmat[I['sid']].reshape(3, 3).copy(),
                                     leaves=d.xpos[I['leaves']].copy(), touched=touched,
                                     obj={b: (d.xipos[b].copy(), d.ximat[b].reshape(3, 3).copy()) for b in touched}))
                n = len(I['rec'])
                if onset[s] is None and n >= 3:
                    common = set(I['rec'][-3]['touched']) & set(I['rec'][-2]['touched']) & set(I['rec'][-1]['touched'])
                    if common & free:
                        onset[s] = (n - 3, sorted(common & free, key=lambda b: -len(I['rec'][-3]['touched'][b]))[0])
            if all(o is not None and len(info[s]['rec']) > o[0] + 12 for s, o in onset.items()) or term or trunc:
                break

        def first(I, ok, persist):
            R_ = I['rec']
            for f in range(len(R_)):
                cand = [b for b in R_[f]['touched'] if ok(b)]
                if persist:
                    cand = [b for b in cand if all(b in R_[g]['touched'] for g in range(f, min(f + 3, len(R_))))]
                if cand:
                    return f, sorted(cand, key=lambda b: -len(R_[f]['touched'][b]))[0]
            return None
        how = {}
        for s, I in info.items():                      # free body held 3 frames > free body touched (tap) > anything held 3 frames
            how[s] = 'free_held'
            if onset[s] is None:
                onset[s] = first(I, lambda b: b in free, False); how[s] = 'free_touch'
            if onset[s] is None:
                onset[s] = first(I, lambda b: True, True); how[s] = 'other_held'
        for s, I in info.items():
            if onset[s] is None:
                out.append(dict(task=t, hand=h, side=s, scene=r['scene_id'], ok=False, why='no contact')); continue
            c, tb = onset[s]
            if c < HZ:
                out.append(dict(task=t, hand=h, side=s, scene=r['scene_id'], ok=False, why='contact < 1 s')); continue
            rec = I['rec']; arm = I['arm']
            dev = float(np.linalg.norm(rec[c]['tcp'] - S[c, arm, :3]))
            if dev > 0.03:
                out.append(dict(task=t, hand=h, side=s, scene=r['scene_id'], ok=False, why=f'replay dev {dev:.3f}')); continue
            op, oR = rec[c]['obj'][tb]
            inert = M.body_inertia[tb]; order = np.argsort(inert); Ax = oR[:, order]          # columns = principal axes, long axis first
            gs = [g for g in range(M.ngeom) if M.geom_bodyid[g] == tb]
            rb = float(max([M.geom_rbound[g] for g in gs] or [0.05]))
            q = A[:, arm, 6:6 + len(rng[s])]
            clo = ((q - rng[s][:, 0]) / np.maximum(rng[s][:, 1] - rng[s][:, 0], 1e-6)).clip(0, 1).mean(1)
            feat = {}
            for o in OFFS:
                k = c + o
                if k < 0:
                    continue                                    # contact before 3 s: earlier samples missing
                p = rec[k]
                v = op - p['tcp']; dist = np.linalg.norm(v); u = v / max(dist, 1e-9)
                tag = f'{o / HZ:+.1f}s'
                feat[f'pos/dist_norm@{tag}'] = dist / rb
                for i in range(3):
                    feat[f'pos/dir_cos_ax{i}@{tag}'] = abs(u @ Ax[:, i])
                feat[f'pos/elev@{tag}'] = -u[2]
                for j in range(3):
                    a = p['R'][:, j]
                    for i in range(3):
                        feat[f'ori/tcp{j}_cos_ax{i}@{tag}'] = abs(a @ Ax[:, i])
                    feat[f'ori/tcp{j}_cos_approach@{tag}'] = a @ u
                    feat[f'ori/tcp{j}_cos_grav@{tag}'] = -a[2]
                L = p['leaves']
                feat[f'finger/spread@{tag}'] = np.linalg.norm(L - L.mean(0), axis=1).mean() / rb
                if I['thumb']:
                    ti = [I['leaves'].index(b) for b in I['thumb']]; oi = [i for i in range(len(L)) if i not in ti]
                    feat[f'finger/thumb_gap@{tag}'] = np.linalg.norm(L[oi] - L[ti].mean(0), axis=1).mean() / rb
                feat[f'finger/closure@{tag}'] = clo[k]
            w0 = max(c - 60, 0); w = clo[w0: min(c + 20, len(clo))]
            lo_, hi_ = w.min(), w.max()
            on = int(np.argmax(w > lo_ + 0.2 * (hi_ - lo_))) if hi_ - lo_ > 0.05 else None
            feat['timing/closure_onset_rel_contact_s'] = (on + w0 - c) / HZ if on is not None else np.nan
            tch = set().union(*[rec[g]['touched'].get(tb, set()) for g in range(c, min(c + 11, len(rec)))])   # first 0.5 s of contact
            chains = []
            for b_ in I['leaves']:
                p_, chain = b_, []
                while p_ != I['hb'] and p_ > 0:
                    chain.append(p_); p_ = int(M.body_parentid[p_])
                chains.append(set(chain))
            shared = {x for x in set().union(*chains) if sum(x in ch for ch in chains) > 1} | {I['hb']}   # palm = hand body + links shared by >1 finger
            feat['contact/finger_frac'] = sum(bool((ch - shared) & tch) for ch in chains) / max(len(chains), 1)
            feat['contact/palm'] = float(bool(shared & tch))
            out.append(dict(task=t, hand=h, side=s, scene=r['scene_id'], ok=True, target=M.body(tb).name, onset_rule=how[s], contact_frame=c,
                            contact_frac=c / T, replay_dev_m=dev, feat={k: float(v) for k, v in feat.items()}))
        rt.close()
    print('done', t, h, sum(o['ok'] for o in out), '/', len(out), flush=True)
    return out


def twoway(df_cells, hands, units):
    """df_cells[(h,u)] = mean; returns fractions of cell-mean SS: hand, unit, interaction (on the complete sub-grid)."""
    hs = [h for h in hands if all((h, u) in df_cells for u in units)]
    X = np.array([[df_cells[(h, u)] for u in units] for h in hs])
    if X.size == 0 or len(hs) < 2:
        return None
    g = X.mean(); rh = X.mean(1) - g; cu = X.mean(0) - g
    ss_h = X.shape[1] * (rh ** 2).sum(); ss_u = X.shape[0] * (cu ** 2).sum()
    ss_i = ((X - g - rh[:, None] - cu[None]) ** 2).sum(); tot = ss_h + ss_u + ss_i
    return dict(hand=ss_h / tot, unit=ss_u / tot, interaction=ss_i / tot) if tot > 0 else None


if __name__ == '__main__':
    with Pool(NPROC) as P:
        allrec = [o for cell in P.map(run_cell, [(t, h) for t in TASKS for h in HANDS], chunksize=1) for o in cell]
    good = [o for o in allrec if o['ok']]
    keys = sorted({k for o in good for k in o['feat']})
    units = sorted({f"{o['task']}/{o['side']}" for o in good})
    res = dict(n_total=len(allrec), n_ok=len(good),
               drop_reasons={w: sum(1 for o in allrec if not o['ok'] and o['why'].startswith(w)) for w in ('no contact', 'contact < 1 s', 'replay dev')},
               onset_rule={u: {k: sum(1 for o in good if f"{o['task']}/{o['side']}" == u and o['onset_rule'] == k) for k in ('free_held', 'free_touch', 'other_held')} for u in units},
               targets={u: sorted({o['target'] for o in good if f"{o['task']}/{o['side']}" == u}) for u in units},
               contact_frac_by_unit={u: float(np.median([o['contact_frac'] for o in good if f"{o['task']}/{o['side']}" == u])) for u in units})
    per_feat = {}
    for k in keys:
        vals = np.array([o['feat'].get(k, np.nan) for o in good])
        m, s = np.nanmean(vals), np.nanstd(vals)
        if not np.isfinite(s) or s < 1e-9:
            continue
        cells, within = {}, []
        for h in HANDS:
            for u in units:
                v = [(o['feat'].get(k, np.nan) - m) / s for o in good if o['hand'] == h and f"{o['task']}/{o['side']}" == u]
                v = [x for x in v if np.isfinite(x)]
                if len(v) >= 3:
                    cells[(h, u)] = float(np.mean(v)); within.append(float(np.var(v)))
        tw = twoway(cells, HANDS, units)
        if tw:
            tw['within_cell_var_over_total'] = float(np.mean(within))   # total var = 1 after z-score
            per_feat[k] = tw
    groups = sorted({k.split('/')[0] for k in per_feat})
    res['by_group'] = {g: {f: float(np.mean([v[f] for k, v in per_feat.items() if k.startswith(g + '/')]))
                           for f in ('hand', 'unit', 'interaction', 'within_cell_var_over_total')} for g in groups}
    tags = sorted({k.split('@')[1] for k in per_feat if '@' in k})
    res['by_time'] = {tg: {f: float(np.mean([v[f] for k, v in per_feat.items() if k.endswith('@' + tg)]))
                           for f in ('hand', 'unit', 'interaction')} for tg in tags}
    res['per_feature'] = per_feat
    res['records'] = allrec
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ('n_total', 'n_ok', 'drop_reasons', 'onset_rule', 'targets', 'contact_frac_by_unit', 'by_group', 'by_time')}, indent=1))
