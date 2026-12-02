"""Pre-grasp hand usage relative to the CONTACT REGION (affordance label), plus reach-grasp coordination (2026-12-02).
User: the earlier origin (target body centre, pregrasp_dexjoco.py) makes the features depend on the object -> measure from where the
hand actually interacts; also the wrist transport and the grip are coupled in time (peak aperture vs wrist deceleration).

Input = the hxt codec feature files (build_data.py / build_data_dexverse.py, 20 Hz, STATE only):
  hand[48:51] wrist position in the affordance frame (origin = contact-region centre of the stage object pooled over the OTHER hands,
              axes = object axes), hand[51:57] wrist rotation in that frame (6D), hand[57:60] its velocity, hand[60:78] fingertips in
              the wrist frame, hand[78:84] tip -> contact-centre distance, hand[84:90] tip mask; obj[3:9] object rotation (stage-0 body).
  DexJoCo-X wrist = TCP site (axis convention per hand not verified); DexVerse wrist = arm mounting face (canonical palm axes, same for
  every hand).
Event e = first frame of the grasp->function phase in stage 0 (frames labels: DexJoCo grasp/function, DexVerse lift onset). Window
[e-3 s, e]; episodes with e < 1.5 s are dropped.
Features
  pos   wrist-contact distance (m), |cos| of the contact->wrist direction with the object axes, its elevation (world z)  @-2,-1,-0.5,0 s
  ori   |cos| of each wrist axis with the object axes (9), wrist axes vs gravity (3)                                         @-1, 0 s
  grip  aperture = mean fingertip distance from their centroid, scaled 0..1 per hand (min/max over all its frames)       @-2,-1,-0.5,0 s
        mean tip-contact distance (m)                                                                                         @-1, 0 s
  coord wrist speed peak time, deceleration time (speed back to 50 % of the peak after it), peak-aperture time (all relative to e, s),
        lags: aperture peak - speed peak, aperture peak - deceleration; peak aperture (per-hand scale), closure at e (peak - aperture at e)
Analysis as pregrasp_dexjoco.py: per feature, z-score, cell means (hand x task) on the full grid -> share of the between-cell variance
by hand main effect / task main effect / interaction, and within-cell variance / total.

  python pregrasp_affordance.py <hxt_codec dir> <out.json> [hz=20]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT, OUT = Path(sys.argv[1]), sys.argv[2]
HZ = int(sys.argv[3]) if len(sys.argv) > 3 else 20
meta = json.loads((ROOT / 'meta.json').read_text()); TASKS, HANDS = meta['tasks'], meta['hands']


def R6(x):
    a, b = x[..., :3], x[..., 3:6]
    a = a / np.linalg.norm(a, axis=-1, keepdims=True); b = b - (a * b).sum(-1, keepdims=True) * a; b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], -1)


recs, aper_all = [], {}
for t in TASKS:
    for h in HANDS:
        z = np.load(ROOT / f'{t}__{h}.npz'); off = np.r_[0, np.cumsum(z['lengths'])]
        for i in range(len(z['lengths'])):
            a, b = off[i], off[i + 1]; hd, ob = z['hand'][a:b], z['obj'][a:b]; st, ph = z['stage'][a:b], z['phase'][a:b]
            m = hd[0, 84:90] > 0; tips = hd[:, 60:78].reshape(-1, 6, 3)[:, m]
            ap = np.linalg.norm(tips - tips.mean(1, keepdims=True), axis=2).mean(1)
            aper_all.setdefault(h, []).append(ap)
            sw = np.nonzero((st[1:] == 0) & (ph[1:] == 1) & (ph[:-1] == 0))[0]
            base = dict(task=t, hand=h, ep=i)
            if not len(sw):
                recs.append(dict(base, ok=False, why='no phase switch')); continue
            e = int(sw[0]) + 1
            if e < int(1.5 * HZ):
                recs.append(dict(base, ok=False, why='event < 1.5 s')); continue
            recs.append(dict(base, ok=True, e=e, hd=hd, ob=ob, ap=ap, m=m))
lo = {h: np.percentile(np.concatenate(v), 1) for h, v in aper_all.items()}; hi = {h: np.percentile(np.concatenate(v), 99) for h, v in aper_all.items()}

good = []
for r in recs:
    if not r['ok']:
        continue
    hd, ob, e, h = r['hd'], r['ob'], r['e'], r['hand']; w0 = max(e - 3 * HZ, 0)
    apn = (r['ap'] - lo[h]) / max(hi[h] - lo[h], 1e-9)
    Ro = R6(ob[:, 3:9])                                          # object axes (world)
    f = {}
    for s in (-2.0, -1.0, -0.5, 0.0):
        k = e + int(s * HZ)
        if k < 0:
            continue
        tag = f'{s:+.1f}s'; p = hd[k, 48:51]; d = np.linalg.norm(p); u = p / max(d, 1e-9)
        f[f'pos/dist_m@{tag}'] = d
        for j in range(3):
            f[f'pos/dir_cos_ax{j}@{tag}'] = abs(u[j])
        f[f'pos/elev@{tag}'] = (Ro[k] @ u)[2]
        f[f'grip/aperture@{tag}'] = apn[k]
        if s in (-1.0, 0.0):
            Rw = R6(hd[k, 51:57])                                # wrist axes in the object frame
            for j in range(3):
                for i2 in range(3):
                    f[f'ori/w{j}_cos_ax{i2}@{tag}'] = abs(Rw[i2, j])
                f[f'ori/w{j}_cos_grav@{tag}'] = (Ro[k] @ Rw[:, j])[2]
            f[f'grip/tip_contact_m@{tag}'] = float(hd[k, 78:84][r['m']].mean())
    sp = np.linalg.norm(hd[w0:e + 1, 57:60], axis=1); kp = int(np.argmax(sp)); dec = np.nonzero(sp[kp:] < 0.5 * sp[kp])[0]
    ka = int(np.argmax(apn[w0:e + 1]))
    f['coord/t_speed_peak_s'] = (w0 + kp - e) / HZ
    f['coord/t_aperture_peak_s'] = (w0 + ka - e) / HZ
    f['coord/lag_aperture_minus_speed_peak_s'] = (ka - kp) / HZ
    if len(dec):
        f['coord/t_decel_s'] = (w0 + kp + int(dec[0]) - e) / HZ
        f['coord/lag_aperture_minus_decel_s'] = (ka - kp - int(dec[0])) / HZ
    f['coord/peak_aperture'] = float(apn[w0 + ka]); f['coord/closure_at_event'] = float(apn[w0 + ka] - apn[e])
    f['coord/speed_peak_mps'] = float(sp[kp])
    good.append(dict(task=r['task'], hand=h, ep=r['ep'], e=e, feat={k: float(v) for k, v in f.items()}))


def twoway(cm, hands, units):
    hs = [x for x in hands if all((x, u) in cm for u in units)]
    if len(hs) < 2:
        return None
    X = np.array([[cm[(x, u)] for u in units] for x in hs]); g = X.mean(); rh = X.mean(1) - g; cu = X.mean(0) - g
    ss = dict(hand=X.shape[1] * (rh ** 2).sum(), task=X.shape[0] * (cu ** 2).sum(), interaction=((X - g - rh[:, None] - cu[None]) ** 2).sum())
    tot = sum(ss.values())
    return {k: v / tot for k, v in ss.items()} if tot > 0 else None


per = {}
for k in sorted({k for o in good for k in o['feat']}):
    v = np.array([o['feat'].get(k, np.nan) for o in good]); mu, sd = np.nanmean(v), np.nanstd(v)
    if not np.isfinite(sd) or sd < 1e-9:
        continue
    cm, within = {}, []
    for h in HANDS:
        for t in TASKS:
            x = [(o['feat'][k] - mu) / sd for o in good if o['hand'] == h and o['task'] == t and k in o['feat'] and np.isfinite(o['feat'][k])]
            if len(x) >= 5:
                cm[(h, t)] = float(np.mean(x)); within.append(float(np.var(x)))
    tw = twoway(cm, HANDS, TASKS)
    if tw:
        tw['within_over_total'] = float(np.mean(within)); per[k] = tw
grp = lambda pref: {f: float(np.mean([v[f] for k, v in per.items() if k.startswith(pref)])) for f in ('hand', 'task', 'interaction', 'within_over_total')}  # noqa: E731
res = dict(n_total=len(recs), n_ok=len(good), drop={w: sum(1 for r in recs if not r['ok'] and r['why'] == w) for w in ('no phase switch', 'event < 1.5 s')},
           by_group={g: grp(g + '/') for g in ('pos', 'ori', 'grip', 'coord')},
           by_time={tg: {f: float(np.mean([v[f] for k, v in per.items() if k.endswith('@' + tg)])) for f in ('hand', 'task', 'interaction')}
                    for tg in ('-2.0s', '-1.0s', '-0.5s', '+0.0s')},
           coord={k.split('/')[1]: v for k, v in per.items() if k.startswith('coord/')},
           coord_cell_means={f'{h}/{t}': {k: float(np.nanmean([o['feat'].get(k, np.nan) for o in good if o['hand'] == h and o['task'] == t]))
                                          for k in ('coord/lag_aperture_minus_speed_peak_s', 'coord/lag_aperture_minus_decel_s', 'coord/t_aperture_peak_s')}
                             for h in HANDS for t in TASKS},
           per_feature=per, records=good)                    # per episode: task, hand, ep (index in the cell file), e, feat
Path(OUT).write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ('n_total', 'n_ok', 'drop', 'by_group', 'by_time', 'coord')}, indent=1))
