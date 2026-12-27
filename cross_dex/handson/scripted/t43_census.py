"""t43 author census: grasp / table-move / cut-pose types over every right-hand-pickup author demo (t43_pair.py outputs).
Checks the premises of the scripted skill against all demos instead of a few. Usage: python t43_census.py <pair dir> [--out census.json]"""
import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HINGE = np.array([-0.0038435, 0.004882, -0.000210])
RING = dict(F=np.array([-0.020, -0.054, 0.0]), M=np.array([0.021, -0.054, 0.0]))


def in_ring(p, c):
    return abs(p[0] - c[0]) < 0.019 and abs(p[1] - c[1]) < 0.016


def to_M(p, h):
    return R.from_rotvec([0, 0, -h]).as_matrix() @ (np.asarray(p) - HINGE) + HINGE


def row(d):
    h_t, h_l, h_c = d['h']
    out = dict(ep=d['episode'])
    for tag, pads, h in (('ins', d['ins']['pads'], d['ins']['h']), ('hold', d['pads_hold'], h_c)):
        s = ''
        for f, p in enumerate(pads, 1):
            a = 'F' if in_ring(p, RING['F']) else ('M' if in_ring(to_M(p, h), RING['M']) else '-')
            s += a
            out[f'{tag}_z{f}'] = 1000 * float(p[2])
        out[tag] = s
    out['con'] = ' '.join(sorted({k[0] + k[2] for k in d['contacts']}))
    t = d['t']
    out.update(touch=t['touch'], lift=t['lift'], cut=t['cut'], n=t['n'], closed=t['closed'], ncut=len(t['cuts']),
               d_touch_lift=t['lift'] - t['touch'], d_lift_cut=t['cut'] - t['lift'], d_cut_end=t['n'] - t['cut'],
               h_touch=h_t, h_lift=h_l, h_cut=h_c, h_ins=d['ins']['h'],
               tab_path=100 * d['table']['path'], tab_yaw=abs(math.degrees(d['table']['yaw'])), tab_d=100 * math.hypot(d['table']['dx'], d['table']['dy']))
    g = np.asarray(d['goal'])
    out.update(goal_z=100 * g[2, 3], goal_xy=100 * math.hypot(g[0, 3], g[1, 3]), blade=math.degrees(math.asin(np.clip(g[2, 1], -1, 1))),
               normal=d['hang']['normal_cut_deg'], drift_pos=100 * d['cut_drift']['pos'], drift_rot=d['cut_drift']['rot'])
    P = np.asarray(d['palm_lift']); out['palm_R'] = P[:3, :3].tolist(); out['palm_p'] = (1000 * P[:3, 3]).tolist()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dir', type=Path); ap.add_argument('--out', default=None)
    a = ap.parse_args()
    rows = [row(json.loads(f.read_text())) for f in sorted(a.dir.glob('e*.json'))]
    n = len(rows)
    print('n', n)
    for k in ('ins', 'hold', 'con', 'ncut'):
        c = collections.Counter(r[k] for r in rows)
        print(k, '(pad in ring hole per finger 1..5: F fixed / M moving / - none)' if k in ('ins', 'hold') else '', c.most_common(12))
    q = lambda k: np.percentile([r[k] for r in rows if r[k] is not None], [5, 25, 50, 75, 95]).round(1).tolist()
    for k in ('touch', 'lift', 'cut', 'n', 'd_touch_lift', 'd_lift_cut', 'd_cut_end', 'h_touch', 'h_ins', 'h_lift', 'h_cut', 'tab_path', 'tab_yaw', 'tab_d',
              'goal_z', 'goal_xy', 'blade', 'normal', 'drift_pos', 'drift_rot', 'ins_z1', 'ins_z2', 'hold_z1', 'hold_z2', 'hold_z3'):
        print(k, 'p5/25/50/75/95', q(k))
    # palm orientation at the lift, in F: spread about the mean rotation
    Rs = R.from_matrix([r['palm_R'] for r in rows]); m = Rs.mean()
    ang = np.degrees((m.inv() * Rs).magnitude())
    for r, x in zip(rows, ang):
        r['palm_dev'] = float(x)
    print('palm rot dev from mean deg p5/25/50/75/95', np.percentile(ang, [5, 25, 50, 75, 95]).round(0).tolist(), 'n>45:', int((ang > 45).sum()), 'n>90:', int((ang > 90).sum()))
    pp = np.array([r['palm_p'] for r in rows]); print('palm pos in F mm median', np.median(pp, 0).round(0).tolist(), 'std', pp.std(0).round(0).tolist())
    # types
    typ = collections.Counter()
    for r in rows:
        g = 'thumbF+indexM' if r['hold'][0] == 'F' and r['hold'][1] == 'M' else ('thumbF+midM' if r['hold'][0] == 'F' and r['hold'][2] == 'M' else ('thumbF' if r['hold'][0] == 'F' else ('thumbM' if r['hold'][0] == 'M' else 'other')))
        tb = 'table-move' if r['tab_path'] > 5 or r['tab_yaw'] > 20 else 'in-place'
        cl = 'lift-closed' if r['h_lift'] < 0.3 else ('lift-half' if r['h_lift'] < 0.5 else 'lift-open')
        cp = 'blade-up' if r['blade'] > 45 else ('blade-mid' if r['blade'] > 15 else 'blade-flat')
        r['type'] = (g, tb, cl, cp); typ[r['type']] += 1
    for k in range(4):
        print(['grasp', 'table', 'hinge at lift', 'cut pose'][k], collections.Counter(r['type'][k] for r in rows).most_common())
    print('joint types', typ.most_common(12))
    if a.out:
        Path(a.out).write_text(json.dumps(rows))


if __name__ == '__main__':
    main()
