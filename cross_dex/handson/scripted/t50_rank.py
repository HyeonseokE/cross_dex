"""Which template grasp for which layout: every template (t50_canon.py) with the author's bottle pose at the pull (goal) or the recorded one is put on every
layout; the arm follows the palm way kinematically (paired/ik.py arm_track). Cost = how far the arm stays behind while grasping / carrying / at the pull
(cm, 0.1 rad = 1 cm) + how far the index stays from the front of the lever. Output: per layout the candidates, best first.
  python t50_rank.py --hand sharpa --out rank.json name=<run folder> [name=<run folder> ...]"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t50_canon as K  # noqa: E402
import t50_lever as LV  # noqa: E402
from cross_dex.handson.scripted import t50_paired as TP  # noqa: E402
from cross_dex.handson.skills.paired import natural as N, natural_fix as F  # noqa: E402
from cross_dex.handson.skills.paired.ik import arm_track  # noqa: E402

_S = {}


class Off:
    """no finger cleaning: only the palm way is needed"""
    def distance(self, q):
        return np.ones(15)


def tpl(x):
    n, d = x
    T = K.template(d)
    H = N._HM.get(('t50', K.HAND, 'right')) or N.HandModel('t50', K.HAND, 'right')
    N._HM['t50', K.HAND, 'right'] = H
    return n, K.front_index(T, F.Chain(H, 200), H)


def one(x):
    i, TT = x[:2]
    if not _S:
        _S['sim'] = TP.make_sim(K.HAND)
    o = []
    for n, T, src in [(f'{n}~{s}', T, s) for s in [y for v in x[2] for y in ((f'{v}s', str(v)) if str(v)[0].isdigit() else (v,))] for n, T in TT] if x[2] else [(n, T, None) for n, T in TT]:
        for goal in ((True,) if i >= 1000 else (True, False)):
            K.GOAL, K.TSRC = goal, K.turn_of(None if src is None else f'x~{src}')
            try:
                _j, z, act, obj, th = K.compose(i, T, Off(), {})
            except Exception as e:
                o.append(dict(template=n, goal=goal, cost=1e3, error=repr(e)))
                continue
            pull = LV.pull_start(th)
            lift = int(np.flatnonzero(obj[:pull, 2] <= obj[0, 2] + .012).max()) + 1
            t = np.arange(0, min(pull + 4, len(act)), 2)
            E, G, _q = arm_track(_S['sim'], [(act[k, :3], R.from_rotvec(act[k, 3:6])) for k in t], z['physx_robot_joint_position'][0, 0, :7])
            g, c = E[(t >= lift - 14) & (t < lift + 6)], E[t >= lift + 6]
            w = E[t < lift - 14] if src is not None else E[:0]                  # arm behind during the turn on the table
            v = [float(np.max(g, initial=0)), float(np.max(c, initial=0)), float(E[-1])]
            miss = float(max(0, -T['miss'][0])) + float(max(0, 9 - T['miss'][1]))
            o.append(dict(template=n, goal=goal, grasp=round(v[0], 2), carry=round(v[1], 2), pull=round(v[2], 2), index=round(miss, 1),
                          turn=round(float(np.max(w, initial=0)), 2), steps=int(pull), cost=round(max(0, float(np.max(w, initial=0)) - .5) + 3 * max(0, v[0] - .3) + max(0, v[1] - .5) + 2 * max(0, v[2] - .5) + .15 * miss + (0 if goal else .7) + .012 * max(0, int(pull) - 180) * (src is not None), 2)))
    return i, sorted(o, key=lambda c: c['cost'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', default='sharpa'); ap.add_argument('--out', required=True); ap.add_argument('--jobs', type=int, default=8); ap.add_argument('--index', help="JSON list of layouts (default 0-99); >= 1000 = number of the author's episode"); ap.add_argument('--turns', help='JSON {layout: [recordings whose turn on the table is tried]}'); ap.add_argument('templates', nargs='+')
    a = ap.parse_intermixed_args()
    TU = json.load(open(a.turns)) if a.turns else {}
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        TT = pool.map(tpl, [x.split('=') for x in a.templates], chunksize=1)
        for n, T in TT:
            print(n, 'palm in bottle', (1e3 * T['grasp'][:3, 3]).round(), 'index short/over/along mm', T['miss'].round(1), flush=True)
        O = dict(pool.map(one, [(i, TT, TU.get(str(i))) for i in ([int(k) for k in TU] or (json.load(open(a.index)) if a.index else range(100)))], chunksize=1))
    json.dump(O, open(a.out, 'w'))
    b = {i: v[0] for i, v in O.items()}
    print('best template', {n: sum(v['template'] == n for v in b.values()) for n, _ in TT}, 'arm reaches (grasp < 1, carry < 2 cm)', sum(v.get('grasp', 9) < 1 and v.get('carry', 9) < 2 for v in b.values()))
    print('hardest', sorted(((v['cost'], i) for i, v in b.items()), reverse=True)[:12])


if __name__ == '__main__':
    main()
