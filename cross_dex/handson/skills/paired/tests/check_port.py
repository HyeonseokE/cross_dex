"""Port check: every ported function against the original evodex code on the same input (Wuji2, t50). Needs a copy of the
original with its data (PORT_ORIG=<dir with imag/ skills/>); run once per change of paired/ or scripted/t50_paired.py.
Prints the largest absolute difference per function."""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

O = Path(os.environ['PORT_ORIG'])
os.chdir(O / 'skills')
sys.path[:0] = [str(O / 'imag'), str(O / 'skills')]
import multi as M0  # noqa: E402
import tune50 as T0  # noqa: E402
import tune_multi as TM  # noqa: E402
import demo_params as P0  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripted'))
import t50_paired as N  # noqa: E402

eps = [int(x) for x in sys.argv[1:]] or [9125, 9130, 9585]


def diff(a, b):
    """max |a-b| over nested containers"""
    if hasattr(a, 'as_matrix'):
        return float(np.abs(a.as_matrix() - b.as_matrix()).max())
    if isinstance(a, dict):
        assert set(a) == set(b), (set(a) ^ set(b))
        return max([diff(a[k], b[k]) for k in a] or [0.])
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b), (len(a), len(b))
        return max([diff(x, y) for x, y in zip(a, b)] or [0.])
    if a is None or isinstance(a, str):
        assert a == b
        return 0.
    return float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max())


im0, H0 = T0._im(0)
N.R_W2 = H0.r[1]
print('index pad thickness', H0.r[1])
im1, H1 = N.sim_of('wuji2')
print('PadHand r, ax', diff([H0.r, H0.ax], [H1.r, H1.ax]), 'limits', diff([H0.lo, H0.hi], [H1.lo, H1.hi]))
q = np.linspace(.1, .7, 20)
print('fk + jac', diff(list(H0.fk(q, True)), list(H1.fk(q, True))))
print('compiled model mass/geom', diff([im0.M.body_mass, im0.M.geom_friction, im0.M.actuator_gainprm], [im1.M.body_mass, im1.M.geom_friction, im1.M.actuator_gainprm]))
print('space', diff([T0.X0, T0.SG, T0.LO, T0.HI], [N.SPACE.x0, N.SPACE.sg, N.SPACE.lo, N.SPACE.hi]), T0.KEYS == N.SPACE.keys)
for d in eps:
    h0, h1 = P0.HUM[d], N.load(d)
    print(d, 'demo', diff([h0[k] for k in ('arm', 'hand', 'palm', 'spray', 'trig', 'table', 'plant')],
                          [h1[k] for k in ('arm', 'hand', 'palm', 'obj', 'trig', 'table')] + [h1['others']['plant']]))
    a, b = P0.extract(d), N.extract(h1)
    print(d, 'extract', {k: float('%.2g' % diff(a[k], b[k])) for k in a})
    P, parts0, st0 = M0.mcontext(d, fresh=True)     # rewrites the IK cache of the copy with the current original code
    parts1 = N.plan_parts('wuji2', h1, b)
    for p0, p1 in zip(parts0, parts1):
        g0, g1 = p0[2], p1[2]
        print(d, p0[0], p1[0], 'contact_ik cost %.4f %.4f' % (g0['cost'], g1['cost']), 'q', diff(g0['q'], g1['q']), 'palm', diff(g0['palm'], g1['palm']))
    # same IK solutions and parameters -> same rollout, step by step
    best = json.load(open(M0.CT + f'm{d}_best.json')) if os.path.exists(M0.CT + f'm{d}_best.json') else None
    ths = best['ths'] if best and not best.get('parts') else [T0.th_of(T0.X0)] * len(parts0)
    s1 = N.context('wuji2', h1)[2]
    for i in range(len(parts0)):
        for m in (0, 7):
            c0, c1 = TM.job((m, i, ths[i], parts0, ths[:i], st0)), N.job(('wuji2', m, i, ths[i], parts0, ths[:i], s1))
            print(d, 'rollout + cost', parts0[i][0], 'hyp', m, '%.6f %.6f' % (c0[0], c1[0]), 'info', diff({k: v for k, v in c0[1].items()}, {k: v for k, v in c1[1].items()}))
rng = np.random.default_rng(3)
A = rng.normal(size=(23, 23))
run0 = lambda L: [(float(np.sum((A @ x - 1) ** 2)) + m, dict(_good=20 if np.sum((A @ x - 1) ** 2) < 30 else 0)) for m, x in L]  # noqa: E731


class Po:
    def map(s, f, L, chunksize=1):
        return run0([(j[0], np.r_[j[2]['off'], j[2]['rot'], j[2]['sq'], j[2]['th'], j[2]['fi'], j[2]['ix'], j[2]['press'], j[2]['slow'], j[2]['open'], j[2]['via'], j[2]['hop'], j[2]['aim']]) for j in L])


t0, j0, g0 = TM.cem(Po(), 0, [('main',)], [], {}, 6, 40, seed=5, verbose=False)
r1 = N.cem(run0, N.SPACE, 6, 40, 8, N.OK['main'], seed=5)
print('cem', diff(np.concatenate([np.ravel(v) for v in t0.values()]), np.concatenate([np.ravel(v) for v in N.th_of(r1['x']).values()])), abs(j0 - r1['J']), g0 == r1['good'])
