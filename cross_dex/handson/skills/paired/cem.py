"""Per-layout parameter search. Source: evodex skills/tune50.py tune(), skills/tune_multi.py cem()."""
import numpy as np


class Space:
    """named scalar parameters: rows (name, start, sigma, low, high)"""

    def __init__(self, rows):
        self.keys = [r[0] for r in rows]
        self.x0, self.sg, self.lo, self.hi = (np.array([r[k] for r in rows], float) for k in (1, 2, 3, 4))

    def index(self, *k):
        return [self.keys.index(x) for x in k]

    def asdict(self, x):
        return {k: float(v) for k, v in zip(self.keys, x)}


def cem(run, space, iters, n, hyps, ok, seed=0, top=8, x0=None, active=None, early=True, log=None):
    """run(list of (hypothesis index, x)) -> list of (cost, info dict): map it over a process pool.
    1) search under hypothesis 0: mutate one of the 20 best (or the start) with shrinking sigma, 60 % of the parameters at a time;
    2) the `top` best are rolled out under all `hyps` hypotheses; the smallest mean + 0.5 std is returned.
    ok(info) -> success-like. early: stop once > 50 % of a round succeeds and the best cost has settled.
    -> dict(x, J, good [ok per hypothesis], info [info per hypothesis], evals)"""
    rng, mu, pool, best, ev = np.random.default_rng(seed), np.array(space.x0 if x0 is None else x0, float), [], [], 0
    m, act = len(space.keys), np.ones(len(space.keys), bool) if active is None else np.asarray(active, bool)
    for it in range(iters):
        X = [np.clip((mu if (not pool or rng.random() < .3) else pool[min(int(rng.exponential(4)), len(pool) - 1)][1])
                     + rng.normal(size=m) * space.sg * act * (1.0 * .8 ** it) * (rng.random(m) < .6), space.lo, space.hi) for _ in range(n)]
        if it == 0:
            X[0] = mu
        r = run([(0, x) for x in X])
        ev += len(X)
        pool = sorted(pool + [(c[0], x, c) for c, x in zip(r, X)], key=lambda a: a[0])[:20]
        best.append(pool[0][0])
        fr = sum(bool(ok(c[1])) for c in r) / n
        if log:
            log(f'it {it} best {pool[0][0]:.2f} success-like {fr:.2f}')
        if early and it >= 3 and fr > .5 and best[-3] - best[-1] < .06 * best[-3]:
            break
    pool = pool[:top]
    r = run([(h, p[1]) for p in pool for h in range(hyps)])
    ev += len(r)
    J = np.array([c[0] for c in r]).reshape(len(pool), -1)
    J = J.mean(1) + .5 * J.std(1)
    b = int(J.argmin())
    I = [r[b * hyps + h][1] for h in range(hyps)]
    return dict(x=pool[b][1], J=float(J[b]), good=[bool(ok(i)) for i in I], info=I, evals=ev)
