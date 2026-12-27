"""t45: choose the layouts both hands have confirmed so that the start poses are spread as in the author's 300 demos.
Five start values (spoon x, y, direction of the handle; pot x, y), four bins each at the author's quartiles. Greedy with exchanges: smallest difference
of the bin shares, tries longer than the longest demo (628 steps) only if needed.
Usage: t45_select.py <confirmed.json> <n> <out.json>     confirmed.json: {hand: {ep: {steps, dir, server, ...}}}
Writes the chosen layouts and a table (share of every bin: author, all common ones, chosen)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cross_dex.handson.scripted.t45_paired import T7, load  # noqa: E402

NAMES = ('spoon x (mm)', 'spoon y (mm)', 'handle direction (deg)', 'pot x (mm)', 'pot y (mm)')


def start(e):
    h = load(e)
    O, p = T7(h['obj'][0]), h['others']['pot'][0]
    a = O[1].apply([0, 0, 1.])
    return [1e3 * O[0][0], 1e3 * O[0][1], np.degrees(np.arctan2(a[1], a[0])), 1e3 * p[0], 1e3 * p[1]]


def main():
    C, n, out = json.loads(Path(sys.argv[1]).read_text()), int(sys.argv[2]), Path(sys.argv[3])
    A = np.array([start(e) for e in range(5600, 5900)])
    m = np.radians(A[:, 2])         # directions around their mean: no jump at 180 deg
    c = np.degrees(np.arctan2(np.sin(m).mean(), np.cos(m).mean()))
    A[:, 2] = (A[:, 2] - c + 180) % 360 - 180 + c
    Q = np.quantile(A, [.25, .5, .75], axis=0)
    B = np.array([[np.searchsorted(Q[:, k], x[k]) for k in range(5)] for x in A])
    H = np.zeros((300, 5, 4))
    for k in range(5):
        H[np.arange(300), k, B[:, k]] = 1
    both = sorted(set.intersection(*({int(e) for e in v} for v in C.values())))
    long_ = {e: sum(v[str(e)]['steps'] > 628 for v in C.values()) for e in both}
    deep = {e: sum(v[str(e)]['overlap'] or 0. for v in C.values()) for e in both}
    rep = {e: sum(v[str(e)].get('again', 0) > 0 for v in C.values()) for e in both}
    n = min(n, len(both))
    ref = H.mean(0)

    def cost(S):
        i = np.array(S) - 5600
        return np.abs(H[i].mean(0) - ref).sum() + .02 * sum(long_[e] for e in S) + .006 * sum(rep[e] for e in S) + .0005 * sum(deep[e] for e in S)       # spread, length, handle taken at once, finger overlap
    S = []
    while len(S) < n:
        S.append(min((e for e in both if e not in S), key=lambda e: cost(S + [e])))
    better = True
    while better:
        better = False
        for a in list(S):
            r = [e for e in both if e not in S]
            if not r:
                break
            b = min(r, key=lambda e: cost([x for x in S if x != a] + [e]))
            if cost([x for x in S if x != a] + [b]) < cost(S) - 1e-9:
                S[S.index(a)] = b
                better = True
    S.sort()
    T = []
    for k, name in enumerate(NAMES):
        e = [A[:, k].min(), *Q[:, k], A[:, k].max()]
        for b in range(4):
            T.append(dict(value=name, bin=f'{e[b]:.0f} .. {e[b + 1]:.0f}', author=round(100 * ref[k, b], 1), common=round(100 * H[np.array(both) - 5600, k, b].mean(), 1), chosen=round(100 * H[np.array(S) - 5600, k, b].mean(), 1)))
    out.write_text(json.dumps(dict(n=len(S), layouts=S, repeated_handle_grasp={h: [e for e in S if v[str(e)].get('again', 0) > 0] for h, v in C.items()}, over_628={h: [e for e in S if v[str(e)]['steps'] > 628] for h, v in C.items()}, common=both, table=T), indent=1))
    print('common', len(both), 'chosen', len(S), 'over 628 steps', {h: sum(v[str(e)]['steps'] > 628 for e in S) for h, v in C.items()})
    for t in T:
        print(f"{t['value']:24s} {t['bin']:>16s}  author {t['author']:5.1f} %  common {t['common']:5.1f} %  chosen {t['chosen']:5.1f} %")


if __name__ == '__main__':
    main()
