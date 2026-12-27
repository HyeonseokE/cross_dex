"""t45: variety of a collection against the author's demos, and which demo every stage came from.
Usage: t45_diversity.py <author states dir> <ledger.jsonl>. Right-palm path from the start to the end of stirring, resampled to 100 points,
relative to the pot's start; distance of two episodes = mean point distance (cm). The author's episodes are those of the same layouts."""
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'handson' / 'scripts' / 'physx_wuji1'))
from states import read_episode  # noqa: E402


def res(p, pot):
    p = p[:, :3] - pot[0, :3]
    return np.array([np.interp(np.linspace(0, len(p) - 1, 100), np.arange(len(p)), p[:, k]) for k in range(3)]).T


def spread(X):
    X = np.array(X)
    D = 100 * np.linalg.norm(X[:, None] - X[None], axis=-1).mean(-1)
    i = np.triu_indices(len(X), 1)
    np.fill_diagonal(D, 1e9)
    return dict(n=len(X), pair_median=round(float(np.median(D[i])), 1), nearest_median=round(float(np.median(D.min(1))), 1), nearest_min=round(float(D.min()), 1))


def main():
    root, led = sys.argv[1], [json.loads(x) for x in open(sys.argv[2])]
    ok = [r for r in led if r['success']]
    A, B, P = [], [], []
    for r in ok:
        z = np.load(r['dir'] + '/rollout.npz')
        m, s = read_episode(root, f"e{r['ep']:06d}")
        rb, i = m['rigid_body_names'], m['robot_sides'].index('right')
        pot = s['physx_task_rigid_body_state'][:, [j for j, x in enumerate(rb) if x.endswith('/dutch_oven')][0], :7]
        A.append(res(s['physx_tcp_state'][:, i, :3], pot)), B.append(res(z['palm_r'], z['pot']))
        P.append(100 * np.linalg.norm(A[-1] - B[-1], axis=1).mean())
    print('author   ', spread(A))
    print('collected', spread(B))
    print('to the own demo, median cm %.1f' % np.median(P))
    for n, q in (('new rule', [r for r in ok if 'stages' in r]), ('kept from the old rule', [r for r in ok if 'stages' not in r])):
        if q and 'stages' in q[0]:
            print(n, len(q), 'from the own demo:', {k: sum(r['stages'][k]['demo'] == r['ep'] for r in q) for k in ('pick', 'drop', 'regrasp', 'stir')})
        elif q:
            print(n, len(q), 'from the own demo:', dict(pick=sum(r['pick_from'] == r['ep'] for r in q), drop=sum(r['donors'][1] == r['ep'] for r in q)))
    c = collections.Counter(r['stages']['drop']['demo'] if 'stages' in r else r['donors'][1] for r in ok)
    print('layouts per drop demo: max', max(c.values()), 'demos used', len(c), c.most_common(5))
    print('steps median %d max %d' % (np.median([r['steps'] for r in ok]), max(r['steps'] for r in ok)), 'over 628:', [r['ep'] for r in ok if r['steps'] > 628])


main()
