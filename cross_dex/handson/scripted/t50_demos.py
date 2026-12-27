"""t50 demo library for demo following: per author episode the recorded EEF52 COMMANDS (palm pose + hand20), re-expressed
for one target hand, with the bottle/plant states of the same frames.

  wuji1           commands as recorded (identity)
  wuji2 / sharpa  palm = recorded palm command @ X (one palm offset per hand, retarget_skill/reference.py xpalm);
                  hand = per-frame fingertip IK of the commanded Wuji1 hand (same Retargeter: link points + thumb-finger
                  distances), so the closing depth of the command is kept too
Output npz: ep (N), n (N frames), cat arrays with offsets: palm (wxyz pose7), hand (20), spray (7), trig, tcp (author measured),
plant0, spray0, reset_seed. CPU only.
Usage: python t50_demos.py --states <physx_wuji1_states> --parquet <dir episode_XXXXXX.parquet> --hand wuji2 --xpalm xpalm.json
       --out demos_wuji2.npz [--jobs 12] [--first 9100 --count 500]
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / 'retarget_skill'))
sys.path.insert(0, str(HERE.parents[4] / 'handson' / 'scripts' / 'physx_wuji1'))

_RT = {}


def one(args):
    states, parquet, hand, X, ep = args
    import pyarrow.parquet as pq
    from states import read_episode
    try:
        meta, st = read_episode(states, ep)
    except Exception as exc:
        return dict(ep=ep, error=repr(exc))
    act = np.stack(pq.read_table(Path(parquet) / f'episode_{ep[1:]}.parquet')['action'].to_pylist()).astype(float)
    si = meta['robot_sides'].index('right')
    T = min(len(act), len(st['physx_tcp_state']))
    M = np.zeros((T, 4, 4)); M[:, 3, 3] = 1
    M[:, :3, :3] = R.from_rotvec(act[:T, 3:6]).as_matrix(); M[:, :3, 3] = act[:T, :3]
    M = M @ np.asarray(X)
    q = R.from_matrix(M[:, :3, :3]).as_quat()
    palm = np.concatenate([M[:, :3, 3], q[:, [3, 0, 1, 2]]], 1)
    h1 = act[:T, 6:26]
    err = 0.0
    if hand == 'wuji1':
        h2 = h1
    else:
        from reference import Retargeter
        if hand not in _RT:
            _RT[hand] = Retargeter(hand, 'right', X)
        rt = _RT[hand]
        h2 = np.zeros_like(h1)
        qp = np.clip(h1[0], rt.dst.lo, rt.dst.hi)
        e = []
        for t in range(T):
            qp = rt.solve(h1[t], qp, qprev=qp if t else None, nfev=60 if t == 0 else 25)
            h2[t] = qp
            if t % 10 == 0:
                e.append(rt.check(h1[t], qp)[0])
        err = (np.mean(e, 0) * 1e3).round(1).tolist()
    bodies = meta['rigid_body_names']
    ip = [i for i, n in enumerate(bodies) if n.endswith('plant/plant')][0]
    return dict(ep=ep, T=T, palm=palm, hand=h2, spray=st['physx_task_articulation_root_state'][:T, 0, :7],
                trig=st['physx_task_articulation_dof_position'][:T, 0, 0], tcp=st['physx_tcp_state'][:T, si, :7],
                plant0=st['physx_task_rigid_body_state'][0, ip, :7], err=err)


def main():
    ap = argparse.ArgumentParser()
    for k in ('--states', '--parquet', '--hand', '--out'):
        ap.add_argument(k, required=True)
    ap.add_argument('--xpalm')
    ap.add_argument('--first', type=int, default=9100)
    ap.add_argument('--count', type=int, default=500)
    ap.add_argument('--jobs', type=int, default=12)
    a = ap.parse_args()
    X = np.eye(4) if a.hand == 'wuji1' else np.asarray(json.loads(Path(a.xpalm).read_text())['right']['X'])
    eps = [f'e{i:06d}' for i in range(a.first, a.first + a.count)]
    with Pool(a.jobs) as p:
        res = p.map(one, [(a.states, a.parquet, a.hand, X, e) for e in eps], chunksize=4)
    bad = [r for r in res if 'error' in r]
    print('errors', len(bad), bad[:3])
    res = [r for r in res if 'error' not in r]
    n = np.array([r['T'] for r in res])
    cat = {k: np.concatenate([r[k] for r in res]).astype(np.float32) for k in ('palm', 'hand', 'spray', 'trig', 'tcp')}
    np.savez_compressed(a.out, ep=np.array([r['ep'] for r in res]), n=n, off=np.r_[0, np.cumsum(n)],
                        plant0=np.stack([r['plant0'] for r in res]), X=X, **cat)
    if a.hand != 'wuji1':
        print('tip err mm mean', np.mean([r['err'] for r in res], 0).round(1))
    print('DEMOS DONE', a.hand, len(res), 'frames', int(n.sum()), 'median', int(np.median(n)))


if __name__ == '__main__':
    main()
