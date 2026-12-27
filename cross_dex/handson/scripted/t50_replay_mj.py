"""Replay lists of t50_skill.py (method replay, closed loop about a recording) in the planning MuJoCo: cheap ranking of command variants before PhysX.
  python t50_replay_mj.py --hand sharpa --params nfP.json --out x.json [--hyps 1.5:1,1.5:1.3] [--jobs 8] <list.json> [...]
Result per list row: per hypothesis whether the pull passes .3 rad with the bottle within 3 cm / 25 deg of the recorded pose, and where it was lost."""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[3])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import t50_lever as LV  # noqa: E402
from cross_dex.handson.scripted import t50_paired as TP  # noqa: E402

_S = {}


def pose_T(p):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = R.from_quat(np.asarray(p, float)[[4, 5, 6, 3]]).as_matrix(), p[:3]
    return m


def controller():
    """the class the PhysX runner uses, taken from its source (that module imports the simulator)"""
    s = (Path(__file__).with_name('t50_skill.py')).read_text()
    ns = dict(np=np, R=R, LV=LV, pose_T=pose_T)
    exec(s[s.index('class ReplayActions:'):s.index('class PairedSkill:')], ns)
    return ns['ReplayActions']


def run(a):
    hand, row, params, h = a
    if (hand, h) not in _S:
        _S[hand, h] = TP.make_sim(hand, dict(mu=h[0], mass=h[1], trig=1))
    im = _S[hand, h]
    sk = controller()(params, row, None)
    z = np.load(row['actions'])
    q = np.array(row['robot_q'])[0]
    ih = [7 + 5 * k + f for f in range(5) for k in range(4)]
    im.set(q[:7], q[ih], row['spray_full'][:7], dict(plant=row['plant_full'][:7]), row['table_full'][2])
    sk.palm_fn = lambda: pose_T(np.r_[im.D.xpos[im.PALM], im.D.xquat[im.PALM]])
    o, n, best, lost = z['obj'], len(z['action']), 0., None
    pull = LV.pull_start(z['trig'])
    for k in range(n + 25):
        s = im.state()
        c = sk.act(k, None, pose_T(s['obj']), dict(trigger=s['trig']))
        im.step(c[:26])
        s = im.state()
        w = o[min(k + 1, len(o) - 1)]
        d = float(np.linalg.norm(s['obj'][:3] - w[:3]))
        g = float(np.degrees((R.from_quat(s['obj'][[4, 5, 6, 3]]) * R.from_quat(w[[4, 5, 6, 3]]).inv()).magnitude()))
        if lost is None and (d > .06 or g > 45):
            lost = k
            if k < pull:
                break
        if k >= pull - 2 and d < .03 and g < 25:
            best = max(best, s['trig'])
        if best > .3:
            break
    return dict(ok=bool(best > .3), trig=round(best, 3), lost=lost, pull=int(pull))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--params', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--hyps', default='1.5:1', help='friction:mass factor, ..'); ap.add_argument('--jobs', type=int, default=8); ap.add_argument('lists', nargs='+')
    a = ap.parse_intermixed_args()
    P, H = json.load(open(a.params))['common'], [tuple(float(y) for y in x.split(':')) for x in a.hyps.split(',')]
    J = [(f, i, r) for f in a.lists for i, r in enumerate(json.load(open(f)))]
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        O = pool.map(run, [(a.hand, r, P, h) for _f, _i, r in J for h in H], chunksize=1)
    res = [dict(list=f, row=i, index=r['index'], actions=r['actions'], hyps=O[k * len(H):(k + 1) * len(H)]) for k, (f, i, r) in enumerate(J)]
    json.dump(res, open(a.out, 'w'))
    for f in a.lists:
        v = [sum(h['ok'] for h in x['hyps']) for x in res if x['list'] == f]
        print(Path(f).name, len(v), 'rows; passes per row', v, flush=True)
    print('MJ DONE', flush=True)


if __name__ == '__main__':
    main()
