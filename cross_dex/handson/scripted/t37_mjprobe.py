"""t37: MuJoCo rollout of the paired skill with a stored (pkl/json) layout; prints the same trace as the PhysX rollout summary
(bristle r/z in the bottle frame, in-hand rotation since the lift, scrub force, finger forces) to compare the two simulators.
Run: t37_mjprobe.py --hand wuji2 --ep 5965 --dir <paired dir> [--hyp 0] [--th '{"press":0.0}'] [--step 10]"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t37_paired as TP  # noqa: E402
from cross_dex.handson.skills.paired.se3 import T7, T7w  # noqa: E402


def roll(hand, ep, d, hyp=0, th_over=None, step=10, quiet=False):
    f = Path(d) / f'e{ep:06d}_{hand}'
    D = pickle.load(open(f'{f}.pkl', 'rb')); th = json.loads(Path(f'{f}.json').read_text())['th']; th.update(th_over or {})
    im, H = TP.sim_of(hand, hyp); h0 = D['h0']
    im.set(h0['arm'], np.zeros(20), h0['obj'], dict(bottle=h0['bottle']), h0['table_z'])
    st0 = dict(im.state(), bottle=h0['bottle']); sk = TP.Skill(H, D['P'], D['G'], th, st0)
    Bo = T7(h0['bottle']); o, rel0, z0 = [], None, st0['obj'][2]
    for i in range(int(sk.b[-1]) + 400):
        if sk.last:
            break
        c, n = sk.act(TP.sim_state(im, h0['bottle'])); im.step(c)
        x = dict(im.state(), f=im.forces()[0], cmd=c, tag=n, fs=TP.scrub_force(im)); x['touch'] = x['fs'] > 1e-6; o.append(x)
        Br, Pa = T7(x['obj']), T7w(x['palm']); rel = Br[1].inv() * Pa[1]
        if rel0 is None and n == 'carry':
            rel0 = rel
        if not quiet and rel0 is not None and i % step == 0:
            bp = TP.bristle_in_bottle(Bo, Br); ax = Bo[1].inv().apply(Br[1].apply([1., 0, 0])); az = np.arctan2(bp[1], bp[0])
            print('  %3d %-7s r %.3f z %.3f axr %+.2f axu %+.2f inhand %3.0f fs %5.2f ff %s' % (
                i, n, np.hypot(bp[0], bp[1]), bp[2], ax @ [np.cos(az), np.sin(az), 0], ax[2], np.degrees((rel0.inv() * rel).magnitude()), x['fs'],
                np.round(x['f'], 1).tolist()), getattr(sk, 'dbg', ''),
                'jm %.2f' % float(np.minimum(x['arm'] - im.LO, im.HI - x['arm']).min()),
                'hb', sorted({im.M.body(bb).name[-14:] for g1, g2 in im.D.contact.geom[:im.D.ncon] for aa, bb in ((im.M.geom_bodyid[g1], im.M.geom_bodyid[g2]), (im.M.geom_bodyid[g2], im.M.geom_bodyid[g1])) if aa == im.task.bottle_body and bb != im.SP}),
                'bt', sorted({im.M.body(bb).name[-10:] for g1, g2 in im.D.contact.geom[:im.D.ncon] for aa, bb in ((im.M.geom_bodyid[g1], im.M.geom_bodyid[g2]), (im.M.geom_bodyid[g2], im.M.geom_bodyid[g1])) if aa == im.SP and bb not in im.FB and bb != im.PALM and bb != im.task.bottle_body}))
    print('own', dict(pr=sk.pr, path=round(sk.path, 3), viol=sk.viol, wait=sk.wait, steps=len(o)))
    c = TP.score(o, sk, st0)
    return c, o, sk


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--ep', type=int, required=True); ap.add_argument('--dir', required=True)
    ap.add_argument('--hyp', type=int, default=0); ap.add_argument('--th', default='{}'); ap.add_argument('--step', type=int, default=10)
    a = ap.parse_args()
    c, o, sk = roll(a.hand, a.ep, a.dir, a.hyp, json.loads(a.th), a.step)
    print('N', sk.N, 'score', json.dumps(c[2], default=str))
