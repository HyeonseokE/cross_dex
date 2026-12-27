"""t37: how hard can the bristles be pushed before the brush turns in the hand? MuJoCo (point contacts, condim 3), CPU only.

The hand starts in a state recorded in PhysX after the lift (rollout.npz of t37_aspire.py: joints, palm, brush). A candidate is a new finger
command; the fingers close onto it, then the bristle point is pushed in directions perpendicular to the handle (and along it) with growing force.
A direction holds a force while the brush turns less than TURN deg in the hand. Fingers through each other are measured with paired/collide.py.
  probe  : hold table of the recorded command itself
  search : CEM over per-finger changes of the command (same bend in neighbouring fingers preferred), prints / stores the best commands
  dirs   : directions of the real push (bottle radius, climb friction) in the palm frame, from recorded scrubs
Usage: t37_hold.py probe --hand sharpa --run <run dir> --at 196
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
os.environ.setdefault('T37_CONDIM', '3')
sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parent)]
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402

import t37_paired as TP  # noqa: E402
from cross_dex.handson.skills.paired.collide import NAMES, hand_collision  # noqa: E402

BR = np.array([-.088, 0, 0]); FS = (1, 2, 3, 4, 5, 6, 8, 10); TURN = 10.
IH = [7 + 5 * k + f for f in range(5) for k in range(4)]
Q = lambda x: R.from_quat(np.asarray(x, float)[..., [1, 2, 3, 0]])  # noqa: E731  wxyz


def rollout(run):
    return np.load(sorted(glob.glob(f'{run}/**/rollout.npz', recursive=True))[-1], allow_pickle=True)


def state(run, at):
    z = rollout(run); q = z['sub_q'][at - 1, -1, 0].astype(float); t = z['sub_target'][at - 1, -1, 0].astype(float)
    return dict(arm=q[:7], q=q[IH], cmd=t[IH], palm=z['palm_r'][at - 1].astype(float), brush=z['brush'][at - 1].astype(float), run=str(run), at=at, ff=z['ff'][at - 1])


class Hold:
    def __init__(self, hand, mu=.9):
        self.im = TP.make_sim(hand, dict(mu=mu, condim=int(os.environ['T37_CONDIM']))); self.hand = hand; self.C = hand_collision(hand)
        self.lim = self.im.M.jnt_range[[self.im.M.joint(n).id for n in TP.joint_names(hand)]] if hasattr(TP, 'joint_names') else None

    def rel(self):
        s = self.im.state(); a = R.from_rotvec(s['palm'][3:]); return a.inv() * Q(s['obj'][3:]), a.inv().apply(s['obj'][:3] - s['palm'][:3])

    def settle(self, S, cmd, n=30, hold=15):
        im = self.im; far = dict(bottle=np.r_[5., 5., 1., 1, 0, 0, 0])
        im.set(S['arm'], S['q'], S['brush'], far, 0., hand_t=S['cmd']); im.D.xfrc_applied[:] = 0
        self.pc = im.state()['palm'].copy(); r0, p0 = self.rel(); self.r00, self.p00 = r0, p0
        for k in range(n + hold):
            w = min(1., (k + 1) / n); im.step(np.r_[self.pc, S['cmd'] + (cmd - S['cmd']) * w])
        r, p = self.rel(); self.cmd = cmd
        self.saved = mujoco.MjData(im.M); mujoco.mj_copyData(self.saved, im.M, im.D)
        return dict(turn=float(np.degrees((r0.inv() * r).magnitude())), move=float(1e3 * np.linalg.norm(p - p0)), ff=im.forces()[0].copy(), q=im.state()['hand'], rel=(r, p))

    def push(self, u, fs=FS, k=6):
        """u: direction in the palm frame. Largest force held, turn at each force"""
        im = self.im; mujoco.mj_copyData(im.D, im.M, self.saved); r0, _ = self.rel(); a = R.from_rotvec(im.state()['palm'][3:]); f = a.apply(u); ok, t = 0., []
        for F in fs:
            for _ in range(k):
                b = im.state()['obj']; im.D.xfrc_applied[im.SP, :3] = f * F
                im.D.xfrc_applied[im.SP, 3:] = np.cross(Q(b[3:]).apply(BR) + b[:3] - im.D.xipos[im.SP], f * F)
                im.step(np.r_[self.pc, self.cmd])
            r, _ = self.rel(); x = float(np.degrees((r0.inv() * r).magnitude())); t.append(x)
            if x > TURN:
                break
            ok = F
        im.D.xfrc_applied[:] = 0
        return ok, t

    def fan(self, n=8):
        """directions perpendicular to the handle (palm frame), then along it"""
        ax = self.rel()[0].apply([1., 0, 0]); e1 = np.cross(ax, [0, 0, 1.]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
        return [np.cos(a) * e1 + np.sin(a) * e2 for a in np.arange(n) * 2 * np.pi / n] + [ax, -ax]

    def overlap(self, q):
        d = -1e3 * self.C.distance(q); i = int(np.argmax(d)); return float(d[i]), NAMES[i]


def probe(a):
    H = Hold(a.hand, a.mu); S = state(a.run, a.at); print('PhysX ff', S['ff'].round(1), 'cmd-q', (S['cmd'] - S['q']).round(2).tolist())
    s = H.settle(S, S['cmd']); print('MuJoCo ff', s['ff'].round(1), 'settle turn %.1f deg move %.1f mm' % (s['turn'], s['move']), 'overlap mm', H.overlap(s['q']))
    for u in H.fan():
        ok, t = H.push(u); print('  push', u.round(2), 'held N', ok, 'turn', np.round(t, 1).tolist())


def dirs(a):
    """real push directions: rollouts in which the bristles touch, up to 15 deg of in-hand turn"""
    for run in a.run.split(','):
        for f in sorted(glob.glob(run + '/**/rollout.npz', recursive=True)):
            z = np.load(f, allow_pickle=True); on = np.where(z['f_scrub'] > .05)[0]
            if not len(on):
                continue
            P, B, O = Q(z['palm_r'][:, 3:]), Q(z['brush'][:, 3:]), Q(z['bottle'][:, 3:]); rel = P.inv() * B; r0 = rel[max(on[0] - 3, 0)]
            on = [t for t in on if np.degrees((r0.inv() * rel[t]).magnitude()) < 15]
            bp = z['brush'][:, :3] + B.apply(BR) - z['bottle'][:, :3]; h = O.apply([0, 0, 1.]); er = bp - h * (bp * h).sum(1)[:, None]; er /= np.linalg.norm(er, axis=1)[:, None]
            m = lambda v: np.round(P[on].inv().apply(v[on]).mean(0), 2).tolist()  # noqa: E731
            print(f.split('runs/')[-1][:45], len(on), 'radial out (palm)', m(er), 'down (palm)', m(-h), 'brush axis (palm)', m(B.apply([1., 0, 0])), 'max f %.1f' % z['f_scrub'].max())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what'); ap.add_argument('--hand', default='sharpa'); ap.add_argument('--run'); ap.add_argument('--at', type=int, default=196); ap.add_argument('--mu', type=float, default=.9)
    a = ap.parse_args(); globals()[a.what](a)
