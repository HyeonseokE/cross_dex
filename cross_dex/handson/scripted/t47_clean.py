"""Hand commands without fingers through each other (user rule 12-25: the simulators do not collide a hand with itself, so the plan
must). JSON lines on stdin {q: [20 joint targets]} -> {q, d0 mm, d1 mm, moved rad}: the closest command (few gradient steps on
cross_dex/handson/skills/paired/collide.py's overlap cost, warm-started from the last correction so that it does not flicker) whose links
are `margin` apart. Runs under the planning python (the PhysX python has no MuJoCo).  usage: t47_clean.py serve --hand sharpa"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


class Cleaner:
    def __init__(self, hand, margin=.001, iters=16, wt=None, robust=0., wthumb=1., free_index=False, fb_margin=None, pred=False):
        self.pred = pred
        from cross_dex.handson.skills.paired import collide
        from cross_dex.handson.skills.paired.hand import joint_names
        self.C = collide.hand_collision(hand); M = self.C.M
        r = M.jnt_range[[M.joint(n).id for n in joint_names(hand, 'right')]]; self.lo, self.hi = r[:, 0], r[:, 1]
        self.margin, self.iters, self.d = margin, iters, np.zeros(20)
        # free_index: index-finger pairs are left alone. Wuji2 e016801: the index at the trigger lies 4 mm in the middle finger, which friction holds on
        # the handle; correcting for it moved only the ring finger, 8 mm into the little finger. fb_margin: the measured hand is corrected from there on
        self.pm = np.array([not (free_index and 1 in (a, b)) for a, b in collide.PAIRS], float); self.fb_margin = margin if fb_margin is None else fb_margin
        self.w = np.ones(20) if wt is None else np.asarray(wt, float)
        if wt is None:
            self.w[4:8] = 0.      # the index works the trigger: its command stays (o1: with the index moved the trigger was pulled to 0.4 only), the neighbours give way
        self.w[0:4] *= wthumb     # 0: the thumb stays where the grasp put it (on the side of the handle, holding against the pull)
        self.var = []
        self.cap = np.full(20, .35); self.cap[[4 * f + j for f in range(1, 5) for j in (0, 2, 3)]] = .15      # curl joints of the fingers: little
        for f in (2, 3, 4) if robust > 0 else ():
            o = np.zeros(20); o[[4 * f, 4 * f + 2]] = -robust; self.var.append(o)
        self.I = np.zeros(20); self.fbm = np.zeros(20); self.fbm[[0, 1, 2, 3, 5, 9, 13, 17]] = 1.
        self.fbm[0:4] *= min(1., wthumb); self.fbm[5] = 0.

    def reset(self):
        self.d[:] = 0; self.I[:] = 0

    def _c(self, x, margin):
        d, J = self.C._one(np.asarray(x, float), True); r = np.maximum(margin - d, 0) / .001 * self.pm
        return float(r @ r), -2 * (r / .001) @ J

    def cost(self, x, margin=None):
        """overlap cost of the command and, with `robust` rad, of the same command with the middle, the ring or the little finger
        stopped that much earlier (the handle stops the fingers at other depths than commanded: Sharpa e016876 ring 0.2 rad short
        of its command, and there the measured hand overlapped 6.5 mm although the command was clear)"""
        margin = self.margin if margin is None else margin; c, g = self._c(x, margin)
        for off in self.var:
            c2, g2 = self._c(np.clip(x + off, self.lo, self.hi), margin); c += c2; g = g + g2 * self.fbm      # the stopped-short cases are taken apart by the spread joints and the thumb only
        return c, g

    def solve(self, x, margin=None):
        for _ in range(self.iters):
            c, g = self.cost(x, margin)
            if c <= 0:
                break
            gw = g * self.w
            x = np.clip(x - np.clip(.7 * c / (float(g @ gw) + 1e-12) * gw, -.06, .06), self.lo, self.hi)
        return x

    def feedback(self, m, gain=.3, cap=.35):
        """the measured hand overlaps although the command does not (fingers stopped by the object at other angles than
        commanded, spread joints pushed aside): integrate what would take the MEASURED posture apart, on the spread joints and
        the thumb only (the curl that holds the object is left alone), and add it to the command"""
        m = np.asarray(m, float); x = self.solve(np.clip(m, self.lo, self.hi), self.fb_margin); d = (x - m) * self.fbm
        self.I = np.clip(.97 * self.I + gain * d, -cap, cap)

    def predicted(self, q, m, step=.08, stuck=.12, gain=.25, margin=0.):
        """collision-free where the fingers WILL be, not where they are commanded: a finger held off its command by the drill (the battery foot kept
        Sharpa's little finger 0.25 rad from its command, 8 mm in the ring finger, while the commands were clear of each other) counts at its measured
        joints and does not move; the free spread joints share what is left. Integrated on the command"""
        m = np.asarray(m, float); c = np.clip(q + self.I, self.lo, self.hi); y = m + np.clip(c - m, -step, step)
        w = self.fbm * (np.abs(c - m) < stuck); keep, self.w = self.w, w; x = self.solve(y, margin); self.w = keep
        self.I = np.clip(.995 * self.I + gain * (x - y), -.35, .35)
        return np.clip(q + self.I, self.lo, self.hi)

    def __call__(self, q, m=None, fb=True, free=False):
        q = np.asarray(q, float); d0 = float(self.C.distance(q).min())
        self.dm = None if m is None else float(self.C.distance(np.asarray(m, float)).min())     # the executed posture, for the record
        if self.pred and m is not None and free:
            # nothing held yet (the approach): the command itself is made clear, at once. The integrator of predicted() trailed the quick hand change before
            # the grasp by a few steps: 5.7-5.8 mm for 1-2 steps, the only reason why 7 Sharpa layouts with 3-8 official successes were not confirmed
            x = np.clip(self.solve(np.clip(q + .9 * self.d, self.lo, self.hi)), q - self.cap, q + self.cap); self.d = x - q; self.I = self.d.copy()
            return x, d0, float(self.C.distance(x).min())
        if self.pred and m is not None:
            x = self.predicted(q, m); self.d = x - q
            return x, d0, float(self.C.distance(x).min())
        if m is not None and fb:
            self.feedback(m); q = np.clip(q + self.I, self.lo, self.hi)
        x = np.clip(q + .9 * self.d, self.lo, self.hi)
        x = np.clip(self.solve(x), q - self.cap, q + self.cap)      # never far from what was commanded: the grip must stay a grip
        self.d = x - q
        return x, d0, float(self.C.distance(x).min())


def serve(a):
    out = sys.stdout; sys.stdout = sys.stderr; cl = Cleaner(a.hand, a.margin, robust=a.robust, wthumb=a.wthumb, free_index=bool(a.free_index), fb_margin=a.fb_margin, pred=bool(a.pred))
    for line in sys.stdin:
        r = json.loads(line)
        try:
            if r.get('op') == 'reset':
                cl.reset(); o = dict(ok=True)
            else:
                x, d0, d1 = cl(r['q'], r.get('m'), r.get('fb', True), bool(r.get('free'))); o = dict(dm=None if cl.dm is None else round(1e3 * cl.dm, 2), q=x.tolist(), d0=round(1e3 * d0, 2), d1=round(1e3 * d1, 2), moved=round(float(np.abs(cl.d).max()), 3))
        except Exception as exc:  # noqa: BLE001
            o = dict(error=repr(exc)[:300])
        out.write(json.dumps(o) + '\n'); out.flush()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('op'); ap.add_argument('--hand', required=True); ap.add_argument('--margin', type=float, default=.001); ap.add_argument('--robust', type=float, default=0.); ap.add_argument('--wthumb', type=float, default=1.); ap.add_argument('--free-index', type=int, default=0); ap.add_argument('--fb-margin', type=float, default=None); ap.add_argument('--pred', type=int, default=0)
    serve(ap.parse_args())
