"""Close pictures of the hand next to the author at the same phase: palm side, back of the hand, thumb side (recorded joints and objects drawn with the MuJoCo
geometry on the CPU; no physics, no GPU). Thumb red, index green, middle blue, ring yellow, pinky violet; object orange.

  MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python natural_view.py --task t50 --hand sharpa --author 9130 --out x.jpg [--frames 10,40,..] [--views palm,back,side] <episode>
Columns: the middle of every phase and the frames of the worst flags (or --frames). The author column shows the same phase at the same fraction of it.
  ... natural_view.py --task t50 --zero --out x.jpg      every joint of the three hands bent alone from the zero pose (sign and zero check)"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from cross_dex.handson.skills.paired import natural as N  # noqa: E402

W, H = 230, 230
COL = ((.9, .1, .1, 1), (.1, .7, .1, 1), (.1, .35, .95, 1), (.95, .8, .1, 1), (.7, .2, .85, 1))
VIEW = dict(palm=(1, 0, .1), back=(-1, 0, .1), side=(.1, 1, .1))             # camera side in the palm frame (x: palm normal, y: thumb side, z: fingers)
_R = {}


def renderer(task, hand, side):
    k = (task, hand, side)
    if k not in _R:
        hm = N._HM.setdefault(k, None) or N.HandModel(*k)
        N._HM[k] = hm
        M = hm.im.M
        M.vis.headlight.ambient[:], M.vis.headlight.diffuse[:], M.vis.headlight.specular[:] = .45, .55, 0
        M.light_active[:] = 0
        for g in range(M.ngeom):
            b = M.geom_bodyid[g]
            f = hm.im.FB.get(b)
            M.geom_matid[g] = -1
            c = np.array(COL[f - 1]) if f else np.array((.75, .75, .75, 1) if b in hm.rob else (.4, .35, .3, .15) if b in hm.skip else (1, .55, .1, .28 if b in hm.im.OBJ else .12))
            if f:
                c[:3] = c[:3] * (.55 + .15 * (hm.link[b] - 1))
            if f and not (M.geom_contype[g] or M.geom_conaffinity[g]) and any(M.geom_contype[x] for x in range(M.ngeom) if M.geom_bodyid[x] == b):
                c[3] = 1
            M.geom_rgba[g] = c
        _R[k] = (hm, mujoco.Renderer(M, H, W))
    return _R[k]


def shot(hm, r, view, dist=.36, look=(.03, 0, .10)):
    D, P = hm.im.D, hm.im.PALM
    Rp, p0 = D.xmat[P].reshape(3, 3), D.xpos[P]
    s = 1 if hm.side == 'right' else -1
    d = np.array(VIEW[view], float) * [1, s, 1]
    d = Rp @ (d / np.linalg.norm(d))
    at = p0 + Rp @ np.array(look)
    up = Rp[:, 2] - d * (Rp[:, 2] @ d)
    r.update_scene(D, mujoco.MjvCamera())
    for c in r.scene.camera:
        c.pos[:], c.forward[:], c.up[:] = at + dist * d, -d, up / np.linalg.norm(up)
    return Image.fromarray(r.render())


def same_moment(ma, mb, i):
    """author frame of the phase of frame i of ours, at the same fraction of the phase"""
    p = mb['phase'][i]
    b, a = np.flatnonzero(mb['phase'] == p), np.flatnonzero(ma['phase'] == p)
    if not len(a):
        return int(round(i / max(len(mb['phase']) - 1, 1) * (len(ma['phase']) - 1)))
    return int(a[int(round(np.searchsorted(b, i) / max(len(b) - 1, 1) * (len(a) - 1)))])


def label(im, t, col=(255, 255, 0)):
    ImageDraw.Draw(im).multiline_text((4, 3), t, fill=col)
    return im


def sheet(task, hand, side, path, author, frames, views, out, cmd=None):
    e, a = N.load(task, hand, path, side), N.load_author(task, author, side)
    if cmd:                             # hand commands of natural_fix.py on the recorded arm and object (not simulated)
        z = np.load(cmd); h = z['hand']                # 'off' (moved palm) is not drawn here: use a rollout
        e = dict(e, q=np.r_[e['q'][:1], h[:-1]], cmd=None, name='PLAN ' + e['name'])
    m, ma = N.measure(task, e), N.measure(task, a)
    note = {}
    if frames is None:
        frames = [int(np.median(np.flatnonzero(m['phase'] == p))) for p in range(5) if (m['phase'] == p).any()]
        s = N.author(task, side).score(m)
        for k in sorted((k for k in N.ITEMS if s[k]['flag']), key=lambda k: -s[k]['times'])[:4]:
            note.setdefault(s[k]['frame'], []).append(f"{k} {s[k]['finger']}")
        frames = sorted(set(frames) | set(note))
    G = Image.new('RGB', (W * len(frames), 2 * H * len(views)))
    for c, i in enumerate(frames):
        j = same_moment(ma, m, i)
        for q, (ep, k, mm, h) in enumerate(((a, j, ma, 'wuji1'), (e, i, m, hand))):
            hm, r = renderer(task, h, side)
            hm.pose(ep, k)
            for v, view in enumerate(views):
                t = f"{'AUTHOR ' + str(author) if q == 0 else h + ' ' + ep['name'][-14:]} f{k}\n{view} {N.PHASES[mm['phase'][k]]}" + ('\n' + '\n'.join(note.get(i, [])) if q else '')
                G.paste(label(shot(hm, r, view), t, (120, 255, 255) if q == 0 else (255, 255, 0)), (c * W, (2 * v + q) * H))
    G.save(out, quality=85)
    print('wrote', out, G.size, 'frames', frames)


def zero(task, out, a=.7):
    """rows: hand; columns: zero pose, then thumb joints 1-4 and index joints 1-4 (all fingers' for the last four) bent alone by a rad, palm and side view"""
    rows = []
    for hand in ('wuji1', 'wuji2', 'sharpa'):
        hm, r = renderer(task, hand, 'right')
        im = hm.im
        for view in ('palm', 'side'):
            row = Image.new('RGB', (W * 9, H))
            for c in range(9):
                q = np.zeros(20)
                if 1 <= c <= 4:
                    q[c - 1] = a
                elif c > 4:
                    q[[4 * f + c - 5 for f in range(1, 5)]] = (.35 * N.abd_sign(hand) if c == 6 else a)
                im.D.qpos[:] = 0
                im.D.qpos[im.SQ:im.SQ + 7] = [5, 5, -5, 1, 0, 0, 0]
                im.D.qpos[im.QH] = q
                mujoco.mj_forward(im.M, im.D)
                n = 'zero' if c == 0 else f'thumb j{c} +{a}' if c < 5 else f"fingers j{c - 4} {'canon +.35' if c == 6 else f'+{a}'}"
                row.paste(label(shot(hm, r, view), f'{hand} {view}\n{n}'), (c * W, 0))
            rows.append(row)
    G = Image.new('RGB', (rows[0].width, H * len(rows)))
    for i, x in enumerate(rows):
        G.paste(x, (0, i * H))
    G.save(out, quality=85)
    print('wrote', out, G.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=N.TASKS)
    ap.add_argument('--hand')
    ap.add_argument('--side', default='right')
    ap.add_argument('--author', type=int)
    ap.add_argument('--frames')
    ap.add_argument('--views', default='palm,back,side')
    ap.add_argument('--out', default='natural.jpg')
    ap.add_argument('--cmd', help='npz of natural_fix.py: draw its commands instead of the recorded fingers')
    ap.add_argument('--zero', action='store_true')
    ap.add_argument('episode', nargs='?')
    a = ap.parse_intermixed_args()
    if a.zero:
        zero(a.task, a.out)
    else:
        sheet(a.task, a.hand, a.side, a.episode, a.author, [int(x) for x in a.frames.split(',')] if a.frames else None, a.views.split(','), a.out, a.cmd)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    import os
    os._exit(0)                 # osmesa teardown can hang
