"""t45: recorded states of tries and author demos side by side as frame strips (joint angles and object poses of the PhysX record drawn with
the MuJoCo geometry, CPU rendering, no physics). Two close views per episode (from the front, from the side), camera on a spoon point.
Usage: MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa t45_view.py <out.jpg> <spec> [<spec> ...]
  spec: <hand>:<rollout dir>:<frames>:<focus>[:<title>]  or  author:<ep>:<frames>:<focus>[:<title>];  frames: 1,4,9 or a-b/step;  focus: head|handle|pot|hand (three views)|left (left hand, three views)|pinch (views
along the spoon and across it, camera fixed at the spoon's place in the first frame: a sliding spoon is seen to move)"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cross_dex.handson.scripted.t45_paired import DATA, T7, T7w, load, make_sim  # noqa: E402

W, H = 300, 260
TIPS = dict(finger1=(.9, .1, .1, 1), finger2=(.1, .7, .1, 1), finger3=(.1, .3, .95, 1), finger4=(.6, .6, .6, 1), finger5=(.6, .6, .6, 1))      # thumb red, index green, middle blue
_S = {}


def sim(hand, side='right'):
    if (hand, side) not in _S:
        im = make_sim(hand, side=side)
        M = im.M
        for i in range(M.ngeom):
            b = mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_BODY, M.geom_bodyid[i]) or ''
            n = mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_GEOM, i) or ''
            c = (1, .6, .1, 1) if b == 'spoon' else (.5, .5, .6, .25) if b == 'pot' else (.35, .3, .28, 1) if 'table' in n else next((v for k, v in TIPS.items() if k in b), (.75, .75, .75, 1))
            M.geom_rgba[i] = c
            M.geom_matid[i] = -1
        M.vis.headlight.ambient[:], M.vis.headlight.diffuse[:] = .45, .55
        _S[hand, side] = (im, mujoco.Renderer(M, H, W))
    return _S[hand, side]


def frames(s, n):
    if '-' in s:
        r, st = s.split('/')
        a, b = r.split('-')
        return [min(i, n - 1) for i in range(int(a), int(b) + 1, int(st))]
    return [min(int(x), n - 1) for x in s.split(',')]


def order(hand, d, side='right'):
    """(arm, hand) columns of the recorded joints: names from the raw.json of any success of this hand"""
    for r in (Path(d).parent, *(DATA / 'raw/p1').glob('*/ep')):
        for f in sorted(r.glob('*/raw.json')):
            j = json.loads(f.read_text())
            if j['hand_type'] == hand:
                N = j['robot_joint_names'][side]
                return [N.index(f'joint{k}_{side}') for k in range(1, 8)], [N.index(x) for x in j['hand_control_order'][side]]
    raise FileNotFoundError('no raw.json of ' + hand)


def episode(spec):
    p = spec.split(':')
    if p[0] == 'author':
        h = load(int(p[1]))
        if p[3] == 'left':
            g = load(int(p[1]), 'left')
            h = dict(h, arm=g['arm'], hand=g['hand'])
        a = dict(arm=h['arm'], hand=h['hand'], spoon=h['obj'], pot=h['others']['pot'], force=None)
        return 'wuji1', a, frames(p[2], len(h['obj'])), p[3], p[4] if len(p) > 4 else f'author {p[1]}'
    if p[1].endswith('.npz'):           # rollout of the MuJoCo model (save_sim)
        z = np.load(p[1])
        a = dict(arm=z['arm'], hand=z['hand'], spoon=z['obj'], pot=z['pot'], force=z['f'])
        return p[0], a, frames(p[2], len(z['arm'])), p[3], p[4] if len(p) > 4 else 'mujoco'
    z = np.load(p[1] + '/rollout.npz', allow_pickle=True)
    sd = 'left' if p[3] == 'left' else 'right'
    q, (ia, ih) = z['sub_q'][:, -1, int(sd == 'left')], order(p[0], p[1], sd)
    a = dict(arm=q[:, ia], hand=q[:, ih],
             spoon=z['spoon'], pot=z['pot'], force=z['force_r'], palm=z['palm_l' if sd == 'left' else 'palm_r'])
    return p[0], a, frames(p[2], len(q)), p[3], p[4] if len(p) > 4 else Path(p[1]).name


def save_sim(o, path):
    np.savez(path, **{k: np.array([x[k] for x in o]) for k in ('arm', 'hand', 'obj', 'pot', 'f')}, tag=np.array([x['tag'] for x in o]))


def main():
    rows = []
    for spec in sys.argv[2:]:
        hand, a, F, focus, title = episode(spec)
        im, r = sim(hand, 'left' if focus == 'left' else 'right')
        O0 = T7(a['spoon'][F[0]])
        ax = O0[1].apply([0, 0, 1.])
        hd = np.degrees(np.arctan2(-ax[1], -ax[0]))
        for az, el in ((hd, -6), (hd + 90, -6)) if focus == 'pinch' else ((180, -12), (90, -12), (270, -12)) if focus in ('hand', 'left') else ((180, -12), (90, -12)):
            row = Image.new('RGB', (W * len(F), H))
            for c, k in enumerate(F):
                im.set(a['arm'][k], a['hand'][k], *((a['pot'][k], dict(spoon=a['spoon'][k])) if focus == 'left' else (a['spoon'][k], dict(pot=a['pot'][k]))), None)
                O = T7(a['spoon'][k])
                cam = mujoco.MjvCamera()
                cam.lookat[:] = a['pot'][k][:3] + [0, 0, .08] if focus == 'pot' else O[0] + O[1].apply([0, 0, -.05 if focus == 'head' else .02])
                if focus == 'pinch':
                    cam.lookat[:] = O0[0] + O0[1].apply([0, 0, -.055]) + [0, 0, .02]
                if focus in ('hand', 'left'):
                    p6 = T7w(im.state()['palm'])
                    cam.lookat[:] = p6[0] - [0, 0, .04]
                cam.distance, cam.azimuth, cam.elevation = .55 if focus == 'pot' else .22 if focus == 'pinch' else .42 if focus in ('hand', 'left') else .34, az, el
                r.update_scene(im.D, cam)
                I = Image.fromarray(r.render())
                t = f'{title} f{k}' + ('' if a['force'] is None else f" F{float(np.sum(a['force'][k])):.0f}") + f' x{abs(O[1].apply([1., 0, 0])[2]):.2f}'
                if 'palm' in a and c == 0:
                    e = np.linalg.norm(np.asarray(im.state()['palm'])[:3] - a['palm'][k][:3])
                    if e > .005:
                        t += f' FK OFF {1e3 * e:.0f}mm'
                ImageDraw.Draw(I).text((4, 3), t, fill=(255, 255, 0))
                row.paste(I, (c * W, 0))
            rows.append(row)
    G = Image.new('RGB', (max(x.width for x in rows), H * len(rows)))
    for i, x in enumerate(rows):
        G.paste(x, (0, i * H))
    G.save(sys.argv[1], quality=85)
    print('wrote', sys.argv[1], G.size)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    import os
    os._exit(0)
