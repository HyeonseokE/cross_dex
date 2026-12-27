"""t45: search handle grasps for holding strength (MuJoCo, one floating spoon, the arm holds still). The hand closes on a spoon that is only
held back a little (0.4 N at 0.1 m/s), as it leans in the pot, a few mm and degrees off its expected place and with the hand turned about the pinch axis; then the
bowl is pushed in six directions with growing force. Score: largest force held (weakest direction twice, mean once), averaged over the starts;
grasps at joint limits, bent backwards, with overlapping fingers or very high forces lose points.
Usage: t45_hold.py <hand> <out.pkl> <n grips> <iterations> <population> <procs> <seed grips.pkl> [...]"""
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cross_dex.handson.scripted.t45_paired import *  # noqa: E402,F403
from cross_dex.handson.scripted.t45_paired import closing, mul, inv, spin  # noqa: E402

FS = (.25, .5, 1, 1.5, 2, 3)
KEYS = ['off0', 'off1', 'off2', 'rot0', 'rot1', 'rot2', 'thz', 'fiz', 'cy', 'sq', 'lag', 'open']
SD = np.array([.005, .005, .005, .1, .1, .1, .006, .006, .002, .005, .15, .004])
LO = np.r_[[-.03] * 3, [-.6] * 3, -.02, -.02, -.006, .008, -.6, .016]
HI = np.r_[[.03] * 3, [.6] * 3, .02, .02, .006, .035, .6, .04]
_P = {}


def starts(seed, n=4):
    """the exact place first, then n - 1 random ones: offset (m), turn (rad), share of the allowed turn about the pinch axis"""
    r = np.random.default_rng(seed)
    return [(np.zeros(3), np.zeros(3), 0.)] + [(r.normal(0, [.002, .002, .004]), r.normal(0, .07, 3), float(r.uniform(-1, 1))) for _ in range(n - 1)]


def test(hand, s, x, start):
    """-> (force held per direction +-x +-y +-z of the spoon (N), force before pushing, how far the closing moved the bowl (m), grasp)"""
    if hand not in _P:
        _P[hand] = (*sim_of(hand), load(5668))
    im, H, h = _P[hand]
    context(hand, h)
    M, D, th = im.M, im.D, {**TH2, **dict(zip(KEYS, x))}
    sel = {k: v for k, v in s['s2'].items() if k not in ('sq', 'lag')}
    g = Grasp(H, s['G2'], sel, th)
    dp, dr, a = start
    z = np.array(list(sel['z'].values()))
    a *= np.arcsin(min(1., .006 / max(np.abs(z - z.mean()).max(), 1e-3)))
    mujoco.mj_resetData(M, D)
    D.qpos[im.QA] = h['arm'][0]
    mujoco.mj_kinematics(M, D)
    p0 = im.state()['palm'].copy()
    O0 = mul(mul(T7w(p0), inv(spin(sel, g.T, a))), (dp, R.from_rotvec(dr)))
    far, b, r = dict(pot=np.r_[5., 5., 1., 1, 0, 0, 0]), im.SP, []
    v = M.jnt_dofadr[M.joint(im.task.obj_joint).id]

    def head():
        w = mul(inv(T7w(im.state()['palm'])), T7(im.state()['obj']))
        return w[0] + w[1].apply(HEAD)

    M.dof_damping[v:v + 6] = 0
    im.set(h['arm'][0], g.qo, to7(O0), far, TOP - .6, hand_t=g.qo)
    h1 = head()
    for k in range(14):
        M.dof_damping[v:v + 6] = [4, 4, 4, .04, .04, .04] if k < 10 else 0          # like the friction of its two supports, 0.4 N at 0.1 m/s
        D.xfrc_applied[b, 2] = 9.81 * M.body_mass[b] * (k < 10)
        im.step(np.r_[p0, closing(g, (k + 1) / 10)])
    D.xfrc_applied[b] = 0
    F0, moved = im.forces()[0], float(np.linalg.norm(head() - h1))
    if F0[1] < .05 or F0[2:].sum() < .05 or moved > .08:
        return np.zeros(6), F0.sum(), moved, g
    keep = (D.qpos.copy(), D.qvel.copy(), D.act.copy(), D.ctrl.copy(), D.qacc_warmstart.copy())
    for ax in range(3):
        for sg in (1, -1):
            D.qpos[:], D.qvel[:], D.act[:], D.ctrl[:], D.qacc_warmstart[:] = keep
            mujoco.mj_forward(M, D)
            ok, h0 = 0., head()
            for F in FS:
                for _k in range(5):
                    O = T7(im.state()['obj'])
                    f = O[1].apply(np.eye(3)[ax] * sg * F)
                    D.xfrc_applied[b, :3], D.xfrc_applied[b, 3:] = f, np.cross(O[1].apply(HEAD), f)
                    im.step(np.r_[p0, g.qs])
                if not np.linalg.norm(head() - h0) < .03:
                    break
                ok = F
            D.xfrc_applied[b] = 0
            r.append(ok)
    return np.array(r), F0.sum(), moved, g


def rate(a):
    hand, i, s, x, S = a
    try:
        out, mv = [], []
        for st in S:
            r, F, m, g = test(hand, s, x, st)
            out.append(r), mv.append(m)
            if len(out) == 2 and np.sum(out) == 0:
                break
        n, o = len(S), np.array(out)
        im, H = _P[hand][:2]
        bad = 0.
        for q in (g.qg, g.qs):
            bad += .3 * np.maximum(0, .05 - np.minimum(q - H.lo, H.hi - q)[:8]).sum() / .05 + .5 * np.maximum(0, -.1 - np.r_[q[2:4], q[6:8]]).sum() / .1
        bad += sum(.05 * max(0., float(np.degrees(q[2] + q[3])) - 75) for q in (g.qo, g.qg, g.qs))        # curled thumb: the author's stays below 33 deg, the check fails at 93
        bad += .5 * max(0., *(1e3 * overlap(im, q)[0] for q in (g.qg, g.qo))) + max(0, F - 45) / 30
        return i, x, (2 * o.min(1).sum() + o.mean(1).sum()) / n - bad - 10 * min(.1, float(np.mean(mv))), o.min(1), o.mean(), float(np.mean(mv)), g.T, g.qg, g.qs, g.qo
    except (np.linalg.LinAlgError, ValueError) as e:
        return i, x, -99., repr(e)


def first_x(s):
    """start values: of an earlier search if there was one, else three orders of closing"""
    b = s['s2']
    if 'sq' in b:
        return [np.r_[[0.] * 9, b['sq'], b['lag'], s.get('open', .028)]]
    return [np.r_[[0.] * 9, .02, l, .028] for l in (-.3, 0., .3)]


NS = int(__import__('os').environ.get('STARTS', 4))      # starts per candidate


def main():
    hand, out, n, its, pop, pr = *sys.argv[1:3], *map(int, sys.argv[3:7])
    S = [s for f in sys.argv[7:] for s in pickle.load(open(DATA / 'tune' / f, 'rb'))]
    rng = np.random.default_rng(0)
    with mp.get_context('fork').Pool(pr) as po:
        T0 = starts(7)
        r = po.map(rate, [(hand, i, s, x, T0) for i, s in enumerate(S) for x in first_x(s)], chunksize=1)
        first = {}
        for a in sorted(r, key=lambda a: -a[2]):
            first.setdefault(a[0], a)
        ids = list(first)[:n]
        print(hand, 'seeds', len(S), 'errors', sum(a[2] < -50 for a in r), 'start scores', [(i, S[i]['ep'], round(first[i][2], 2)) for i in ids], flush=True)
        m, sd = {i: first[i][1].copy() for i in ids}, {i: SD.copy() for i in ids}
        for it in range(its):
            t, J = time.time(), starts(100 + it, NS)
            res = po.map(rate, [(hand, i, S[i], np.clip(m[i] + sd[i] * rng.normal(size=len(SD)) * (k > 0), LO, HI), J) for i in ids for k in range(pop)], chunksize=1)
            for i in ids:
                q = sorted([a for a in res if a[0] == i], key=lambda a: -a[2])[:max(4, pop // 5)]
                e = np.array([a[1] for a in q])
                m[i], sd[i] = .7 * e.mean(0) + .3 * m[i], np.maximum(.6 * e.std(0) + .4 * sd[i], .2 * SD)
            print('it', it, f'{time.time() - t:.0f}s', ' '.join(f'{i}:{np.mean([a[2] for a in res if a[0] == i][:1]):.1f}/{max(a[2] for a in res if a[0] == i):.1f}' for i in ids), flush=True)
            if it % 3 == 2 or it == its - 1:
                save(hand, S, po.map(rate, [(hand, i, S[i], np.clip(m[i], LO, HI), starts(999, 12)) for i in ids], chunksize=1), out)
    print('HOLD DONE', flush=True)


def save(hand, S, fin, out):
    G = []
    for a in sorted(fin, key=lambda a: -a[2]):
        if a[2] < -50:
            continue
        i, x, c, w, me, mv, T, qg, qs, qo = a
        s, t = S[i], dict(zip(KEYS, x))
        s2 = dict({k: v for k, v in s['s2'].items()}, z={k: v + (t['thz'] if k == 1 else t['fiz']) for k, v in s['s2']['z'].items()}, y=s['s2']['y'] + t['cy'], sq=float(t['sq']), lag=float(t['lag']))
        G.append(dict(ep=s['ep'], two=s.get('two'), app=s['app'], cost=s['cost'], G2=dict(s['G2'], palm=T, q=qg), s2=s2, score=c, held=float(np.mean(w > 0)), open=float(t['open'])))
        print('ep', s['ep'], 'two' if s.get('two') else 'three', 'fresh starts: score %.2f, held %.2f, mean %.1f N, closing moves the bowl %.0f mm' % (c, np.mean(w > 0), me, 1e3 * mv), 'sq %.3f lag %.2f open %.3f' % (t['sq'], t['lag'], t['open']), 'index', qs[4:8].round(2), flush=True)
    pickle.dump(G, open(DATA / 'tune' / out, 'wb'))


if __name__ == '__main__':
    main()
