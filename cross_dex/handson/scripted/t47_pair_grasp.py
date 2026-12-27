"""t47 paired-demo contact IK: for one target hand (wuji2 / sharpa) and one author demo, find the palm pose (drill frame)
and finger joints so that the same fingers touch the drill at the same points (author contacts from t47_pair_params.py),
the index pad waits in front of the author's trigger point, and nothing cuts into the drill, the table (drill where it
starts) or the wood block (drill where the author pressed).

Idea follows evodex skills_t47/grasp47.py (amp7 handson_work/evodex, read-only reference, 12-24); written here for any
hand whose Isaac MJCF uses right_palm_link / right_finger{1..5}_link{1..4} bodies (Wuji2, Sharpa). Point-to-link
distances use a tiny static sphere at the target point, so no per-hand pad model is needed.

usage: t47_pair_grasp.py --hand wuji2 --params params.pkl --out grasp_wuji2.pkl [--procs 8] [ids...]
"""
import argparse, glob, os, pickle, warnings
import multiprocessing as mp
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from t47_pair_params import DR, WD, TRG, T7, mul, inv, load_demo, WS

HAND_XML = {'wuji2': 'rokae_wuji2_right_isaac_*.xml', 'sharpa': 'rokae_sharpa_right_isaac_*.xml'}
NT = 6   # target spheres: up to 4 held fingers + palm + index


def build(scene_xml, hand_xml):
    """t47 scene with the robots removed and the target hand (from right_hand_mount down) on a free joint"""
    s = mujoco.MjSpec.from_file(scene_xml)
    for b in ('base_right', 'base_left'):
        if s.body(b) is not None: s.delete(s.body(b))
    c = mujoco.MjSpec.from_file(hand_xml)
    names = {k: {x.name for x in getattr(c, k)} for k in ('meshes', 'materials', 'textures')}
    for k in names:
        for x in list(getattr(s, k)):
            if x.name in names[k]: s.delete(x)
    for x in list(c.actuators) + list(c.sensors) + list(c.keys): c.delete(x)
    fr = s.worldbody.add_frame(); fr.attach_body(c.body('right_hand_mount'), '', '')
    s.body('right_hand_mount').add_freejoint()
    for i in range(NT):
        g = s.worldbody.add_geom(); g.name = f'tgt{i}'; g.type = mujoco.mjtGeom.mjGEOM_SPHERE; g.size = [0.0005, 0, 0]
        g.contype = 0; g.conaffinity = 0; g.pos = [0, 0, -5]
    return s.compile()


class Hand:
    def __init__(s, scene_xml, hand_xml):
        M = s.M = build(scene_xml, hand_xml); s.D = mujoco.MjData(M)
        J = lambda n: M.jnt_qposadr[M.joint(n).id]
        fj = [i for i in range(M.njnt) if M.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE and M.body(M.jnt_bodyid[i]).name == 'right_hand_mount'][0]
        s.FQ = M.jnt_qposadr[fj]; s.SQ = J(DR + '_root_joint'); s.WQ = J(WD + '_root_joint'); s.TQ = J(TRG + '_joint')
        s.HJ = [i for i in range(M.njnt) if M.body(M.jnt_bodyid[i]).name.startswith('right_finger') and M.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
        s.HJ.sort(key=lambda i: (M.body(M.jnt_bodyid[i]).name, i)); s.QH = [M.jnt_qposadr[i] for i in s.HJ]
        s.lo, s.hi = M.jnt_range[s.HJ].T.copy(); s.names = [M.joint(i).name for i in s.HJ]
        col = lambda g: M.geom_contype[g] or M.geom_conaffinity[g]
        body = lambda g: M.body(M.geom_bodyid[g]).name
        s.SP, s.TR, s.WB, s.TB = M.body(DR).id, M.body(TRG).id, M.body(WD).id, M.body('table').id
        s.PALM = M.body('right_palm_link').id
        s.HG = [g for g in range(M.ngeom) if col(g) and (body(g).startswith('right_') or body(g) == 'right_hand_mount')]
        s.link = {}                                   # (finger, link) -> geoms; finger 0 = palm
        for g in s.HG:
            n = body(g); k = (int(n[12]), int(n[-1])) if n.startswith('right_finger') else (0, 0)
            s.link.setdefault(k, []).append(g)
        s.DG = [g for g in range(M.ngeom) if col(g) and M.geom_bodyid[g] == s.SP]
        s.TG = [g for g in range(M.ngeom) if col(g) and M.geom_bodyid[g] == s.TR]
        s.WG = [g for g in range(M.ngeom) if col(g) and M.geom_bodyid[g] == s.WB]
        s.BG = [g for g in range(M.ngeom) if col(g) and M.geom_bodyid[g] == s.TB]
        s.TGT = [M.geom(f'tgt{i}').id for i in range(NT)]
        s.TB0 = M.body_pos[s.TB].copy()
        # palm_link pose relative to right_hand_mount (fixed)
        s.D.qpos[:] = s.M.qpos0; s.D.qpos[s.FQ:s.FQ + 7] = [0, 0, 0, 1, 0, 0, 0]; mujoco.mj_kinematics(M, s.D)
        s.mount_palm = (s.D.xpos[s.PALM].copy(), R.from_matrix(s.D.xmat[s.PALM].reshape(3, 3).copy()))

    def put(s, palm_w, q, drill, wood, table_z=None, trig=0.0):
        """palm_w = right_palm_link world pose"""
        mount = mul(palm_w, inv(s.mount_palm)); D = s.D
        D.qpos[s.FQ:s.FQ + 3] = mount[0]; D.qpos[s.FQ + 3:s.FQ + 7] = mount[1].as_quat()[[3, 0, 1, 2]]
        D.qpos[s.QH] = q; D.qpos[s.SQ:s.SQ + 7] = drill; D.qpos[s.WQ:s.WQ + 7] = wood; D.qpos[s.TQ] = trig
        if table_z is not None: s.M.body_pos[s.TB] = [s.TB0[0], s.TB0[1], table_z]
        mujoco.mj_kinematics(s.M, D)

    def dist(s, G1, G2, dmax=0.05):
        ft = np.zeros(6); return min(mujoco.mj_geomDistance(s.M, s.D, a, b, dmax, ft) for a in G1 for b in G2)


def targets(P):
    """held fingers (not the index) with their author contact point / normal (drill frame), palm contact, trigger point"""
    C = {}
    for (f, l, part), v in P['contacts'].items():
        if part != 'body' or f == 2 or v['gap'] > 0.003: continue
        if f not in C or l > C[f][0]: C[f] = (l, v['point'], v['normal'] / (np.linalg.norm(v['normal']) + 1e-9))
    T = [v for (f, l, part), v in P['press'].items() if f == 2]
    tp, tn = (T[0]['point'], T[0]['normal']) if T else (None, None)
    return C, tp, tn


def solve(H, P, h, hover=0.010, prior=(0.03, 0.35), starts=4, nfev=60):
    t = P['t']; Dp = T7(h['drill'][t['pull']]); D0 = T7(h['drill'][0])
    C, tp, tn = targets(P); held = sorted(C)
    pal = P['palm_link']                                 # author palm_link in the drill frame
    ub = lambda x: (pal[0] + x[:3], pal[1] * R.from_rotvec(x[3:6]))
    tgt_w = {}                                           # target sphere positions at the use pose (world)
    for i, f in enumerate(held[:NT - 1]): tgt_w[f] = (i, Dp[0] + Dp[1].apply(C[f][1]))
    if tp is not None:
        tn = tn / (np.linalg.norm(tn) + 1e-9); tgt_w['idx'] = (NT - 1, Dp[0] + Dp[1].apply(tp + tn * hover))
    for k, (i, p) in tgt_w.items(): H.M.geom_pos[H.TGT[i]] = p
    q_neu = 0.5 * (H.lo + H.hi)
    tz = h['table'][0, 2]

    def res(x, full=False):
        rel = ub(x); q = x[6:]; r = []
        # use pose (drill where the author pressed, wood where it was)
        H.put(mul(Dp, rel), q, h['drill'][t['pull']], h['wood'][t['pull']], tz)
        ft = np.zeros(6); out = {}
        for f in held[:NT - 1]:
            i, _ = tgt_w[f]; d = min(mujoco.mj_geomDistance(H.M, H.D, g, H.TGT[i], 0.1, ft) for g in sum((H.link[k] for k in H.link if k[0] == f), []))
            out[f] = d; r.append(d / (0.002 if f else 0.006))
        if 'idx' in tgt_w:
            i, _ = tgt_w['idx']; d = min(mujoco.mj_geomDistance(H.M, H.D, g, H.TGT[i], 0.1, ft) for g in H.link.get((2, 4), []) + H.link.get((2, 3), []))
            out['idx'] = d; r.append(d / 0.004)
        gd = lambda G, O, m: np.array([min(mujoco.mj_geomDistance(H.M, H.D, g, o, m, ft) for o in O) for g in G])
        idx_g = set(sum((H.link[k] for k in H.link if k[0] == 2), []))
        e_d = np.minimum(0.0, gd(H.HG, H.DG, 0.01) + 0.0008)
        e_t = np.minimum(0.0, gd([g for g in H.HG if g not in idx_g], H.TG, 0.01) - 0.002)
        e_w = np.minimum(0.0, gd(H.HG, H.WG, 0.02) - 0.002)
        e_i = np.minimum(0.0, gd(sorted(idx_g), H.TG, 0.02) - max(0.0, hover - 0.006) + 0.0005) if 'idx' in tgt_w else np.zeros(0)   # index on / in front of the trigger, not into it
        # start pose: drill standing where it starts, table under it
        H.put(mul(D0, rel), q, h['drill'][0], h['wood'][0], tz)
        e_b = np.minimum(0.0, gd(H.HG, H.BG, 0.02) - 0.003)
        pv = np.array([e.min() if len(e) else 0.0 for e in (e_d, e_t, e_w, e_b)])
        r += list(e_d / 0.0005) + list(e_i / 0.001) + list(e_t / 0.001) + list(e_w / 0.001) + list(e_b / 0.001)
        r += list(x[:3] / prior[0]) + list(x[3:6] / prior[1]) + list((q - q_neu) / 3.0)
        return np.array(r) if not full else (out, -pv * 1e3)

    lo = np.r_[-0.08 * np.ones(3), -1.0 * np.ones(3), H.lo]; hi = np.r_[0.08 * np.ones(3), 1.0 * np.ones(3), H.hi]
    rng = np.random.default_rng(0); best = None
    for k in range(starts):
        x0 = np.r_[rng.normal(size=3) * 0.01 * (k > 0), rng.normal(size=3) * 0.1 * (k > 0), np.clip(q_neu + rng.normal(size=len(q_neu)) * 0.3 * (k > 0), H.lo, H.hi)]
        o = least_squares(res, np.clip(x0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), max_nfev=nfev, diff_step=1e-3, x_scale='jac', ftol=1e-10, xtol=1e-10)
        if best is None or o.cost < best.cost: best = o
    out, pen = res(best.x, True); rel = ub(best.x)
    return dict(id=P['id'], palm_link=rel, q=best.x[6:], names=H.names, held=held, cost=float(best.cost),
                gap_mm={str(k): round(1e3 * v, 1) for k, v in out.items()},
                pen_mm=dict(zip(('drill', 'trigger', 'wood', 'table_start'), pen.round(1))),
                dpalm=(float(1e3 * np.linalg.norm(best.x[:3])), float(np.degrees(np.linalg.norm(best.x[3:6])))))


_G = {}
def job(a):
    d, args = a; warnings.filterwarnings('ignore')
    if 'H' not in _G:
        _G['H'] = Hand(args.scene, args.hand_xml); _G['P'] = pickle.load(open(args.params, 'rb'))
    h = load_demo(f'{args.demos}/e{d:06d}.npz'); return d, solve(_G['H'], _G['P'][d], h, hover=args.hover, starts=args.starts, nfev=args.nfev, prior=tuple(args.prior))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ids', nargs='*', type=int); ap.add_argument('--hand', required=True)
    ap.add_argument('--params', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--demos', default=f'{WS}/datasets/handson/t47_author')
    ap.add_argument('--scene', default=f'{WS}/assets/handson/t47_mjcf_wuji1/t47_trigger_drill_on_block_scene_isaac.xml')
    ap.add_argument('--mjcf_dir', default=f'{WS}/datasets/handson/paired/t50/mjcf')
    ap.add_argument('--procs', type=int, default=8); ap.add_argument('--starts', type=int, default=4); ap.add_argument('--nfev', type=int, default=200)
    ap.add_argument('--prior', type=float, nargs=2, default=[0.06, 0.6])
    ap.add_argument('--hover', type=float, default=0.0)
    a = ap.parse_args(); a.hand_xml = sorted(glob.glob(f'{a.mjcf_dir}/{HAND_XML[a.hand]}'))[0]
    ids = a.ids or sorted(pickle.load(open(a.params, 'rb')))
    with mp.get_context('fork').Pool(a.procs) as P: L = dict(P.map(job, [(d, a) for d in ids], chunksize=1))
    pickle.dump(L, open(a.out, 'wb'))
    n = 0
    for d, g in sorted(L.items()):
        gaps = [v for k, v in g['gap_mm'].items() if k not in ('0', 'idx')]
        ok = max(gaps, default=99) < 5 and g['gap_mm'].get('idx', 99) < 5 and max(g['pen_mm'].values()) < 2.5; n += ok
        print(d, 'ok' if ok else '--', 'held', g['held'], 'gap', g['gap_mm'], 'pen', g['pen_mm'], 'palm moved %.0f mm %.0f deg' % g['dpalm'], 'cost %.1f' % g['cost'])
    print(a.hand, 'demos ok', n, 'of', len(L))


if __name__ == '__main__':
    main()
