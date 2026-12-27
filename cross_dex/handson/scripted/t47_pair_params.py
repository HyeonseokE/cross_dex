"""t47 paired-demo parameters: for each author Wuji1 demo, read only skill parameters (no joint trajectory).

Method follows evodex skills_t47/params47.py (amp7 handson_work/evodex, read-only reference, 12-24);
rewritten here as kinematics only (author hand FK in the Isaac-exported MJCF, no actuators).

Per demo:
  palm      TCP pose in the drill frame during the final hold (at pull start); palm_link = right_palm_link body pose
  contacts  {(finger, link, part): gap_m, point, outward normal} in the drill frame, median over the final hold
            finger 0 = palm, 1 = thumb, 2 = index ...; part 'body' or 'trigger'
  press     trigger contacts a few frames after the press (>= 0.8)
  touch / goal  drill pose in the wood frame at first drill-wood contact / at the press
  via       drill poses in the wood frame at 1/3 and 2/3 between lift-off and touch
  t         stage frames: grasp (final hold start), lift, touch, pull (trigger leaves 0.1), press (>=0.8), n
  regrip    palm-in-drill moved > 12 mm / 12 deg between lift-off and the final hold (re-grasp during carry)
Check (author hand FK): per finger the median gap over the hold window and its spread, and whether the
same drill-frame point stays under the same link (link-frame drift).

usage: t47_pair_params.py --out params.pkl [--procs 8] [ids...]
"""
import argparse, glob, json, os, pickle, sys
import multiprocessing as mp
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

WS = os.environ.get('WORKSPACE', '/workspace')
DR, WD, TRG = 'ycb05_power_drill', 'ycb05_wood_block', 'power_drill_Trigger'
TRANGE = 0.004
W2R = lambda w: R.from_quat(np.asarray(w)[[4, 5, 6, 3]])          # pos + wxyz -> Rotation
T7 = lambda w: (np.asarray(w[:3], float), W2R(w))
mul = lambda A, B: (A[0] + A[1].apply(B[0]), A[1] * B[1])
inv = lambda A: (A[1].inv().apply(-A[0]), A[1].inv())


def load_demo(path):
    m = json.load(open(path[:-4] + '.json')); z = np.load(path)
    i = m['robot_sides'].index('right'); N = m['robot_joint_names']['right']
    rb = {n.split('/')[-1]: k for k, n in enumerate(m['rigid_body_names'])}
    q = z['physx_robot_joint_position'][:, i]; B = z['physx_task_rigid_body_state']
    return dict(id=int(m['episode_index']), names=N, q=q, palm=z['physx_tcp_state'][:, i, :7],
                drill=z['physx_task_articulation_root_state'][:, 0, :7], wood=B[:, rb[WD], :7],
                table=B[:, rb['table'], :7], trig=z['physx_task_articulation_dof_position'][:, 0, 0])


class Kin:
    def __init__(s, xml):
        M = s.M = mujoco.MjModel.from_xml_path(xml); s.D = mujoco.MjData(M)
        J = lambda n: M.jnt_qposadr[M.joint(n).id]
        s.J = J; s.SQ = J(DR + '_root_joint'); s.WQ = J(WD + '_root_joint'); s.TQ = J(TRG + '_joint')
        s.SP, s.TR, s.WB, s.TB = M.body(DR).id, M.body(TRG).id, M.body(WD).id, M.body('table').id
        s.TB0 = M.body_pos[s.TB].copy(); s.PALM = M.body('right_palm_link').id
        s.FB = {i: int(M.body(i).name[12]) for i in range(M.nbody) if M.body(i).name.startswith('right_finger')}
        col = lambda g: M.geom_contype[g] or M.geom_conaffinity[g]
        s.HG = [g for g in range(M.ngeom) if col(g) and (M.geom_bodyid[g] in s.FB or M.geom_bodyid[g] == s.PALM)]
        s.OG = [g for g in range(M.ngeom) if col(g) and M.geom_bodyid[g] in (s.SP, s.TR)]
        s.WG = [g for g in range(M.ngeom) if col(g) and M.geom_bodyid[g] == s.WB]

    def set(s, h, i):
        M, D = s.M, s.D
        for k, n in enumerate(h['names']): D.qpos[s.J(n)] = h['q'][i, k]
        D.qpos[s.SQ:s.SQ + 7] = h['drill'][i]; D.qpos[s.WQ:s.WQ + 7] = h['wood'][i]; D.qpos[s.TQ] = h['trig'][i]
        mujoco.mj_kinematics(M, D)

    def touch(s, h, i, dmax=0.006):
        """closest points hand link - drill part -> {(finger, link, part): (gap, point_drill, normal_drill, point_link)}"""
        s.set(h, i); M, D = s.M, s.D; O = T7(h['drill'][i]); ft = np.zeros(6); out = {}
        for g in s.HG:
            b = M.geom_bodyid[g]; f = s.FB.get(b, 0); link = int(M.body(b).name[-1]) if f else 0
            for o in s.OG:
                ft[:] = 0; d = mujoco.mj_geomDistance(M, D, g, o, 0.03, ft)
                if d >= dmax or not ft.any(): continue
                part = 'trigger' if M.geom_bodyid[o] == s.TR else 'body'; k = (f, link, part)
                if k in out and d >= out[k][0]: continue
                v = (ft[3:] - ft[:3]) * (1 if d >= 0 else -1); v /= np.linalg.norm(v) + 1e-9
                Rb = D.xmat[b].reshape(3, 3); pl = Rb.T @ (ft[3:] - D.xpos[b])     # object point in the link frame
                pd = O[1].inv().apply(ft[3:] - O[0])
                if np.linalg.norm(pd) > 0.3 or np.linalg.norm(pl) > 0.15: continue   # mj_geomDistance sometimes returns a stale fromto
                out[k] = (float(d), pd, O[1].inv().apply(-v), pl)
        return out

    def wood_gap(s, h, i):
        s.set(h, i); ft = np.zeros(6)
        return min(mujoco.mj_geomDistance(s.M, s.D, g, w, 0.05, ft) for g in s.OG for w in s.WG)


def extract(k, h):
    n = len(h['trig']); q = h['trig'] / TRANGE; T = [T7(x) for x in h['drill']]
    rel = [mul(inv(T[i]), T7(h['palm'][i])) for i in range(n)]
    ok = bool((q >= 0.8).any())
    p = n - 1
    while p > 0 and q[p] >= 0.8: p -= 1
    p += 1 if ok else 0; pull = p
    while pull > 0 and q[pull] > 0.1: pull -= 1
    g = pull                                       # final hold: palm-in-drill within 12 mm / 12 deg of the one at the pull
    dpose = lambda a, b: (np.linalg.norm(rel[a][0] - rel[b][0]), (rel[a][1].inv() * rel[b][1]).magnitude())
    while g > 0 and dpose(g - 1, pull)[0] < 0.012 and dpose(g - 1, pull)[1] < 0.21: g -= 1
    z0 = h['drill'][0, 2]; lift = next((i for i in range(n) if h['drill'][i, 2] > z0 + 0.01), g)
    wg = np.array([k.wood_gap(h, i) for i in range(n)]); tch = next((i for i in range(lift, n) if wg[i] < 0.002), p)
    # re-grasp during carry: palm-in-drill differs from the final hold somewhere between lift-off and the hold
    rg = [i for i in range(lift, g) if dpose(i, pull)[0] > 0.012 or dpose(i, pull)[1] > 0.21]
    W = T7(h['wood'][0]); Wp = T7(h['wood'][p]); Wt = T7(h['wood'][tch])
    via = [mul(inv(W), T[int(lift + (tch - lift) * f)]) for f in (1 / 3, 2 / 3)]
    A = {}
    for i in range(min(max(g, pull - 5), pull - 4), pull + 1):
        for kk, v in k.touch(h, i).items(): A.setdefault(kk, []).append(v)
    C = {}
    for kk, V in A.items():
        if len(V) < 3: continue
        P = np.array([v[1] for v in V]); L = np.array([v[3] for v in V])
        C[kk] = dict(gap=float(np.median([v[0] for v in V])), gap_max=float(np.max([v[0] for v in V])),
                     point=np.median(P, 0), normal=np.mean([v[2] for v in V], 0),
                     drift_mm=float(1e3 * np.linalg.norm(P - np.median(P, 0), axis=1).max()),
                     link_drift_mm=float(1e3 * np.linalg.norm(L - np.median(L, 0), axis=1).max()), n=len(V))
    k.set(h, pull); D = k.D
    palm_link = mul(inv(T[pull]), (D.xpos[k.PALM].copy(), R.from_matrix(D.xmat[k.PALM].reshape(3, 3).copy())))
    Pz = k.touch(h, min(p + 3, n - 1)) if ok else {}
    press = {kk: dict(gap=v[0], point=v[1], normal=v[2]) for kk, v in Pz.items() if kk[2] == 'trigger'}
    return dict(id=h['id'], ok=ok, palm=rel[pull], palm_link=palm_link, contacts=C, press=press,
                touch=mul(inv(Wt), T[tch]), goal=mul(inv(Wp), T[p]), via=via,
                wood_moved_mm=float(1e3 * np.linalg.norm(h['wood'][p][:3] - h['wood'][0][:3])),
                t=dict(grasp=g, lift=lift, touch=tch, pull=pull, press=p, n=n),
                regrip=bool(rg), regrip_frames=len(rg), lift_cm=float(100 * (h['drill'][g:max(p, g + 1), 2].max() - z0)))


_K = {}
def job(a):
    path, xml = a
    if 'k' not in _K: _K['k'] = Kin(xml)
    h = load_demo(path); return extract(_K['k'], h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ids', nargs='*', type=int)
    ap.add_argument('--demos', default=f'{WS}/datasets/handson/t47_author')
    ap.add_argument('--xml', default=f'{WS}/assets/handson/t47_mjcf_wuji1/t47_trigger_drill_on_block_scene_isaac.xml')
    ap.add_argument('--out', required=True); ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    fs = sorted(glob.glob(f'{a.demos}/e0*.npz'))
    if a.ids: fs = [f for f in fs if int(os.path.basename(f)[1:7]) in set(a.ids)]
    with mp.get_context('fork').Pool(a.procs) as P: L = P.map(job, [(f, a.xml) for f in fs], chunksize=1)
    pickle.dump({p['id']: p for p in L}, open(a.out, 'wb'))
    np.set_printoptions(precision=1, suppress=True, linewidth=220)
    for p in L:
        body = {kk: v for kk, v in p['contacts'].items() if kk[2] == 'body' and v['gap'] < 0.003}
        fing = sorted({kk[0] for kk in body}); tf = sorted({kk[0] for kk, v in p['press'].items() if v['gap'] < 0.003})
        gm = max([v['gap'] for v in body.values()], default=np.nan); ld = max([v['link_drift_mm'] for v in body.values()], default=np.nan)
        print(p['id'], 'ok' if p['ok'] else 'NOPRESS', 't', list(p['t'].values()), 'regrip', int(p['regrip']),
              '| hold fingers', fing, 'gap_max_mm %.1f' % (1e3 * gm), 'link_drift_mm %.1f' % ld,
              '| trigger fingers', tf, '| palm_in_drill_mm', 1e3 * p['palm'][0])
    print('n', len(L), 'press ok', sum(p['ok'] for p in L), 'regrip', sum(p['regrip'] for p in L),
          'index on trigger', sum(any(kk[0] == 2 and v['gap'] < 0.003 for kk, v in p['press'].items()) for p in L))


if __name__ == '__main__':
    main()
