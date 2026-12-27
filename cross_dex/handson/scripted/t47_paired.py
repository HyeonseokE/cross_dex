"""t47_trigger_drill_on_block with paired-demo skills (cross_dex/handson/skills/paired): every layout uses the author demo of the SAME layout.

Task part ported from amp7 evodex skills_t47/{sim47,params47,grasp47,use_skill,retry47}.py (read-only reference, 12-24; Wuji2 there),
on the shared library; hands are arguments. Read from the demo: which finger touches the drill where during the final hold (after a
re-grasp, the contacts after it: the contact IK puts them on the standing drill from the start), palm pose, approach direction, index
point on the trigger, drill pose (wood frame) at the first wood touch and at the press, two way-points, stage lengths. The motion is
made by the skill: approach, reach, close, lift, carry (drill pose is the goal, measured in-hand pose), touch the wood, arm, press, hold.

  tune   python t47_paired.py tune --hand sharpa --eps 16801,16805 --out <dir> --jobs 8 [--round 0|1|2]   (MuJoCo, CPU)
  check  python t47_paired.py params --eps ...   (demo parameters and contact IK only)
  serve  python t47_paired.py serve --hand sharpa --out <dir>     JSON lines; used by t47_aspire.py replay_source 'paired' (PhysX)
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')   # one core per worker (CPU share on the server)
import argparse
import json
import multiprocessing as mp
import pickle
import sys
import time
import warnings
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cross_dex.handson.skills.paired import demo as DM  # noqa: E402
from cross_dex.handson.skills.paired.cem import Space, cem  # noqa: E402
from cross_dex.handson.skills.paired.follow import ObjectFollower, ViaPath, between  # noqa: E402
from cross_dex.handson.skills.paired.hand import PadHand, geom_points, quat_mat  # noqa: E402
from cross_dex.handson.skills.paired.ik import contact_ik, table_top  # noqa: E402
from cross_dex.handson.skills.paired.se3 import T7, T7w, ease, inv, mul, row, to7  # noqa: E402
from cross_dex.handson.skills.paired.sim import ArmHandSim, TaskScene  # noqa: E402

DATA = Path(os.environ.get('T47_PAIRED_DATA', '/workspace/datasets/handson/paired/t47'))
STATES = Path(os.environ.get('T47_STATES', '/workspace/datasets/handson/physx_wuji1/physx_wuji1_states'))
DR, WD, TRG = 'ycb05_power_drill', 'ycb05_wood_block', 'power_drill_Trigger'
TRANGE = .004                                   # trigger travel (m); state trig = joint / TRANGE
TIP = np.array([0, .091565, .060])              # drill tip in the drill frame
WOOD_HALF = np.array([.0434, .1004, .0427])
FLEX = np.array([1, 0, 1, .6])
HYPS = [dict(mu=m, mass=a, trig=t) for m, a, t in ((1.25, 1, 1), (1.5, 1, 1), (1.1, 1, 1), (.9, 1, 1), (.7, 1, 1), (1.25, 1.4, 1), (1.25, .7, 1), (1.1, 1.2, 1.5))]
TH0 = dict(off=(0, 0, 0), rot=(0, 0, 0), sq=.25, hov=.008, press=.004, push=.004, lift=.05, via=(0, 0, 0), aim=(0, 0, 0), slow=1., plead=4., poff=(0, 0, 0), pdep=.006)
SPACE = Space([  # name, start, sigma, low, high
    ('off0', 0, .006, -.025, .025), ('off1', 0, .008, -.03, .03), ('off2', 0, .006, -.025, .025),
    ('rot0', 0, .08, -.35, .35), ('rot1', 0, .08, -.35, .35), ('rot2', 0, .08, -.35, .35), ('sq', .25, .1, 0, .6),
    ('hov', .008, .003, .002, .02), ('press', .004, .003, -.004, .012), ('push', .004, .003, 0, .015), ('lift', .05, .02, .02, .12),
    ('via0', 0, .012, -.05, .05), ('via1', 0, .012, -.05, .05), ('via2', 0, .012, -.03, .05),
    ('aim0', 0, .04, -.2, .2), ('aim1', 0, .04, -.2, .2), ('aim2', 0, .04, -.2, .2), ('slow', 1., .2, .7, 2.),
    ('plead', 4., 1.5, 1., 10.), ('poff0', 0, .004, -.015, .015), ('poff1', 0, .004, -.015, .015), ('poff2', 0, .004, -.015, .015), ('pdep', .006, .003, 0, .02)])
MAX_STEPS = 420


def th_of(x):
    return dict(off=tuple(x[:3]), rot=tuple(x[3:6]), sq=float(x[6]), hov=float(x[7]), press=float(x[8]), push=float(x[9]),
                lift=float(x[10]), via=tuple(x[11:14]), aim=tuple(x[14:17]), slow=float(x[17]), plead=float(x[18]), poff=tuple(x[19:22]), pdep=float(x[22]))


def widen():
    S, i = SPACE, SPACE.index
    S.lo[i('off0', 'off1', 'off2')], S.hi[i('off0', 'off1', 'off2')] = -.04, .04
    S.lo[i('rot0', 'rot1', 'rot2')], S.hi[i('rot0', 'rot1', 'rot2')] = -.6, .6
    S.sg[i('rot0', 'rot1', 'rot2')], S.sg[i('via0', 'via1', 'via2')] = .15, .025


# ------------------------------------------------------------------ scene
def drop_vertex(s, scene_xml):
    """PhysX cooks the battery hull without one corner that sticks out 1.8 mm, so its drill rests tilted by 2.7 deg; remove the same
    corner here (evodex sim47.drop_vertex)"""
    import os.path as op
    q = R.from_quat([.009390732, .021856705, 0, .999716938]); best = (1,)
    for g in s.body(DR).geoms:
        if not (g.contype or g.conaffinity):
            continue
        m = s.mesh(g.meshname)
        f = m.file if op.isabs(m.file) else op.join(op.dirname(scene_xml), s.meshdir or '', m.file)
        if not f.endswith('.obj'):
            return
        v = np.array([ln.split()[1:4] for ln in open(f) if ln.startswith('v ')], float) * np.array(m.scale)
        w = q.apply(v); k = int(w[:, 2].argmin())
        best = min(best, (w[k, 2], g.meshname, k, v), key=lambda b: b[0])
    if len(best) < 4:
        return
    _z, n, k, v = best; m = s.mesh(n); keep = np.linalg.norm(v - v[k], axis=1) > 1e-4
    m.file = ''; m.scale = [1, 1, 1]; m.uservert = v[keep].astype(np.float32).ravel()


class T47(TaskScene):
    scene_xml = str(DATA / 'mjcf' / 't47_trigger_drill_on_block_scene_isaac.xml')
    obj, obj_joint, aux_joint, aux_body, aux_scale = DR, DR + '_root_joint', TRG + '_joint', TRG, TRANGE
    free = dict(wood=(WD, WD + '_root_joint'))
    hyp0 = dict(mu=1.25, mass=1., trig=1., kp=1., com=0.)

    def configure(self, s, h, robot):
        j = s.joint(TRG + '_joint')     # constants of _configure_ycb05_physics (evodex sim47)
        j.stiffness, j.damping, j.frictionloss, j.armature = [0, 0, 0], [0, 0, 0], .05, .05
        j.solref_limit, j.solimp_limit = [.004, 1], [.99, .9999, .0001, .5, 2]
        a = s.add_actuator(name='a_trig', target=TRG + '_joint', trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=800 * h['trig'], kv=2)
        a.forcelimited, a.forcerange = 1, [-5 * h['trig'], 5 * h['trig']]
        super().configure(s, h, robot)
        for x in s.geoms:
            if x.contype or x.conaffinity:
                x.solref, x.solimp = [.004, 1], [.97, .995, .001, .5, 2]
        drop_vertex(s, self.scene_xml)

    def after(self, M, h):
        i = M.body(DR).id
        for b in (i, M.body(TRG).id):
            M.body_mass[b] *= h['mass']; M.body_inertia[b] *= h['mass']
        a = M.jnt_dofadr[M.joint(DR + '_root_joint').id]
        M.dof_damping[a:a + 6] = [.1 * M.body_mass[i]] * 3 + [.5 * M.body_inertia[i].mean()] * 3
        mujoco.mj_setConst(M, mujoco.MjData(M))


def make_sim(hand, h=None):
    xml = None if hand == 'wuji1' else str(sorted((DATA / 'mjcf').glob(f'rokae_{hand}_right_isaac_*.xml'))[0])
    im = ArmHandSim(T47(), hand, h, robot_xml=xml)
    M = im.M; im.WB = M.body(WD).id; im.WQ = im.FREE['wood'][1]
    im.WG = [g for g in range(M.ngeom) if M.geom_bodyid[g] == im.WB and (M.geom_contype[g] or M.geom_conaffinity[g])]
    im.OG = [g for g in range(M.ngeom) if M.geom_bodyid[g] in im.OBJ and (M.geom_contype[g] or M.geom_conaffinity[g])]
    return im


_SIM = {}
_WRAP = None


def sim_of(hand, m=0):
    if (hand, m) not in _SIM:
        im = make_sim(hand, HYPS[m] if m is not None else None)
        H = PadHand(im) if hand != 'wuji1' or os.environ.get('T47_WUJI1_SKILL') else None      # wuji1: its demos are only read, except in the trial with our skill (12-26)
        if H is not None:   # clearance check on <= 60 surface points per collision geom (full meshes: ~40k points, 5 min per IK)
            rng = np.random.default_rng(0)
            H.pts = {g: v if len(v) <= 60 else v[rng.choice(len(v), 60, replace=False)] for g, v in H.pts.items()}
        _SIM[hand, m] = (im, H)
    return _SIM[hand, m]


def wood_force(im):
    """drill (body + trigger) - wood normal force"""
    f, s = np.zeros(6), 0.
    for i in range(im.D.ncon):
        c = im.D.contact[i]; a, b = im.M.geom_bodyid[c.geom1], im.M.geom_bodyid[c.geom2]
        if (a in im.OBJ and b == im.WB) or (b in im.OBJ and a == im.WB):
            mujoco.mj_contactForce(im.M, im.D, i, f); s += f[0]
    return s


def wood_gap(im):
    ft = np.zeros(6)
    return min(mujoco.mj_geomDistance(im.M, im.D, g, w, .05, ft) for g in im.OG for w in im.WG)


class Success:
    """official rule (ycb05_semantics.update_ycb05_state, revision 2): drill touches wood, trigger released (<= .2) while touching
    >= .05 s, then pressed >= .8 by the hand for .5 s without losing wood contact (evodex sim47.Success)"""

    def __init__(s):
        s.arm = False; s.ct = 0; s.p = 0; s.ok = False; s.best = 0

    def __call__(s, wood_f, trig, ft, dt=1 / 30):
        if s.ok:
            return True
        if wood_f < 1e-3:
            s.arm = False; s.ct = s.p = 0
            return False
        s.ct += dt
        if not s.arm:
            s.arm = s.ct >= .05 and trig <= .2
            return False
        s.p = s.p + dt if trig >= .8 and ft > 1e-3 else 0
        s.best = max(s.best, s.p); s.ok = s.p >= .5
        return s.ok


# ------------------------------------------------------------------ demo
def load(did):
    h = DM.load_demo(STATES, f'e{did:06d}', obj=('art', 0), others=dict(wood=('body', WD)))
    h['q'] = h['trig'] / TRANGE
    return h


def face(tip_in_block, bit=None):
    """block face the person presses on. The tip near an edge is as close to a second face: then the one the bit points into (e016816, 840, 857, 883 had the
    neighbouring face: our push went along the block instead of into it and the tip hung 0-1 mm beside the wood)"""
    t = tip_in_block / WOOD_HALF; k = int(np.argmax(np.abs(t))); n = np.zeros(3); n[k] = np.sign(t[k])
    if bit is not None:
        N = [m for m in np.concatenate([np.eye(3), -np.eye(3)]) if abs(tip_in_block @ m - WOOD_HALF @ np.abs(m)) < .006]
        if N:
            n = max(N, key=lambda m: -float(bit @ m))
    return n


def extract(h):
    im, _ = sim_of('wuji1', None)
    q, s, n = h['q'], h['obj'], len(h['q']); T = [T7(x) for x in s]; rel = DM.rel_palm(h); W = [T7(x) for x in h['others']['wood']]
    p = n - 1
    while p > 0 and q[p] >= .8:
        p -= 1
    p += 1; pull = p
    while pull > 0 and q[pull] > .1:
        pull -= 1
    dp = lambda a, b: (np.linalg.norm(rel[a][0] - rel[b][0]), (rel[a][1].inv() * rel[b][1]).magnitude())  # noqa: E731
    g = pull
    while g > 0 and dp(g - 1, pull)[0] < .012 and dp(g - 1, pull)[1] < .21:
        g -= 1
    lift = next((i for i in range(n) if s[i, 2] > s[0, 2] + .01), g)   # first lift (the drill is often not 1 cm above its start at the press)
    tch = p
    for i in range(min(lift, p), p + 1):
        im.set(h['arm'][i], h['hand'][i], h['obj'][i], dict(wood=h['others']['wood'][i]), h['table'][i][2], q[i])
        if wood_gap(im) < .002:
            tch = i
            break
    contacts = DM.hold_contacts(im, h, range(min(max(g, pull - 5), pull - 4), pull + 1))
    im.set(h['arm'][pull], h['hand'][pull], h['obj'][pull], dict(wood=h['others']['wood'][pull]), h['table'][pull][2], q[pull])
    D = im.D; palm_link = mul(inv(T[pull]), (D.xpos[im.PALM].copy(), R.from_matrix(D.xmat[im.PALM].reshape(3, 3).copy())))
    a = g                              # palm direction (drill frame) from which the final grasp comes, after the push if there is one
    while a > 0 and np.linalg.norm(rel[a][0] - rel[g][0]) < .08:
        a -= 1
    ap = rel[a][0] - rel[g][0]; ap = ap / (np.linalg.norm(ap) + 1e-9); turn = np.degrees((rel[a][1].inv() * rel[g][1]).magnitude())
    tipw = T[p][0] + T[p][1].apply(TIP); tib = W[p][1].inv().apply(tipw - W[p][0])
    via = [mul(inv(W[0]), T[int(round(lift + (tch - lift) * f))]) for f in (1 / 3, 2 / 3)]
    up = lambda i: np.degrees(np.arccos(np.clip(T[i][1].apply([0, 0, 1])[2], -1, 1)))  # noqa: E731
    pf, pc = [], []                   # push: the index alone touches the drill before the final grasp, the drill turns on the table
    for i in range(0, g):
        c = {k: v for k, v in DM.touch(im, h, i).items() if v[0] < .003}
        fs = {k[0] for k in c}
        if 2 in fs and len(fs - {2}) <= 1:
            pf.append(i); pc.append(min((v for k, v in c.items() if k[0] == 2), key=lambda v: v[0]))
    push = None
    if pf:
        a_, b_ = pf[0], pf[-1]
        if np.linalg.norm(s[b_, :2] - s[a_, :2]) > .015 or (T[b_][1] * T[a_][1].inv()).magnitude() > np.radians(8):
            m_ = pf[len(pf) // 2]
            im.set(h['arm'][m_], h['hand'][m_], h['obj'][m_], dict(wood=h['others']['wood'][m_]), h['table'][m_][2], q[m_])
            pl_ = mul(inv(T[m_]), (im.D.xpos[im.PALM].copy(), R.from_matrix(im.D.xmat[im.PALM].reshape(3, 3).copy())))
            nn = np.mean([v[2] for v in pc], 0)
            Hw = PadHand(im); a0 = max(0, a_ - 10); tip, prot = [], []
            for i in range(a0, b_ + 1):
                im.set(h['arm'][i], h['hand'][i], h['obj'][i], dict(wood=h['others']['wood'][i]), h['table'][i][2], q[i])
                Rp = im.D.xmat[im.PALM].reshape(3, 3).copy(); c_, a__ = Hw.fk(np.asarray(h['hand'][i], float))
                tip.append(im.D.xpos[im.PALM] + Rp @ (c_[1] + a__[1] * Hw.r[1])); prot.append(R.from_matrix(Rp).as_rotvec())
            push = dict(a=a_, b=b_, a0=a0, pt=np.median([v[1] for v in pc], 0), n=nn / (np.linalg.norm(nn) + 1e-9), palm=pl_,
                        path=[np.asarray(x, float) for x in s[a0:b_ + 1]], tip=np.array(tip), prot=np.array(prot), end=np.asarray(s[g], float))
    return dict(id=h['id'], contacts=contacts, palm=rel[pull], palm_link=palm_link, push=push, approach=ap, approach_rot=turn,
                press={k: v for k, v in DM.touch(im, h, min(p + 2, n - 1)).items() if k[2] == 'trigger'},
                goal=mul(inv(W[p]), T[p]), touch=mul(inv(W[tch]), T[tch]), via=via, face=face(tib, (W[p][1].inv() * T[p][1]).apply([0, 1., 0])), tip_in_block=tib,
                regrip=bool(max(up(i) for i in range(lift + 1)) - up(0) > 45), lift_h=float(s[lift:max(pull, lift + 1), 2].max() - s[0, 2]),
                wood_moved_mm=float(1e3 * np.linalg.norm(h['others']['wood'][p][:3] - h['others']['wood'][0][:3])),
                t=dict(near=a, grasp=g, lift=lift, touch=tch, pull=pull, press=p, n=n),
                arm_touch=np.asarray(h['arm'][tch], float), arm_press=np.asarray(h['arm'][p], float))


# ------------------------------------------------------------------ grasp
_HULL = {}


def drill_depth(im):
    """signed distance (< 0 inside) of drill-frame points to the drill (body hulls + trigger at rest)"""
    if id(im.M) not in _HULL:
        M = im.M; E = []
        for g in range(M.ngeom):
            b = M.geom_bodyid[g]
            if b not in im.OBJ or not (M.geom_contype[g] or M.geom_conaffinity[g]):
                continue
            v = geom_points(M, g) @ quat_mat(M.geom_quat[g]).T + M.geom_pos[g]
            if b != im.SP:
                v = v @ quat_mat(M.body_quat[b]).T + M.body_pos[b]
            E.append(ConvexHull(v).equations)
        _HULL[id(im.M)] = E
    E = _HULL[id(im.M)]
    return lambda L: np.min([(L @ e[:, :3].T + e[:, 3]).max(1) for e in E], 0)


def trig_point(P):
    v = [(x[1], x[2]) for k, x in P['press'].items() if k[0] == 2]
    if not v:
        v = [(x[1], x[2]) for k, x in P['press'].items()]
    p, n = v[0] if v else (np.array([0, .010, .022]), np.array([0, 1., 0]))
    return np.asarray(p, float), np.asarray(n, float) / (np.linalg.norm(n) + 1e-9)


def arm_solve(im, Tg, Q, it=300):
    """arm_reach that also returns the joints: (mm, deg, margin deg), q"""
    M = im.M; D = mujoco.MjData(M); best = None
    for q in Q:
        q = np.array(q, float)
        for _ in range(it):
            D.qpos[im.QA] = q; mujoco.mj_kinematics(M, D); mujoco.mj_comPos(M, D); mujoco.mj_jacBody(M, D, im.jp, im.jr, im.PALM)
            J = np.vstack([im.jp, im.jr])[:, im.VA]
            e = np.r_[Tg[0] - D.xpos[im.PALM], (Tg[1] * R.from_matrix(D.xmat[im.PALM].reshape(3, 3)).inv()).as_rotvec()]
            k = min(1, .05 / (np.linalg.norm(e[:3]) + 1e-9), .2 / (np.linalg.norm(e[3:]) + 1e-9))
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + .02 ** 2 * np.eye(6), e * k), im.LO, im.HI)
        r = (1e3 * float(np.linalg.norm(e[:3])), float(np.degrees(np.linalg.norm(e[3:]))), float(np.degrees(np.min(np.minimum(q - im.LO, im.HI - q)))))
        if best is None or r[0] + 3 * r[1] - .2 * min(r[2], 15) < best[0][0] + 3 * best[0][1] - .2 * min(best[0][2], 15):
            best = (r, q.copy())
    return best


def arm_fk(im, q):
    M = im.M; D = mujoco.MjData(M); D.qpos[im.QA] = q; mujoco.mj_kinematics(M, D)
    return D.xpos[im.PALM].copy(), R.from_matrix(D.xmat[im.PALM].reshape(3, 3).copy())


def arm_reach(im, Tg, Q, it=300):
    """can the arm put the palm at Tg (same damped IK as the env, from several start arms)? -> (mm, deg, joint margin deg)"""
    M = im.M; D = mujoco.MjData(M); best = None
    for q in Q:
        q = np.array(q, float)
        for _ in range(it):
            D.qpos[im.QA] = q; mujoco.mj_kinematics(M, D); mujoco.mj_comPos(M, D); mujoco.mj_jacBody(M, D, im.jp, im.jr, im.PALM)
            J = np.vstack([im.jp, im.jr])[:, im.VA]
            e = np.r_[Tg[0] - D.xpos[im.PALM], (Tg[1] * R.from_matrix(D.xmat[im.PALM].reshape(3, 3)).inv()).as_rotvec()]
            k = min(1, .05 / (np.linalg.norm(e[:3]) + 1e-9), .2 / (np.linalg.norm(e[3:]) + 1e-9))
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + .02 ** 2 * np.eye(6), e * k), im.LO, im.HI)
        r = (1e3 * float(np.linalg.norm(e[:3])), float(np.degrees(np.linalg.norm(e[3:]))), float(np.degrees(np.min(np.minimum(q - im.LO, im.HI - q)))))
        if best is None or r[0] + 3 * r[1] < best[0] + 3 * best[1]:
            best = r
    return best


def grasp_ik(im, H, P, drill7, prior=(.03, .35), hover=.008, arms=None):
    """contact IK; the palm may turn away from the person's less and less until the arm reaches it (the person's wrist is often
    near the joint-7 limit already)"""
    G = None
    for rb in (.8, .4, .2, .1):
        G = _grasp_ik(im, H, P, drill7, prior, hover, rb)
        if arms is None:
            return G
        G['reach'] = arm_reach(im, mul(T7(drill7), G['palm']), arms)
        if G['reach'][0] < 5 and G['reach'][1] < 4:
            break
    G['rot_bound'] = rb
    return G


def _grasp_ik(im, H, P, drill7, prior, hover, rb):
    C = {}
    for (f, l, part), (gap, p, n) in P['contacts'].items():
        if f >= 1 and f != 2 and part == 'body' and gap < .003 and l == max(k[1] for k in P['contacts'] if k[0] == f and k[2] == 'body'):
            C[f - 1] = (np.asarray(p, float), np.asarray(n, float) / (np.linalg.norm(n) + 1e-9))
    tp, tn = trig_point(P)
    return contact_ik(im, H, C, P['palm_link'], drill7, im._top, drill_depth(im), hold=list(C),
                      points={1: (tp + tn * (H.r[1] + hover), .004)}, prior=prior, follow_from=2, q0=im._q0, max_nfev=80, bounds=(.06, rb))


# ------------------------------------------------------------------ skill
class Skill:
    """act(st) -> (command row, stage). st: obj, wood (pose7), palm (pose6), hand, trig, wood_f, ft"""

    def __init__(s, H, P, G, th, st0):
        s.H, s.P, s.G = H, P, G
        s.th = th = dict(TH0, **th); t = P['t']
        s.T = (G['palm'][0] + th['off'], G['palm'][1] * R.from_rotvec(th['rot']))
        s.O0 = T7(st0['obj']); s.W0 = T7(st0['wood']); s.start = T7w(st0['palm']); s.h0 = np.asarray(st0['hand'], float).copy()
        s.tp, s.tn = trig_point(P); TI = inv(s.T)
        s.qg = np.asarray(G['q'], float).copy()
        c = np.zeros((5, 3)); c[1] = TI[0] + TI[1].apply(s.tp + s.tn * (H.r[1] + th['hov'])); s.qg = H.reach(c, s.qg, s.qg, [1])
        s.qs = s.qg.copy()
        for f in G['hold']:
            s.qs[4 * f:4 * f + 4] += (np.array([.4, 0, 1, .6]) if f == 0 else FLEX) * th['sq']
        for f in (2, 3, 4):
            if f not in G['hold']:
                g_ = min((k for k in G['hold'] if k >= 2), key=lambda k: abs(k - f), default=None)
                if g_ is not None:
                    s.qs[4 * f:4 * f + 4] = s.qs[4 * g_:4 * g_ + 4]
        s.qs = np.clip(s.qs, H.lo, H.hi)
        s.qo = s.qg.copy()
        for f in range(5):
            if f != 1:
                s.qo[4 * f:4 * f + 4] -= (np.array([.4, 0, .6, .4]) if f == 0 else FLEX) * .35
        s.qo = np.clip(s.qo, H.lo, H.hi)
        s.gr = mul(s.O0, s.T); s.pre = (s.gr[0] + s.O0[1].apply(.07 * P['approach']) + [0, 0, .03], s.gr[1])
        dist = np.linalg.norm(s.pre[0] - s.start[0])
        s.n_app = int(max(20, dist / .014, (s.pre[1] * s.start[1].inv()).magnitude() / .07))
        s.n_reach = int(np.clip(t['grasp'] - t['near'], 20, 40)) if t['grasp'] > t['near'] else 24
        s.ph, s.k, s.F, s.push, s.ct, s.lost, s.held, s.ix = 'approach', 0, ObjectFollower(), 0., 0, 0, 0, 0.
        s.bi, s.br = np.zeros(3), np.zeros(3)
        Pu = P.get('push'); s.pu = Pu if (Pu and G.get('push')) else None
        if s.pu:
            s.path = [T7(x) for x in Pu['path']]; s.end = T7(Pu['end']); s.j, s.extra, s.wait, s.pin = 0, 0., 0, 0.
            s.relp = G['push']['palm']; s.qp = np.asarray(G['push']['q'], float)
            m_ = Pu['a'] + (Pu['b'] - Pu['a']) // 2 - Pu['a0']        # hand-frame change author palm -> this hand's palm, from the push IK
            s.C = R.from_rotvec(Pu['prot'][m_]).inv() * (s.path[m_][1] * s.relp[1])
            c_, a_ = H.fk(s.qp); s.cpad = c_[1] + a_[1] * H.r[1]
            Rw = R.from_rotvec(Pu['prot'][0]) * s.C; s.cpad = c_[1] + a_[1] * H.r[1]
            s.ptouch = (Pu['tip'][0] - Rw.apply(s.cpad), Rw); s.ppre = (s.ptouch[0] + [0, 0, .04], Rw)
            s.d0 = T7(st0['obj'])
            ok = sorted(G.get('yaw_ok') or [0]); s.inner = [v for v in ok if v - 5 in ok and v + 5 in ok] or ok
            s.n_app = int(max(20, np.linalg.norm(s.ppre[0] - s.start[0]) / .014, (s.ppre[1] * s.start[1].inv()).magnitude() / .07)); s.ph = 'ppre'

    def moved(s, O):
        return np.linalg.norm(O[0][:2] - s.d0[0][:2]) > .003 or (O[1] * s.d0[1].inv()).magnitude() > .03

    def yaw_err(s, O):
        """drill yaw about the person's grasp pose (deg), and how far it is from the arm's reachable range"""
        d = np.degrees(DM.wrap(DM.yaw_y(O[1]) - DM.yaw_y(s.end[1]))); v = min(s.inner, key=lambda x: abs(x - d))
        return d, (0. if abs(v - d) <= 2.5 else v - d)

    def begin_grasp(s, O, Pm, hand):
        s.start = Pm; s.h0 = np.asarray(hand, float).copy(); s.gr = mul(O, s.T)
        s.pre = (s.gr[0] + O[1].apply(.07 * s.P['approach']) + [0, 0, .03], s.gr[1])
        s.n_app = int(max(24, (np.linalg.norm(s.pre[0] - s.start[0]) + .12) / .014, (s.pre[1] * s.start[1].inv()).magnitude() / .07))

    @classmethod
    def takeover(cls, H, P, th, st, hold, reach=None, solve=None, fk=None):
        """start at the lift with the measured palm-in-drill grasp and the commanded hold hand (no grasp of ours)"""
        s = cls.__new__(cls); s.H, s.P, s.G = H, P, dict(hold=[]); given = set(th); s.th = th = dict(TH0, **th)
        O, Pm = T7(st['obj']), T7w(st['palm']); s.T = mul(inv(O), Pm); s.tp, s.tn = trig_point(P)
        s.qs = np.clip(hold, H.lo, H.hi); s.qg = s.qs.copy(); s.pu = None
        # hand-over without a jump: ramp from the last COMMANDED hand (the measured hand lags the command by the squeeze, so a
        # ramp from it lets the grip go for a moment), and every finger target is rate-limited from there on
        s.h0 = np.asarray(st['hand_cmd'] if st.get('hand_cmd') is not None and th.get('from_cmd', 1) else st['hand'], float).copy()
        s.hix = s.h0[4:8].copy()
        if th.get('idx_mcp_min') is not None:   # index base joint never bent back past this (rad) in the finger IK either: natural.py
            H.rlo = np.array(H.rlo, float); H.rlo[4] = max(H.rlo[4], th['idx_mcp_min'])   # flagged mcp -16..-30 deg at the pull
        s.qlast = s.h0.copy() if th.get('hrate', .06) > 0 else None
        s.k, s.F, s.push, s.ct, s.lost, s.held, s.ix = 0, ObjectFollower(), 0., 0, 0, 0, 0.
        s.bi, s.br = np.zeros(3), np.zeros(3); s.lift0 = (Pm, O); s.ph = 'lift'; s.keep_index = bool(th.get('keep_index', 0))
        s.solve = solve; s.reach = reach; s.jpath = None; qs = None
        if th.get('thumb_beside', 0) or th.get('little', 0):
            # the thumb lay across the curled middle finger (Sharpa, 12-15 mm into it): put it beside the fingers on the drill, clear of the index at the trigger too
            from cross_dex.handson.scripted.t47_wrap import Wrap
            global _WRAP
            if _WRAP is None:
                _WRAP = Wrap(H.im.hand)
            m_ = np.asarray(st['hand'], float); s.thumb_info = None
            if th.get('little', 0):
                s.qs[16:20], s.little_info = _WRAP.little(inv(s.T), m_); s.qg[16:20] = s.qs[16:20]; m_[16:20] = s.qs[16:20]
        if th.get('thumb_beside', 0):
            ix = s.index_q(m_.copy(), s.T, -(.004 + th['press']))[4:8]
            y_, s.thumb_info = _WRAP.beside(inv(s.T), m_, ix, th.get('thumb_press', .006))
            if y_ is not None:
                s.qs[:4] = y_; s.qg[:4] = y_; s.thumb_new = True
        chain_aim = solve is not None and fk is not None and st.get('arm') is not None and 'aim' not in given and th.get('aim_chain', 1)
        if chain_aim:
            qs, info, s.aim_info = s.chain_aim(np.asarray(st['arm'], float), T7(st['obj']), T7(st['wood']), reach, solve, int(th.get('chain_max', 10)))
        elif reach is not None and 'aim' not in given:
            s.th['aim'], s.aim_info = s.reachable_aim(T7(st['wood']), reach, [st.get('arm'), P.get('arm_press'), P.get('arm_touch')])
        if solve is not None and fk is not None and st.get('arm') is not None:
            # joint-space carry: the env's palm IK follows the current arm branch and can run into joint limits on the way;
            # solve the arm at the person's via points and our stand-off, chained from the measured arm, and command the palm
            # along the forward kinematics of the joint interpolation
            if qs is None:
                qs, info, _pk = s.chain(np.asarray(st['arm'], float), T7(st['obj']), T7(st['wood']), s.T, solve)
            if len(qs) > 1:
                s.jpath, s.fk = qs, fk; s.aim_info = dict(getattr(s, 'aim_info', None) or {}, jpath=info)
                L = sum(np.abs(b - a).max() for a, b in zip(qs[:-1], qs[1:]))     # rad of the most-moving joint
                s.nc = int(max(30, th['slow'] * L / th.get('jrate', .012))); s.ph = 'carry'
        return s

    def press_reach(s, q, W, Tpd, solve):
        """from arm q at the stand-off: can the same damped IK go on to the press pose and 15 mm further into the wood, away
        from the joint limits (the env's palm IK stalls at a limit: the tip then hovers over the wood) -> points reached (0..2)"""
        GL = s.goal(W); nw = W[1].apply(s.P['face']); n = 0; q = np.asarray(q, float); s.qpress = None
        for X in (GL, (GL[0] - nw * .015, GL[1])):
            r, qn = solve(mul(X, Tpd), [q])
            if not (r[0] < 6 and r[1] < 4 and r[2] > s.th.get('press_margin', 2.) and np.abs(qn - q).max() < .6):
                break
            n += 1; q = qn
            if n == 1:
                s.qpress = qn
        if n == 2 and s.th.get('hand_room_chk', 0) and s.clear(W, Tpd, s.qs, s.qpress)[2] < s.th.get('hand_room', .004):
            n = 1            # reachable, but the hand or the wrist would lie on the wood / the table there
        return n

    def clear(s, W, Tpd, hand, arm=None):
        """the drill in this press pose (a pose turned about the tip can bring the chuck, the body or the battery onto the wood
        or the table before the tip touches): at the stand-off 3 cm off the face, how much closer than the tip any other part
        of the drill comes to the wood; drill - table room at the press; hand - wood / table room at the press (needs the arm
        there) -> (m, m, m)"""
        im = s.H.im; M, D = im.M, im.D; GL = s.goal(W); nw = W[1].apply(s.P['face']); ft = np.zeros(6)
        if not hasattr(im, 'HG'):
            rb = set(im.FB) | {im.PALM} | {b for b in range(M.nbody) if any(M.body(b).name.startswith(n) for n in ('link5_', 'link6_', 'link7_', 'attachment_'))}
            im.HG = [g for g in range(M.ngeom) if M.geom_bodyid[g] in rb and (M.geom_contype[g] or M.geom_conaffinity[g])]
            im.TG = [g for g in range(M.ngeom) if M.geom_bodyid[g] == im.TB and (M.geom_contype[g] or M.geom_conaffinity[g])]
        a = arm if arm is not None else D.qpos[im.QA].copy()
        im.set(a, hand, to7((GL[0] + nw * .03, GL[1])), dict(wood=to7(W)))
        d_drill = wood_gap(im) - .03
        im.set(a, hand, to7(GL), dict(wood=to7(W)))
        # table_file: the table is a body whose height is drawn per layout (0.0025-0.0194 m in the person's first frames) and
        # this model keeps it at 0, so drill - table room read here was up to 19 mm too large and press poses with the battery
        # in the table passed (measured at the stalls of Sharpa e016869: drill 1 mm inside the real table, elbow pushing
        # 38 N m, no wood contact). The file holds the table height of each layout, read from the person's first frame.
        tb = 0.
        if s.th.get('table_file'):
            if not hasattr(s, 'tabz'):
                s.tabz = float(json.load(open(s.th['table_file'])).get(str(s.P['id']), 0.))
            tb = s.tabz
        d_table = min(mujoco.mj_geomDistance(M, D, g, w, .05, ft) for g in im.OG for w in im.TG) - tb
        d_hand = min(min(mujoco.mj_geomDistance(M, D, g, w, .03, ft) for g in im.HG for w in im.WG),
                     min(mujoco.mj_geomDistance(M, D, g, w, .05, ft) for g in im.HG for w in im.TG) - tb) if arm is not None else 1.
        return float(d_drill), float(d_table), float(d_hand)

    def clear_ok(s, W, Tpd):
        """tip first on the wood (2 mm slack) and the drill clear of the table (6 mm, or what the person's own pose has)"""
        if not hasattr(s, 'tab0'):
            keep = s.th['aim']; s.th['aim'] = (0, 0, 0); s.tab0 = s.clear(W, Tpd, s.qs)[1]; s.th['aim'] = keep
        c = s.clear(W, Tpd, s.qs)
        if s.th.get('table_file'):   # with the real table height: always table_room, also where the person's battery rests on the table
            return c[0] >= -s.th.get('tip_first', .002) and c[1] >= s.th.get('table_room', .006)
        return c[0] >= -s.th.get('tip_first', .002) and c[1] >= min(s.th.get('table_room', .006), s.tab0 - .002)

    def aim_cands(s):
        """press poses about the drill tip, closest to the person's first: turned in the wood frame (the bit leaves the person's
        direction) and rolled about the bit axis (the bit keeps it; counted at 0.4) -> [(cost rad, rotation in the wood frame)]"""
        g = s.P['goal'][1]; out = []
        if s.th.get('aim_tilt_keep', 0):
            # seen in the state playback (Sharpa e016869, Wuji2 e016845; 13 of 31 failed Sharpa tries): a press pose 15-20 deg
            # shallower than the person's lays the chuck on the wood and the tip hovers 3-16 mm over the face. So only poses
            # that keep the bit's angle to the face: turned about the face normal, rolled about the bit, or steeper.
            fc = np.asarray(s.P['face'], float); b = g.apply([0, 1., 0]); ax = np.cross(b, -fc); t0 = np.degrees(np.arctan2(np.linalg.norm(ax), float(b @ -fc)))
            ax = ax / (np.linalg.norm(ax) + 1e-9)
            for roll in (0, 20, -20, 40, -40, 60, -60, 90, -90):
                rr = g * R.from_euler('y', roll, degrees=True) * g.inv()
                for yaw in (0, 5, -5, 10, -10, 15, -15, 20, -20, 30, -30, 45, -45, 60, -60, 80, -80):
                    for up in (0, 8, 15, -float(s.th.get('tilt_more', 4.))):
                        if up > t0:
                            continue
                        ra = R.from_rotvec(fc * np.radians(yaw)) * R.from_rotvec(ax * np.radians(up))
                        out.append((ra.magnitude() + .4 * np.radians(abs(roll)), ra * rr))
            return sorted(out, key=lambda c: c[0])
        for roll in ((0, 20, -20, 40, -40, 60, -60, 90, -90) if s.th.get('aim_roll', 0) else (0,)):
            rr = g * R.from_euler('y', roll, degrees=True) * g.inv()
            for yz in (0, 5, -5, 10, -10, 15, -15, 20, -20, 30, -30, 45, -45, 60, -60, 80, -80):
                for tx in (0, 8, -8, 15, -15):
                    for ty in (0, 8, -8, 15, -15):
                        ra = R.from_euler('zxy', [yz, tx, ty], degrees=True)
                        out.append((ra.magnitude() + .4 * np.radians(abs(roll)), ra * rr))
        return sorted(out, key=lambda c: c[0])

    def chain_aim(s, q0, O0, W, reach, solve, n_max=10):
        """press pose closest to the person's (turned about the drill tip) for which the WHOLE way works on one arm branch:
        joint chain along the person's drill path to our stand-off, then on to the press and into the wood"""
        nw = W[1].apply(s.P['face']); Q = [q0] + [np.asarray(q, float) for q in (s.P.get('arm_press'), s.P.get('arm_touch')) if q is not None]
        full = int(s.th.get('jn', 12)) + 1 + (1 if s.th.get('lift_first', 0) else 0); best = None; tried = 0; cheap = []; nclr = 0
        nreach = 0; C_ = s.aim_cands()
        if s.th.get('aim_branch', 0):
            # first the press poses that the arm reaches from where it IS. With the person's arm among the seeds the test passed for poses on another arm
            # branch, the chain then broke off after 1-10 of 12 points (17 of 20 failed Sharpa tries), and the hand swung the rest of the way in a few steps
            C_ = [(c, r, 1) for c, r in C_] + [(c, r, 0) for c, r in C_]
        else:
            C_ = [(c, r, 0) for c, r in C_]
        nb = 0
        for cost_, r_, own in C_:
            if own and (nb >= s.th.get('aim_branch_max', 250) or tried >= n_max):
                continue
            if not own and nb and nreach == nb:
                nreach, tried = 0, 0
            s.th['aim'] = tuple(r_.as_rotvec()); GL = s.goal(W)
            if not s.clear_ok(W, s.T):
                nclr += 1
                continue                    # another part of the drill would meet the wood or the table before the tip
            if not own and nreach >= s.th.get('aim_reach_max', 160 if s.th.get('aim_roll', 0) or s.th.get('aim_tilt_keep', 0) else 10 ** 9):
                break
            nreach += 1; nb += own
            e = [reach(mul(X, s.T), Q[:1] if own else Q) for X in (GL, (GL[0] + nw * .03, GL[1]))]
            cheap.append((sum(x[0] + 3 * x[1] for x in e) + 20 * cost_, s.th['aim'])); cheap.sort(key=lambda c: c[0]); cheap = cheap[:3]
            if any(x[0] > 6 or x[1] > 4 or x[2] < 2 for x in e):
                continue
            qs, info, pk = s.chain(q0, O0, W, s.T, solve, press=True); tried += 1
            key = (len(qs) == full and pk == 2, len(qs) + pk, -cost_)
            if best is None or key > best[0]:
                best = (key, s.th['aim'], qs, info, pk)
            if key[0] or (tried >= n_max and not own):
                break
        if best is None or not best[0][0]:  # nothing passes: chain the clear ones closest by the quick test as well
            for _sc, aim in (cheap or [(0, (0., 0., 0.))]):
                s.th['aim'] = aim; qs, info, pk = s.chain(q0, O0, W, s.T, solve, press=True)
                key = (len(qs) == full and pk == 2, len(qs) + pk, -float(np.linalg.norm(aim)))
                if best is None or key > best[0]:
                    best = (key, aim, qs, info, pk)
        _k, aim, qs, info, pk = best; s.th['aim'] = aim
        if not _k[0] and s.th.get('direct', 0):
            d_ = s.direct(q0, O0, W, solve, Q, int(s.th.get('direct_max', 60)))
            if d_ is not None:
                qs, info, pk, full = d_[0], [], 2, len(d_[0]); aim = s.th['aim']
        return qs, info, dict(deg=round(float(np.degrees(np.linalg.norm(aim))), 1), chain=len(qs) - 1, of=full - 1, press=pk, tried=tried, blocked=nclr,
                               reach_tests=nreach,
                               clear=np.round(1e3 * np.array(s.clear(W, s.T, s.qs, getattr(s, 'qpress', None))), 1).tolist())

    def direct(s, q0, O0, W, solve, Q, n_max=60, room=.008):
        """the person's drill path cannot be followed with this grasp on one arm branch (the chain breaks off): lift, then straight in joint space to the
        stand-off of the closest press pose whose way keeps arm, hand and drill clear of table and wood -> ([q0, lifted, stand-off],) or None; sets the aim"""
        im = s.H.im; nw = W[1].apply(s.P['face']); r, up = solve(mul((O0[0] + [0, 0, .07], O0[1]), s.T), [q0]); up = up if r[0] < 10 and np.abs(up - q0).max() < .8 else np.asarray(q0, float)
        keep, n, pm_ = s.th['aim'], 0, s.th.get('press_margin', 2.); s.th['press_margin'] = min(pm_, s.th.get('direct_margin', .2))      # 2 of 8: every stand-off within 2 deg of a joint limit, yet reached to 0 mm
        for _c, r_ in s.aim_cands():
            s.th['aim'] = tuple(r_.as_rotvec()); GL = s.goal(W)
            if not s.clear_ok(W, s.T):
                continue
            n += 1
            if n > n_max:
                break
            X = (GL[0] + nw * .03, GL[1]); c = []
            for q in Q:
                r, qn = solve(mul(X, s.T), [q])
                if r[0] < 6 and r[1] < 4 and r[2] > s.th.get('direct_margin', .2):
                    c.append(qn)
            free = lambda a, b, u0=0., u1=1.: all(s.way_room(a + (b - a) * u, W) > room for u in np.linspace(u0, u1, max(4, int(np.abs(b - a).max() / .12))))  # noqa: E731
            for qn in sorted(c, key=lambda y: np.abs(y - up).max()):
                if np.abs(qn - up).max() > 3. or s.press_reach(qn, W, s.T, solve) != 2:
                    continue
                if free(up, qn, .1, .92):
                    return ([np.asarray(q0, float), up, qn],)
                # the straight joint line runs into the table or the wood half way (6 of 8 Sharpa layouts that kept failing): over the top. Raise the drill,
                # come down from above / from further off the face
                for dz, off in ((.10, 0.), (.18, 0.), (.12, .10)) if s.th.get('direct_via', 1) else ():
                    r1, qa = solve(mul((O0[0] + [0, 0, dz], O0[1]), s.T), [up]); r2, qb = solve(mul((X[0] + [0, 0, dz] + nw * off, X[1]), s.T), [qn])
                    if r1[0] < 8 and r1[1] < 5 and r2[0] < 8 and r2[1] < 5 and np.abs(qa - up).max() < 1.2 and np.abs(qb - qn).max() < 1.2 and np.abs(qb - qa).max() < 3. and free(qa, qb) and free(qb, qn, 0., .9):
                        return ([np.asarray(q0, float), up, qa, qb, qn],)
        s.th['aim'] = keep
        return None

    def way_room(s, q, W):
        """smallest distance of arm (links 5-7), hand and drill to the table and the wood at arm joints q with the drill as it lies in the hand (m)"""
        im = s.H.im; M, D = im.M, im.D; s.clear_ok(W, s.T) if not hasattr(im, 'HG') else None; ft = np.zeros(6); D.qpos[im.QA] = q; mujoco.mj_kinematics(M, D)
        P_ = (D.xpos[im.PALM].copy(), R.from_matrix(D.xmat[im.PALM].reshape(3, 3))); im.set(q, s.qs, to7(mul(P_, inv(s.T))), dict(wood=to7(W))); tb = getattr(s, 'tabz', 0.)
        A_ = im.HG + im.OG
        return min(min(mujoco.mj_geomDistance(M, D, g, w, .03, ft) for g in A_ for w in im.TG) - tb, min(mujoco.mj_geomDistance(M, D, g, w, .03, ft) for g in A_ for w in im.WG))

    def reaim(s, q, W, solve):
        """at the stand-off with the drill as it now sits in the hand: if the press is out of the arm's reach from here, the
        closest other press pose (about the tip, from the present one) that is -> (aim, stand-off joints) or None"""
        Tpd = s.F.rel; a0 = R.from_rotvec(s.th['aim']); nw = W[1].apply(s.P['face']); keep = s.th['aim']
        if s.press_reach(q, W, Tpd, solve) == 2 and s.clear_ok(W, Tpd):
            return None
        for r_ in sorted([c[1] for c in s.aim_cands()], key=lambda r: (r * a0.inv()).magnitude())[:400]:
            s.th['aim'] = tuple(r_.as_rotvec()); GL = s.goal(W)
            if not s.clear_ok(W, Tpd):
                continue
            r, qn = solve(mul((GL[0] + nw * .03, GL[1]), Tpd), [q])
            if r[0] < 6 and r[1] < 4 and r[2] > 2 and np.abs(qn - q).max() < 1. and s.press_reach(qn, W, Tpd, solve) == 2:
                return s.th['aim'], qn
        s.th['aim'] = keep
        return None

    def chain(s, q0, O0, W, Tpd, solve, press=False):
        """arm joints along the person's drill path (lift, vias, our stand-off) holding the drill at palm-in-drill Tpd,
        chained from q0 on one arm branch -> (joint list incl. q0, per-point (mm, deg, margin, jump), press points reached)"""
        th, P = s.th, s.P
        if True:  # noqa: SIM108
            GL = s.goal(W); nw = W[1].apply(P['face']); stand = (GL[0] + nw * .03, GL[1])
            up = (O0[0] + [0, 0, th['lift']], O0[1])
            vp = ViaPath([O0, up] + [mul(W, (v[0] + np.asarray(th['via']), v[1])) for v in P['via']] + [stand])
            q = np.asarray(q0, float); qs = [q]; info = []; XS = [vp(u) for u in np.linspace(0, 1, int(th.get('jn', 12)) + 1)[1:]]
            if th.get('lift_first', 0):
                # seen in the state playback (Sharpa c2: e016848, 855, 888, 829): the joint path turns the drill from its first
                # step while its base still stands on the table (palm 0-10 mm DOWN after 40 steps), the drill turns 14-34 deg in
                # the hand within 30 steps and the try ends as a jam or a burst; tries that held turned <= 12 deg. So the first
                # path point is the drill straight up by `lift_first` m in its grasp orientation, the rest follows from there.
                up = (O0[0] + [0, 0, th['lift_first']], O0[1])
                XS = [up] + [ViaPath([up] + [mul(W, (v[0] + np.asarray(th['via']), v[1])) for v in P['via']] + [stand])(u) for u in np.linspace(0, 1, int(th.get('jn', 12)) + 1)[1:]]
            for X in XS:   # dense: the joint path follows the person's drill path
                # continuity: chain from the previous point first; a seed from the person's arm only if it stays on our branch
                # (a branch flip mid-carry swings the drill over and makes the carry far too long)
                ok_ = lambda r, qn: r[0] < 8 and r[1] < 5 and r[2] > 1 and np.abs(qn - qs[-1]).max() < th.get('jjump', 1.0)  # noqa: E731
                r, qn = solve(mul(X, Tpd), [qs[-1]])
                if not ok_(r, qn) and P.get('arm_touch') is not None:
                    r2, q2 = solve(mul(X, Tpd), [qs[-1], P.get('arm_touch'), P.get('arm_press')])
                    if ok_(r2, q2):
                        r, qn = r2, q2
                info.append(np.round(r, 1).tolist() + [round(float(np.abs(qn - qs[-1]).max()), 2)])
                if ok_(r, qn):
                    qs.append(qn)
            pk = s.press_reach(qs[-1], W, Tpd, solve) if press and len(qs) == len(XS) + 1 else 0
            return qs, info, pk

    def arm_plan(s, st, solve, fk):
        """author grasp after another controller's turn: pick the grasp arm configuration (seeds: ours and the person's
        arm) from which the whole carry stays on one arm branch, and approach it in joint space (lift, then to the pre-grasp)"""
        O, W, Pm = T7(st['obj']), T7(st['wood']), T7w(st['palm']); q0 = np.asarray(st['arm'], float)
        best = None
        for seed in [q0, s.P.get('arm_touch'), s.P.get('arm_press')]:
            if seed is None:
                continue
            r, qg = solve(s.gr, [seed])
            if not (r[0] < 6 and r[1] < 4):
                continue
            qs, info, _pk = s.chain(qg, O, W, s.T, solve)
            sc = (len(qs), -float(np.abs(qg - q0).max()))
            if best is None or sc > best[0]:
                best = (sc, qg, len(qs))
        s.plan_info = dict(n_ok=None if best is None else best[2], of=int(s.th.get('jn', 12)) + 1)
        if best is None:
            return
        qg = best[1]
        r1, qup = solve((Pm[0] + [0, 0, .06], Pm[1]), [q0]); r2, qpre = solve(s.pre, [qg])
        if not (r2[0] < 8 and r2[1] < 5):
            return
        s.japp = [q0, qup if r1[0] < 10 else q0, qpre]; s.fk = fk
        L = sum(np.abs(b - a).max() for a, b in zip(s.japp[:-1], s.japp[1:]))
        s.n_app = int(max(30, L / s.th.get('japp_rate', .02))); s.plan_info.update(jump=round(float(np.abs(qg - q0).max()), 2), n_app=s.n_app)

    def jpalm(s, u):
        n = len(s.jpath) - 1; x = min(n - 1e-9, u * n); i = int(x); q = s.jpath[i] + (s.jpath[i + 1] - s.jpath[i]) * (x - i)
        return s.fk(q)

    def reachable_aim(s, W, reach, seeds, margin=3.):
        """our grasp differs from the person's: the press pose closest to the person's (turned about the drill tip) that the arm reaches"""
        Q = [np.asarray(q, float) for q in seeds if q is not None]
        nw = W[1].apply(s.P['face']); cands = []
        for yz in (0, 10, -10, 20, -20, 30, -30, 45, -45, 60, -60, 80, -80):
            for tx in (0, 15, -15):
                for ty in (0, 15, -15):
                    r = R.from_euler('zxy', [yz, tx, ty], degrees=True); cands.append((r.magnitude(), r.as_rotvec()))
        best = None
        for ang, rv in sorted(cands, key=lambda c: c[0]):
            s.th['aim'] = tuple(rv); GL = s.goal(W)
            ok = True; res = []
            for X in (GL, (GL[0] + nw * .03, GL[1])):
                e = reach(mul(X, s.T), Q); res.append(e)
                if e[0] > 6 or e[1] > 4 or e[2] < margin:
                    ok = False; break
            if ok:
                return tuple(rv), dict(deg=round(float(np.degrees(ang)), 1), reach=res)
            sc = sum(e[0] + 3 * e[1] for e in res) / len(res)
            if best is None or sc < best[0]:
                best = (sc, tuple(rv), np.degrees(ang))
        return best[1], dict(deg=round(float(best[2]), 1), reach='none ok')

    def goal(s, W, aim=True):
        """drill pose at the press (wood frame from the demo) on the measured wood, turned about the tip by `aim`"""
        g = s.P['goal']; ra = R.from_rotvec(s.th['aim']) if aim else R.identity()
        g = (g[0] + g[1].apply(TIP) - (ra * g[1]).apply(TIP), ra * g[1])
        return mul(W, g)

    def fix(s, X, Dm, gain=.04, rmax=.15):
        s.bi = np.clip(s.bi + gain * (X[0] - Dm[0]), -.02, .02); s.br = s.br + gain * (X[1] * Dm[1].inv()).as_rotvec()
        s.br *= min(1, rmax / (np.linalg.norm(s.br) + 1e-9))
        return X[0] + s.bi, R.from_rotvec(s.br) * X[1]

    def index_q(s, q, rel, y):
        I = inv(rel); c = np.zeros((5, 3)); c[1] = I[0] + I[1].apply(s.tp + s.tn * (s.H.r[1] + y))
        r = s.th.get('idx_ref')
        if r:   # the person pulls with a straight index bent at its base (median mcp 46, pip 1, dip 6 deg at the press; ours
            # hooked: mcp -30..10, pip 90-120): solve from and near that posture [mcp_fe, pip, dip] (rad)
            ref = s.qg.copy(); ref[4], ref[6], ref[7] = r
            q[4:8] = s.H.reach(c, ref, ref, [1], it=30, w=s.th.get('idx_ref_w', .02))[4:8]
            return q
        q[4:8] = s.H.reach(c, s.qg, s.qg, [1], it=15, w=.006)[4:8]
        return q

    def act(s, st):
        th, H = s.th, s.H; s.k += 1; k = s.k
        O, Pm, W = T7(st['obj']), T7w(st['palm']), T7(st['wood']); rel = mul(inv(O), Pm); con = st['wood_f'] > 1e-3

        def nx(p):
            s.ph, s.k = p, 0
        if s.ph in ('ppre', 'ptouch', 'push', 'release'):
            q = s.qp.copy()
            if s.ph == 'ppre':
                u = ease(k / s.n_app); q = s.h0 + (s.qp - s.h0) * u
                T = (s.start[0] + (s.ppre[0] - s.start[0]) * u, Slerp([0, 1], R.concatenate([s.start[1], s.ppre[1]]))(u))
                if k >= s.n_app:
                    nx('ptouch')
            elif s.ph == 'ptouch':
                T = between(s.ppre, s.ptouch, ease(k / 8))
                if k >= 8:
                    nx('push')
            elif s.ph == 'push':   # the index pad follows the person's pad path; advance by drill progress (not time), lean in while it lags
                L = len(s.path); near = lambda i: np.linalg.norm(O[0][:2] - s.path[i][0][:2]) + .05 * (O[1] * s.path[i][1].inv()).magnitude()  # noqa: E731
                if s.moved(O):
                    b = min(range(s.j, min(L, s.j + 12)), key=near)
                    if b > s.j or near(min(L - 1, s.j + 1)) < .006:
                        s.j, s.wait = max(b, s.j + 1) if b <= s.j else b, 0; s.pin = max(0., s.pin - .002)
                    else:
                        s.wait += 1; s.pin = min(.03, s.pin + .0006)   # the drill lags (friction differs between simulators): lean in
                else:
                    s.j = min(L - 1, s.j + 1)                          # before first contact: move along the person's approach
                d, need = s.yaw_err(O); xy = s.end[0][:2] - O[0][:2]
                i = min(L - 1, s.j + int(round(s.th['plead']))); tp = s.pu['tip'][i]; mv = s.pu['tip'][min(L - 1, i + 2)] - s.pu['tip'][max(0, i - 2)]
                mv = np.r_[mv[:2], 0] / (np.linalg.norm(mv[:2]) + 1e-9)
                if s.j >= L - 1:                 # path done but grasp not yet reachable: keep pushing the same way, a little at a time
                    s.extra += .0015; tp = tp + mv * s.extra
                Rw = R.from_rotvec(s.pu['prot'][i]) * s.C
                T = (tp + mv * (s.pin + s.th['pdep']) + np.asarray(s.th['poff']) - Rw.apply(s.cpad), Rw)
                if (s.j >= .6 * L and not need and np.linalg.norm(xy) < .025) or k > 3 * L + 80 or s.extra > .04:
                    s.rel0 = Pm; s.nw = -mv; nx('release')
            else:
                u = ease(k / 8); T = (s.rel0[0] + (s.nw * .04 + [0, 0, .03]) * u, s.rel0[1]); q = s.qp + (s.qo - s.qp) * u
                if k >= 8:
                    s.begin_grasp(O, Pm, st['hand']); nx('approach')
        elif s.ph == 'approach':   # over the drill: up first, across, then down to the pre-grasp pose
            u = ease(k / s.n_app); q = s.h0 + (s.qo - s.h0) * u
            zt = max(s.start[0][2], s.pre[0][2]) + (.06 if s.pu else 0); w = np.clip(np.array([u / .35, (u - .2) / .6, (u - .65) / .35]), 0, 1)
            p_ = s.start[0].copy(); p_[2] += (zt - s.start[0][2]) * ease(w[0]); p_[:2] += (s.pre[0][:2] - s.start[0][:2]) * ease(w[1]); p_[2] += (s.pre[0][2] - zt) * ease(w[2])
            T = (p_ if s.pu else s.start[0] + (s.pre[0] - s.start[0]) * u, Slerp([0, 1], R.concatenate([s.start[1], s.pre[1]]))(u))
            if getattr(s, 'japp', None):
                n_ = len(s.japp) - 1; x = min(n_ - 1e-9, u * n_); i = int(x); T = s.fk(s.japp[i] + (s.japp[i + 1] - s.japp[i]) * (x - i))
            if k >= s.n_app:
                nx('reach')
        elif s.ph == 'reach':
            u = ease(min(1, k / s.n_reach)); s.gr = mul(O, s.T); T = between(s.pre, s.gr, u); q = s.qo + (s.qg - s.qo) * ease((u - .6) / .4)
            if k >= s.n_reach + 3:
                nx('close')
        elif s.ph == 'close':
            T = s.gr; q = s.qg + (s.qs - s.qg) * ease(k / 8)
            if k >= 10:
                s.lift0 = (Pm, O); nx('lift')
        else:
            s.F.update(rel, .35 if s.ph in ('arm', 'press', 'hold') else .2); q = s.qs.copy()
            if getattr(s, 'sqa', 0.) > 0:             # extra squeeze from the slip guard (held fingers, not the index)
                for f_ in (0, 2, 3, 4):
                    if (f_ == 0 and getattr(s, 'thumb_new', False)) or (f_ == 4 and (th.get('little', 0) or th.get('hold_press') is not None)):
                        continue            # placed by t47_wrap.py: stay there
                    q[4 * f_:4 * f_ + 4] += (np.array([.4, 0, 1, .6]) if f_ == 0 else FLEX) * s.sqa
                q = np.clip(q, H.lo, H.hi)
            if th.get('hold_press') is not None and s.ph != 'press':
                # the trigger is in although the index does not touch it: the middle finger lies on it (Sharpa, 10 of 13 'timeout@arm': 200-600 steps like
                # that, the check waits for a released trigger). Open the middle finger step by step until it is out, and stay there
                s.toff = getattr(s, 'toff', 0) + 1 if st['trig'] > .15 and st['ft'] < .5 else 0
                if s.toff > 8:
                    s.moff = min(.7, getattr(s, 'moff', 0.) + .012)
            if getattr(s, 'moff', 0.) > 0:
                q[8:12] = np.clip(q[8:12] - FLEX * s.moff, H.lo[8:12], H.hi[8:12])
            if getattr(s, 'h0', None) is not None and s.ph == 'carry' and k <= 15:   # takeover: ramp into the squeezed hold
                q = s.h0 + (q - s.h0) * (k / 15)
            if s.ph != 'press':     # arming needs a released trigger: back the index off while the trigger is in
                s.open = min(.03, getattr(s, 'open', 0.) + .002) if st['trig'] > .2 else getattr(s, 'open', 0.)
            hv = th['hov'] + getattr(s, 'open', 0.); y = hv
            if getattr(s, 'Wc', None) is not None and s.ph in ('arm', 'press') and th.get('freeze_wood', 0):
                W = s.Wc         # wood as it stood at the first touch: a block that slides under the push must not be chased
            GL = s.goal(W); nw = W[1].apply(s.P['face']); stand = (GL[0] + nw * .03, GL[1])
            if s.ph == 'lift':
                n = max(4, int(th['lift'] / .007)); u = ease(min(1, k / n)); T = (s.lift0[0][0] + [0, 0, th['lift'] * u], s.lift0[0][1])
                if k >= n:
                    vias = [mul(W, (v[0] + np.asarray(th['via']), v[1])) for v in s.P['via']]
                    s.path = ViaPath([O] + vias + [stand]); d = np.linalg.norm(stand[0] - O[0]); a = (stand[1] * O[1].inv()).magnitude()
                    s.nc = int(max(20, th['slow'] * max(d / .010, a / .05))); nx('carry')
            elif s.ph == 'carry':
                u = min(1, k / s.nc)
                if getattr(s, 'jpath', None):
                    # slip guard (closed loop on the measured drill-in-palm rotation): past slip_deg, slow the joint path
                    # down and squeeze harder; resume when the grasp holds
                    # slip measured from a reference that re-anchors once the grasp has settled (a settled slip must not
                    # keep the carry slow); slow down only while the drill is still turning in the hand, at most slip_max_k steps
                    slip = np.degrees((rel[1] * s.T[1].inv()).magnitude())
                    if th.get('replan_deg') and slip > th['replan_deg'] and not getattr(s, 'replanned', 0) and st.get('arm') is not None and getattr(s, 'solve', None) is not None:
                        # the drill has turned in the hand: plan aim and arm path again for the drill as it lies now
                        s.replanned = 1; keep_ = s.th['aim']; s.T = rel; q_, i_, a_ = s.chain_aim(np.asarray(st['arm'], float), O, W, s.reach, s.solve, int(th.get('chain_max', 10)))
                        if len(q_) > 1:
                            s.jpath, s.ju = q_, 0.; s.nc = int(max(20, th['slow'] * sum(np.abs(y - x).max() for x, y in zip(q_[:-1], q_[1:])) / th.get('jrate', .012))); s.F = ObjectFollower(); s.F.update(rel, 1.)
                        else:
                            s.th['aim'] = keep_
                        s.k = 0; s.h0 = None; s.note = 'replan at %.0f deg: chain %s/%s press %s' % (slip, a_['chain'], a_['of'], a_['press']); slip = 0.
                        if hasattr(s, 'sref'):
                            del s.sref
                    if not hasattr(s, 'sref'):
                        s.sref, s.shist, s.slow_k = slip, [], 0
                    s.shist = (s.shist + [slip])[-10:]
                    if len(s.shist) == 10 and max(s.shist) - min(s.shist) < 1.:
                        s.sref = slip
                    if slip - s.sref > th.get('slip_deg', 10.) and s.slow_k < th.get('slip_max_k', 80):
                        s.sqa = min(th.get('sq_max', .6), getattr(s, 'sqa', 0.) + .02); du = .25; s.slow_k += 1
                    else:
                        du = 1.
                    if th.get('jend') and getattr(s, 'ju', 0.) > 1 - th.get('jend_frac', .15):
                        du *= th['jend']    # last stretch before the stand-off at a lower joint rate (arrive without leftover speed)
                    s.ju = min(1., getattr(s, 'ju', 0.) + du / s.nc); u = s.ju
                    T = s.jpalm(ease(u)); X = mul(T, inv(s.T))
                else:
                    X = s.path(u); X = s.fix(X, O) if u > .7 else X; T = s.F.palm(X)
                if (u >= 1 if getattr(s, 'jpath', None) else k >= s.nc + 4) and (np.linalg.norm(X[0] - s.bi - O[0]) < .008 or k >= s.nc + 20 + (getattr(s, 'jextra', 0))):
                    ra = None
                    tail = th.get('tail_path', 0) and getattr(s, 'jpath', None) and not getattr(s, 'tailed', 0) and np.linalg.norm(stand[0] - O[0]) > .03
                    if not tail and getattr(s, 'solve', None) is not None and st.get('arm') is not None and th.get('reaim', 1) and not getattr(s, 'reaimed', 0):
                        s.reaimed = 1; qn_ = np.asarray(st['arm'], float); ra = s.reaim(qn_, W, s.solve)
                    if tail:
                        # the joint chain ended before the stand-off (seen: the touch then starts 5-10 cm / tens of degrees away
                        # and the hand swings there in a few steps): go on to the stand-off along a straight drill path, slowly
                        s.tailed = 1; s.jpath = None; s.path = ViaPath([O, stand]); d_ = np.linalg.norm(stand[0] - O[0]); a_ = (stand[1] * O[1].inv()).magnitude()
                        s.nc = int(max(20, th['slow'] * max(d_ / .006, a_ / .03))); s.k = 0; s.note = 'tail %.0f mm %.0f deg' % (1e3 * d_, np.degrees(a_))
                    elif ra is not None and getattr(s, 'fk', None) is not None:   # turn about the tip at the stand-off, in joint space
                        s.T = s.F.rel; s.jpath = [qn_, ra[1]]; s.ju = 0.; s.nc = int(max(12, np.abs(ra[1] - qn_).max() / th.get('jrate', .012)))
                        s.k = 0; s.h0 = None; s.note = 'reaim %.0f' % np.degrees(np.linalg.norm(ra[0]))
                        if hasattr(s, 'sref'):
                            del s.sref
                    else:
                        nx('touch')
            else:
                # the push on the wood = how far the palm command leads the measured palm along the face normal. Regulated to
                # what the person keeps while pressing (5 demos with commands: 7-14 mm on a side face, where the block can
                # slide; 25-37 mm on the top face), a little more each step the contact is lost
                # lead_reg is OFF by default: the n3 test with it (and the roll / wrist-room press poses) gave 1/13 against 5/20
                # before. The arm also stands ~1 cm behind its command in free space: that offset (lead0) is not push.
                lead_raw = float((s.Tcmd[0] - Pm[0]) @ -nw) if getattr(s, 'Tcmd', None) is not None else 0.
                if th.get('lead_reg', 0) and not con and s.ph == 'touch':
                    s.lead0 = lead_raw if getattr(s, 'lead0', None) is None else .8 * s.lead0 + .2 * lead_raw
                lead = lead_raw - (getattr(s, 'lead0', None) or 0.)
                lead_t = (th.get('lead_side', .010) if abs(nw[2]) < .5 else th.get('lead_top', .025)) if th.get('soft_touch', 1) and th.get('lead_reg', 0) else None
                if s.ph == 'touch':
                    tipw = O[0] + O[1].apply(TIP); gap = float((tipw - W[0]) @ nw - WOOD_HALF @ np.abs(s.P['face']))
                    soft = th.get('soft_touch', 1)      # the last centimetre slowly: the arm lags the command, the lag is the push
                    # touch_align: do not go down on the wood while the drill is still turned away from the press pose (seen: the
                    # chuck then lands on the wood before the tip); wait for the servo, at most touch_wait steps
                    aerr = float(np.degrees((GL[1] * O[1].inv()).magnitude())); s.tw = getattr(s, 'tw', 0)
                    hold_ = bool(th.get('touch_align', 0)) and not con and aerr > th.get('touch_ang', 6.) and s.tw < th.get('touch_wait', 60) or (getattr(s, 'clamped', False) and not con and s.tw < 120)      # the palm still travels: no push yet
                    s.tw += 1 if hold_ else 0
                    s.push += 0 if hold_ else ((.001 if soft and gap < .010 else .0025) if not con else 0); s.ct = s.ct + 1 if con else 0
                    if s.ct >= (2 if soft else 4) or k - s.tw > (70 if soft else 45):
                        if soft and con and getattr(s, 'Tcmd', None) is not None:
                            # the command has run ahead of the palm by the arm's lag: take it back, so that the press on the
                            # wood is th['push'] and no more (a hard push slides the block away, and the hand runs after it)
                            s.push = max(0., s.push - max(0., lead) * th.get('lag_back', .8)); s.Wc = W
                        s.goalp = s.push + th['push']; nx('arm')
                elif s.ph == 'arm':   # press the drill on firmly before the finger pulls: the pull itself shakes the contact
                    s.ct = s.ct + 1 if con else 0
                    if lead_t is None:
                        s.push += np.clip(s.goalp - s.push, -.0015, .0015)
                        if not con:
                            s.goalp += .0012
                        settled = abs(s.goalp - s.push) < 2e-4
                    else:
                        s.lead_x = min(.015, getattr(s, 'lead_x', 0.) + (.0008 if not con else 0.))
                        s.push += np.clip(.3 * (lead_t + s.lead_x - lead), -.0015, .0015) if con else .0012   # no contact: go on towards the wood
                        settled = abs(lead_t + s.lead_x - lead) < .003
                    # use_stage: the official check's own stage (3 = it now waits for the pull; read from the env metrics). The
                    # first pull comes only once the check is there, so it is not made into a check that would ignore it.
                    js = st.get('jstage', -9) if th.get('use_stage', 1) else -9
                    if js != -9:
                        if js == 3 and s.ct >= th.get('arm_wc_steps', 2) and st['trig'] <= .18 and (settled or k > 12):   # arm_wc_steps: wood contact held this many steps before the first pull (pulls begun 2-6 steps after the touch lost the contact for 1-5 steps and had to be repeated)
                            nx('press')
                        elif k > 150:
                            nx('press')
                    elif s.ct >= 4 and settled and st['trig'] <= .18:
                        nx('press')
                    elif k > 40:
                        nx('press')
                else:
                    if not con:
                        s.lost += 1
                    else:
                        s.lost = 0
                    if lead_t is None:
                        s.goalp += 0 if con else .0010; s.push += np.clip(s.goalp - s.push, -.0015, .0015)
                    else:
                        s.lead_x = min(.015, getattr(s, 'lead_x', 0.) + (.0008 if not con else 0.))
                        s.push += np.clip(.3 * (lead_t + s.lead_x - lead), -.0015, .0015) if con else .0012
                    if st['trig'] < .92 and k > 14:
                        s.ix = min(.008, s.ix + .0005)
                    y = hv - min(1, k / 12) * (hv + H.r[1] * 0 + .004 + th['press']) - s.ix
                    # rearm: the official check leaves its press stage on ONE step without wood contact (or never entered it when
                    # the trigger came in too early) and then wants the trigger released on the wood again. Measured in 12 of 36
                    # failed tries: wood contact + trigger >= 0.8 + finger on the trigger held for 120-570 steps, no success.
                    # So a pull held longer than the 15 steps a success needs is let go and made again.
                    s.held = getattr(s, 'held', 0) + 1 if (con and st['trig'] >= .8) else 0
                    js = st.get('jstage', -9) if th.get('use_stage', 1) else -9
                    if js != -9:      # the check left its press stage while the trigger is in: let go at once (contact is kept)
                        if (js != 3 and js != 5 and st['trig'] > .2 and k > 2) or s.lost >= 3:
                            nx('arm'); s.ix = 0.; s.held = 0
                    elif s.lost >= 3 or (th.get('rearm', 1) and s.held > th.get('rearm_steps', 24)):
                        nx('arm'); s.ix = 0.; s.held = 0
                s.push = min(s.push, .06)
                lc = th.get('lead_cap')
                if lc and s.ph in ('arm', 'press') and getattr(s, 'Tcmd', None) is not None:
                    # push no harder than the person (palm command ahead of the palm along the face normal: 7-14 mm on a side face, 25-37 mm on top). Wuji2
                    # e016878: first touch gentle (5 mm/step, wood still for 85 steps), then one lost contact while re-arming let the push grow from 9 to 49 mm
                    # and the block was shoved 15 cm
                    ex = lead_raw - (lc[0] if abs(nw[2]) < .5 else lc[1])
                    if ex > 0:
                        s.push -= min(.003, .5 * ex); s.goalp = min(s.goalp, s.push)
                X = s.fix((GL[0] + nw * (.03 - s.push), GL[1]), O, .04 if s.ph == 'touch' and not con else 0., .35 if th.get('touch_align', 0) else .15); T = s.F.palm(X)
                s.Tcmd = T
            q = s.index_q(q, rel, y)
            if s.ph == 'press':
                s.pressed = 1
            elif th.get('idx_wait_straight', 0) and (not getattr(s, 'pressed', 0) or th.get('idx_rearm_straight', 0)) and getattr(s, 'hix', None) is not None:
                # idx_rearm_straight: also between two pulls. Its waiting point had the index rolled up behind the trigger (180 deg in all; author 71 at most while not
                # on the trigger): official successes of Wuji2 e016837, e016824, Sharpa e016825 were not confirmed for that
                # until the first pull the index stays as it was at the takeover (straight along the drill, as the person's);
                # the waiting point in front of the trigger had it hooked (mcp -30, pip 120 deg) for the whole carry
                q[4:8] = s.hix
            elif th.get('idx_wait_straight', 0):
                q[4] = max(q[4], -.17)    # waiting again after a pull: the index base not bent back (it was at -30 deg)
            if th.get('idx_lead', 0) and s.ph != 'press' and st.get('hand') is not None:
                # the index only waits off the trigger until the press. Seen before the Sharpa 'drill left the workspace' tries:
                # with the drill turned in the hand its waiting point lies behind the drill body, the index command runs 2 rad
                # or more past the blocked finger and pushes the drill out. So the waiting index may lead its joints by idx_lead.
                hm = np.asarray(st['hand'], float)[4:8]; q[4:8] = np.clip(q[4:8], hm - th['idx_lead'], hm + th['idx_lead'])
            if getattr(s, 'qlast', None) is not None:         # no finger target moves faster than hrate (rad / step)
                q = s.qlast + np.clip(q - s.qlast, -th.get('hrate', .06), th.get('hrate', .06)); s.qlast = q.copy()
            pr_ = th.get('palm_rate')
            if pr_:
                # the palm command never moves faster than the person carries (90th percentile grasp -> press: 9.3 mm, 4.3 deg per step): where the planned arm
                # path broke off, the command jumped 5-20 cm at the start of the touch; the drill turned in the hand or shoved the block
                P0 = getattr(s, 'Tprev', None) or Pm; dv = T[0] - P0[0]; dr = (T[1] * P0[1].inv()).as_rotvec(); u_ = min(1., pr_[0] / (np.linalg.norm(dv) + 1e-9), np.radians(pr_[1]) / (np.linalg.norm(dr) + 1e-9))
                T = (P0[0] + u_ * dv, R.from_rotvec(u_ * dr) * P0[1]); s.Tprev = T; s.clamped = u_ < .999
        return row(T, q), s.ph


# ------------------------------------------------------------------ imagination
def context(hand, h, m=0):
    im, H = sim_of(hand, m); z = h['table'][0][2]; q0 = np.zeros(20)
    im.set(h['arm'][0], q0, h['obj'][0], dict(wood=h['others']['wood'][0]), z); im._q0 = im.D.qpos.copy(); im._top = table_top(im)
    st0 = dict(im.state(), wood=np.asarray(h['others']['wood'][0], float), table_z=z)
    return im, H, st0


def yaw_rot(d):
    return R.from_euler('z', np.radians(d))


def ik_of(hand, h, P, prior=(.03, .35)):
    """final grasp on the drill where the person grasped it (after the push); drill yaws (deg, about that pose) from which the arm
    reaches that grasp; index-push pose"""
    im, H, _st = context(hand, h); t = P['t']; g = t['grasp']; D = np.asarray(h['obj'][g], float); arms = [h['arm'][g], h['arm'][t['pull']], h['arm'][0]]
    G = grasp_ik(im, H, P, D, prior, arms=arms); Dg = T7(D)
    G['yaw_ok'] = [d for d in range(-50, 51, 5) if (lambda r: r[0] < 5 and r[1] < 4)(arm_reach(im, mul((Dg[0], yaw_rot(d) * Dg[1]), G['palm']), arms[:1], 200))]
    if P.get('push'):
        pu = P['push']; mid = pu['path'][len(pu['path']) // 2]
        Gp = contact_ik(im, H, {}, pu['palm'], mid, im._top, drill_depth(im), hold=[], points={1: (pu['pt'] + pu['n'] * H.r[1], .003)},
                        prior=(.03, .35), follow_from=5, q0=im._q0, max_nfev=60)
        A = [h['arm'][pu['a']], h['arm'][0]]
        G['push'] = dict(palm=Gp['palm'], q=Gp['q'], pen=Gp['pen'], reach=[arm_reach(im, mul(T7(pu['path'][i]), Gp['palm']), A, 200) for i in (0, -1)])
    return G


def rollout(im, sk, h, n=MAX_STEPS, full=False):
    S = Success(); o = []; z0 = h['obj'][0][2]
    st = dict(im.state(), wood_f=0., ft=0.)
    for i in range(n):
        c, ph = sk.act(st); im.step(c); st = im.state(); f, ft = im.forces(); wf = wood_force(im)
        st.update(wood_f=wf, ft=float(ft.sum())); ok = S(wf, st['trig'], st['ft'])
        o.append(dict(ph=ph, obj=st['obj'], wood=st['wood'], palm=st['palm'], trig=st['trig'], wf=wf, f=f, ft=float(ft.sum()), arm=st['arm']))
        if ok or np.linalg.norm(st['obj'][:3] - h['obj'][0][:3]) > .8:
            break
    return S, o


def cost(S, o, sk, h):
    th = sk.th; nm = lambda k, s: np.linalg.norm(np.array(k) / s)  # noqa: E731
    ph = o[-1]['ph']; z0 = h['obj'][0][2]; W0 = h['others']['wood'][0]
    lifted = max([x['obj'][2] for x in o if x['ph'] in ('lift', 'carry')] or [z0]) - z0
    pr = [x for x in o if x['ph'] in ('arm', 'press')]
    e = pr[0] if pr else o[-1]; G = mul(inv(T7(e['wood'])), T7(e['obj'])); g = sk.P['goal']
    gmm, gdeg = 1e3 * np.linalg.norm(G[0] - g[0]), np.degrees((G[1] * g[1].inv()).magnitude())
    ca = [x for x in o if x['ph'] in ('carry', 'touch', 'arm', 'press')]
    sl = 0.
    if ca:
        r = lambda x: mul(inv(T7(x['obj'])), T7w(x['palm']))  # noqa: E731
        A = r(ca[0])
        sl = max(1e3 * np.linalg.norm(r(x)[0] - A[0]) + .5 * np.degrees((r(x)[1] * A[1].inv()).magnitude()) for x in ca)
    early = max([x['trig'] for x in o if x['ph'] in ('approach', 'reach', 'close', 'lift', 'carry', 'touch')] or [0])
    wood = 1e3 * np.linalg.norm(o[-1]['wood'][:3] - W0[:3])
    al = np.array([x['arm'] for x in o[-30:]]); im = sk.H.im
    mg = float(np.degrees(np.min(np.minimum(al - im.LO, im.HI - al))))
    c = dict(fail=0 if S.ok else 8 - 6 * min(1, S.best / .5) + dict(approach=8, reach=8, close=8, lift=6, carry=4, touch=3, arm=2, press=0).get(ph, 10),
             lift=4 * (lifted < .02), slip=min(sl / 12, 6), goal=min(gmm / 25 + gdeg / 15, 10), early=4 * min(1, max(0, early - .15) / .1),
             wood=max(0, wood - 20) / 20, margin=max(0, 3 - mg) / 6, steps=len(o) / 150,
             human=.3 * nm(th['off'], .01) + .3 * nm(th['rot'], .15) + .2 * nm(th['via'], .01) + .2 * nm(th['aim'], .08) + .2 * nm(th['poff'], .005))
    return sum(c.values()), c, dict(ok=S.ok, best=S.best, steps=len(o), ph=ph, goal_mm=gmm, goal_deg=gdeg, slip=sl, wood=wood, lifted=lifted)


def job(a):
    hand, m, th, did, G = a
    try:
        h = _H[did]; P = _P[did]; im, H, st0 = context(hand, h, m); sk = Skill(H, P, G, th, st0); S, o = rollout(im, sk, h)
        c = cost(S, o, sk, h)
        return c[0], dict(c[1], **{'_' + k: v for k, v in c[2].items()})
    except (np.linalg.LinAlgError, ValueError) as e:
        return 99., dict(err=repr(e)[:200])


_H, _P = {}, {}
OK = lambda d: bool(d.get('_ok', False))  # noqa: E731


def tune(po, hand, did, G, seed=0, budget=(10, 112)):
    it, n = budget
    r = cem(lambda L: po.map(job, [(hand, m, th_of(x), did, G) for m, x in L], chunksize=1), SPACE, it, n, len(HYPS), OK, seed=seed)
    th = {k: np.asarray(v, float).tolist() for k, v in th_of(r['x']).items()}
    return dict(th=th, J=round(r['J'], 2), good=r['good'], evals=r['evals'], steps=[int(x.get('_steps', 0)) for x in r['info']],
                info=[{k: (float(v) if isinstance(v, (float, np.floating, bool, np.bool_, int)) else v) for k, v in x.items()} for x in r['info']])


def ik_job(a):
    hand, did, prior = a; warnings.filterwarnings('ignore'); return ik_of(hand, _H[did], _P[did], prior)


def prep(did):
    warnings.filterwarnings('ignore'); h = load(did); P = extract(h); return did, h, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['tune', 'serve', 'params', 'extract'])
    ap.add_argument('--hand', default='sharpa'); ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--eps', default=''); ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--round', type=int, default=0, help='0: first try; 1: other seed; 2: wider search')
    ap.add_argument('--iters', type=int, default=10); ap.add_argument('--pop', type=int, default=112)
    a = ap.parse_args(); warnings.filterwarnings('ignore'); a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == 'serve':
        return serve(a)
    if a.round >= 2:
        widen()
    ids = [int(x) for x in a.eps.split(',') if x]
    ctx = mp.get_context('fork')
    with ctx.Pool(min(a.jobs, len(ids))) as po:
        for did, h, P in po.imap(prep, ids):
            _H[did], _P[did] = h, P
            if a.mode == 'extract':        # demo parameters only (hand-free), for the PhysX takeover after another grasp
                (a.out / 'P').mkdir(exist_ok=True); pickle.dump(P, open(a.out / 'P' / f'{did}.pkl', 'wb')); print('EXTRACT', did, flush=True)
    if a.mode == 'extract':
        print('EXTRACT DONE', flush=True); return
    todo = [d for d in ids if not (a.out / f'{d}_r{a.round}.json').exists()]
    with ctx.Pool(min(a.jobs, max(1, len(todo)))) as po:
        GG = dict(zip(todo, po.map(ik_job, [(a.hand, d, (.05, .5) if a.round >= 2 else (.03, .35)) for d in todo], chunksize=1)))
    for did in todo:
        f = a.out / f'{did}_r{a.round}.json'
        try:
            t = time.time(); h, P = _H[did], _P[did]; G = GG[did]
            Gs = dict(palm=G['palm'], q=G['q'], C=G['C'], hold=G['hold'], gap=G['gap'], tan=G['tan'], pen=G['pen'], reach=G['reach'], rot_bound=G['rot_bound'],
                      yaw_ok=G['yaw_ok'], push=G.get('push'))
            pickle.dump(dict(P=P, G=Gs), open(a.out / f'{did}_r{a.round}.pkl', 'wb'))
            line = f"{did} regrip {int(P['regrip'])} t {list(P['t'].values())} hold {[f + 1 for f in G['hold']]} IK gap {({k: round(v, 1) for k, v in G['gap'].items()})} pen {G['pen']:.1f} arm reach mm/deg/margin {np.round(G['reach'], 1).tolist()} rot bound {G['rot_bound']} yaw ok {G['yaw_ok']} push {None if not G.get('push') else dict(frames=(P['push']['a'], P['push']['b']), reach=np.round(G['push']['reach'], 1).tolist(), pen=round(G['push']['pen'], 1))}"
            if a.mode == 'params':
                print('PARAMS', line, flush=True); continue
            with ctx.Pool(a.jobs) as po:
                r = tune(po, a.hand, did, Gs, seed=a.round, budget=(a.iters, a.pop))
            r.update(id=did, hand=a.hand, round=a.round, wall_s=round(time.time() - t))
            f.with_suffix('.tmp').write_text(json.dumps(r, default=float)); f.with_suffix('.tmp').rename(f)
            print('TUNED', line, '| J', r['J'], 'ok hyps', sum(r['good']), '/', len(r['good']), 'steps', r['steps'],
                  'goal mm', [round(x.get('_goal_mm', 0)) for x in r['info']], f"{time.time() - t:.0f}s", flush=True)
        except Exception:
            import traceback
            print('ERR', did, traceback.format_exc()[-900:], flush=True)
    print('TUNE DONE', a.hand, flush=True)


class CloseHold:
    """close the hand on the drill where it lies in the hand now, fingers placed by t47_wrap.Wrap.hold (author's bend, side by side, thumb beside them, off the
    trigger), palm still; then the usual takeover. Replaces the blind squeeze, which pulled Sharpa's handle to 36 mm from the knuckles (author 65), pressed
    the trigger with the middle finger and laid the thumb across the fingers"""

    def __init__(s, H, P, th, st):
        from cross_dex.handson.scripted.t47_wrap import Wrap
        global _WRAP
        if _WRAP is None:
            _WRAP = Wrap(H.im.hand)
        s.H, s.P, s.th, s.k = H, P, dict(th), 0; Pm = s.Pm = T7w(st['palm']); s.h0 = np.asarray(st.get('hand_cmd', st['hand']), float).copy(); s.n = int(th.get('close_n', 22))
        s.c, s.info = s.solve(st)

    def solve(s, st):
        rel = mul(inv(T7(st['obj'])), T7w(st['palm'])); t = Skill.__new__(Skill); t.H, t.P, t.th = s.H, s.P, dict(TH0, **s.th); t.tp, t.tn = trig_point(s.P); m = np.asarray(st['hand'], float); t.qg = m.copy()
        ix = t.index_q(m.copy(), rel, -(.004 + t.th['press']))[4:8]
        _x, c, info = _WRAP.hold(inv(rel), m, ix, t.tp, s.th.get('hold_press', .007), s.th.get('thumb_hold_press'), bool(s.th.get('hold_keep', 0))); c[4:8] = s.h0[4:8]
        return c, info

    def act(s, st):
        s.k += 1; q = s.h0 + (s.c - s.h0) * ease(min(1., s.k / s.n))
        return row(s.Pm, q), 'close_hold'


def serve(a):
    """JSON lines: {op: start, did, round, st} / {op: act, st} -> {cmd, stage}. st: obj, wood (pose7), palm (pose6), hand, trig, wood_f, ft"""
    out = sys.stdout; sys.stdout = sys.stderr; im0, H = sim_of(a.hand); sk = None
    fix = lambda d: {k: (float(v) if k in ('trig', 'wood_f', 'ft', 'table_z') else np.asarray(v, float)) for k, v in d.items()}  # noqa: E731
    for line in sys.stdin:
        r = json.loads(line)
        try:
            st = fix(r['st'])
            if r['op'] == 'takeover':     # another controller grasped and lifted: carry / touch / press from the same-layout demo
                P = pickle.load(open(a.out / 'P' / f"{r['did']}.pkl", 'rb'))
                if (r.get('th') or {}).get('hold_place'):
                    sk = CloseHold(H, P, dict(r['th']), st); out.write(json.dumps(dict(ok=True, aim=dict(thumb=sk.info))) + '\n'); out.flush(); continue
                sk = Skill.takeover(H, P, dict(r.get('th') or {}), st, np.asarray(r['hold'], float), reach=lambda Tg, Q: arm_reach(im0, Tg, Q, 150),
                                    solve=lambda Tg, Q: arm_solve(im0, Tg, [q for q in Q if q is not None], 200), fk=lambda q: arm_fk(im0, q))
                o = dict(ok=True, aim=dict(getattr(sk, 'aim_info', None) or {}, thumb=getattr(sk, 'thumb_info', None), little=getattr(sk, 'little_info', None)))
            elif r['op'] == 'grasp':      # another controller turned the drill: the author's final grasp (contact IK) on the live drill, then carry
                d = pickle.load(open(a.out / 'G' / a.hand / f"{r['did']}_r0.pkl", 'rb')); P = pickle.load(open(a.out / 'P' / f"{r['did']}.pkl", 'rb'))
                th = dict(r.get('th') or {}); sk = Skill(H, P, dict(d['G'], push=None), th, st); sk.ag = (P, th)
                if st.get('arm') is not None and not th.get('no_arm_plan'):
                    sk.arm_plan(st, lambda Tg, Q: arm_solve(im0, Tg, [q for q in Q if q is not None], 200), lambda q: arm_fk(im0, q))
                o = dict(ok=True, info=dict(hold=[f + 1 for f in d['G']['hold']], reach=np.round(d['G']['reach'], 1).tolist(), plan=getattr(sk, 'plan_info', None)))
            elif r['op'] == 'start':
                f = a.out / f"{r['did']}_r{r['round']}"; d = pickle.load(open(f'{f}.pkl', 'rb'))
                sk = Skill(H, d['P'], d['G'], json.loads(Path(f'{f}.json').read_text())['th'], st); o = dict(ok=True)
            else:
                note = None
                if isinstance(sk, CloseHold) and sk.k >= sk.n + int(sk.th.get('close_wait', 6)):
                    P, th, hold = sk.P, {k: v for k, v in sk.th.items() if k not in ('hold_place', 'thumb_beside', 'little')}, sk.c; st = dict(st, hand_cmd=sk.c.copy())
                    if th.get('hold_again', 0):
                        hold, i2 = sk.solve(st); note = 'again ' + json.dumps(i2, default=str)[:400]
                    sk = Skill.takeover(H, P, th, st, hold, reach=lambda Tg, Q: arm_reach(im0, Tg, Q, 150), solve=lambda Tg, Q: arm_solve(im0, Tg, [q for q in Q if q is not None], 200), fk=lambda q: arm_fk(im0, q))
                    sk.thumb_new = True; sk.note = note or ('aim ' + json.dumps(getattr(sk, 'aim_info', None), default=str)[:300])
                c, n = sk.act(st)
                if getattr(sk, 'ag', None) and n == 'lift':      # author grasp closed: carry etc. as after a takeover (joint-space carry)
                    P, th = sk.ag; st = dict(st, hand_cmd=np.asarray(c, float)[6:26])
                    sk = Skill.takeover(H, P, th, st, sk.qs.copy(), reach=lambda Tg, Q: arm_reach(im0, Tg, Q, 150),
                                        solve=lambda Tg, Q: arm_solve(im0, Tg, [q for q in Q if q is not None], 200), fk=lambda q: arm_fk(im0, q))
                    c, n = sk.act(st)
                o = dict(cmd=c.tolist(), stage=n)
                if getattr(sk, 'note', None):
                    o['note'] = sk.note; sk.note = None
        except Exception:
            import traceback
            o = dict(error=traceback.format_exc()[-1500:])
        out.write(json.dumps(o) + '\n'); out.flush()


if __name__ == '__main__':
    main()
