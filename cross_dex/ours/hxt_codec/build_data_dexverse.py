"""Hand x task codec, stage 1 (state-based), DexVerse teleop single-hand tasks: per-frame features (2026-12-02).
Same layout as build_data.py (DexJoCo-X) so train_codec.py runs unchanged (TASKS / HANDS / HOLD come from meta.json):
  4 tasks x 6 hands x 50 teleop demos, recorded at 60 Hz, subsampled x3 -> 20 Hz.
  obj  (E_T)  object root pose (pos + 6D rot), affordance points (world) of affordance_labels/<Task>_<hand>.npz:
              contact_pt_loo (grasp region pooled WITHOUT this hand), tool_pt, target_pt; stage one-hot (2, always stage 0); phase
  hand (E_H)  finger joint positions (padded 24, mask), arm-mounting-face wrist pose in the affordance frame (pos, 6D rot), its
              velocity, 5 fingertips in the mounting-face frame (padded 6, mask), tip -> contact_pt_loo distances
  act         --act command (default, 2026-12-02 v2): the RECORDED command. At 20 Hz frame s (env step s, 60 Hz) the command of env
              step k = s + 2 (the last step of the 3-step interval; the replay reaches target i at step 3i + 2): wrist = mounting-face
              TARGET pose (reference FK of the commanded wrist joints q = offset + scale * a, calibration of dexverse_xlvla.wrist, on
              the recorded root pose and finger state) minus the CURRENT mounting-face pose, as world translation delta + rotation
              vector (R_cmd R_cur^T); fingers = the recorded finger targets in Hand.jn order (inspire: the 6 drivers + the mimic
              joints from the bridge coupling q_m = a q_driver + b) (padded 22, mask).
              --act state (v1): state-derived, wrist = mounting-face pose change to the next 20 Hz frame, fingers = next-frame joint
              positions. Rejected 2026-12-02: the recorded wrist targets lead the achieved state by ~10 env steps (PD tracking) and
              finger targets squeeze past the achieved angles; replaying state-derived actions failed (sharpa 0/5, wuji 0/5 vs the
              recorded actions 5/5, 3/5; dexverse_replay_check.sh).
  phase       subtask of the labels (0 = before lift onset, 1 = after); prog = progress inside the phase
  scenes      reset_id of the demo (same reset_id = same initial layout across hands; demos of one hand cover different subsets)
Wrist pose and fingertips: the colleague's hand model (xhand-wrist-offset-f, --xwo) exactly as wrist_pairs/task_f.py:
  mounting face = reference FK palm_body (recorded root pose + joints) o palm_transform o mount_K (verified vs USD FK < 0.001 mm,
  ablation/dexverse-wrist-adaptation README); fingertips = Hand.tips (canonical palm frame, same axes for every hand).
Affordance frame = object root rotation, origin at contact_pt_loo.
Hand descriptor e = fingertips at the finger joints' lower / upper limits (mounting-face frame), tip mask, finger DoF / 22.

  dexlatent python build_data_dexverse.py --xwo <repo> --mount mount_flange.json --inspire inspire_bridge.json --out <dir>
"""
import argparse
import glob
import json
import os
import pickle
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'wrist_pairs'))
WS = os.environ.get('WORKSPACE', '/workspace')
TASKS = ['GraspKettle', 'GraspBleach', 'GraspPan', 'FunctionalHammerStrike']
HANDS = ['shadow', 'inspire', 'sharpa', 'wuji', 'allegro', 'leap']
# held-out cells: one per hand, every task at least once; each hand keeps 3 tasks, each task keeps >= 4 hands
HOLD = [('shadow', 'GraspKettle'), ('inspire', 'GraspBleach'), ('sharpa', 'GraspPan'), ('wuji', 'FunctionalHammerStrike'),
        ('allegro', 'GraspPan'), ('leap', 'GraspKettle')]
NQ, NA, NTIP, SUB, HZ = 24, 22, 6, 3, 20


def r6(R):
    return np.concatenate([R[..., :, 0], R[..., :, 1]], -1)


def models(a):
    import train_f_cmp as T
    C, tf = T.load_pd2(a.xwo)
    from xwo_inspire.coupling import couple
    bridge = json.load(open(a.inspire)); bridge['mimic'] = {k: tuple(v) for k, v in bridge['mimic'].items()}
    names = list(C.HANDS) + ['inspire']; hands = [C.Hand(h, 'cpu') for h in names]; couple(hands[-1].fk, bridge['mimic'])
    K = T.mount_K(a.mount, hands, C, names, bridge)
    return dict(zip(names, hands)), dict(zip(names, K))


def build_cell(job):
    t, h, a = job
    warnings.filterwarnings('ignore')
    sys.path.insert(0, a.xwo)
    from xhand_latent.kinematics import palm_transform
    from xhand_latent.reference_kin import make_T
    Hs, Ks = models(a); H = Hs[h]; K = Ks[h]; fk = H.fk; P = palm_transform(fk.spec) @ K; Kinv = np.linalg.inv(K)
    f = sorted(glob.glob(f'{a.pkl}/*/Dexverse-{t}-v0/Dexverse-{t}-v0_*_floating_{h}_right.pkl')); assert len(f) == 1, (t, h, f)
    d = pickle.load(open(f[0], 'rb')); names = d['action_layout']['robot_joint_names']
    if a.act == 'command':                                     # action term names + the wrist command -> joint map of the pipeline
        sys.path.insert(0, a.dexlatent)
        from dexverse_xlvla import hands as HH
        from dexverse_xlvla.replay import action_names
        from dexverse_xlvla.wrist import load_wrists
        an = action_names(f'Dexverse-{t}-v0', h)
        Wc = load_wrists(f'{a.calib}/wrist_calib_Dexverse-{t}-v0.json', {h: HH.CanonicalHandModel(h)})[h]
        wi_ = [names.index(n) for n in an[:6]]
        mimic = json.load(open(a.inspire))['mimic'] if h == 'inspire' else {}
        src = []                                               # per Hand.jn joint: ('a', action column) | ('m', column, mult, offset)
        for n in H.jn:
            if n in an[6:]:
                src.append(('a', an.index(n), 1.0, 0.0))
            else:
                drv, mu, of = mimic[n]; src.append(('m', an.index(drv), float(mu), float(of)))
    lab = np.load(f'{a.labels}/{t}_{h}.npz')
    fi = [names.index(n) for n in H.jn]; ri = [names.index(n) for n in fk.reference.joint_order]
    tips_q = lambda Q: (H.tips(Q.astype(np.float32)).astype(np.float64) @ Kinv[:3, :3].T + Kinv[:3, 3])   # (n,5,3) mounting-face frame  # noqa: E731
    valid = np.asarray(H.valid, bool); nt = len(valid)
    tl, th = tips_q(np.stack([H.lo, H.hi]))
    tipm = np.zeros(NTIP); tipm[:nt] = valid
    e = np.zeros(NTIP * 7 + 1); e[:nt * 3] = (tl * valid[:, None]).ravel(); e[NTIP * 3:NTIP * 3 + nt * 3] = (th * valid[:, None]).ravel()
    e[NTIP * 6:NTIP * 7] = tipm; e[-1] = len(fi) / NA
    eps = []
    for ei, ep in enumerate(d['episodes']):
        S = ep['states']; st = lambda k1, k2, k3: np.stack([np.asarray(s[k1][k2][k3]).reshape(-1) for s in S]).astype(np.float64)   # noqa: E731
        jp, root, objp = st('articulation', 'robot', 'joint_position'), st('articulation', 'robot', 'root_pose'), st('rigid_object', 'object', 'root_pose')
        m = np.nonzero(lab['episode'] == ei)[0]
        assert len(m) == len(S), (t, h, ei, len(m), len(S))
        sel = np.arange(0, len(S), SUB); T_ = len(sel)
        L = {k: lab[k][m][sel] for k in ('subtask', 'contact_pt_loo', 'tool_pt', 'target_pt')}
        assert np.allclose(lab['obj_pose'][m][sel][:, :3], objp[sel, :3], atol=1e-4)
        # mounting-face pose (world)
        Mw = np.stack([np.asarray(fk.reference.fk(jp[i:i + 1, ri], root_T=make_T(root[i, :3], root[i, 3:]))[fk.spec['palm_body']])[0] for i in sel]) @ P
        Ro = Rot.from_quat(objp[sel, 3:7], scalar_first=True).as_matrix(); AP = L['contact_pt_loo']
        rel_p = np.einsum('tji,tj->ti', Ro, Mw[:, :3, 3] - AP); rel_R = np.einsum('tji,tjk->tik', Ro, Mw[:, :3, :3])
        vel = np.gradient(rel_p, axis=0) * HZ
        q = jp[sel][:, fi]; tips = tips_q(q)                                               # (T,5,3)
        tips_w = Mw[:, None, :3, 3] + np.einsum('tij,tkj->tki', Mw[:, :3, :3], tips)
        tdist = np.linalg.norm(tips_w - AP[:, None], axis=2) * valid
        qp = np.zeros((T_, NQ)); qp[:, :len(fi)] = q; qm = np.zeros(NQ); qm[:len(fi)] = 1
        tp = np.zeros((T_, NTIP, 3)); tp[:, :nt] = tips * valid[:, None]; td = np.zeros((T_, NTIP)); td[:, :nt] = tdist
        hand = np.concatenate([qp, np.tile(qm, (T_, 1)), rel_p, r6(rel_R), vel, tp.reshape(T_, -1), td, np.tile(tipm, (T_, 1))], 1)
        ph = L['subtask'].astype(int)
        obj = np.concatenate([objp[sel, :3], r6(Ro), AP, L['tool_pt'], L['target_pt'], np.tile([1.0, 0.0], (T_, 1)), ph[:, None]], 1)
        act = np.zeros((T_, 6 + NA))
        if a.act == 'command':
            rec = np.asarray(ep['actions'], np.float64); kk = np.minimum(sel + SUB - 1, len(rec) - 1)
            jc = jp[sel].copy(); jc[:, wi_] = np.stack([Wc.joints(rec[k, :6]) for k in kk])
            Mc = np.stack([np.asarray(fk.reference.fk(jc[i:i + 1, ri], root_T=make_T(root[s_, :3], root[s_, 3:]))[fk.spec['palm_body']])[0]
                           for i, s_ in enumerate(sel)]) @ P
            act[:, :3] = Mc[:, :3, 3] - Mw[:, :3, 3]
            act[:, 3:6] = Rot.from_matrix(np.einsum('tij,tkj->tik', Mc[:, :3, :3], Mw[:, :3, :3])).as_rotvec()
            for j, (kind, c, mu, of) in enumerate(src):
                act[:, 6 + j] = mu * rec[kk, c] + of
        else:
            act[:-1, :3] = Mw[1:, :3, 3] - Mw[:-1, :3, 3]
            act[:-1, 3:6] = Rot.from_matrix(np.einsum('tij,tkj->tik', Mw[1:, :3, :3], Mw[:-1, :3, :3])).as_rotvec()
            act[:, 6:6 + len(fi)] = np.r_[q[1:], q[-1:]]
        actm = np.zeros(6 + NA); actm[:6 + len(fi)] = 1
        prog = np.zeros(T_)
        for s in np.unique(ph):
            idx = np.nonzero(ph == s)[0]; prog[idx] = (idx - idx[0]) / max(len(idx) - 1, 1)
        # decoder state available at inference (train_codec --s0 proprio): mounting-face pose in the world frame (the runtime has the
        # recorded root pose + joints -> same FK) as position + 6D rotation, finger joints padded (+ mask); layout as add_proprio.py
        prop = np.concatenate([Mw[:, :3, 3], Mw[:, :3, 0], Mw[:, :3, 1], qp, np.tile(qm, (T_, 1))], 1)
        eps.append(dict(scene=f"reset_{int(ep['reset_id']):03d}", obj=obj, hand=hand, act=act, phase=ph, prog=prog, prop=prop))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cat = lambda k, dt: np.concatenate([x[k] for x in eps]).astype(dt)   # noqa: E731
    np.savez_compressed(out / f'{t}__{h}.npz', e=e.astype(np.float32), scenes=np.array([x['scene'] for x in eps]), lengths=np.array([len(x['act']) for x in eps]),
                        actm=actm.astype(np.float32), drift=np.zeros(len(eps)), obj=cat('obj', np.float32), hand=cat('hand', np.float32), act=cat('act', np.float32),
                        stage=np.zeros(sum(len(x['act']) for x in eps), np.int8), phase=cat('phase', np.int8), prog=cat('prog', np.float32))
    np.savez_compressed(out / f'{t}__{h}.prop.npz', prop=cat('prop', np.float32))
    A = np.concatenate([x['act'] for x in eps])
    info = dict(task=t, hand=h, file=os.path.basename(f[0]), episodes=len(eps), frames=int(len(A)), finger_dof=len(fi), tips_valid=valid.tolist(),
                wrist_step_mm_rms=float(np.sqrt((A[:, :3] ** 2).sum(1).mean()) * 1000), wrist_step_deg_rms=float(np.degrees(np.sqrt((A[:, 3:6] ** 2).sum(1).mean()))),
                aff_to_wrist_mm_median=float(np.median(np.linalg.norm(np.concatenate([x['hand'][:, 48:51] for x in eps]), axis=1)) * 1000),
                phase1_frac=float(np.mean(np.concatenate([x['phase'] for x in eps]))))
    print(json.dumps(info), flush=True)
    return info


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('--xwo', '--mount', '--inspire', '--out'):
        p.add_argument(k, required=True)
    p.add_argument('--pkl', default=f'{WS}/datasets/dexverse/teleop_pkl_bs1')
    p.add_argument('--labels', default=f'{WS}/datasets/dexverse/affordance_labels')
    p.add_argument('--workers', type=int, default=24); p.add_argument('--only', default='')
    p.add_argument('--act', default='command', choices=['command', 'state'])
    p.add_argument('--dexlatent', default=f'{WS}/codes/dexverse/DexLatent')
    p.add_argument('--calib', default=f'{WS}/checkpoints/dexverse/xlvla/hf6/_dl/latent/6hand-vae/wrist')
    a = p.parse_args(); a.xwo = os.path.abspath(a.xwo)
    jobs = [(t, h, a) for t in TASKS for h in HANDS if not a.only or f'{t}/{h}' == a.only]
    with Pool(min(a.workers, len(jobs))) as P:
        infos = P.map(build_cell, jobs, chunksize=1)
    if not a.only:
        dims = dict(obj=3 + 6 + 9 + 3, hand=NQ * 2 + 3 + 6 + 3 + NTIP * 3 + NTIP * 2, act=6 + NA, e=NTIP * 7 + 1)
        (Path(a.out) / 'meta.json').write_text(json.dumps(dict(cells=infos, dims=dims, tasks=TASKS, hands=HANDS, hold=HOLD, hz=HZ,
                                                                 act=('recorded command: world mounting-face target - current, finger targets'
                                                                      if a.act == 'command' else 'state-derived: world mounting-face delta + next finger joints'),
                                                                 act_mode=a.act), indent=1))
