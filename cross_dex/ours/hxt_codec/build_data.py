"""Hand x task codec, stage 1 (state-based), DexJoCo-X single-arm tasks: build per-frame features (2026-12-01).
Run from the DexJoCo-X root with envs/dexjoco/main python:
    python build_data.py --data-root <training_v1> --aff-raw <affordance_raw> --aff-labels <affordance_labels> --out <dir> [--workers 21]

Per episode (task x hand x scene, 3 x 7 x 50), per frame t (20 Hz):
  obj  (E_T input)  task bodies' world poses (pos + 6D rot, padded to 4 bodies, mask), current stage's affordance point (world),
                    stage one-hot (2), phase (grasp 0 / function 1)
  hand (E_H input)  hand joint positions (padded 24, mask), TCP pose in the affordance frame (pos, 6D rot), TCP velocity in that
                    frame, fingertips in the TCP frame (padded 6, mask), fingertip -> affordance point distances
  act  (decoder out) native action: 6 arm deltas + actuator targets (padded 22, mask)
  stage, phase, prog progress in [0,1] within the (stage, phase) segment -> chunk pairing across hands / tasks
Affordance frame of a stage = the stage object's body frame moved to the score-weighted centre of the contact map pooled over
the OTHER six hands (map key contact|k|<obj>|loo[h]) -> no information from hand h itself, also usable for its unseen cells.
Hand descriptor e (per hand, from the model, not from demos): fingertips in the TCP frame at the hand joints' lower and upper
limits, fingertip mask, actuator count.
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as Rot

TASKS = ['hammer_nail', 'pick_bucket', 'single_hand_hanoi']
HANDS = ['allegro', 'inspire', 'leap', 'linkerhand_l20', 'sharpa_wave', 'wuji', 'xhand']
BODIES = {'hammer_nail': ['hammer_body', 'nail'], 'pick_bucket': ['boxed_food_0', 'bucket', 'bucket_link_0'],
          'single_hand_hanoi': ['hanoi_disk_medium', 'hanoi_disk_small', 'hanoi_disk_large', 'hanoi_base']}
STAGE_OBJ = {'hammer_nail': ['hammer_body'], 'pick_bucket': ['boxed_food_0', 'bucket_link_0'], 'single_hand_hanoi': ['hanoi_disk_medium', 'hanoi_disk_small']}
NB, NQ, NA, NTIP = 4, 24, 22, 6


def r6(R):
    """rotation matrices (...,3,3) -> 6D (first two columns)"""
    return np.concatenate([R[..., :, 0], R[..., :, 1]], -1)


def hand_model(task, hand, seed):
    import sys
    sys.path.insert(0, 'evaluation')
    from runtime import Runtime
    rt = Runtime(task, hand, seed, 'arm40_v1', 'native', render=False)
    M = rt.m; sid = rt.e._tcp_sites['right']; hb = int(M.site_bodyid[sid])
    hand_b = [b for b in range(M.nbody) if any(p == hb for p in _anc(M, b))]
    kids = {int(M.body_parentid[b]) for b in hand_b if b != hb}
    leaves = sorted([b for b in hand_b if b not in kids], key=lambda b: (0 if 'thumb' in M.body(b).name.lower() else 1, M.body(b).name))[:NTIP]
    qidx = np.asarray(rt.e._full_hand_qpos['right'])
    jids = [j for j in range(M.njnt) if M.jnt_qposadr[j] in set(qidx.tolist())]
    nact = len(rt.e._native_ctrl_ids['right'])
    return rt, M, sid, leaves, qidx, jids, nact


def _anc(M, b):
    out = []
    while b > 0:
        out.append(b); b = int(M.body_parentid[b])
    return out


def fk_tips(M, d, sid, leaves, qidx, Q):
    """hand joint positions (T, n) -> fingertips in the TCP frame (T, len(leaves), 3)"""
    out = np.zeros((len(Q), len(leaves), 3))
    for i, q in enumerate(Q):
        d.qpos[qidx] = q; mujoco.mj_kinematics(M, d)
        R = d.site_xmat[sid].reshape(3, 3); p = d.site_xpos[sid]
        out[i] = (d.xpos[leaves] - p) @ R
    return out


def aff_point(maps, task, k, obj, hand):
    """score-weighted centre (body frame) of the stage-k contact map pooled over the other six hands"""
    P = maps[f'{obj}|points']; s = maps[f'contact|{k}|{obj}|loo'][HANDS.index(hand)]
    w = np.where(s > 0.3 * s.max(), s, 0) if s.max() > 0 else np.ones(len(P))
    return (P * w[:, None]).sum(0) / w.sum()


def build_cell(job):
    task, hand, a = job
    D = Path(a.data_root); raw = Path(a.aff_raw) / task / hand
    man = sorted([r for r in json.load(open(D / 'bundle/manifests' / f'{task}.json')) if r['hand'] == hand and r['split'] == 'train'],
                 key=lambda r: r['scene_id'])
    maps = np.load(Path(a.aff_labels) / f'map_{task}.npz'); frames = np.load(Path(a.aff_labels) / f'frames_{task}__{hand}.npz')
    rt, M, sid, leaves, qidx, jids, nact = hand_model(task, hand, man[0]['seed'])
    d = mujoco.MjData(M)
    # descriptor e: tips at the joints' lower / upper limits (+ mask, actuator count)
    lo = np.array([M.jnt_range[j][0] for j in jids]); hi = np.array([M.jnt_range[j][1] for j in jids])
    tl, th = fk_tips(M, d, sid, leaves, qidx, np.stack([lo, hi]))
    tipm = np.zeros(NTIP); tipm[:len(leaves)] = 1
    e = np.zeros(NTIP * 6 + NTIP + 1); e[:len(leaves) * 3] = tl.ravel(); e[NTIP * 3:NTIP * 3 + len(leaves) * 3] = th.ravel()
    e[NTIP * 6:NTIP * 7] = tipm; e[-1] = nact / NA
    aff_local = {k: aff_point(maps, task, k, o, hand) for k, o in enumerate(STAGE_OBJ[task])}
    eps = []
    for r in man:
        z = np.load(D / 'bundle' / r['tensor']); A = z['action'][:, 0]; S = z['state'][:, 0]; am = z['action_mask'][0, 0]
        ar = np.load(raw / f"{r['scene_id']}.npz"); lab = frames[r['scene_id']]
        T = min(len(A), int(ar['replayed']), len(lab))
        names = [M.body(int(b)).name for b in ar['body_ids']]
        pose = ar['pose'][:T]                                          # (T, nbody, 7) xyz + quat wxyz (body frame)
        stage, phase = lab[:T, 0].astype(int), lab[:T, 1].astype(int)
        # objects
        ob = np.zeros((T, NB, 9)); om = np.zeros(NB)
        for i, n in enumerate(BODIES[task]):
            p = pose[:, names.index(n)]; ob[:, i, :3] = p[:, :3]; ob[:, i, 3:] = r6(Rot.from_quat(p[:, 3:], scalar_first=True).as_matrix()); om[i] = 1
        # affordance frame per frame (its stage's object)
        AP = np.zeros((T, 3)); AR = np.zeros((T, 3, 3))
        for k, o in enumerate(STAGE_OBJ[task]):
            m = stage == k; p = pose[m, names.index(o)]; Rk = Rot.from_quat(p[:, 3:], scalar_first=True).as_matrix()
            AR[m] = Rk; AP[m] = p[:, :3] + Rk @ aff_local[k]
        obj = np.concatenate([ob.reshape(T, -1), np.tile(om, (T, 1)), AP, np.eye(2)[np.minimum(stage, 1)], phase[:, None]], 1)
        # hand
        q = S[:T, 7:7 + len(qidx)]
        tcp = S[:T, :3]; Rt = Rot.from_quat(S[:T, 3:7], scalar_first=True).as_matrix()
        rel_p = np.einsum('tji,tj->ti', AR, tcp - AP)                  # TCP position in the affordance frame
        rel_R = np.einsum('tji,tjk->tik', AR, Rt)
        vel = np.gradient(rel_p, axis=0) * 20
        tips = fk_tips(M, d, sid, leaves, qidx, q)                    # TCP frame
        tips_w = tcp[:, None] + np.einsum('tij,tkj->tki', Rt, tips)
        tdist = np.linalg.norm(tips_w - AP[:, None], axis=2)
        qp = np.zeros((T, NQ)); qp[:, :q.shape[1]] = q; qm = np.zeros(NQ); qm[:q.shape[1]] = 1
        tp = np.zeros((T, NTIP, 3)); tp[:, :len(leaves)] = tips; td = np.zeros((T, NTIP)); td[:, :len(leaves)] = tdist
        handf = np.concatenate([qp, np.tile(qm, (T, 1)), rel_p, r6(rel_R), vel, tp.reshape(T, -1), td, np.tile(tipm, (T, 1))], 1)
        act = np.zeros((T, 6 + NA)); act[:, :am.sum()] = A[:T][:, am]; actm = np.zeros(6 + NA); actm[:am.sum()] = 1
        # progress within each (stage, phase) segment
        seg = stage * 2 + phase; prog = np.zeros(T)
        for s in np.unique(seg):
            idx = np.nonzero(seg == s)[0]; prog[idx] = (idx - idx[0]) / max(len(idx) - 1, 1)
        eps.append(dict(scene=r['scene_id'], obj=obj.astype(np.float32), hand=handf.astype(np.float32), act=act.astype(np.float32),
                        actm=actm.astype(np.float32), stage=stage.astype(np.int8), phase=phase.astype(np.int8), prog=prog.astype(np.float32),
                        drift=float(ar['drift'])))
    rt.close()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'{task}__{hand}.npz', e=e.astype(np.float32), scenes=np.array([x['scene'] for x in eps]),
                        lengths=np.array([len(x['act']) for x in eps]), actm=eps[0]['actm'], drift=np.array([x['drift'] for x in eps]),
                        **{k: np.concatenate([x[k] for x in eps]) for k in ('obj', 'hand', 'act', 'stage', 'phase', 'prog')})
    info = dict(task=task, hand=hand, episodes=len(eps), frames=int(sum(len(x['act']) for x in eps)), leaves=[M.body(b).name for b in leaves],
                nq=len(qidx), nact=nact, act_dims=int(eps[0]['actm'].sum()), max_drift=float(max(x['drift'] for x in eps)),
                aff_local={k: np.round(v, 4).tolist() for k, v in aff_local.items()})
    print(json.dumps(info), flush=True)
    return info


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('--data-root', '--aff-raw', '--aff-labels', '--out'):
        p.add_argument(k, required=True)
    p.add_argument('--workers', type=int, default=21)
    a = p.parse_args()
    with Pool(a.workers) as P:
        infos = P.map(build_cell, [(t, h, a) for t in TASKS for h in HANDS], chunksize=1)
    dims = dict(obj=NB * 9 + NB + 3 + 3, hand=NQ * 2 + 3 + 6 + 3 + NTIP * 3 + NTIP * 2, act=6 + NA, e=NTIP * 7 + 1)
    (Path(a.out) / 'meta.json').write_text(json.dumps(dict(cells=infos, dims=dims, tasks=TASKS, hands=HANDS, hz=20), indent=1))
