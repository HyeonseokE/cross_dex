"""DexVerse: hxt codec action -> the simulator's native action, and its checks (2026-12-02, before any policy training on it).

The DexVerse codec action (build_data_dexverse.py) is state-derived at 20 Hz:
  wrist   = change of the arm-mounting-face pose to the next 20 Hz frame in the WORLD frame (translation 3, rotation vector 3),
            mounting face = colleague reference FK palm o palm_transform o mount_K (axes: colleague canonical palm)
  fingers = finger joint positions at the next 20 Hz frame, colleague hand-model joint order (Hand.jn = simulator joint names)
Conversion = the pipeline of our latent policies (dexverse_xlvla.wrist with XLVLA_WRIST_MOUNT = mount_flange.json, used by the
pi0.5 latent servers): the wrist target is the pipeline's mounting-face frame X (our canonical axes, same mounting-face point) moved
by the codec's world delta from the CURRENT state, X(t+1) = (p_X(t) + dp, R_d R_X(t)) (a world-frame delta does not depend on the
axes), then the pipeline's damped Gauss-Newton IK (warm start = current wrist joints) -> wrist action terms; fingers = the codec's
joint values written into the env's finger action terms by name (absolute joint-position targets, as dexverse_xlvla.replay does).
20 Hz -> 60 Hz: the target of 20 Hz step i is reached linearly over env steps 3i .. 3i+2 (interpolated in action space).

Checks (one cell, chosen episodes), printed and saved to <out>/check.json:
  codec      our recomputed codec action == hxt_codec_v1 npz (same code path as the dataset)
  frame      codec world delta vs the pipeline frame X's own delta between the same states (mm / deg; 0 if the origins coincide)
  vs_record  converted 60 Hz actions vs the recorded actions: wrist as mounting-face pose (mm / deg), fingers (rad)
  nonzero    converted actions are not zero / constant
Writes <out>/actions.npz (+ policy/server.json, replay.json) for dexverse_xlvla.server's open-loop replay (run_eval.py), mode
  ours (converted) or raw (recorded actions, reference).

  dexlatent python dexverse_action.py --task Dexverse-GraspKettle-v0 --hand allegro --episodes 0 --mode ours --out <dir> \
      --xwo <xhand-wrist-offset-f repo> --codec <datasets/dexverse/hxt_codec_v1> [--calib <wrist_calib_<task>.json>]
"""
import argparse
import glob
import json
import os
import pickle
import sys
import warnings

import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.environ.get('WORKSPACE', '/workspace')
sys.path.insert(0, os.path.join(HERE, '..', 'wrist_pairs'))
SUB = 3


def main():
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True); ap.add_argument('--hand', required=True); ap.add_argument('--episodes', default='0')
    ap.add_argument('--mode', choices=['ours', 'raw', 'ours_wrist', 'ours_finger'], default='ours'); ap.add_argument('--out', required=True)
    ap.add_argument('--xwo', required=True); ap.add_argument('--codec', default=f'{WS}/datasets/dexverse/hxt_codec_v2')
    ap.add_argument('--pkl', default=f'{WS}/datasets/dexverse/teleop_pkl_bs1')
    ap.add_argument('--codec_act', default='command', choices=['state', 'command'], help='command = hxt_codec_v2 (recorded-command action)')
    ap.add_argument('--lead', type=int, default=1, help='target = the codec deltas of the next LEAD 20 Hz steps composed (1 = the codec action as is)')
    ap.add_argument('--calib', default=''); ap.add_argument('--mount', default=os.path.join(HERE, '..', 'wrist_pairs', 'mount_flange.json'))
    ap.add_argument('--inspire', default=os.path.join(HERE, '..', 'wrist_pairs', 'xwo_inspire', 'inspire_bridge.json'))
    a = ap.parse_args(); a.xwo = os.path.abspath(a.xwo); a.out = os.path.abspath(a.out); os.makedirs(f'{a.out}/policy', exist_ok=True)
    eps = [int(x) for x in a.episodes.split(',')]
    T, h, tshort = a.task, a.hand, a.task.replace('Dexverse-', '').replace('-v0', '')
    # colleague hand model -> mounting face (exactly as build_data_dexverse.build_cell)
    sys.path.insert(0, a.xwo)
    import build_data_dexverse as B
    from xhand_latent.kinematics import palm_transform
    from xhand_latent.reference_kin import make_T
    Hs, Ks = B.models(a); Hc = Hs[h]; fk = Hc.fk; P = palm_transform(fk.spec) @ Ks[h]
    # pipeline wrist (our canonical axes, mounting-face origin)
    from dexverse_xlvla import hands as HH
    from dexverse_xlvla.replay import action_names
    from dexverse_xlvla.wrist import load_wrists
    calib = a.calib or f'{WS}/checkpoints/dexverse/xlvla/hf6/_dl/latent/6hand-vae/wrist/wrist_calib_{T}.json'
    W = load_wrists(calib, {h: HH.CanonicalHandModel(h)}, mount=a.mount)[h]
    f = sorted(glob.glob(f'{a.pkl}/*/{T}/{T}_*_floating_{h}_right.pkl')); assert len(f) == 1, f
    d = pickle.load(open(f[0], 'rb')); names = list(d['action_layout']['robot_joint_names']); an = action_names(T, h)
    wi = [names.index(n) for n in an[:6]]; fi = [names.index(n) for n in Hc.jn]; ri = [names.index(n) for n in fk.reference.joint_order]
    fcols = {}
    for c, n in enumerate(an[6:], 6):
        if n in Hc.jn:
            fcols[c] = Hc.jn.index(n)
    missing = [n for n in an[6:] if n not in Hc.jn]
    cz = np.load(f'{a.codec}/{tshort}__{h}.npz'); off = np.r_[0, np.cumsum(cz['lengths'])]
    acts, chk = {}, dict(task=T, hand=h, mode=a.mode, lead=a.lead, file=os.path.basename(f[0]), action_names=an, finger_names_missing=missing, episodes={})
    for e in eps:
        ep = d['episodes'][e]; S = ep['states']; rec = np.asarray(ep['actions'], np.float64)
        st = lambda k1, k2, k3: np.stack([np.asarray(s[k1][k2][k3]).reshape(-1) for s in S]).astype(np.float64)   # noqa: E731
        jp, root = st('articulation', 'robot', 'joint_position'), st('articulation', 'robot', 'root_pose')
        sel = np.arange(0, len(S), SUB); n = len(sel)
        Mw = np.stack([np.asarray(fk.reference.fk(jp[i:i + 1, ri], root_T=make_T(root[i, :3], root[i, 3:]))[fk.spec['palm_body']])[0] for i in sel]) @ P
        dp = np.zeros((n, 3)); rv = np.zeros((n, 3))
        dp[:-1] = Mw[1:, :3, 3] - Mw[:-1, :3, 3]
        rv[:-1] = Rot.from_matrix(np.einsum('tij,tkj->tik', Mw[1:, :3, :3], Mw[:-1, :3, :3])).as_rotvec()
        qf = jp[sel][:, fi]; qf_next = np.r_[qf[1:], qf[-1:]]
        codec = np.concatenate([dp, rv, qf_next], 1)
        npz = cz['act'][off[e]:off[e + 1]][:, :6 + len(fi)]
        assert len(npz) == n, (len(npz), n)
        if a.codec_act == 'command':                              # v2 codec (recorded command): use the dataset's action as the policy would output it
            codec = npz.astype(np.float64)
        # pipeline frame X at the same states, and its own deltas
        qw = jp[sel][:, wi]; X = np.stack([W.pose(q) for q in qw])
        dpX = X[1:, :3, 3] - X[:-1, :3, 3]; rvX = Rot.from_matrix(np.einsum('tij,tkj->tik', X[1:, :3, :3], X[:-1, :3, :3])).as_rotvec()
        # targets from the current state + codec delta -> IK -> wrist actions (20 Hz)
        tgt = np.zeros((n, 9)); Ld = a.lead
        for i in range(n):                                  # compose the codec deltas i .. i+LEAD-1 (world frame)
            p, R = X[i, :3, 3].copy(), X[i, :3, :3].copy()
            for j in range(i, min(i + Ld, n)):
                p = p + codec[j, :3]; R = Rot.from_rotvec(codec[j, 3:6]).as_matrix() @ R
            tgt[i, :3] = p; tgt[i, 3:] = np.concatenate([R[:, 0], R[:, 1]])
        qt = np.stack([W.joints_from_vec(tgt[i:i + 1], q_init=qw[i])[0] for i in range(n)])
        a20 = np.zeros((n, len(an))); a20[:, :6] = W.actions(qt)
        for c, j in fcols.items():
            a20[:, c] = codec[np.minimum(np.arange(n) + Ld - 1, n - 1), 6 + j]
        # 60 Hz: env step k in [3i, 3i+3) goes linearly from the previous target to target i
        L = len(rec); a60 = np.zeros((L, len(an)))
        prev = np.r_[a20[:1], a20[:-1]]
        for k in range(L):
            i = min(k // SUB, n - 1); w = (k % SUB + 1) / SUB
            a60[k] = (1 - w) * prev[i] + w * a20[i]
        # checks
        Xr = np.stack([W.pose(W.joints(x)) for x in rec[:, :6]]); Xo = np.stack([W.pose(W.joints(x)) for x in a60[:, :6]])
        cols = sorted(fcols)
        chk['episodes'][e] = dict(
            steps_60hz=L, steps_20hz=n,
            codec_vs_npz_maxabs=float(np.abs(codec - npz).max()),
            frame_delta_trans_mm=float(np.linalg.norm(dpX - codec[:-1, :3], axis=1).mean() * 1000),
            frame_delta_rot_deg=float(np.degrees(np.linalg.norm(Rot.from_rotvec(rvX).inv().__mul__(Rot.from_rotvec(codec[:-1, 3:6])).as_rotvec(), axis=1).mean())),
            ik_residual_mm=float(np.linalg.norm(np.stack([W.pose(q)[:3, 3] for q in qt]) - tgt[:, :3], axis=1).max() * 1000),
            vs_record_wrist_mm=float(np.linalg.norm(Xo[:, :3, 3] - Xr[:, :3, 3], axis=1).mean() * 1000),
            vs_record_wrist_deg=float(np.degrees(np.linalg.norm(Rot.from_matrix(np.einsum('tji,tjk->tik', Xr[:, :3, :3], Xo[:, :3, :3])).as_rotvec(), axis=1).mean())),
            vs_record_finger_rad_mean=float(np.abs(a60[:, cols] - rec[:, cols]).mean()),
            vs_record_finger_rad_p95=float(np.percentile(np.abs(a60[:, cols] - rec[:, cols]), 95)),
            record_finger_minus_state_rad_mean=float(np.abs(rec[:, cols] - jp[1:len(rec) + 1, [names.index(an[c]) for c in cols]]).mean()),
            action_std=float(a60.std(0).mean()), action_zero_frac=float((np.abs(a60) < 1e-9).mean()))
        Xs = np.stack([W.pose(q) for q in jp[:, wi]])                 # state wrist (pipeline frame), 60 Hz
        lag = {k: float(np.linalg.norm(Xr[:L - k, :3, 3] - Xs[1 + k:L + 1, :3, 3], axis=1).mean() * 1000) for k in (0, 3, 6, 10, 15, 20, 30)}
        chk['episodes'][e]['record_wrist_vs_state_mm_by_lag'] = lag                # recorded wrist target vs the state k steps later
        mix = rec.copy()                                      # attribution: ours_wrist = our wrist + recorded fingers, ours_finger = the reverse
        if a.mode == 'ours_wrist':
            mix[:, :6] = a60[:, :6]
        elif a.mode == 'ours_finger':
            mix[:, cols] = a60[:, cols]
        acts[e] = (a60 if a.mode == 'ours' else rec if a.mode == 'raw' else mix).astype(np.float32)
        print(json.dumps({'episode': e, **chk['episodes'][e]}), flush=True)
    np.savez(f'{a.out}/actions.npz', **{str(k): v for k, v in acts.items()})
    json.dump({'mode': 'replay', 'actions': f'{a.out}/actions.npz', 'episodes': eps}, open(f'{a.out}/policy/server.json', 'w'))
    json.dump({'max_steps': int(max(len(v) for v in acts.values())) + 120, 'demos': f[0], 'episodes': eps}, open(f'{a.out}/replay.json', 'w'))
    json.dump(chk, open(f'{a.out}/check.json', 'w'), indent=1)
    print('missing finger action names:', missing)


if __name__ == '__main__':
    main()
