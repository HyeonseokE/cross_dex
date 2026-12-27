"""Does the author's right-hand grasp motion work with our hand? Follow the author's palm path (world, or relative to the
measured spoon) and the author's Wuji 20-value hand packet (copied, + optional flex squeeze) from frame 0 to lift+30 on the
same layout; report the spoon lift and whether it is still held. Left arm follows the author's left palm path.
Usage: run.sh t45_author_path.py --hand wuji2 --out <dir> --states <dir> --episode e005600 --seed 329030765"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE.parents[3] / 'handson' / 'scripts' / 'physx_wuji1'))
from common import reset_episode  # noqa: E402
from t45_common import build_env  # noqa: E402
from states import read_episode  # noqa: E402
from cross_dex.handson.skills.core import pose_T, T_pose  # noqa: E402

FLEXMASK = np.array([1.0, 0.0, 1.0, 1.0] * 5)


def sample(rng):
    return dict(dx=rng.uniform(-0.03, 0.03), dy=rng.uniform(-0.035, 0.01), dz=rng.uniform(-0.03, 0.03),
                rx=rng.uniform(-15, 15), ry=rng.uniform(-15, 15), rz=rng.uniform(-15, 15),
                b_mcp=rng.uniform(-0.3, 0.6), b_pip=rng.uniform(-0.3, 0.6), b_dip=rng.uniform(-0.3, 0.6),
                t_flex=rng.uniform(-0.3, 0.6), t_abd=rng.uniform(-0.3, 0.3), t_ip=rng.uniform(-0.3, 0.6))


def hand_bias(v):
    b = np.zeros(20)
    for f in range(1, 5):
        b[4 * f + 0] = v['b_mcp']; b[4 * f + 2] = v['b_pip']; b[4 * f + 3] = v['b_dip']
    b[0] = v['t_flex']; b[1] = v['t_abd']; b[2] = v['t_ip']; b[3] = v['t_ip']
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--states', required=True); ap.add_argument('--episode', default='e005600'); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--lead-grid', action='store_true', help='spoon mode; hand packet lead 0/4/8 frames x joint1 squeeze 0/0.3')
    ap.add_argument('--n', type=int, default=0, help='random variants (spoon-relative path) instead of the 4 fixed checks')
    ap.add_argument('--rng', type=int, default=0)
    ap.add_argument('--png-frames', default='', help='comma frames to render (first run only), e.g. 80,97,110')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    _, st = read_episode(a.states, a.episode)
    tcp = st['physx_tcp_state'][:, :, :7]
    q = st['physx_robot_joint_position'][:, :, 7:].reshape(-1, 2, 4, 5).transpose(0, 1, 3, 2).reshape(-1, 2, 20)
    rb = st['physx_task_rigid_body_state']
    lift = int(np.argmax(rb[:, 2, 2] > rb[0, 2, 2] + 0.01)); end = min(lift + 30, len(rb) - 1)
    pf = [int(x) for x in a.png_frames.split(',') if x]
    env, wrapped, contract = build_env(a.hand, a.out, cameras=bool(pf))
    if pf:
        from handson.evaluation.cameras import render_probe
        from handson.evaluation.native import capture
    from handson.eef52 import EEF52Control, live_state
    out = []
    try:
        rng = np.random.default_rng(a.rng)
        runs = [dict(mode=m, sq=sq) for m in (('world',) if pf else ('world', 'spoon')) for sq in ((0.0,) if pf else (0.0, 0.25))] if not a.n else \
            [dict(mode='spoon', sq=0.0, v=sample(rng)) for _ in range(a.n)]
        if a.lead_grid:
            runs = [dict(mode='spoon', sq=0.0, lead=L, sq1=s1) for L in (0, 4, 8) for s1 in (0.0, 0.3)]
        J1 = np.array([1.0, 0.0, 0.0, 0.0] * 5)
        for run in runs:
            lead, sq1 = run.get('lead', 0), run.get('sq1', 0.0)
            mode, sq, v = run['mode'], run['sq'], run.get('v')
            if True:
                reset_episode(env, wrapped, contract, a.seed, a.out / 'ep')
                s0 = np.asarray(live_state(env)[0], dtype=np.float64)
                ctl = EEF52Control(env)
                z0 = float(env._pose('spoon')[2]); zmax = 0.0; fmax = 0.0
                ps = np.asarray(env._pose('spoon'), float)
                dpos = float(np.linalg.norm(ps[:3] - rb[0, 2, :3])); drot = float(np.degrees((R.from_quat(ps[[4, 5, 6, 3]]).inv() * R.from_quat(rb[0, 2, [4, 5, 6, 3]])).magnitude()))
                for i in range(end + 1):
                    Tr = pose_T(tcp[i, 0])
                    if mode == 'spoon':
                        G = np.linalg.inv(pose_T(rb[i, 2, :7])) @ Tr          # author palm in the spoon frame
                        if v is not None:
                            G = G.copy(); G[:3, 3] += [v['dx'], v['dy'], v['dz']]
                            G[:3, :3] = R.from_euler('xyz', [v['rx'], v['ry'], v['rz']], degrees=True).as_matrix() @ G[:3, :3]
                        Tr = pose_T(env._pose('spoon')) @ G
                    act = s0.copy()
                    for off, T_, hq in ((0, Tr, q[min(i + lead, len(q) - 1), 0] + sq1 * J1 * min(1.0, max(0.0, (i - 88) / 6))), (26, pose_T(tcp[i, 1]), q[i, 1])):
                        p = T_pose(T_); act[off:off + 3] = p[:3]; act[off + 3:off + 6] = R.from_quat(p[[4, 5, 6, 3]]).as_rotvec()
                        ramp = min(1.0, max(0.0, (i - (lift - 25)) / 15))
                        act[off + 6:off + 26] = hq + ((sq * FLEXMASK + (hand_bias(v) if v is not None else 0)) * ramp if off == 0 else 0)
                    ctl.step(act)
                    rollmax = max(rollmax if i else 0.0, float(np.degrees((R.from_quat(ps[[4, 5, 6, 3]]).inv() * R.from_quat(np.asarray(env._pose('spoon'), float)[[4, 5, 6, 3]])).magnitude())))
                    zmax = max(zmax, float(env._pose('spoon')[2]) - z0); fmax = max(fmax, float(env._b320_contact_force['right']))
                    if pf and run is runs[0] and i in pf:
                        render_probe(env, dict(task='t45_stir_pot', paper_variant=None), a.out, i, a.seed, f'f{i:03d}', capture)
                        from cross_dex.handson.skills.core import tip_bodies
                        names = list(env._robots['right'].body_names); bs = env._robots['right'].data.body_state_w.detach().cpu().numpy()[0]
                        tips = [float(bs[names.index(b), 2]) - z0 for b in tip_bodies(env)['right']]
                        print('TIPS', i, [round(t, 3) for t in tips], flush=True)
                dz_end = float(env._pose('spoon')[2]) - z0
                r = dict(hand=a.hand, mode=mode, squeeze=sq, v=v, lead=lead, sq1=sq1, spoon_vs_author_cm=round(100 * dpos, 2), spoon_vs_author_deg=round(drot, 1), roll_max_deg=round(rollmax, 0), lift_frame=lift, spoon_rise_max=round(zmax, 3), spoon_rise_end=round(dz_end, 3),
                         author_rise_end=round(float(rb[end, 2, 2] - rb[0, 2, 2]), 3), force_max=round(fmax, 1))
                out.append(r)
                print('APATH', json.dumps(r), flush=True)
        (a.out / 'author_path.json').write_text(json.dumps(out))
        print('T45A PROC DONE', flush=True)
    finally:
        import os
        os._exit(0)


if __name__ == '__main__':
    main()
