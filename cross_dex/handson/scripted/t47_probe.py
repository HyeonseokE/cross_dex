"""Probe t47 in PhysX for one hand: contact views/predicate wiring, hand/drill geometry, step/reset timing,
and t0 layouts for a list of reset seeds (for comparison with the authors' Wuji1 demos)."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_env, reset_episode, object_poses, body_world, prim_world, metrics, jdump, pose_T  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', default='0-19')
    ap.add_argument('--steps', type=int, default=60)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lo, hi = (int(x) for x in a.seeds.split('-'))
    t = time.monotonic()
    env, wrapped, contract = build_env(a.hand, out)
    res = dict(hand=a.hand, live_hand=env.hand_type, construct_s=time.monotonic() - t)
    try:
        from handson.eef52 import EEF52Control, live_state
        from handson.sim.isaaclab.ycb05_semantics import YCB05_TRIGGER_BODY_NAME
        t = time.monotonic()
        reset_episode(env, wrapped, contract, lo, out / 'ep_probe')
        res['reset_s'] = time.monotonic() - t
        res['contact_views'] = sorted(env._ycb05_contact_views)
        res['groups'] = {k: [p.rsplit('/', 1)[-1] for p in v] for k, v in env._ycb05_right_hand_paths_by_finger().items()}
        res['finger_ref_points'] = {f: (None if env._ycb05_finger_reference_point(f) is None else 'ok') for f in range(1, 6)}
        res['warnings'] = [str(w) for w in getattr(env, '_task_state_warnings', [])][-20:]
        m = metrics(env)
        res['metrics_t0'] = {k: v for k, v in m.items() if not isinstance(v, np.ndarray)}
        res['stage'] = dict(env._ycb05_state)
        drill, wood = object_poses(env)
        Td = pose_T(drill)
        res['drill'] = drill; res['wood'] = wood
        trig = prim_world(env, YCB05_TRIGGER_BODY_NAME)
        res['trigger_in_drill'] = (np.linalg.inv(Td) @ trig)[:3, 3] if trig is not None else None
        palm = body_world(env, 'right', 'right_palm_link')
        Tp = pose_T(palm)
        res['palm'] = palm
        res['palm_in_drill'] = np.linalg.inv(Td) @ Tp
        robot = env._robots['right']
        res['body_in_palm'] = {}
        for n in robot.body_names:
            if n.startswith('right_finger') or n.startswith('right_wuji2'):
                b = body_world(env, 'right', n)
                res['body_in_palm'][n] = (np.linalg.inv(Tp) @ pose_T(b))[:3, 3].round(4)
        names = list(robot.joint_names)
        res['hand_joints'] = [names[i] for i in env._hand_joint_ids['right']]
        lim = robot.data.joint_pos_limits.detach().cpu().numpy()[0]
        res['hand_limits'] = [lim[i].round(3).tolist() for i in env._hand_joint_ids['right']]
        ctl = EEF52Control(env)
        s0, _ = live_state(env)
        t = time.monotonic()
        for k in range(a.steps):
            _, _, term, trunc, info = ctl.step(np.asarray(s0, dtype=np.float64))
        res['step_s'] = (time.monotonic() - t) / a.steps
        sub = env._physx_ground_truth_trace.substep_snapshot()
        res['substep_count'] = sub['physx_substep_count'].tolist()
        res['substep_target_shape'] = list(sub['physx_substep_robot_joint_target'].shape)
        res['info_keys'] = sorted(info)
        res['stage_after_hold'] = dict(env._ycb05_state)
        layouts = []
        t = time.monotonic()
        for s in range(lo, hi + 1):
            reset_episode(env, wrapped, contract, s, out / 'ep_probe')
            d, w = object_poses(env)
            layouts.append(dict(seed=s, drill=d, wood=w, delta_h=float(env.delta_h[0])))
        res['reset_avg_s'] = (time.monotonic() - t) / max(1, hi - lo + 1)
        res['layouts'] = layouts
        jdump(out / 'PROBE.json', res)
        print('PROBE DONE', {k: res[k] for k in ('construct_s', 'reset_s', 'step_s', 'reset_avg_s', 'contact_views')}, flush=True)
    finally:
        wrapped.close()


if __name__ == '__main__':
    main()
