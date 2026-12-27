"""Probe 2: no-camera step speed, drill/trigger/handle geometry, hand command->joint mapping, curl direction,
per-substep target capture. Writes PROBE2.json."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (build_env, reset_episode, object_poses, body_world, metrics, jdump, pose_T,  # noqa
                    prim_bbox_in, SubstepRecorder)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    env, wrapped, contract = build_env(a.hand, out, cameras=False)
    res = dict(hand=a.hand)
    try:
        from handson.eef52 import EEF52Control, live_state
        from handson.sim.isaaclab.ycb05_semantics import YCB05_TRIGGER_BODY_NAME, YCB05_DRILL_NAME, YCB05_WOOD_NAME
        reset_episode(env, wrapped, contract, a.seed, out / 'ep')
        res['contact_views'] = sorted(env._ycb05_contact_views)
        res['finger_ref_points'] = [env._ycb05_finger_reference_point(f) is not None for f in range(1, 6)]
        m = metrics(env)
        res['contacts_valid_t0'] = m['contacts_valid']
        drill, wood = object_poses(env)
        Td = pose_T(drill)
        res['drill'] = drill
        res['trigger_bbox_in_drill'] = prim_bbox_in(env, YCB05_TRIGGER_BODY_NAME, Td)
        res['drill_bbox_in_drill'] = prim_bbox_in(env, YCB05_DRILL_NAME, Td)
        res['wood_bbox_in_wood'] = prim_bbox_in(env, YCB05_WOOD_NAME, pose_T(wood))
        robot = env._robots['right']
        hid = list(env._hand_joint_ids['right'])
        ctl = EEF52Control(env)
        rec = SubstepRecorder(env)
        s0 = np.asarray(live_state(env)[0], dtype=np.float64)
        lim = robot.data.joint_pos_limits.detach().cpu().numpy()[0][hid]

        def run(action, n):
            t = time.monotonic()
            for _ in range(n):
                ctl.step(action)
            return (time.monotonic() - t) / n

        res['step_s_nocam'] = run(s0, 30)
        sub = rec.pop()
        res['substep_rows'] = None if sub is None else {k: list(v.shape) for k, v in sub.items()}
        # command->joint mapping: distinct mid-range values per slot
        h = lim[:, 0] + (0.2 + 0.6 * (np.arange(20) % 5) / 4.0) * (lim[:, 1] - lim[:, 0])
        act = s0.copy(); act[6:26] = h
        run(act, 40)
        q = robot.data.joint_pos.detach().cpu().numpy()[0][hid]
        res['map_cmd'] = h; res['map_q'] = q
        # curl test: flex joints of fingers 2-5 at 70% of upper range, thumb neutral
        Tp = pose_T(body_world(env, 'right', 'right_palm_link'))

        def bodies():
            Tp = pose_T(body_world(env, 'right', 'right_palm_link'))
            return {n: (np.linalg.inv(Tp) @ pose_T(body_world(env, 'right', n)))[:3, 3]
                    for n in robot.body_names if n.startswith('right_finger')}
        act = s0.copy(); act[6:26] = 0.0
        run(act, 30)
        res['open_bodies'] = bodies()
        curl = np.zeros(20)
        for f in range(1, 5):
            for j in (0, 2, 3):
                curl[4 * f + j] = 0.7 * lim[4 * f + j, 1]
        act[6:26] = curl
        run(act, 40)
        res['curl_bodies'] = bodies()
        res['curl_cmd'] = curl
        res['limits'] = lim
        res['joint_names'] = [list(robot.joint_names)[i] for i in hid]
        res['palm_world'] = body_world(env, 'right', 'right_palm_link')
        rec.close()
        jdump(out / 'PROBE2.json', res)
        print('PROBE2 DONE', a.hand, res['step_s_nocam'], res['substep_rows'], flush=True)
    finally:
        wrapped.close()


if __name__ == '__main__':
    main()
