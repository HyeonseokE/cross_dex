"""Probe assist actions for the t45 spoon (ASPIRE debug tool): lever press on the bowl (does the handle end rise?) and
palm drag (can the spoon be slid so the handle overhangs the table edge?). Prints table bounds once.
Usage: run.sh t45_assist_probe.py --hand wuji2 --out <dir> --seed 329030765 --author .. --retarget .."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
from common import reset_episode  # noqa: E402
from t45_common import build_env  # noqa: E402
from t45_aspire import DEFAULT, OBJECTS, load_hints, watchdog, HEARTBEAT  # noqa: E402
from cross_dex.handson.skills.core import Runner, Result  # noqa: E402
from cross_dex.handson.skills import manip as S  # noqa: E402
from cross_dex.handson.skills.assist import tip_press, drag_object, tip_push, finger_down_orientation, push_object  # noqa: E402

POINT = np.zeros(20)
POINT[[8, 10, 11, 12, 14, 15, 16, 18, 19]] = [1.4, 1.2, 1.0, 1.4, 1.2, 1.0, 1.4, 1.2, 1.0]   # middle/ring/little curled
POINT[[0, 2]] = [0.4, 0.4]


def table_bounds():
    try:
        import omni.usd
        from pxr import Usd, UsdGeom
        from handson.sim.isaaclab.b320_bimanual_scene import B320_TABLE_PATH
        st = omni.usd.get_context().get_stage()
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        r = cache.ComputeWorldBound(st.GetPrimAtPath(B320_TABLE_PATH)).ComputeAlignedRange()
        return [list(r.GetMin()), list(r.GetMax())]
    except Exception as exc:
        return repr(exc)


def trial(env, wrapped, contract, seed, p, v, ep_dir, max_steps=1200):
    from handson.eef52 import EEF52Control, live_state
    reset_episode(env, wrapped, contract, seed, ep_dir)
    s0 = np.asarray(live_state(env)[0], dtype=np.float64)
    runner = Runner(env, OBJECTS, p)
    out = {}

    def right():
        arm = runner.arms[v.get('arm', 'right')]
        obs = yield S.cmd(arm.cmd, POINT * 0.5)
        Sp = obs.objects['spoon']
        G = np.asarray(p['G'])
        if v['kind'] == 'press':
            R_palm = (Sp @ G)[:3, :3] if v.get('arm', 'right') == 'right' else \
                finger_down_orientation(obs, 'left', v.get('finger', 1), obs.palm['left'][:3, :3], v.get('tilt', 70.0))
            r = yield from tip_press(arm, 'spoon', v['point'], v.get('finger', 1), POINT, R_palm, depth=v['depth'],
                                     watch_local=(0.0, 0.008, 0.095))
        elif v['kind'] == 'edge':
            for _ in range(15):
                obs = yield S.cmd(arm.cmd, POINT)
            R_palm = finger_down_orientation(obs, 'right', 1, (Sp @ G)[:3, :3], v.get('tilt', 55.0))
            tz = obs.objects['spoon'][2, 3]
            head = lambda o: np.degrees(np.arctan2(o.objects['spoon'][1, 2], o.objects['spoon'][0, 2]))
            out['head0'] = head(obs)
            r = yield from push_object(arm, 'spoon', [0.0, 0.0, 0.085], 1, POINT, R_palm, lambda o: [-1.0, 0.0, 0.0], 0.4, 0.01,
                                       tz, tip_h=v.get('tip_h', 0.02), stop_fn=lambda o: abs(((head(o) - 180 + 180) % 360) - 180) < 12)
            obs = yield S.cmd(arm.cmd, POINT)
            out['rot'] = dict(ok=r.ok, cause=r.cause, head=head(obs), **{k: r.data[k] for k in ('hover_err', 'down_err', 'travel', 'push_steps')})
            if r.ok:
                up = obs.palm['right'].copy(); up[2, 3] += 0.06
                for _ in range(20):
                    obs = yield S.cmd(up, POINT)
                end_x = lambda o: (o.objects['spoon'] @ np.array([0, 0.008, 0.10, 1.0]))[0]
                kh = v.get('kh', 0.0)

                def pt(o):
                    e = np.radians(((head(o) - 180 + 180) % 360) - 180)
                    return [float(np.clip(kh * e, -0.02, 0.02)), 0.0, -0.11]
                r = yield from push_object(arm, 'spoon', pt, 1, POINT, R_palm, lambda o: o.objects['spoon'][:3, 2], 0.4, 0.0,
                                           tz, tip_h=v.get('tip_h', 0.02), stop_fn=lambda o: end_x(o) < v.get('end_x', -0.63))
                obs = yield S.cmd(arm.cmd, POINT)
                out['slide'] = dict(ok=r.ok, cause=r.cause, **{k: r.data[k] for k in ('hover_err', 'down_err', 'travel', 'push_steps')})
                for _ in range(30):
                    obs = yield S.cmd(up, POINT)
            out['handle_end'] = (obs.objects['spoon'] @ np.array([0, 0.008, 0.10, 1.0]))[:3].tolist()
            out['spoon_z'] = float(obs.objects['spoon'][2, 3] - tz); out['head'] = head(obs)
        elif v['kind'] == 'push':
            for _ in range(15):
                obs = yield S.cmd(arm.cmd, POINT)
            R_palm = finger_down_orientation(obs, 'right', v.get('finger', 1), (Sp @ G)[:3, :3], v.get('tilt', 65.0))
            d = np.asarray(v['dir'], float)
            r = yield from tip_push(arm, 'spoon', v['point'], v.get('finger', 1), POINT, R_palm, lambda o: d, v['dist'],
                                    f_target=v.get('f', 2.0))
            obs = yield S.cmd(arm.cmd, POINT)
            out['handle_end'] = (obs.objects['spoon'] @ np.array([0, 0.008, 0.10, 1.0]))[:3].tolist()
            out['bowl_tip'] = (obs.objects['spoon'] @ np.array([0, 0.008, -0.12, 1.0]))[:3].tolist()
        else:
            u = Sp[:3, 2] * v.get('sign', 1.0)
            Gd = G.copy(); Gd[:3, 3] += [0.0, 0.0, v.get('dz', 0.0)]
            r = yield from drag_object(arm, 'spoon', Gd, np.zeros(20), u, v['dist'], press_force=v.get('f', 1.5))
            obs = yield S.cmd(arm.cmd, np.zeros(20))
            out['handle_end'] = (obs.objects['spoon'] @ np.array([0, 0.008, 0.10, 1.0]))[:3].tolist()
            out['bowl_tip'] = (obs.objects['spoon'] @ np.array([0, 0.008, -0.12, 1.0]))[:3].tolist()
        out.update({k: (vv if not isinstance(vv, np.ndarray) else None) for k, vv in r.data.items() if k != 'palm'})
        return r

    def idle(side):
        arm = runner.arms[side]
        while True:
            yield S.cmd(arm.cmd, np.zeros(20))
    obs = runner.obs(0)
    ps = v.get('arm', 'right'); other = 'left' if ps == 'right' else 'right'
    runner.start({ps: right(), other: idle(other)}, obs)
    ctl = EEF52Control(env)
    for k in range(max_steps):
        ctl.step(runner.action(obs, s0))
        HEARTBEAT[0] = time.monotonic()
        obs = runner.obs(k + 1)
        runner.advance(obs)
        if runner.done[ps] is not None:
            break
    rr = runner.done[ps] or Result(False, 'steps')
    return dict(ok=bool(rr.ok), cause=rr.cause, steps=k + 1, **out)


VARIANTS = [dict(kind='edge', tip_h=0.02, tilt=55, kh=0.0), dict(kind='edge', tip_h=0.02, tilt=55, kh=0.06),
            dict(kind='edge', tip_h=0.02, tilt=55, kh=-0.06), dict(kind='edge', tip_h=0.018, tilt=55, kh=0.12), dict(kind='edge', tip_h=0.018, tilt=55, kh=-0.12)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--variants', default='')
    ap.add_argument('--author', required=True); ap.add_argument('--retarget', required=True)
    a = ap.parse_args()
    p = load_hints(json.loads(json.dumps(DEFAULT)), a.author, a.retarget.format(hand=a.hand))
    a.out.mkdir(parents=True, exist_ok=True)
    watchdog(600)
    env, wrapped, contract = build_env(a.hand, a.out, cameras=False)
    variants = json.loads(Path(a.variants).read_text()) if a.variants else VARIANTS
    try:
        print('TABLE', json.dumps(table_bounds(), default=float), flush=True)
        for vi, v in enumerate(variants):
            t = time.monotonic()
            try:
                r = trial(env, wrapped, contract, a.seed, p, v, a.out / 'ep')
            except Exception as exc:
                import traceback
                traceback.print_exc()
                r = dict(ok=False, cause=f'error:{exc!r}')
            r.update(variant=v, hand=a.hand, wall_s=round(time.monotonic() - t, 1))
            print('PROBE', json.dumps(r, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)), flush=True)
        print('T45A PROC DONE', flush=True)
    finally:
        import os
        os._exit(0)


if __name__ == '__main__':
    main()
