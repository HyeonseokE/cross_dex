"""Grasp search for t45 (debug tool of the ASPIRE loop): random variants of the palm-down power grasp (palm offset /
roll in the spoon frame, preshape, close scale, press depth) tried on DEV seeds with the library skills only
(power_grasp_press -> lift_with_slip_check -> hold). One line per (variant, seed) in results.jsonl.
Usage: run.sh t45_grasp_search.py --hand wuji2 --out <dir> --seeds a,b --n 12 --rng 0 [--variants file.json] --author .. --retarget .."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
from common import reset_episode  # noqa: E402
from t45_common import build_env  # noqa: E402
from t45_aspire import DEFAULT, OBJECTS, load_hints, watchdog, HEARTBEAT  # noqa: E402
from cross_dex.handson.skills.core import Runner, Result  # noqa: E402
from cross_dex.handson.skills import manip as S  # noqa: E402
from cross_dex.handson.skills.grasp import power_grasp_press, scoop_roll_grasp, claw_pinch  # noqa: E402


def sample(rng):
    return dict(dx=rng.uniform(-0.03, 0.03), dy=rng.uniform(-0.03, 0.015), dz=rng.uniform(-0.04, 0.07),
                roll=rng.uniform(-25, 25), pitch=rng.uniform(-20, 20), pre=rng.uniform(0.0, 0.8), close=rng.uniform(0.8, 1.4),
                press=rng.uniform(0.0, 0.03), drop=rng.uniform(0.0, 0.015))


def sample_scoop(rng):
    tz = rng.uniform(-0.09, 0.09)                     # bowl (< -0.03) or handle (> -0.03)
    tx = rng.uniform(0.03, 0.06) if tz < -0.03 else rng.uniform(0.012, 0.035)
    return dict(mode='scoop', tx=tx, tz=tz, yaw=rng.uniform(-45, 45), slide=rng.uniform(-0.045, -0.01),
                tip_h=rng.uniform(0.0, 0.006), roll=rng.uniform(-20, 20), pitch=rng.uniform(-15, 15), pre=rng.uniform(0.0, 0.5),
                close=rng.uniform(0.8, 1.4), raise_m=rng.uniform(0.0, 0.02), nf=int(rng.integers(2, 4)))


def sample_claw(rng):
    return dict(mode='claw', dx=rng.uniform(-0.03, 0.03), dy=rng.uniform(-0.02, 0.03), dz=rng.uniform(-0.03, 0.06),
                yaw=rng.uniform(-20, 20), roll=rng.uniform(-10, 10), pitch=rng.uniform(-10, 10), pre=rng.uniform(0.0, 0.6),
                tip_h=rng.uniform(0.002, 0.008), sq_pip=rng.uniform(0.3, 1.0), sq_dip=rng.uniform(0.2, 0.9), nf=int(rng.integers(2, 5)),
                cz=rng.uniform(-0.08, 0.04))


def trial(env, wrapped, contract, seed, p, v, ep_dir, max_steps=260):
    from handson.eef52 import EEF52Control, live_state
    reset_episode(env, wrapped, contract, seed, ep_dir)
    s0 = np.asarray(live_state(env)[0], dtype=np.float64)
    runner = Runner(env, OBJECTS, p)
    G = np.asarray(p['G']).copy()
    G[:3, :3] = R.from_euler('yzx', [v.get('yaw', 0.0), v['roll'], v['pitch']], degrees=True).as_matrix() @ G[:3, :3]   # spoon frame: y up (yaw), z handle axis, x
    G[:3, 3] += [v.get('dx', 0), v.get('dy', 0), v.get('dz', 0)]
    pre = np.asarray(p['hand_R_pre']) * v['pre']
    grasp = np.asarray(p['hand_R_grasp']) * v.get('close', 1.0) + np.asarray(p['squeeze_R'])
    out = {}

    def right():
        arm = runner.arms['right']
        obs = yield S.cmd(arm.cmd, pre)
        if v.get('mode') == 'claw':
            r = yield from claw_pinch(arm, 'spoon', G, pre, obs.objects['spoon'][2, 3], [0.0, 0.0, v['cz']],
                                      fingers=tuple(range(1, 1 + v['nf'])), tip_h=v['tip_h'], squeeze=(v['sq_pip'], v['sq_dip']))
            out['gdata'] = {k: r.data.get(k) for k in ('tip_h_before', 'lowered', 'tips_before', 'tips_after', 'force')}
            if not r.ok:
                out['grasp'] = (r.ok, r.cause, r.data.get('force'))
                return r
            hand = np.asarray(r.data['hand'])
            r = yield from S.lift_with_slip_check(arm, 'spoon', hand, 0.06, steps=40, follow=0.6)
            out['lift'] = (r.ok, r.cause, r.data.get('rise'))
            if not r.ok:
                return r
            pio = r.data['palm_in_obj']
            obs = yield S.cmd(arm.cmd, hand)
            Sp = obs.objects['spoon']
            goal = Sp.copy(); goal[:3, :3] = R.from_euler('x', 45, degrees=True).as_matrix() @ Sp[:3, :3]
            r = yield from S.carry_object(arm, 'spoon', lambda o: goal, hand, pio, 0.02, 8.0, 80, obj_rot=np.radians(2.0))
            out['tilt'] = (r.ok, r.cause)
            return r
        if v.get('mode') == 'scoop':
            r = yield from scoop_roll_grasp(arm, 'spoon', G[:3, :3], [v['tx'], 0.0, v['tz']], [v['slide'], 0.0, 0.0], pre, grasp,
                                            obs.objects['spoon'][2, 3], fingers=tuple(range(1, 1 + v['nf'])), tip_h=v['tip_h'],
                                            raise_m=v['raise_m'])
        else:
            r = yield from power_grasp_press(arm, 'spoon', G, pre, grasp, 0.06, v['press'], v['drop'], 20, 10, 0.3)
        out['gdata'] = {k: r.data.get(k) for k in ('stop', 'h_desc', 'perr', 'relax', 'tips_desc', 'tips_slide', 'tips_after', 'force')}
        out['grasp'] = (r.ok, r.cause, r.data.get('force'))
        if not r.ok:
            return r
        r = yield from S.lift_with_slip_check(arm, 'spoon', grasp, 0.06, steps=40, follow=0.6)
        out['lift'] = (r.ok, r.cause, r.data.get('rise'))
        if not r.ok:
            return r
        pio = r.data['palm_in_obj']
        # robustness: tilt the spoon 45 deg about the world x axis while held, then hold
        obs = yield S.cmd(arm.cmd, grasp)
        Sp = obs.objects['spoon']
        goal = Sp.copy(); goal[:3, :3] = R.from_euler('x', 45, degrees=True).as_matrix() @ Sp[:3, :3]
        r = yield from S.carry_object(arm, 'spoon', lambda o: goal, grasp, pio, 0.02, 8.0, 80, obj_rot=np.radians(2.0))
        out['tilt'] = (r.ok, r.cause)
        return r

    def left():
        arm = runner.arms['left']
        while True:
            yield S.cmd(arm.cmd, np.zeros(20))

    obs = runner.obs(0)
    z0 = obs.objects['spoon'][2, 3]
    runner.start({'right': right(), 'left': left()}, obs)
    ctl = EEF52Control(env)
    zmax = 0.0
    for k in range(max_steps):
        ctl.step(runner.action(obs, s0))
        HEARTBEAT[0] = time.monotonic()
        obs = runner.obs(k + 1)
        zmax = max(zmax, obs.objects['spoon'][2, 3] - z0)
        runner.advance(obs)
        if runner.done['right'] is not None:
            break
    held = bool(np.linalg.norm(obs.objects['spoon'][:3, 3] - obs.palm['right'][:3, 3]) < 0.15 and obs.objects['spoon'][2, 3] - z0 > 0.03)
    rr = runner.done['right'] or Result(False, 'steps')
    return dict(ok=bool(rr.ok and held), cause=rr.cause, held_end=held, rise_end=float(obs.objects['spoon'][2, 3] - z0), zmax=zmax, steps=k + 1, **out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--seeds', required=True); ap.add_argument('--episodes', default='')
    ap.add_argument('--n', type=int, default=12); ap.add_argument('--rng', type=int, default=0)
    ap.add_argument('--variants', default='', help='JSON list of variants (instead of random sampling)')
    ap.add_argument('--mode', default='power', choices=['power', 'scoop', 'claw'])
    ap.add_argument('--author', required=True); ap.add_argument('--retarget', required=True)
    a = ap.parse_args()
    p = load_hints(json.loads(json.dumps(DEFAULT)), a.author, a.retarget.format(hand=a.hand))
    seeds = [int(x) for x in a.seeds.split(',')]
    rng = np.random.default_rng(a.rng)
    variants = json.loads(Path(a.variants).read_text()) if a.variants else [{'scoop': sample_scoop, 'claw': sample_claw}.get(a.mode, sample)(rng) for _ in range(a.n)]
    a.out.mkdir(parents=True, exist_ok=True)
    watchdog(600)
    env, wrapped, contract = build_env(a.hand, a.out, cameras=False)
    try:
        for vi, v in enumerate(variants):
            for seed in seeds:
                t = time.monotonic()
                try:
                    r = trial(env, wrapped, contract, seed, p, v, a.out / 'eps' / f'v{vi}_{seed}')
                except Exception as exc:
                    r = dict(ok=False, cause=f'error:{exc!r}')
                r.update(variant=v, vi=vi, rng=a.rng, seed=seed, hand=a.hand, wall_s=round(time.monotonic() - t, 1))
                with open(a.out / 'results.jsonl', 'a') as fh:
                    fh.write(json.dumps(r, default=str) + '\n')
                print('T45G', vi, seed, r.get('ok'), r.get('cause'), round(r.get('zmax', 0), 3), r.get('wall_s'), flush=True)
        print('T45A PROC DONE', flush=True)
    finally:
        import os
        os._exit(0)


if __name__ == '__main__':
    main()
