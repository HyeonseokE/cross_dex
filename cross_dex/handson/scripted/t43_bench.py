"""Cut-only test bench for t43 (development only, never scored): the normal program of a hand (t43_aspire Program or
t43_skill Skill) runs until its 'cut' stage begins; that simulator state is snapshotted and every cut variant starts from
it (robot joints / targets, scissors root + hinge, native cut counter). Variants = JSON list of dicts:
  {name, kind: hold | servo | ff, shapes: file | obj, ...}
Usage: run.sh t43_bench.py --hand sharpa --out <dir> --episodes e012298,.. --refs .. --rtref .. --params p_v33.json
       --variants variants.json --chain chain_{hand}.json [--skill-params <t43_skill run>/params.json]"""
import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
from common import jdump  # noqa: E402
import t43_skill as T43  # noqa: E402
import t43_aspire as TA  # noqa: E402
import t43_post as T43P  # noqa: E402
from cross_dex.handson.skills import articulated as A  # noqa: E402
from cross_dex.handson.skills import manip as S  # noqa: E402
from cross_dex.handson.skills.core import Result  # noqa: E402

CNT = ('_d05_cut_count', '_d05_phase', '_d05_threshold_streak', '_d05_inactive_substeps', '_d05_previous_hinge',
       '_right_tcp_pose', '_left_tcp_pose', '_right_hand', '_left_hand')


def tv(env, x):
    return x if hasattr(x, 'detach') else env._torch.as_tensor(np.asarray(x))


def snapshot(env):
    v = env._task_dof_views[T43.HINGE][0]
    s = dict(root=tv(env, v.get_root_transforms()).clone(), rvel=tv(env, v.get_root_velocities()).clone(),
             q=tv(env, v.get_dof_positions()).clone(), qd=tv(env, v.get_dof_velocities()).clone(),
             targets={k: t.clone() for k, t in env._joint_targets.items()}, robots={}, attr={})
    for side, rb in env._robots.items():
        w = lambda a: (a if hasattr(a, 'detach') else __import__('warp').to_torch(a)).clone()
        s['robots'][side] = (w(rb.data.joint_pos), w(rb.data.joint_vel))
    for k in CNT:
        x = getattr(env, k)
        s['attr'][k] = x.copy() if isinstance(x, np.ndarray) else x
    return s


def restore(env, s):
    """Bench only. First the scissors are parked away for two physics steps (drops the contacts of the previous variant)."""
    v = env._task_dof_views[T43.HINGE][0]
    idx = env._torch.arange(int(v.count), dtype=env._torch.long, device=env._isaac_device)
    away = s['root'].clone(); away[:, 2] += 1.0
    for _ in range(2):
        v.set_root_transforms(away, idx); v.set_root_velocities(env._torch.zeros_like(s['rvel']), idx)
        for side, rb in env._robots.items():
            rb.write_joint_state_to_sim(s['robots'][side][0].clone(), s['robots'][side][1].clone() * 0)
            rb.set_joint_position_target(s['targets'][side].clone()); rb.write_data_to_sim()
        env._sim.step(render=False)
    v.set_root_transforms(s['root'].clone(), idx); v.set_root_velocities(s['rvel'].clone(), idx)
    v.set_dof_positions(s['q'].clone(), idx); v.set_dof_velocities(s['qd'].clone(), idx)
    for side, rb in env._robots.items():
        rb.write_joint_state_to_sim(s['robots'][side][0].clone(), s['robots'][side][1].clone())
        rb.set_joint_position_target(s['targets'][side].clone())
        rb.write_data_to_sim()
        env._joint_targets[side] = s['targets'][side].clone()
    env._sim.forward()
    for rb in env._robots.values():
        rb.update(0.0)
    for k, x in s['attr'].items():
        setattr(env, k, x.copy() if isinstance(x, np.ndarray) else x)
    env._refresh_object_poses()


def to_cut(env, a, p, ref, runner, s0):
    """Run the hand's normal program until its cut stage begins. Returns (step, palm goal, hand) or (None, cause, None)."""
    from handson.eef52 import EEF52Control
    ctl = EEF52Control(env)
    obs = runner.obs(0)
    F0 = obs.objects['F'].copy()
    if a.skill_params:
        sp = json.loads(Path(a.skill_params).read_text())
        sk = T43.Skill(env, sp, F0)
        for k in range(500):
            ctl.step(sk.act(k, s0, obs.objects['F'], obs.h))
            obs = runner.obs(k + 1)
            if sk.phase == 'cut':
                return k + 1, sk.arm_stub.cmd.copy(), sk.hand.copy(), obs, F0, ctl
            if sk.phase == 'done':
                break
        return None, 'phase ' + sk.phase, None, obs, F0, ctl
    prog = TA.Program(p, ref, runner)
    prog.F0 = F0
    runner.start({'right': prog.right()}, obs)
    for k in range(500):
        ctl.step(runner.action(obs, s0))
        obs = runner.obs(k + 1)
        prog.step = k + 1
        runner.advance(obs)
        if runner.done.get('right') is not None:
            return None, (runner.done['right'].cause or 'end') + '@' + prog.stage, None, obs, F0, ctl
        if prog.stage == 'cut':
            return k + 1, np.asarray(runner.last['right']['goal'], float).copy(), np.asarray(runner.arms['right'].hand, float).copy(), obs, F0, ctl
    return None, 'timeout@' + prog.stage, None, obs, F0, ctl


def variant(arm, v, p, hold, hand0, z0, chain):
    """Generator of one cut variant."""
    if v['kind'] == 'hold':
        for _ in range(v.get('steps', 40)):
            yield S.cmd(hold, hand0)
        return Result(True)
    post = dict(p); post.update(v)
    r = yield from T43P.cut_stage(arm, post, hold, hand0, z0, chain=chain)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--episodes', required=True); ap.add_argument('--refs', required=True); ap.add_argument('--rtref', required=True)
    ap.add_argument('--params', required=True); ap.add_argument('--variants', required=True)
    ap.add_argument('--skill-params', default=None); ap.add_argument('--max-cut', type=int, default=300)
    a = ap.parse_args()
    from handson.eef52 import live_state
    p = json.loads(json.dumps(TA.DEFAULT))
    over = json.loads(Path(a.params).read_text()); p.update(over.get('common', {})); p.update(over.get(a.hand, {}))
    p['hand'] = a.hand
    refs = json.loads(Path(a.refs).read_text())
    if p.get('retarget_file'):
        p['_tip_local'] = json.loads(Path(p['retarget_file'].format(hand=a.hand)).read_text())['tip_local']
    eps = a.episodes.split(',')
    for ep in eps:
        T43.AUTHOR_T0[str(refs[ep]['reset_seed'])] = dict(scissors_pose=refs[ep]['scissors0'], table_delta_height=refs[ep]['table_delta'])
    a.out.mkdir(parents=True, exist_ok=True)
    variants = [dict(v, **v.pop(a.hand, {})) for v in json.loads(Path(a.variants).read_text())]
    variants = [{k: x for k, x in v.items() if k not in ('wuji2', 'sharpa')} for v in variants]
    jdump(a.out / 'variants.json', variants)
    env, wrapped, contract = T43.build_env(a.hand, a.out, construction_seed=int(refs[eps[0]]['construction_seed']), cameras=False)
    try:
        for ep in eps:
            try:
                t0 = time.monotonic()
                ref = TA.load_ref(a.rtref, a.hand, ep, refs)
                p['_ep'] = ep
                if p.get('insert_ep') and not a.skill_params:
                    p['_ins'] = json.loads(Path(p['insert_ep'].format(hand=a.hand, ep=ep)).read_text())
                T43.reset_episode(env, wrapped, contract, refs[ep]['reset_seed'], a.out / ep)
                s0 = np.asarray(live_state(env)[0], dtype=np.float64)
                runner = TA.T43Runner(env, (), p)
                k0, hold, hand0, obs, F0, ctl = to_cut(env, a, p, ref, runner, s0)
                if k0 is None:
                    print('T43B EP', ep, 'no cut stage:', hold, flush=True); continue
                snap = snapshot(env)
                print('T43B EP', ep, f'cut stage at {k0} h={obs.h:.2f} lift={obs.objects["F"][2, 3] - F0[2, 3]:.3f} wall={time.monotonic() - t0:.0f}', flush=True)
                for v in variants:
                    try:
                        restore(env, snap)
                        obs = runner.obs(0)
                        arm = runner.arms['right']       # command state set BEFORE the generator's first command is read
                        arm.hand, arm.cmd = hand0.copy(), hold.copy()
                        runner.gens = {'right': variant(arm, v, p, hold, hand0, float(F0[2, 3]), None)}
                        runner.last, runner.done = {'right': next(runner.gens['right'])}, {'right': None}
                        cols = {c: [] for c in ('h', 'tipsF', 'F', 'palm', 'hand', 'cuts', 'fc', 'mc', 'q')}
                        ok, n = None, 0
                        for k in range(a.max_cut):
                            _, _, _, _, info = ctl.step(runner.action(obs, s0))
                            obs = runner.obs(k + 1); n = k + 1
                            Fi = np.linalg.inv(obs.objects['F'])
                            cols['h'].append(obs.h); cols['F'].append(TA.T_pose(obs.objects['F'])); cols['palm'].append(TA.T_pose(obs.palm['right']))
                            cols['tipsF'].append((Fi[:3, :3] @ obs.tips['right'].T).T + Fi[:3, 3])
                            cols['hand'].append(runner.arms['right'].hand.copy()); cols['cuts'].append(obs.cuts)
                            cols['q'].append(np.asarray(live_state(env)[0][6:26], float))
                            cols['fc'].append(bool(obs.m.get('fixed_handle_contact'))); cols['mc'].append(bool(obs.m.get('moving_handle_contact')))
                            if info.get('succeed', False):
                                ok = k + 1; break
                            runner.advance(obs)
                            if runner.done.get('right') is not None:
                                break
                        arr = {c: np.asarray(x) for c, x in cols.items()}
                        np.savez_compressed(a.out / ep / f'{v["name"]}.npz', **arr)
                        rr = runner.done.get('right')
                        cu = arr['cuts']
                        row = dict(ep=ep, v=v['name'], ok=ok, n=n, cuts=int(cu.max()), at=[int(np.argmax(cu >= c)) + 1 for c in range(1, int(cu.max()) + 1)],
                                   cause=None if rr is None else rr.cause, dz=round(float(obs.objects['F'][2, 3] - F0[2, 3]), 3),
                                   h=[round(float(x), 2) for x in arr['h'][::4][:16]], half=None if rr is None else rr.data.get('half'))
                        with open(a.out / 'bench.jsonl', 'a') as fh:
                            fh.write(json.dumps(row) + '\n')
                        print('T43B V', json.dumps({k_: x for k_, x in row.items() if k_ != 'half'}), flush=True)
                    except Exception:
                        print(traceback.format_exc(), flush=True)
            except Exception:
                print(traceback.format_exc(), flush=True)
        print('T43B DONE', flush=True)
    finally:
        os._exit(0)


if __name__ == '__main__':
    main()
