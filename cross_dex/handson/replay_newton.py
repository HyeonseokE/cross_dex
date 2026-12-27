"""Cross-hand replay: run a recorded Newton (Wuji2 / Sharpa) HandsOn demo in the PhysX evaluator.

Restores the recorded t0 robot/task state by *name* into the live PhysX scene (one write, before
action 0), then applies the recorded per-substep joint targets with the packaged
RecordedJointTargetControl. Reports native PhysX task success and object-trajectory drift
against the Newton recording.

Usage (PhysX env):  python replay_newton.py <episode_dir> <output_dir> --hand wuji2
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def load_episode(folder):
    import zarr
    store = zarr.storage.ZipStore(str(Path(folder) / 'replay.zarr.zip'), mode='r')
    data = zarr.open(store, mode='r')['data']
    schema = json.loads((Path(folder) / 'recording_schema.json').read_text())
    newton = schema['environment_schema']['newton']
    keys = ['action_rotvec', 'newton_robot_joint_position', 'newton_robot_joint_velocity',
            'newton_robot_joint_target', 'newton_task_rigid_body_state', 'newton_task_rigid_body_valid',
            'newton_task_articulation_root_state', 'newton_task_articulation_root_valid',
            'newton_task_articulation_dof_position', 'newton_task_articulation_dof_velocity',
            'newton_command_tcp_pose', 'newton_command_hand', 'newton_command_hand_valid',
            'newton_pose_commanded', 'newton_pose_filter_state', 'newton_pose_filter_valid',
            'next_newton_substep_robot_joint_target', 'next_newton_substep_robot_joint_target_valid',
            'next_newton_task_rigid_body_state', 'next_newton_task_articulation_root_state',
            'next_newton_robot_joint_position', 'next_newton_substep_robot_joint_position',
            'next_newton_substep_robot_joint_velocity', 'newton_robot_root_state', 'newton_tcp_state']
    arrays = {k: np.asarray(data[k]) for k in keys if k in data}
    return arrays, newton


def basename(name):
    return str(name).rstrip('/').rsplit('/', 1)[-1].lstrip('_')


def joint_key(name):
    # Newton collector names the ROKAE joints "joint1_right_1"; PhysX MJCF import uses "joint1_right".
    name = str(name)
    return name[:-2] if name.startswith('joint') and name.endswith('_1') else name


def task_from_dir(folder):
    from handson.tasks import CONFIG_MAPPING
    number = Path(folder).parent.name
    matches = [t for t in CONFIG_MAPPING if t.startswith(f't{number}_')]
    if len(matches) != 1:
        raise ValueError(f'Cannot resolve task for {folder}: {matches}')
    return matches[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('episode')
    parser.add_argument('output')
    parser.add_argument('--hand', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-actions', type=int, default=0)
    parser.add_argument('--render-stride', type=int, default=0, help='0 = initial/final only')
    parser.add_argument('--arm-kinematic', action='store_true',
                        help='write the recorded arm joint positions every substep (hands stay physically driven)')
    args = parser.parse_args()
    os.environ['CROSSHAND_HAND_TYPE'] = args.hand
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)

    def write(name, value):
        from handson.evaluation.readback import plain
        (out / name).write_text(json.dumps(plain(value), indent=2) + '\n')

    rec, newton = load_episode(args.episode)
    task = task_from_dir(args.episode)
    n_actions = len(rec['action_rotvec'])
    if args.max_actions:
        n_actions = min(n_actions, args.max_actions)
    rec_sub = int(newton['n_substeps'])

    from handson.evaluation.task_contracts import configure, initialize, install_native_trace
    from handson.evaluation.cameras import install_launcher, install_native_camera_creation, render_probe
    from handson.evaluation.native import construct, capture
    from handson.tasks.registry import TASKS
    os.environ['CROSSHAND_HAND_TYPE'] = args.hand
    contract = configure(task, None)
    os.environ['CROSSHAND_HAND_TYPE'] = args.hand
    os.environ['HANDSON_BACKGROUND_MODE'] = 'off'
    os.environ['HANDSON_ISAACLAB_CACHE'] = str((out / 'scene-cache').resolve())
    os.environ['HANDSON_ISAACLAB_DEFER_CAMERA_RENDER'] = '0'
    os.environ['HANDSON_ISAACLAB_REQUIRE_REAL_RECORDING_CAMERAS'] = '1'
    install_launcher()
    from handson.sim.isaaclab.abc_collection_env import HandsOnABCIsaacLabEnv
    install_native_camera_creation(HandsOnABCIsaacLabEnv)
    adapter = TASKS[task].evaluation_adapter(None)
    adapter.prepare_cameras()
    install_native_trace(task, out, None)
    adapter.prepare(out)
    env, wrapped, _ = construct(task, args.seed)
    result = dict(episode=Path(args.episode).name, task=task, hand=args.hand, live_hand=env.hand_type,
                  recorded_physics_dt=newton['physics_dt'], recorded_substeps=rec_sub,
                  physx_dt=env._physics_dt, physx_substeps=env._n_substeps)
    try:
        if not env._cameras:
            env._init_recording_cameras()
        observation, info = env.reset(seed=args.seed)
        observation, info = initialize(env, wrapped, observation, info, contract, out)
        live_sub = int(env._n_substeps)
        if abs(rec_sub * float(newton['physics_dt']) - live_sub * float(env._physics_dt)) > 1e-9:
            raise ValueError('Recorded and PhysX control periods differ')
        result['substep_resampling'] = 'none' if live_sub == rec_sub else \
            f'linear interpolation of recorded joint targets {rec_sub}->{live_sub} per 30 Hz action'
        trace = env._physx_ground_truth_trace
        schema = trace.schema()
        physx = schema['physx']
        snap = {k: np.array(v, copy=True) for k, v in trace.snapshot().items()}

        # Robot joints, mapped by name per side.
        rec_names = {s: [joint_key(n) for n in newton['robot_joint_names'][s]] for s in newton['robot_sides']}
        sides = list(physx['robot_sides'])
        live_names = {s: list(physx['robot_joint_names'][s]) for s in sides}
        jmap = {}
        for si, s in enumerate(sides):
            rsi = list(newton['robot_sides']).index(s)
            idx = []
            for name in live_names[s]:
                if name not in rec_names[s]:
                    raise ValueError(f'Live joint {name} not in recording ({s})')
                idx.append(rec_names[s].index(name))
            jmap[s] = (si, rsi, np.asarray(idx))
        width = snap['physx_robot_joint_position'].shape[1]

        def to_live(arr):  # (2,27) recorded -> live layout (2,width)
            outa = np.zeros((len(sides), width), dtype=np.float64)
            for s, (si, rsi, idx) in jmap.items():
                outa[si, :len(idx)] = arr[rsi, idx]
            return outa
        snap['physx_robot_joint_position'] = to_live(rec['newton_robot_joint_position'][0])
        snap['physx_robot_joint_velocity'] = to_live(rec['newton_robot_joint_velocity'][0])
        snap['physx_robot_joint_target'] = to_live(rec['newton_robot_joint_target'][0])
        # Controller memory at the pre-action boundary.
        for key in ('command_tcp_pose', 'command_hand', 'command_hand_valid', 'pose_commanded',
                    'pose_filter_state', 'pose_filter_valid'):
            if f'physx_{key}' in snap and f'newton_{key}' in rec:
                value = rec[f'newton_{key}'][0]
                if snap[f'physx_{key}'].shape == value.shape:
                    snap[f'physx_{key}'] = value.astype(snap[f'physx_{key}'].dtype)

        # Task rigid bodies and articulations, mapped by prim basename.
        matched = {}
        rec_bodies = [basename(n) for n in newton.get('rigid_body_names', [])]
        live_bodies = list(physx.get('rigid_body_names', []))
        if live_bodies:
            states = snap['physx_task_rigid_body_state']
            valid = np.zeros(len(live_bodies), dtype=snap['physx_task_rigid_body_valid'].dtype)
            for li, name in enumerate(live_bodies):
                if basename(name) in rec_bodies:
                    ri = rec_bodies.index(basename(name))
                    if rec['newton_task_rigid_body_valid'][0][ri]:
                        states[li] = rec['newton_task_rigid_body_state'][0][ri]
                        valid[li] = 1
                        matched[name] = ri
            snap['physx_task_rigid_body_valid'] = valid
        rec_arts = [basename(n) for n in newton.get('articulation_names', [])]
        live_arts = list(physx.get('articulation_names', []))
        art_matched = {}
        if live_arts:
            roots = snap['physx_task_articulation_root_state']
            rvalid = np.zeros(len(live_arts), dtype=snap['physx_task_articulation_root_valid'].dtype)
            for li, name in enumerate(live_arts):
                if basename(name) in rec_arts:
                    ri = rec_arts.index(basename(name))
                    roots[li] = rec['newton_task_articulation_root_state'][0][ri]
                    rvalid[li] = 1
                    art_matched[name] = ri
                    live_dofs = list(physx['articulation_dof_names'].get(name, []))
                    rec_dofs = list(newton['articulation_dof_names'].get(newton['articulation_names'][ri], []))
                    for di, dname in enumerate(live_dofs):
                        if dname in rec_dofs and 'physx_task_articulation_dof_position' in snap:
                            rdi = rec_dofs.index(dname)
                            snap['physx_task_articulation_dof_position'][li, di] = \
                                rec['newton_task_articulation_dof_position'][0][ri, rdi]
                            snap['physx_task_articulation_dof_velocity'][li, di] = \
                                rec['newton_task_articulation_dof_velocity'][0][ri, rdi]
            snap['physx_task_articulation_root_valid'] = rvalid
        result['state_mapping'] = dict(
            rigid_live=live_bodies, rigid_recorded=newton.get('rigid_body_names', []),
            rigid_matched={k: newton['rigid_body_names'][v] for k, v in matched.items()},
            articulation_live=live_arts, articulation_recorded=newton.get('articulation_names', []),
            articulation_matched={k: newton['articulation_names'][v] for k, v in art_matched.items()})
        snap.pop('physx_control_step', None)
        result['restore_counts'] = trace.restore(snap, schema, sync=True)
        after = trace.snapshot()
        result['restore_joint_max_abs_error'] = float(np.max(np.abs(
            np.asarray(after['physx_robot_joint_position']) - snap['physx_robot_joint_position'])))
        # Frame check: same joint values must put the palm at the same world pose in both scenes.
        live_tcp = np.asarray(after.get('physx_tcp_state', np.zeros((0,))))
        if 'newton_tcp_state' in rec and live_tcp.size:
            rt = rec['newton_tcp_state'][0]
            result['frame_check'] = dict(
                palm_pos_err_m=[float(np.linalg.norm(live_tcp[i, :3] - rt[i, :3])) for i in range(min(len(rt), len(live_tcp)))],
                live_palm=live_tcp[:, :3].round(4).tolist(), rec_palm=rt[:, :3].round(4).tolist(),
                live_root=np.asarray(after.get('physx_robot_root_state', np.zeros((0, 3))))[:, :3].round(4).tolist(),
                rec_root=rec['newton_robot_root_state'][0][:, :3].round(4).tolist() if 'newton_robot_root_state' in rec else None)
            if live_arts:
                la = np.asarray(after['physx_task_articulation_root_state'])
                result['frame_check']['articulation_root'] = {
                    name: dict(live=la[live_arts.index(name), :7].round(4).tolist(),
                               rec=rec['newton_task_articulation_root_state'][0][ri, :7].round(4).tolist())
                    for name, ri in art_matched.items()}
            print('CROSSHAND FRAME ' + json.dumps(result['frame_check']), flush=True)
        write('RESTORE.json', result)
        job = dict(task=task, paper_variant=None)
        render_probe(env, job, out, 0, args.seed, 'initial', capture)

        from handson.replay.control import RecordedJointTargetControl
        from handson.eef52 import live_state
        class TolerantControl(RecordedJointTargetControl):
            # PhysX may adjust some drive targets on write (e.g. limits); keep the packaged apply path but
            # record the readback error instead of aborting the replay.
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                orig = self.trace.apply_robot_joint_targets
                def apply_and_measure(packet, schema, _orig=orig, _self=self):
                    n = _orig(packet, schema)
                    if arm_state['pos'] is not None:
                        k = arm_state['k']
                        import torch
                        for s_, (si_, _, idx_) in jmap.items():
                            robot_ = env._robots[s_]
                            dev = robot_.data.joint_pos.device
                            pos_ = torch.tensor(arm_state['pos'][k, si_, :7][None], dtype=torch.float32, device=dev)
                            vel_ = torch.tensor(arm_state['vel'][k, si_, :7][None], dtype=torch.float32, device=dev)
                            robot_.write_joint_state_to_sim(pos_, vel_, joint_ids=arm_ids[s_])
                        arm_state['k'] = k + 1
                    mask = np.asarray(packet['physx_robot_joint_target_valid']).astype(bool)
                    actual = np.asarray(_self.trace.snapshot()['physx_robot_joint_target'])
                    err = float(np.max(np.abs(actual[mask] - np.asarray(packet['physx_robot_joint_target'])[mask])))
                    _self.readback_max = max(getattr(_self, 'readback_max', 0.0), err)
                    # write back the actual values so the parent's strict check compares like with like
                    packet['physx_robot_joint_target'][mask] = actual[mask]  # in place: same array the parent checks
                    return n
                self.trace.apply_robot_joint_targets = apply_and_measure
        arm_state = {'pos': None, 'vel': None, 'k': 0}
        arm_ids = {s: [list(env._robots[s].joint_names).index(n) for n in live_names[s][:7]] for s in jmap}
        control = TolerantControl(env, physx)
        if args.arm_kinematic:
            result['arm_mode'] = 'kinematic: recorded arm joint positions written each substep'
        prev_pos = np.asarray(rec['newton_robot_joint_position'][0], dtype=np.float64)
        # Single-arm recordings store only the right-arm EEF26 action; hold the left arm at its
        # measured t0 EEF26 (its recorded joint targets are still applied every substep).
        actions = np.asarray(rec['action_rotvec'], dtype=np.float64)
        if actions.shape[1] == 26:
            state0, _ = live_state(env)
            actions = np.concatenate([actions, np.repeat(np.asarray(state0, dtype=np.float64)[None, 26:],
                                                         len(actions), axis=0)], axis=1)
            result['action_layout'] = 'right26 recorded + left26 held at measured t0'
        # PhysX clamps drive targets to joint limits; clip so the target readback check compares like with like.
        lo = np.full((len(sides), width), -np.inf)
        hi = np.full((len(sides), width), np.inf)
        for s, (si, _, idx) in jmap.items():
            robot = env._robots[s]
            lim = np.asarray(robot.data.joint_pos_limits.detach().cpu().numpy()).reshape(-1, len(robot.joint_names), 2)[0]
            for li, name in enumerate(live_names[s]):
                j = list(robot.joint_names).index(name)
                lo[si, li], hi[si, li] = lim[j]
        clip_max = 0.0
        tg = rec['next_newton_substep_robot_joint_target']
        tv = rec['next_newton_substep_robot_joint_target_valid']
        first_success = None
        body_err = []
        joint_err = []  # per step: [arm max err per side..., hand max err per side...] (rad)
        start = time.monotonic()
        index = -1
        prev_target = np.asarray(rec['newton_robot_joint_target'][0], dtype=np.float64)
        t_rec = np.concatenate(([0.0], (np.arange(rec_sub) + 1) / rec_sub))
        t_live = (np.arange(live_sub) + 1) / live_sub
        for index in range(n_actions):
            if live_sub == rec_sub:
                targets = np.stack([to_live(tg[index, k]) for k in range(rec_sub)])
                valid = np.stack([to_live(tv[index, k]) for k in range(rec_sub)]).astype(np.uint8)
            else:
                series = np.concatenate((prev_target[None], tg[index]), axis=0)  # (rec_sub+1, 2, 27)
                flat = series.reshape(len(t_rec), -1)
                interp = np.stack([np.interp(t_live, t_rec, flat[:, c]) for c in range(flat.shape[1])], axis=1)
                interp = interp.reshape(live_sub, *series.shape[1:])
                all_valid = tv[index].all(axis=0)
                targets = np.stack([to_live(interp[k]) for k in range(live_sub)])
                valid = np.stack([to_live(all_valid) for _ in range(live_sub)]).astype(np.uint8)
            prev_target = np.asarray(tg[index, -1], dtype=np.float64)
            if args.arm_kinematic:
                sp = np.asarray(rec['next_newton_substep_robot_joint_position'][index], dtype=np.float64)
                sv = np.asarray(rec['next_newton_substep_robot_joint_velocity'][index], dtype=np.float64)
                if live_sub == rec_sub:
                    pos_k, vel_k = sp, sv
                else:
                    ser = np.concatenate((prev_pos[None], sp), axis=0).reshape(len(t_rec), -1)
                    pos_k = np.stack([np.interp(t_live, t_rec, ser[:, c]) for c in range(ser.shape[1])], axis=1)
                    pos_k = pos_k.reshape(live_sub, *sp.shape[1:])
                    vel_k = np.stack([sv[min(int(np.ceil(t * rec_sub)) - 1, rec_sub - 1)] for t in t_live])
                prev_pos = sp[-1]
                arm_state.update(pos=np.stack([to_live(pos_k[k]) for k in range(live_sub)]),
                                 vel=np.stack([to_live(vel_k[k]) for k in range(live_sub)]), k=0)
            clipped = np.clip(targets, lo, hi)
            clip_max = max(clip_max, float(np.max(np.abs(clipped - targets))))
            targets = clipped
            for s, (si, rsi, idx) in jmap.items():
                valid[:, si, len(idx):] = 0
            _, reward, terminated, truncated, info = control.step(actions[index], targets, valid)
            if info.get('succeed', False) and first_success is None:
                first_success = index + 1
            snap_now = trace.snapshot()
            live = np.asarray(snap_now['physx_task_rigid_body_state'])
            live_q = np.asarray(snap_now['physx_robot_joint_position'])
            rec_q = to_live(rec['next_newton_robot_joint_position'][index])
            q_err = np.abs(live_q - rec_q)
            joint_err.append([float(q_err[si, :7].max()) for s, (si, _, _) in jmap.items()] +
                             [float(q_err[si, 7:len(idx)].max()) for s, (si, _, idx) in jmap.items()])
            errs = []
            for name, ri in matched.items():
                li = live_bodies.index(name)
                errs.append(float(np.linalg.norm(live[li, :3] - rec['next_newton_task_rigid_body_state'][index][ri, :3])))
            body_err.append(errs)
            if args.render_stride and (index + 1) % args.render_stride == 0:
                render_probe(env, job, out, index + 1, args.seed, 'step', capture)
            if truncated or info.get('failed'):
                break
        if not (args.render_stride and (index + 1) % args.render_stride == 0):
            render_probe(env, job, out, index + 1, args.seed, 'step', capture)
        body_err = np.asarray(body_err) if body_err and body_err[0] else np.zeros((0, 0))
        joint_err = np.asarray(joint_err)
        np.savez_compressed(out / 'tracking.npz', body_position_error_m=body_err, joint_abs_error_rad=joint_err,
                            body_names=np.array(list(matched)), sides=np.array(list(jmap)))
        checkpoints = [c for c in (30, 90, 150, 300, 450, 600, 750) if c <= len(joint_err)]
        result['tracking_by_step'] = {str(c): dict(
            body_err_m=body_err[c - 1].round(4).tolist() if body_err.size else None,
            arm_err_rad=joint_err[c - 1, :len(jmap)].round(4).tolist(),
            hand_err_rad=joint_err[c - 1, len(jmap):].round(4).tolist()) for c in checkpoints}
        result.update(completed_actions=index + 1, requested_actions=n_actions,
                      native_success=first_success is not None, first_native_success_step=first_success,
                      body_position_error_final_m=body_err[-1].tolist() if body_err.size else None,
                      body_position_error_max_m=body_err.max(axis=0).tolist() if body_err.size else None,
                      target_max_abs_error=control.max_target_error, target_clip_max_rad=clip_max, target_readback_max_abs_error=getattr(control, 'readback_max', 0.0), wall_seconds=time.monotonic() - start)
        write('RESULT.json', result)
        print('CROSSHAND RESULT ' + json.dumps(dict(task=task, hand=args.hand, success=result['native_success'],
              first=first_success, actions=index + 1, final_err=result['body_position_error_final_m'])), flush=True)
    except BaseException as exc:
        import traceback
        result['error'] = repr(exc)
        result['traceback'] = traceback.format_exc()
        write('ERROR.json', result)
        print('CROSSHAND ERROR ' + repr(exc), flush=True)
        raise
    finally:
        wrapped.close()


if __name__ == '__main__':
    sys.exit(main())
