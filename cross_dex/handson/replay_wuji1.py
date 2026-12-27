"""Command replay of an arbitrary released PhysX/Wuji1 HandsOn episode.

The packaged `python -m handson.replay` only knows its bundled episodes. This wrapper builds the
initial-state restore from the public state supplement (`physx_wuji1_states`) instead:

  1. construct the task with the recorded construction seed and reset with the recorded episode
     reset seed (both from `render-inputs.zip`), then run the native recording-origin settle
     (`task_contracts.initialize`), as the packaged replay does;
  2. write the measured pre-action state of frame 0 (robot joints, palms, task rigid bodies and
     articulations) once with `PhysxGroundTruthTrace.restore` (as `scripts/physx_wuji1/render_rgbd.py`);
  3. execute the public EEF52 actions with the packaged `EEF52Control` under native physics
     (no scene writes after action 0) and report native task success and object-trajectory error
     against the recorded pre-action states (row j+1 = state after action j).

Not restored (absent from the supplement): controller memory, joint drive targets (set to the
measured positions), RNG state, task hidden/event state. These come from the seeded reset.

Usage (PhysX env, run from the repository root):
  python cross_dex/handson/replay_wuji1.py --states-root <.../physx_wuji1_states> \
      --eef52-root <dir with eNNNNNN.npz: actions, states> --episode e005900 --output <new dir>
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[3] / 'handson'
sys.path.insert(0, str(ROOT / 'scripts' / 'physx_wuji1'))
from states import read_episode, read_render_inputs  # noqa: E402

STATIC_BODY_SUFFIXES = ('/table',)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--states-root', type=Path, required=True)
    p.add_argument('--eef52-root', type=Path, required=True)
    p.add_argument('--episode', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stop-at-success', action='store_true',
                   help='stop at first native success (default: run all recorded actions, stop only on failure)')
    p.add_argument('--render', action='store_true', help='render initial/final 3-view probes')
    p.add_argument('--no-appearance', action='store_true')
    p.add_argument('--hold-steps', type=int, default=0,
                   help='diagnostic: if no native success by the last recorded action, keep sending the last '
                        'action for up to N more control steps (reported separately, not counted as replay success)')
    args = p.parse_args()

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    meta, states = read_episode(args.states_root, args.episode)
    source = read_render_inputs(args.states_root, meta)
    task = source['public_task']
    if not task:
        raise ValueError('Historical task without a Core scene')
    cmd = np.load(args.eef52_root / f'{args.episode}.npz')
    actions, rec_eef = cmd['actions'].astype(np.float64), cmd['states'].astype(np.float64)
    if len(actions) != meta['frames']:
        raise ValueError(f"EEF52 length {len(actions)} != state frames {meta['frames']}")

    from handson.evaluation.readback import plain
    from handson.evaluation.task_contracts import configure, initialize, install_native_trace
    from handson.evaluation.cameras import install_launcher, install_native_camera_creation, render_probe
    from handson.evaluation.native import construct, capture
    from handson.eef52 import EEF52Control, live_state, encode_measured
    from handson.tasks.registry import TASKS
    from handson.replay.runtime import should_stop

    def write(name, value):
        (out / name).write_text(json.dumps(plain(value), indent=2) + '\n')

    os.environ.setdefault('CROSSHAND_HAND_TYPE', 'wuji1')
    contract = configure(task, None)
    os.environ['CROSSHAND_HAND_TYPE'] = 'wuji1'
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
    env, wrapped, _ = construct(task, source['construction_seed'])
    result = dict(episode=args.episode, task=task, source_task=meta['source_task'],
                  construction_seed=source['construction_seed'], reset_seed=source['episode_reset_seed'],
                  recorded_physics_dt=meta['physics_dt'], recorded_substeps=meta['n_substeps'],
                  action_count=len(actions), formal_benchmark_trial=False)
    try:
        if not env._cameras:
            env._init_recording_cameras()
        observation, info = env.reset(seed=source['episode_reset_seed'])
        observation, info = initialize(env, wrapped, observation, info, contract, out)
        result.update(physx_dt=env._physics_dt, physx_substeps=env._n_substeps)
        trace = env._physx_ground_truth_trace
        before = {k: np.asarray(v).copy() for k, v in trace.snapshot().items()}
        frame0 = {k: v[0] for k, v in states.items() if k.startswith('physx_')}
        schema = {'physx': meta}
        result['restore_counts'] = trace.restore(frame0, schema, sync=True)
        if not args.no_appearance:
            try:
                from handson.replay.runtime import restore_episode_appearance
                restore_episode_appearance(env, dict(profile=source['appearance'],
                    assets_manifest_sha256=source['appearance_assets_manifest_sha256'],
                    source_metadata_sha256=source['render_metadata_sha256']))
                result['appearance'] = 'recorded profile restored'
            except Exception as exc:  # visual only
                result['appearance'] = f'not restored: {exc!r}'
        after = trace.snapshot()
        live_bodies = [str(n) for n in trace.schema()['physx'].get('rigid_body_names', [])]
        rec_bodies = list(meta.get('rigid_body_names', []))
        live_arts = [e.name for e in trace.articulations]
        rec_arts = list(meta.get('articulation_names', []))
        # Seeded reset vs recorded t0 (how much the restore had to move things).
        reset_gap = {}
        for li, name in enumerate(live_bodies):
            if name in rec_bodies:
                ri = rec_bodies.index(name)
                reset_gap[name] = float(np.linalg.norm(before['physx_task_rigid_body_state'][li, :3]
                                                       - frame0['physx_task_rigid_body_state'][ri, :3]))
        result['seeded_reset_vs_recorded_t0_body_pos_m'] = reset_gap
        restore_err = {}
        for li, name in enumerate(live_bodies):
            if name in rec_bodies:
                ri = rec_bodies.index(name)
                restore_err[name] = float(np.max(np.abs(np.asarray(after['physx_task_rigid_body_state'])[li, :3]
                                                        - frame0['physx_task_rigid_body_state'][ri, :3])))
        result['restore_body_pos_max_abs_err_m'] = restore_err
        live_eef, _ = live_state(env)
        result['initial_eef52_max_abs_err'] = float(np.max(np.abs(live_eef - rec_eef[0])))
        result['body_mapping'] = dict(live=live_bodies, recorded=rec_bodies,
                                      live_articulations=live_arts, recorded_articulations=rec_arts)
        write('RESTORE.json', result)
        print('WUJI1 RESTORE ' + json.dumps(dict(episode=args.episode, task=task,
              eef_err=result['initial_eef52_max_abs_err'], restore=restore_err, reset_gap=reset_gap)), flush=True)
        job = dict(task=task, paper_variant=None)
        if args.render:
            render_probe(env, job, out, 0, source['episode_reset_seed'], 'initial', capture)

        control = EEF52Control(env)
        moving = [(li, rec_bodies.index(n), n) for li, n in enumerate(live_bodies)
                  if n in rec_bodies and not n.endswith(STATIC_BODY_SUFFIXES)
                  and states['physx_task_rigid_body_valid'][0][rec_bodies.index(n)]]
        art_dofs = []  # (live art index, live dof col, rec art index, rec dof col, name)
        live_art_dof_names = trace.schema()['physx'].get('articulation_dof_names', {})
        for la, name in enumerate(live_arts):
            if name in rec_arts:
                ra = rec_arts.index(name)
                rnames = meta['articulation_dof_names'][name]
                for ld, dn in enumerate(live_art_dof_names.get(name, [])):
                    if dn in rnames:
                        art_dofs.append((la, ld, ra, rnames.index(dn), f'{name}:{dn}'))
        roots = [(la, rec_arts.index(name), name) for la, name in enumerate(live_arts) if name in rec_arts]
        n = len(actions)
        root_err = np.full((n, len(roots)), np.nan)
        body_err = np.full((n, len(moving)), np.nan)
        dof_err = np.full((n, len(art_dofs)), np.nan)
        eef_err = np.full(n, np.nan)
        live_body_traj = np.full((n, len(moving), 7), np.nan)
        first_success = None
        stop_reason = None
        start = time.monotonic()
        index = -1
        row_info = {}
        hold_info = {}
        hold_success = None
        executed = 0
        for index in range(n + max(args.hold_steps, 0)):
            if index >= n and (first_success is not None or hold_success is not None or stop_reason is not None):
                break
            _, reward, terminated, truncated, info = control.step(actions[min(index, n - 1)])
            executed = index + 1
            if info.get('succeed', False) and first_success is None and hold_success is None:
                if index < n:
                    first_success = index + 1
                else:
                    hold_success = index + 1 - n
            snap = trace.snapshot()
            if index + 1 < n:
                body = np.asarray(snap['physx_task_rigid_body_state'])
                for k, (li, ri, _) in enumerate(moving):
                    live_body_traj[index, k] = body[li, :7]
                    if states['physx_task_rigid_body_valid'][index + 1][ri]:
                        body_err[index, k] = np.linalg.norm(body[li, :3] - states['physx_task_rigid_body_state'][index + 1][ri, :3])
                if roots:
                    rstate = np.asarray(snap['physx_task_articulation_root_state'])
                    for k, (la, ra, _) in enumerate(roots):
                        root_err[index, k] = np.linalg.norm(rstate[la, :3] - states['physx_task_articulation_root_state'][index + 1][ra, :3])
                if art_dofs:
                    dpos = np.asarray(snap['physx_task_articulation_dof_position'])
                    for k, (la, ld, ra, rd, _) in enumerate(art_dofs):
                        dof_err[index, k] = abs(dpos[la, ld] - states['physx_task_articulation_dof_position'][index + 1][ra, rd])
                eef, _ = live_state(env)
                P = [0, 1, 2, 26, 27, 28]
                eef_err[index] = float(np.max(np.abs(np.asarray(eef)[P] - rec_eef[index + 1][P])))
            if index < n:
                row_info = info
            else:
                hold_info = info
            if index % 50 == 0:
                print(f'WUJI1 STEP {index + 1}/{n} success={first_success}', flush=True)
            if should_stop(terminated, truncated, info, complete_recording=not args.stop_at_success):
                stop_reason = dict(terminated=bool(terminated), truncated=bool(truncated),
                                   failed=bool(info.get('failed', False)), succeed=bool(info.get('succeed', False)))
                break
        if args.render:
            render_probe(env, job, out, index + 1, source['episode_reset_seed'], 'step', capture)
        np.savez_compressed(out / 'tracking.npz', body_position_error_m=body_err, body_names=np.array([m[2] for m in moving]),
                            articulation_dof_abs_error=dof_err, articulation_dof_names=np.array([a[4] for a in art_dofs]),
                            articulation_root_position_error_m=root_err, articulation_root_names=np.array([r[2] for r in roots]),
                            palm_xyz_max_abs_err_m=eef_err, live_body_pose=live_body_traj)

        def summary(arr):
            a = arr[np.isfinite(arr)] if arr.size else arr
            return None if a.size == 0 else dict(rms=float(np.sqrt(np.mean(a ** 2))), max=float(a.max()))
        result.update(
            completed_actions=min(executed, n), hold_steps_executed=max(executed - n, 0),
            success_within_hold=hold_success is not None, hold_steps_to_success=hold_success,
            hold_terminal_info={k: v for k, v in hold_info.items() if isinstance(v, (bool, int, float, str))},
            native_success=first_success is not None,
            first_native_success_step=first_success, recorded_length=n, stop=stop_reason,
            object_position_error_m={m[2]: summary(body_err[:, k]) for k, m in enumerate(moving)},
            object_position_error_final_m={m[2]: (float(body_err[min(index, n - 2), k]) if n > 1 else None)
                                           for k, m in enumerate(moving)},
            articulation_root_position_error_m={r[2]: summary(root_err[:, k]) for k, r in enumerate(roots)},
            articulation_dof_error={a[4]: summary(dof_err[:, k]) for k, a in enumerate(art_dofs)},
            palm_xyz_error_m=summary(eef_err),
            terminal_info={k: v for k, v in row_info.items() if isinstance(v, (bool, int, float, str))},
            wall_seconds=time.monotonic() - start)
        write('RESULT.json', result)
        print('WUJI1 RESULT ' + json.dumps(dict(episode=args.episode, task=task, success=result['native_success'],
              first=first_success, hold=hold_success, actions=min(executed, n), of=n,
              obj={k: (v and round(v['rms'], 4)) for k, v in result['object_position_error_m'].items()},
              root={k: (v and round(v['rms'], 4)) for k, v in result['articulation_root_position_error_m'].items()},
              dof={k: (v and round(v['rms'], 4)) for k, v in result['articulation_dof_error'].items()})), flush=True)
    except BaseException as exc:
        result['error'] = repr(exc)
        result['traceback'] = traceback.format_exc()
        write('ERROR.json', result)
        print('WUJI1 ERROR ' + repr(exc), flush=True)
        raise
    finally:
        wrapped.close()


if __name__ == '__main__':
    sys.exit(main())
