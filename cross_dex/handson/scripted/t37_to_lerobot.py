"""raw t37 recordings (t37_raw.RawRecorder) -> LeRobot v2.1 set with the columns and metadata of the public wuji1 PhysX set (as t45_to_lerobot.py: two hands).
  python t37_to_lerobot.py --out <new dir> --ref <existing set of the same format (code/, language/, schema)> --raws raws.json        the set
  python t37_to_lerobot.py --pool <dir> --raws raws.json        states of single demos for the renderer, each under its own fixed number ("id"); known ones are kept, new ones added
raws.json: [{"raw": <dir with raw.npz + raw.json>, "ref_ep": 5953, "id": 59531, "demo_of_layout": 1, "skill_parameters": {...}, "generated_by": "...", "attempts": n, ...}]   (order = episode order)"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from t50_to_lerobot import dumps, lines, pose6, sha, write_parquet  # noqa: F401
import pyarrow.parquet as pq

PROMPT = 'Hold the water bottle with the left hand. Brush its lower, middle, then upper bands with the right hand. Release both objects, leaving the bottle upright and stable.'
TASK_INDEX, SOURCE_TASK, MAX_FRAMES = 16, 'b320_hs005_sink_bottle_stabilized_scrub', 1350      # as in the public set (meta/tasks.jsonl); frames: the task's 45 s
# the 121 state columns of the public wuji1 PhysX states of this task (checked against the first frame of e005953: equal but for the hand and the settling of the objects)
HS = ('bottle_pose', 'brush_pose', 'sink_pose', 'body_velocities', 'role_contacts', 'brush_contact', 'coverage_mask', 'order_state', 'path_length', 'release_state', 'stability_state', 'stage', 'reset_parameters', 'valid')
STATE121 = ('tcp_pose', 'gripper_pose', *(f'hs005_{k}' for k in HS), 'table_delta_height')
STATE121_W = [14, 32, 7, 7, 7, 12, 6, 4, 3, 4, 1, 3, 4, 6, 9, 1, 1]
NOT_STATE = ('command_tcp_pose', 'command_hand', 'pose_commanded', 'stage', 'task_flags')


def read(r):
    """raw recording -> (its json, arrays with the 121 public state columns), checked: all bands, way, released, objects where they belong"""
    d = Path(r['raw'])
    d = d if (d / 'raw.npz').exists() else next(d.glob('*/e*/raw.npz')).parent      # the folder of the run is enough
    m, z = json.loads((d / 'raw.json').read_text()), dict(np.load(d / 'raw.npz'))
    assert m['success'] and m['task'] == 't37_scrub_bottle' and m['episode'] == f"e{r['ref_ep']:06d}", d
    if z['state'].shape[1] != 121:            # the recorder keeps every state key of the env
        off, at = 0, {}
        for k, w in m['state_keys']:
            at[k] = (off, off + w); off += w
        assert off == z['state'].shape[1] and [at[k][1] - at[k][0] for k in STATE121] == STATE121_W, d
        z['state'] = np.concatenate([z['state'][:, at[k][0]:at[k][1]] for k in STATE121], 1)
    n, fl, F = m['frames'], z['task_flags'], m['task_flag_names']; g = lambda k: fl[:, F.index(k)]  # noqa: E731
    assert n <= MAX_FRAMES and z['state'].shape == (n, 121) and g('progress')[-1] == 3 and g('path_mm')[-1] >= 80 and g('release_seen')[-1] == 1 and not g('scrub_touch')[-1] and not g('left_touch')[-1], (d, n, fl[-1])
    b = z['physx_task_rigid_body_state']    # order bottle, brush, table: the bottle stands (up axis within 5 deg at the end), the brush is lifted
    assert b.shape[1] == 3 and [x.split('/')[-1] for x in m['rigid_body_names']] == ['Bottle', 'Brush', 'table'] and np.ptp(b[:, 1, 2]) > .05, d
    q = b[-1, 0, 3:7]; assert 1 - 2 * (q[1] ** 2 + q[2] ** 2) > .996, (d, q)
    return d, m, z, g


def write_states(sd, e, d, m, z, uid):
    sd.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(sd / f'e{e:06d}.npz', **{k: z[k] for k in z if k not in NOT_STATE})
    (sd / f'e{e:06d}.json').write_text(json.dumps(dict(
        articulation_dof_names=m['articulation_dof_names'], articulation_names=m['articulation_names'], control_dt=m['control_dt'], episode_index=e,
        episode_uid=uid, fps=30, frames=m['frames'], n_substeps=m['n_substeps'], npz_sha256=sha(sd / f'e{e:06d}.npz'), physics_dt=m['physics_dt'],
        rigid_body_names=m['rigid_body_names'], rigid_body_sources=m['rigid_body_sources'], robot_joint_names=m['robot_joint_names'],
        robot_sides=['right', 'left'], source_task=SOURCE_TASK,
        state_layout=['position_xyz', 'quaternion_wxyz', 'linear_velocity_xyz', 'angular_velocity_xyz']), indent=2) + '\n')


def uid_of(d, r):
    return hashlib.sha256((sha(d / 'raw.npz') + json.dumps(r.get('skill_parameters'), sort_keys=True)).encode()).hexdigest()


def pool(out, raws):
    """states of single demos under fixed numbers, for render_dataset.py; the numbers do not depend on the final choice"""
    out.mkdir(parents=True, exist_ok=True); f = out / 'source_manifest.jsonl'; have = {x['episode_index']: x for x in lines(f)} if f.exists() else {}; new = 0
    for r in raws:
        if r['id'] in have:
            assert have[r['id']]['raw'] == r['raw'], (r['id'], r['raw'], have[r['id']]['raw'])
            continue
        d, m, z, _ = read(r)
        write_states(out / f"physx_{m['hand_type']}_states", r['id'], d, m, z, uid_of(d, r))
        with open(f, 'a') as h:
            h.write(json.dumps(dict(episode_index=r['id'], reference_wuji1_episode=r['ref_ep'], raw=r['raw'], frames=m['frames'])) + '\n')
        new += 1
    print('POOL', out, 'new', new, 'all', len(have) + new)


def episode(r, e, start, out, states):
    d, m, z, g = read(r); n, S, A, b = m['frames'], [], [], z['physx_task_rigid_body_state']
    for s, side in enumerate(('right', 'left')):
        ix = [m['robot_joint_names'][side].index(j) for j in m['hand_control_order'][side]]
        S.append(np.c_[pose6(z['physx_tcp_state'][:, s, :7]), z['physx_robot_joint_position'][:, s][:, ix]])
        A.append(np.c_[pose6(z['command_tcp_pose'][:, s]), z['command_hand'][:, s]])
    S, A = np.concatenate(S, 1).astype(np.float32), np.concatenate(A, 1).astype(np.float32)
    assert S.shape == A.shape == (n, 52) and np.isfinite(S).all() and np.isfinite(A).all()
    dp = f'data/chunk-000/episode_{e:06d}.parquet'
    write_parquet(out / dp, S, A, e, start)
    t = pq.read_table(out / dp)              # task index of this task (write_parquet of t50 writes its own)
    if 'task_index' in t.column_names and t['task_index'][0].as_py() != TASK_INDEX:
        import pyarrow as pa
        t = t.set_column(t.schema.get_field_index('task_index'), 'task_index', pa.array(np.full(n, TASK_INDEX)))
        pq.write_table(t, out / dp)
    uid = uid_of(d, r)
    write_states(out / states, e, d, m, z, uid)
    st = lambda X: dict(mean=X.astype(float).mean(0).tolist(), std=X.astype(float).std(0).tolist(), min=X.astype(float).min(0).tolist(),  # noqa: E731
                        max=X.astype(float).max(0).tolist(), count=[n])
    src = dict(representation='world_palm_command_eef52_v1', source_task=SOURCE_TASK, core_task=m['task'], video_paths={}, active_sides=['right', 'left'],
               inactive_side_target='measured_state_hold', next_actual_state_used_as_target=False,
               action_source='next_physx_command_tcp_pose+next_physx_command_hand', pose_commanded_counts=[int(x) for x in np.asarray(z['pose_commanded']).reshape(n, -1).sum(0)[:2]],
               frames=n, fps=30, episode_index=e, prompt=PROMPT, parquet_sha256=sha(out / dp), episode_uid=uid, split='train', data_path=dp,
               hand_type=m['hand_type'], generated_by=r['generated_by'], reference_wuji1_episode=r['ref_ep'], reset_seed=m['reset_seed'],
               construction_seed=m.get('construction_seed'), skill_parameters=r.get('skill_parameters'), stage_per_frame=z['stage'].tolist(),
               lift_frame=int(np.argmax(b[:, 1, 2] > b[0, 1, 2] + .02)), left_contact_frame=int(np.argmax(g('left_touch') > 0)), scrub_frame=int(np.argmax(g('scrub_touch') > 0)),
               scrub_path_mm=int(g('path_mm')[-1]), demo_of_layout=r.get('demo_of_layout', 1), judge=m.get('judge'),
               render_passes_per_view=0, environment_class=m['environment_class'], attempts=r.get('attempts'), similarity=r.get('similarity'))
    return n, dict(episode_index=e, tasks=[PROMPT], length=n), dict(episode_index=e, stats={'observation.state': st(S), 'action': st(A)}), src


def check(out, states):
    src, eps, tot = lines(out / 'source_manifest.jsonl'), lines(out / 'meta/episodes.jsonl'), 0
    for s, p in zip(src, eps):
        t = pq.read_table(out / s['data_path'])
        j = json.loads((out / states / f"e{s['episode_index']:06d}.json").read_text())
        z = np.load(out / states / f"e{s['episode_index']:06d}.npz")
        ix = t['index'].to_numpy()
        assert len(t) == s['frames'] == p['length'] == j['frames'] == len(z['physx_tcp_state']) <= MAX_FRAMES, s['episode_index']
        assert ix[0] == tot and ix[-1] == tot + len(t) - 1 and set(t['episode_index'].to_pylist()) == {s['episode_index']}
        assert sha(out / s['data_path']) == s['parquet_sha256'] and sha(out / states / f"e{s['episode_index']:06d}.npz") == j['npz_sha256']
        q = np.array(t['observation.state'].to_pylist())
        assert np.abs(q[:, :3] - z['physx_tcp_state'][:, 0, :3]).max() < 1e-5
        tot += len(t)
    info = json.loads((out / 'meta/info.json').read_text())
    assert info['total_frames'] == tot and info['total_episodes'] == len(src) == len(eps)
    return len(src), tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raws', required=True, type=Path)
    for k in ('--out', '--ref', '--pool'):
        ap.add_argument(k, type=Path)
    a = ap.parse_args()
    if a.pool:
        return pool(a.pool, json.loads(a.raws.read_text()))
    assert not a.out.exists(), a.out
    raws, E, T, M, tot = json.loads(a.raws.read_text()), [], [], [], 0
    info = json.loads((a.ref / 'meta/info.json').read_text())
    a.out.mkdir(parents=True)
    for d in ('code', 'language'):
        shutil.copytree(a.ref / d, a.out / d)
    (a.out / 'meta').mkdir()
    shutil.copy2(a.ref / 'meta/handson_policy_schema.json', a.out / 'meta/handson_policy_schema.json')
    (a.out / 'meta/tasks.jsonl').write_text(json.dumps(dict(task_index=TASK_INDEX, task=PROMPT)) + '\n')
    m = read(raws[0])[1]
    states = f"physx_{m['hand_type']}_states"
    for e, r in enumerate(raws):
        n, p, st, s = episode(r, e, tot, a.out, states)
        E.append(p); T.append(st); M.append(s); tot += n
    info.update(robot_type=f"rokae_{m['hand_type']}", total_episodes=len(raws), splits={'train': f'0:{len(raws)}'},
                hand_control_joint_names=m['hand_control_order'], total_frames=tot)
    (a.out / 'meta/splits.json').write_text(json.dumps(dict(train=list(range(len(raws))), validation=[]), indent=2) + '\n')
    (a.out / 'meta/info.json').write_text(json.dumps(info, indent=2, ensure_ascii=False) + '\n')
    for f, X in (('meta/episodes.jsonl', E), ('meta/episodes_stats.jsonl', T), ('source_manifest.jsonl', M)):
        (a.out / f).write_text(dumps(X))
    print('WROTE', a.out, 'episodes, frames', check(a.out, states), 'median length', int(np.median([p['length'] for p in E])))


if __name__ == '__main__':
    main()
