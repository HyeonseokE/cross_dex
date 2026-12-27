"""raw t45 recordings (t45_raw.RawRecorder) -> LeRobot v2.1 set with the columns and metadata of the public wuji1 PhysX set
(same layout as t50_to_lerobot.py: data/, meta/, physx_<hand>_states/, source_manifest.jsonl).
  python t45_to_lerobot.py --out <new dir> --ref <existing set of the same format (code/, language/, schema)> --raws raws.json
raws.json: [{"raw": <dir with raw.npz + raw.json>, "ref_ep": 5668, "skill_parameters": {...}, "generated_by": "...",
             "attempts": [...], "similarity": {...}}]   (order = episode order)"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from t50_to_lerobot import check as _check_unused, dumps, lines, pose6, sha, write_parquet  # noqa: F401
import pyarrow.parquet as pq

PROMPT = 'Hold the open pot with the left hand and stir with the right-hand spoon through the six ordered checkpoints and over 650 degrees.'
TASK_INDEX, SOURCE_TASK, MAX_FRAMES = 13, 'b320_dutch_oven_stabilized_stirring', 1200      # as in the public set; frames: the task's 40 s
NOT_STATE = ('command_tcp_pose', 'command_hand', 'pose_commanded', 'stage', 'task_flags')


def episode(r, e, start, out, states):
    d = Path(r['raw']); m, z = json.loads((d / 'raw.json').read_text()), np.load(d / 'raw.npz')
    assert m['success'], d
    n, S, A = m['frames'], [], []
    fl = z['task_flags']                    # stir_deg, sectors, left_holds, right_touched, all_sectors, over_650_deg, pot_still, drift (mm)
    assert n <= MAX_FRAMES and z['state'].shape == (n, 123) and fl[-1, 2:7].all() and fl[-1, 0] >= 650 and fl[-1, 1] == 6, (d, n, fl[-1])
    b = z['physx_task_rigid_body_state']    # order pot, lid, spoon: the pot stands near (-0.2, 0.1), the lid at (0.13, 0.36), the spoon is lifted
    assert b.shape[1] == 3 and b[0, 1, 0] > 0 and np.ptp(b[:, 2, 2]) > .08 > np.ptp(b[:, 0, 2]), d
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
    sd = out / states; sd.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(sd / f'e{e:06d}.npz', **{k: z[k] for k in z.files if k not in NOT_STATE})
    import hashlib
    uid = hashlib.sha256((sha(d / 'raw.npz') + json.dumps(r.get('skill_parameters'), sort_keys=True)).encode()).hexdigest()
    (sd / f'e{e:06d}.json').write_text(json.dumps(dict(
        articulation_dof_names=m['articulation_dof_names'], articulation_names=m['articulation_names'], control_dt=m['control_dt'], episode_index=e,
        episode_uid=uid, fps=30, frames=n, n_substeps=m['n_substeps'], npz_sha256=sha(sd / f'e{e:06d}.npz'), physics_dt=m['physics_dt'],
        rigid_body_names=m['rigid_body_names'], rigid_body_sources=m['rigid_body_sources'], robot_joint_names=m['robot_joint_names'],
        robot_sides=['right', 'left'], source_task=SOURCE_TASK,
        state_layout=['position_xyz', 'quaternion_wxyz', 'linear_velocity_xyz', 'angular_velocity_xyz']), indent=2) + '\n')
    st = lambda X: dict(mean=X.astype(float).mean(0).tolist(), std=X.astype(float).std(0).tolist(), min=X.astype(float).min(0).tolist(),  # noqa: E731
                        max=X.astype(float).max(0).tolist(), count=[n])
    src = dict(representation='world_palm_command_eef52_v1', source_task=SOURCE_TASK, core_task=m['task'], video_paths={}, active_sides=['right', 'left'],
               inactive_side_target='measured_state_hold', next_actual_state_used_as_target=False,
               action_source='next_physx_command_tcp_pose+next_physx_command_hand', pose_commanded_counts=[int(x) for x in np.asarray(z['pose_commanded']).reshape(n, -1).sum(0)[:2]],
               frames=n, fps=30, episode_index=e, prompt=PROMPT, parquet_sha256=sha(out / dp), episode_uid=uid, split='train', data_path=dp,
               hand_type=m['hand_type'], generated_by=r['generated_by'], reference_wuji1_episode=r['ref_ep'], reset_seed=m['reset_seed'],
               construction_seed=m['construction_seed'], skill_parameters=r.get('skill_parameters'), stage_per_frame=z['stage'].tolist(),
               lift_frame=int(np.argmax(b[:, 2, 2] > b[0, 2, 2] + .01)), left_contact_frame=int(np.argmax(fl[:, 2] > 0)),
               stir_deg=int(fl[-1, 0]), pot_drift_mm=int(fl[:, 7].max()),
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
    for k in ('--out', '--ref', '--raws'):
        ap.add_argument(k, required=True, type=Path)
    a = ap.parse_args()
    assert not a.out.exists(), a.out
    raws, E, T, M, tot = json.loads(a.raws.read_text()), [], [], [], 0
    info = json.loads((a.ref / 'meta/info.json').read_text())
    a.out.mkdir(parents=True)
    for d in ('code', 'language'):
        shutil.copytree(a.ref / d, a.out / d)
    (a.out / 'meta').mkdir()
    shutil.copy2(a.ref / 'meta/handson_policy_schema.json', a.out / 'meta/handson_policy_schema.json')
    (a.out / 'meta/tasks.jsonl').write_text(json.dumps(dict(task_index=TASK_INDEX, task=PROMPT)) + '\n')
    m = json.loads((Path(raws[0]['raw']) / 'raw.json').read_text())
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
