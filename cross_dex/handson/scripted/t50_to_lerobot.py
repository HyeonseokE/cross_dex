"""raw t50 recordings (t50_skill.py record_raw) -> LeRobot v2.1 set with the columns and metadata of the public wuji1 PhysX set.
Format taken from amp7 evodex skills/to_lerobot.py.
  build    python t50_to_lerobot.py build   --out <new dir> --ref <existing set> --raws raws.json
  replace  python t50_to_lerobot.py replace --out <new dir> --ref <existing set> --raws raws.json   copy of <ref> with single
           episodes exchanged (matched by reference_wuji1_episode); <ref> itself is never written
raws.json: [{"raw": <dir with raw.npz + raw.json>, "ref_ep": 9575, "skill_parameters": {...}, "generated_by": "..."}]"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as R

PROMPT = 'Grasp the spray bottle and aim it at the plant before pressing, then press the sprayer so that the water lands on the plant or its soil.'
TASK_INDEX, SOURCE_TASK = 92, 'c04_water_plant'
DEMOS = None
NOT_STATE = ('command_tcp_pose', 'command_hand', 'pose_commanded', 'stage')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pose6(T):
    return np.concatenate([T[..., :3], R.from_quat(T[..., [4, 5, 6, 3]].reshape(-1, 4)).as_rotvec().reshape(*T.shape[:-1], 3)], -1)


def dumps(rows):
    return ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows)


def lines(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def write_parquet(p, S, A, e, start):
    n = len(S)
    fsl = lambda X: pa.FixedSizeListArray.from_arrays(pa.array(X.reshape(-1), pa.float32()), 52)  # noqa: E731
    p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({'observation.state': fsl(S), 'action': fsl(A), 'timestamp': pa.array((np.arange(n) / 30).astype(np.float32)),
                             'frame_index': pa.array(np.arange(n)), 'episode_index': pa.array(np.full(n, e)), 'index': pa.array(np.arange(start, start + n)),
                             'task_index': pa.array(np.full(n, TASK_INDEX))}), p)


def at_pull(z):
    """tilt of the bottle and nozzle - plant distance when the trigger is first pulled (evodex human_check50)"""
    t = z['physx_task_articulation_dof_position'][:, 0, 0]
    i = int(np.argmax(t > .3)) if (t > .3).any() else len(t) - 1
    s, p = z['physx_task_articulation_root_state'][i, 0], z['physx_task_rigid_body_state'][i, 1]
    m = R.from_quat(s[[4, 5, 6, 3]])
    n = s[:3] + m.apply([0, .076, .072])
    return i, s, dict(tilt_deg=float(np.degrees(np.arcsin(np.clip(m.apply([0, 1, 0])[2], -1, 1)))), nozzle_plant_cm=float(100 * np.linalg.norm(n[:2] - p[:2])))


def to_reference(z, demos, ep):
    """bottle pose at the pull against the author demo of the same layout"""
    k = [str(x) for x in demos['ep']].index(f'e{ep:06d}'); q = slice(int(demos['off'][k]), int(demos['off'][k + 1]))
    sp, tr, pl = demos['spray'][q], demos['trig'][q], demos['plant0'][k]
    h, (_i, s, v) = sp[int(np.argmax(tr > .3))], at_pull(z)
    m = R.from_quat(h[[4, 5, 6, 3]]); n = h[:3] + m.apply([0, .076, .072])
    ref = dict(tilt_deg=float(np.degrees(np.arcsin(np.clip(m.apply([0, 1, 0])[2], -1, 1)))), nozzle_plant_cm=float(100 * np.linalg.norm(n[:2] - pl[:2])))
    return dict(human_like=bool(20 <= v['tilt_deg'] <= 60 and 7 <= v['nozzle_plant_cm'] <= 18), reference=ref,
                to_reference_mm=float(1e3 * np.linalg.norm(s[:3] - h[:3])), to_reference_deg=float(np.degrees((R.from_quat(s[[4, 5, 6, 3]]) * m.inv()).magnitude())))


def episode(r, e, start, out, states):
    """writes one episode; returns the rows of episodes / stats / source_manifest"""
    d = Path(r['raw']); m, z = json.loads((d / 'raw.json').read_text()), np.load(d / 'raw.npz')
    assert m['success'], d
    n, S, A = m['frames'], [], []
    assert n <= 417, (d, n)
    for s, side in enumerate(('right', 'left')):
        ix = [m['robot_joint_names'][side].index(j) for j in m['hand_control_order'][side]]
        S.append(np.c_[pose6(z['physx_tcp_state'][:, s, :7]), z['physx_robot_joint_position'][:, s][:, ix]])
        A.append(np.c_[pose6(z['command_tcp_pose'][:, s]), z['command_hand'][:, s]])
    S, A = np.concatenate(S, 1).astype(np.float32), np.concatenate(A, 1).astype(np.float32)
    A[:, 26:] = S[:, 26:]                      # inactive left side: measured_state_hold, as in the wuji1 set
    assert S.shape == A.shape == (n, 52) and np.isfinite(S).all() and np.isfinite(A).all()
    dp = f'data/chunk-000/episode_{e:06d}.parquet'
    write_parquet(out / dp, S, A, e, start)
    sd = out / states; sd.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(sd / f'e{e:06d}.npz', **{k: z[k] for k in z.files if k not in NOT_STATE})
    uid = hashlib.sha256((sha(d / 'raw.npz') + json.dumps(r.get('skill_parameters'), sort_keys=True)).encode()).hexdigest()
    (sd / f'e{e:06d}.json').write_text(json.dumps(dict(
        articulation_dof_names=m['articulation_dof_names'], articulation_names=m['articulation_names'], control_dt=m['control_dt'], episode_index=e,
        episode_uid=uid, fps=30, frames=n, n_substeps=m['n_substeps'], npz_sha256=sha(sd / f'e{e:06d}.npz'), physics_dt=m['physics_dt'],
        rigid_body_names=m['rigid_body_names'], rigid_body_sources=m['rigid_body_sources'], robot_joint_names=m['robot_joint_names'],
        robot_sides=['right', 'left'], source_task=SOURCE_TASK,
        state_layout=['position_xyz', 'quaternion_wxyz', 'linear_velocity_xyz', 'angular_velocity_xyz']), indent=2) + '\n')
    st = lambda X: dict(mean=X.astype(float).mean(0).tolist(), std=X.astype(float).std(0).tolist(), min=X.astype(float).min(0).tolist(),  # noqa: E731
                        max=X.astype(float).max(0).tolist(), count=[n])
    src = dict(representation='world_palm_command_eef52_v1', source_task=SOURCE_TASK, core_task=m['task'], video_paths={}, active_sides=['right'],
               inactive_side_target='measured_state_hold', next_actual_state_used_as_target=False,
               action_source='next_physx_command_tcp_pose+next_physx_command_hand', pose_commanded_counts=[n, 0],   # left side is only held (its command is replaced by the measured state above)
               frames=n, fps=30, episode_index=e, prompt=PROMPT, parquet_sha256=sha(out / dp), episode_uid=uid, split='train', data_path=dp,
               hand_type=m['hand_type'], generated_by=r['generated_by'], reference_wuji1_episode=r['ref_ep'], reset_seed=m['reset_seed'],
               construction_seed=m['construction_seed'], skill_parameters=r.get('skill_parameters'), stage_per_frame=z['stage'].tolist(),
               at_pull=dict(at_pull(z)[2], **(to_reference(z, DEMOS, r['ref_ep']) if DEMOS is not None else {})), render_passes_per_view=0, environment_class=m['environment_class'],
               spin_deg=r.get('spin_deg', m.get('spin_deg', 0.0)), turn=r.get('turn', m.get('turn')), attempts=r.get('attempts'), **(r.get('extra') or {}))
    return n, dict(episode_index=e, tasks=[PROMPT], length=n), dict(episode_index=e, stats={'observation.state': st(S), 'action': st(A)}), src


def check(out, states):
    """every file against the metadata; returns the number of frames"""
    src, eps, tot = lines(out / 'source_manifest.jsonl'), lines(out / 'meta/episodes.jsonl'), 0
    for s, p in zip(src, eps):
        t = pq.read_table(out / s['data_path'])
        j = json.loads((out / states / f"e{s['episode_index']:06d}.json").read_text())
        z = np.load(out / states / f"e{s['episode_index']:06d}.npz")
        ix = t['index'].to_numpy()
        assert len(t) == s['frames'] == p['length'] == j['frames'] == len(z['physx_tcp_state']) <= 417, s['episode_index']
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
    ap.add_argument('mode', choices=['build', 'replace'])
    for k in ('--out', '--ref', '--raws'):
        ap.add_argument(k, required=True, type=Path)
    ap.add_argument('--demos', type=Path, help='demos_wuji1.npz (t50_demos.py): pull pose against the author')
    a = ap.parse_args()
    global DEMOS
    DEMOS = {k: v for k, v in np.load(a.demos).items()} if a.demos else None
    assert not a.out.exists(), a.out
    raws, E, T, M, tot = json.loads(a.raws.read_text()), [], [], [], 0
    info = json.loads((a.ref / 'meta/info.json').read_text())
    if a.mode == 'replace':
        shutil.copytree(a.ref, a.out)
        states = next(a.out.glob('physx_*_states')).name
        new = {r.get('replaces', r['ref_ep']): r for r in raws}      # replaces: another layout takes the place of this one
        old = zip(lines(a.ref / 'meta/episodes.jsonl'), lines(a.ref / 'meta/episodes_stats.jsonl'), lines(a.ref / 'source_manifest.jsonl'))
        for e, (p, st, s) in enumerate(old):
            if s['reference_wuji1_episode'] in new:
                n, p, st, s = episode(new.pop(s['reference_wuji1_episode']), e, tot, a.out, states)
            else:
                n, f = p['length'], a.out / s['data_path']
                t = pq.read_table(f)
                if t['index'][0].as_py() != tot:        # frames shift after an exchanged episode
                    t = t.set_column(t.schema.get_field_index('index'), 'index', pa.array(np.arange(tot, tot + n)))
                    pq.write_table(t, f)
                    s['parquet_sha256'] = sha(f)
            E.append(p); T.append(st); M.append(s); tot += n
        assert not new, new
    else:
        a.out.mkdir(parents=True)
        for d in ('code', 'language'):
            shutil.copytree(a.ref / d, a.out / d)
        (a.out / 'meta').mkdir()
        for f in ('handson_policy_schema.json', 'tasks.jsonl'):
            shutil.copy2(a.ref / 'meta' / f, a.out / 'meta' / f)
        m = json.loads((Path(raws[0]['raw']) / 'raw.json').read_text())
        states = f"physx_{m['hand_type']}_states"
        for e, r in enumerate(raws):
            n, p, st, s = episode(r, e, tot, a.out, states)
            E.append(p); T.append(st); M.append(s); tot += n
        info.update(robot_type=f"rokae_{m['hand_type']}", total_episodes=len(raws), splits={'train': f'0:{len(raws)}'}, hand_control_joint_names=m['hand_control_order'])
        (a.out / 'meta/splits.json').write_text(json.dumps(dict(train=list(range(len(raws))), validation=[]), indent=2) + '\n')
    info['total_frames'] = tot
    (a.out / 'meta/info.json').write_text(json.dumps(info, indent=2, ensure_ascii=False) + '\n')
    for f, X in (('meta/episodes.jsonl', E), ('meta/episodes_stats.jsonl', T), ('source_manifest.jsonl', M)):
        (a.out / f).write_text(dumps(X))
    print('WROTE', a.out, 'episodes, frames', check(a.out, states), 'median length', int(np.median([p['length'] for p in E])))


if __name__ == '__main__':
    main()
