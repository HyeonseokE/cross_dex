"""Object poses and contacts of the DexJoCo-X training demos, by replaying them (RSS2027 affordance-guided, 2026-11-27).

The released episodes store robot states only. Each train episode is replayed open loop from its scene seed with the saved
native commands (the same calls as DexJoCo-X evaluation/audit_training_replay.py: load_validated_episode -> commands ->
Runtime.step), and BEFORE every control step i (= training frame i) this records
  pose      world pose of every body that is not part of the robot
  hand      contacts robot body <-> other body: step, robot body, other body, position in the other body's frame, penetration
  scene     contacts between two non-robot bodies (not world <-> world): step, body a, body b, position in a's and in b's frame
plus the replay's drift from the recorded robot states and the step the task first reports success.
geometry_<task>.pkl: the non-robot bodies' geoms (type, size, pose in the body, mesh vertices / faces) for surface sampling.
Run from the DexJoCo-X root with its reference environment:

  python <this> --data-root <training_v1> --out <dir> [--tasks a,b] [--hands x,y] [--per 50] [--workers 32]
"""
import os
os.environ.update(OPENBLAS_CORETYPE='Haswell', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl')
import argparse
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), 'evaluation')]


def robot_bodies(m, e):
    """Bodies of the arm + hand tree (the top-level body that carries the tcp site). Scene objects with their own actuated
    joints (the basket handle of pick_bucket) are not the robot."""
    roots = {int(m.body_rootid[m.site_bodyid[sid]]) for sid in e._tcp_sites.values()}
    return np.array([b > 0 and int(m.body_rootid[b]) in roots for b in range(m.nbody)])


def geometry(m, keep):
    import mujoco
    G = []
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if not keep[b] or m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        d = dict(body=b, name=m.geom(g).name, type=int(m.geom_type[g]), size=m.geom_size[g].copy(), pos=m.geom_pos[g].copy(), quat=m.geom_quat[g].copy())
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]; v0, nv, f0, nf = m.mesh_vertadr[k], m.mesh_vertnum[k], m.mesh_faceadr[k], m.mesh_facenum[k]
            d.update(vert=m.mesh_vert[v0:v0 + nv].copy(), face=m.mesh_face[f0:f0 + nf].copy())
        G.append(d)
    return G


def run(job):
    row, data_root, out = job
    import mujoco
    from runtime import Runtime, CONTRACTS
    from episode_validation import load_validated_episode
    from audit_dexlatent_validation_replay import commands, initial_error
    from collection.training_rollout import robot_state, state_error
    t0 = time.time(); bundle = Path(data_root) / 'bundle'; name = f"{row['task']}__{row['hand']}__{row['scene_id']}"
    try:
        expected, raw = load_validated_episode(bundle, row, CONTRACTS[row['task'] + '/' + row['hand']])
        with np.load(bundle / row['tensor'], allow_pickle=False) as z:
            state_mask = z['state_mask'].copy()
        rt = Runtime(row['task'], row['hand'], row['seed'], 'arm40_v1', 'native', False); m, d = rt.m, rt.d
        rob = robot_bodies(m, rt.e); keep = ~rob; keep[0] = False; ids = np.nonzero(keep)[0]; start = float(initial_error(rt, expected[0]))
        pose, hand, scene, drift, first = [], [], [], 0.0, None
        for i in range(len(raw)):
            drift = max(drift, float(state_error(robot_state(rt), expected[i], state_mask[i])))
            pose.append(np.c_[d.xpos[ids], d.xquat[ids]].astype(np.float32))
            for c in d.contact[:d.ncon]:
                a, b = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                if rob[a] and rob[b] or a == 0 and b == 0:
                    continue
                def local(body):
                    return d.xmat[body].reshape(3, 3).T @ (c.pos - d.xpos[body])
                if rob[a] or rob[b]:
                    r, o = (a, b) if rob[a] else (b, a); hand.append((i, r, o, *local(o), c.dist))
                else:
                    scene.append((i, a, b, *local(a), *local(b), c.dist))
            ok, term, trunc, _, _ = rt.step(rt.encode_action(commands(rt, raw[i])))
            if ok and first is None:
                first = i
            if term or trunc:
                break
        geo = None
        if row['scene_id'] == 'scene_000':
            geo = dict(geoms=geometry(m, keep), body_names=[m.body(int(b)).name for b in range(m.nbody)], robot=rob, keep_ids=ids, parent=m.body_parentid.copy())
        rt.close(); f = Path(out) / row['task'] / row['hand']; f.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f / f"{row['scene_id']}.npz", pose=np.array(pose), body_ids=ids, hand=np.array(hand, np.float32).reshape(-1, 7), scene=np.array(scene, np.float32).reshape(-1, 10),
                            steps=len(raw), replayed=len(pose), first_success=-1 if first is None else first, drift=drift, seed=row['seed'])
        return name, dict(ok=True, steps=len(raw), replayed=len(pose), first_success=first, drift=drift, start_error=start, hand_contacts=len(hand), scene_contacts=len(scene), seconds=time.time() - t0), geo
    except Exception as e:  # noqa: BLE001
        import traceback
        return name, dict(ok=False, error=repr(e), trace=traceback.format_exc()[-600:]), None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True); p.add_argument('--out', required=True)
    p.add_argument('--tasks', default='hammer_nail,pick_bucket,single_hand_hanoi'); p.add_argument('--hands', default='allegro,inspire,leap,linkerhand_l20,sharpa_wave,wuji,xhand')
    p.add_argument('--per', type=int, default=50); p.add_argument('--workers', type=int, default=32)
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); jobs = []
    for task in a.tasks.split(','):
        rows = json.loads((Path(a.data_root) / 'bundle/manifests' / f'{task}.json').read_text())
        for hand in a.hands.split(','):
            jobs += [(r, a.data_root, a.out) for r in rows if r['hand'] == hand and r['split'] == 'train'][:a.per]
    res = {}; t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for k, fut in enumerate(as_completed([ex.submit(run, j) for j in jobs])):
            name, r, geo = fut.result(); res[name] = r
            if geo is not None:
                pickle.dump(geo, open(out / f"geometry_{name.rsplit('__', 1)[0]}.pkl", 'wb'))
            if not r['ok'] or k % 50 == 0 or len(jobs) <= 12:
                print(k + 1, len(jobs), name, json.dumps({x: (round(y, 6) if isinstance(y, float) else y) for x, y in r.items()}), f"{time.time() - t0:.0f}s", flush=True)
    (out / 'extract.json').write_text(json.dumps(res, indent=1))
    ok = [r for r in res.values() if r['ok']]
    print('DONE episodes', len(res), 'ok', len(ok), 'success', sum(r['first_success'] is not None for r in ok), 'max drift', max([r['drift'] for r in ok], default=None), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
