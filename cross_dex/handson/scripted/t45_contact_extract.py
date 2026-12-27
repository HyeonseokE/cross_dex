"""Stage 2 of contact retargeting for t45 (mujoco env, no sim): Wuji1 author contacts per frame and per phase.
Usage: python t45_contact_extract.py --states <physx_wuji1_states> --episode e005600 --meshes object_meshes.npz --out <dir>
Right hand vs spoon (rigid body 2), left hand vs dutch_oven (rigid body 0). tcp side 0 = right, 1 = left (= palm link pose)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[3] / 'handson' / 'handson')); sys.path.insert(0, str(HERE.parents[3] / 'handson' / 'scripts' / 'physx_wuji1'))
from contact_retarget import HandGeom, ObjectField, extract_contacts  # noqa: E402
from states import read_episode  # noqa: E402

XML_DIR = HERE.parents[3] / 'handson' / 'handson' / 'handson' / 'sim' / 'envs' / 'xmls'
SIDES = {'right': dict(idx=0, obj='spoon', rb=2), 'left': dict(idx=1, obj='dutch_oven', rb=0)}


def T(p):
    m = np.eye(4); m[:3, :3] = R.from_quat(np.asarray(p)[[4, 5, 6, 3]]).as_matrix(); m[:3, 3] = p[:3]
    return m


def phases(st, n):
    rb = st['physx_task_rigid_body_state']
    z0 = rb[0, 2, 2]
    lift = int(np.argmax(rb[:, 2, 2] > z0 + 0.01))
    return lift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--states', required=True); ap.add_argument('--episode', default='e005600')
    ap.add_argument('--meshes', required=True); ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--hand', default='wuji1')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta, st = read_episode(a.states, a.episode)
    M = np.load(a.meshes)
    n = len(st['physx_tcp_state'])
    lift = phases(st, n)
    res = dict(episode=a.episode, frames=n, lift_frame=lift, sides={})
    for side, cfg in SIDES.items():
        hand = HandGeom(a.hand, side, XML_DIR)
        field = ObjectField(M[f"{cfg['obj']}_V"].astype(np.float64), M[f"{cfg['obj']}_F"])
        q = st['physx_robot_joint_position'][:, cfg['idx'], 7:].reshape(-1, 4, 5).transpose(0, 2, 1).reshape(-1, 20)
        frames = []
        for i in range(n):
            rows = extract_contacts(hand, q[i], T(st['physx_tcp_state'][i, cfg['idx'], :7]), T(st['physx_task_rigid_body_state'][i, cfg['rb'], :7]), field)
            frames.append([dict(part=r['part'], seg=r['segment'], kind=r['kind'], d=round(r['dist'], 4), sd=round(r['signed'], 4), n=r['n_pts'],
                                link_pt=np.round(r['link_pt'], 4).tolist(), obj_pt=np.round(r['obj_pt'], 4).tolist(),
                                nrm=np.round(r['obj_normal'], 3).tolist()) for r in rows])
        res['sides'][side] = dict(object=cfg['obj'], frames=frames)
        nc = [sum(r['kind'] == 'contact' for r in f) for f in frames]
        print(side, cfg['obj'], 'contact parts per frame: every 10th', nc[::10], flush=True)
    (a.out / f'contacts_{a.episode}.json').write_text(json.dumps(res))
    print('lift frame', lift, 'T45 CONTACT EXTRACT DONE', flush=True)


if __name__ == '__main__':
    main()
