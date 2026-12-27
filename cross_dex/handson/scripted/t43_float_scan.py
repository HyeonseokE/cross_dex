"""Author demos (PhysX Wuji1 states, d05_scissors_three_cuts): find episodes where the scissors rise without any hand near.
Per episode: first frame where the scissors root is >= rise_m above its start; at that frame (and the 10 frames before) the
minimum surface distance of every part of BOTH hands (palm, f1..f5; wuji1 meshes at the recorded joints/TCP) to the scissors
capsules (handles + blades). Also: table height change, rise speed, and the right-hand distance at the lift of normal demos.
Usage: python t43_float_scan.py <states root> <out.json> [--rise_m 0.02] [--far_m 0.03]"""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

import t43_author as TA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path); ap.add_argument('out', type=Path)
    ap.add_argument('--rise_m', type=float, default=0.02); ap.add_argument('--far_m', type=float, default=0.03)
    a = ap.parse_args()
    meshes = {s: TA.HandMesh('wuji1', s) for s in ('right', 'left')}
    rows = []
    for z in sorted(a.root.glob('states-*.zip')):
        for name in sorted(n[:-5] for n in zipfile.ZipFile(z).namelist() if n.endswith('.json')):
            meta, st = TA.read_episode(a.root, name)
            if meta['source_task'] != TA.SOURCE_TASK:
                continue
            S = st['physx_task_articulation_root_state'][:, 0, :7]
            h = st['physx_task_articulation_dof_position'][:, 0, 0]
            tcp = st['physx_tcp_state'][:, :, :7]
            q = st['physx_robot_joint_position']
            table = st['physx_task_rigid_body_state'][:, 0, :7]
            dz = S[:, 2] - S[0, 2]
            up = np.where(dz >= a.rise_m)[0]
            r = dict(name=name, frames=len(S), rise_frame=int(up[0]) if len(up) else None, table_dz_max=float(np.abs(table[:, 2] - table[0, 2]).max()))
            if len(up):
                i0 = int(up[0])
                d = {}
                for side, si in (('right', 0), ('left', 1)):
                    best = 9.0
                    for i in range(max(0, i0 - 10), i0 + 1):
                        c = TA.contacts(meshes[side], TA.hand20(q[i, si]), tcp[i, si], TA.T(S[i]), TA.moving_T(TA.T(S[i]), h[i]))
                        best = min(best, min(min(v['fixed'], v['moving'], v['blade']) for v in c.values()))
                    d[side] = best
                r.update(right_min_m=d['right'], left_min_m=d['left'],
                         rise_speed_mps=float((S[min(i0 + 3, len(S) - 1), 2] - S[max(i0 - 3, 0), 2]) * 30 / 6),
                         xy_shift_m=float(np.linalg.norm(S[i0, :2] - S[0, :2])))
                # the first frame any hand part is within 6 mm of the scissors
                first = None
                for i in range(0, len(S), 2):
                    for side, si in (('right', 0), ('left', 1)):
                        c = TA.contacts(meshes[side], TA.hand20(q[i, si]), tcp[i, si], TA.T(S[i]), TA.moving_T(TA.T(S[i]), h[i]))
                        if min(min(v['fixed'], v['moving'], v['blade']) for v in c.values()) < TA.CONTACT_M:
                            first = (i, side); break
                    if first:
                        break
                r['first_touch'] = first
                r['floating'] = bool(min(d.values()) > a.far_m)
            rows.append(r)
            print(name, r.get('rise_frame'), round(r.get('right_min_m', 9), 3), round(r.get('left_min_m', 9), 3), r.get('first_touch'),
                  'FLOAT' if r.get('floating') else '', flush=True)
    a.out.write_text(json.dumps(rows, indent=1))
    fl = [r['name'] for r in rows if r.get('floating')]
    print('episodes', len(rows), 'floating', len(fl), fl)


if __name__ == '__main__':
    main()
