"""Similarity of collected t43 episodes to the paired author demo of the same layout (numbers for the manifest / paper).
  python t43_similarity.py --raws raws.json --refs author_t43_refs.json --out raws_sim.json
Per episode (ours vs author, same layout): frames; lift frame; frame of the 1st / 3rd completed cut; scissors pose at the
1st completed cut (position / orientation difference in the world); scissors motion on the table before the lift
(path, yaw change); number of cuts. The author series come from t43_refs.py (scissors pose and hinge per frame)."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R


def rot(q):       # wxyz
    return R.from_quat(np.asarray(q, float)[..., [1, 2, 3, 0]])


def table_move(P, lift):
    P = np.asarray(P, float)[:max(lift, 1) + 1]
    path = float(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1).sum()) if len(P) > 1 else 0.0
    yaw = float((rot(P[-1, 3:7]) * rot(P[0, 3:7]).inv()).as_euler('zyx', degrees=True)[0])
    return path, yaw


def one(r, refs):
    d = Path(r['raw']); m, z = json.loads((d / 'raw.json').read_text()), np.load(d / 'raw.npz')
    a = refs[m['episode']]
    S = z['physx_task_articulation_root_state'][:, 0, :7]
    fl = z['task_flags']
    lift = int(np.argmax(fl[:, 1] > 0)); cuts = [int(np.argmax(fl[:, 0] >= c)) for c in (1, 2, 3)]
    A = np.asarray(a['scissors'], float); cyc = a['cycles']
    out = dict(frames=int(m['frames']), author_frames=int(a['frames']), frames_ratio=round(m['frames'] / a['frames'], 2),
               lift_frame=lift, author_lift_frame=int(a['lift']), cut_frames=cuts, author_cut_frames=[int(c[1]) for c in cyc],
               author_cuts=int(a['n_cycles']))
    if cyc:
        ta = min(int(cyc[0][1]), len(A) - 1)
        out.update(first_cut_pos_diff_m=round(float(np.linalg.norm(S[cuts[0], :3] - A[ta, :3])), 3),
                   first_cut_rot_diff_deg=round(float(np.degrees((rot(S[cuts[0], 3:7]) * rot(A[ta, 3:7]).inv()).magnitude())), 1))
    p, y = table_move(S, lift); pa, ya = table_move(A, int(a['lift']))
    out.update(table_path_m=round(p, 3), table_yaw_deg=round(y, 1), author_table_path_m=round(pa, 3), author_table_yaw_deg=round(ya, 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raws', required=True); ap.add_argument('--refs', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    refs = json.loads(Path(a.refs).read_text())
    raws = json.loads(Path(a.raws).read_text())
    for r in raws:
        r['similarity'] = one(r, refs)
    Path(a.out).write_text(json.dumps(raws))
    S = [r['similarity'] for r in raws]
    med = lambda k: float(np.median([s[k] for s in S if k in s]))  # noqa: E731
    print(json.dumps(dict(n=len(S), **{k: med(k) for k in ('frames', 'author_frames', 'frames_ratio', 'lift_frame', 'author_lift_frame',
                                                           'first_cut_pos_diff_m', 'first_cut_rot_diff_deg', 'table_path_m',
                                                           'author_table_path_m', 'table_yaw_deg', 'author_table_yaw_deg')},
                          le_260=int(sum(s['frames'] <= 260 for s in S)))))


if __name__ == '__main__':
    main()
