"""Phase table + images from contacts_<ep>.json (t45_contact_extract.py output).
Usage: python t45_contact_table.py --contacts contacts_e005600.json --states <dir> --meshes object_meshes.npz --out <dir>"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / 'handson' / 'scripts' / 'physx_wuji1'))
from states import read_episode  # noqa: E402


def windows(st, lift):
    rb = st['physx_task_rigid_body_state']
    n = len(rb)
    head = rb[:, 2, :3] + np.einsum('nij,j->ni', R.from_quat(rb[:, 2, [4, 5, 6, 3]]).as_matrix(), [0, 0, -0.10])
    rel = head - rb[:, 0, :3]
    ok = (np.linalg.norm(rel[:, :2], axis=1) < 0.12) & (np.abs(rel[:, 2]) < 0.16)
    stir = lift + int(np.argmax(ok[lift:])) if ok[lift:].any() else n
    return stir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--contacts', required=True); ap.add_argument('--states', required=True)
    ap.add_argument('--meshes', required=True); ap.add_argument('--out', required=True, type=Path)
    a = ap.parse_args()
    C = json.loads(Path(a.contacts).read_text())
    _, st = read_episode(a.states, C['episode'])
    lift, n = C['lift_frame'], C['frames']
    stir = windows(st, lift)
    summary = dict(episode=C['episode'], lift_frame=lift, stir_start=stir, sides={})
    for side, S in C['sides'].items():
        fr = S['frames']
        first = next((i for i, f in enumerate(fr) if any(r['kind'] == 'contact' for r in f)), n)
        if side == 'right':
            W = dict(approach=(0, first), grasp=(first, lift), carry=(lift, stir), stir=(stir, n))
        else:
            W = dict(approach=(0, first), hold=(first, n))
        tab = {}
        for ph, (s, e) in W.items():
            if e <= s:
                continue
            agg = defaultdict(list)
            for f in fr[s:e]:
                for r in f:
                    agg[r['seg']].append(r)
            rows = {}
            for seg, rs in agg.items():
                frames_c = len({id(x) for x in rs if x['kind'] == 'contact'})
                cont = [x for x in rs if x['kind'] == 'contact'] or rs
                P = np.array([x['obj_pt'] for x in cont])
                rows[seg] = dict(contact_frac=round(sum(x['kind'] == 'contact' for x in rs) / (e - s), 2),
                                 near_frac=round(len(rs) / (e - s), 2), d_med_mm=round(1000 * float(np.median([x['d'] for x in rs])), 1),
                                 obj_pt_med=np.round(np.median(P, 0), 3).tolist(), obj_pt_iqr_mm=round(1000 * float(np.mean(np.subtract(*np.percentile(P, [75, 25], 0)))), 1),
                                 link_pt_med=np.round(np.median([x['link_pt'] for x in cont], 0), 3).tolist())
            tab[ph] = dict(frames=[s, e], parts=dict(sorted(rows.items(), key=lambda kv: -kv[1]['contact_frac'])))
        summary['sides'][side] = dict(object=S['object'], first_contact=first, phases=tab)
        print(f'== {side} ({S["object"]}) first contact {first}, lift {lift}, stir {stir}')
        for ph, t in tab.items():
            print(f'  [{ph} {t["frames"][0]}-{t["frames"][1]}]')
            for seg, r in t['parts'].items():
                if r['contact_frac'] >= 0.2 or r['near_frac'] >= 0.5:
                    print(f'    {seg:16s} contact {r["contact_frac"]:.2f} near {r["near_frac"]:.2f} d {r["d_med_mm"]:5.1f}mm obj {r["obj_pt_med"]} iqr {r["obj_pt_iqr_mm"]}mm')
    (a.out / f'contact_table_{C["episode"]}.json').write_text(json.dumps(summary, indent=1))
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        M = np.load(a.meshes)
        cols = dict(thumb='r', index='orange', middle='g', ring='b', little='m', palm='k')
        for side, S in summary['sides'].items():
            V = M[f'{S["object"]}_V'][::3]
            phs = list(S['phases'].items())
            fig, ax = plt.subplots(2, len(phs), figsize=(3.2 * len(phs), 5.6))
            ax = np.atleast_2d(ax).reshape(2, -1)
            for j, (ph, t) in enumerate(phs):
                for r_, (u, v) in enumerate(((0, 2), (0, 1))):
                    A = ax[r_, j]; A.scatter(V[:, u], V[:, v], s=0.2, c='0.75'); A.set_aspect('equal')
                    for seg, r in t['parts'].items():
                        if r['contact_frac'] < 0.2:
                            continue
                        p = r['obj_pt_med']; A.scatter(p[u], p[v], s=30, c=cols[seg.split('_')[0]], marker='o' if 'distal' in seg else ('s' if 'middle' in seg else ('^' if 'proximal' in seg else '*')))
                    A.set_title(f'{ph} {"xz" if r_ == 0 else "xy"}', fontsize=8)
            fig.suptitle(f'{C["episode"]} wuji1 {side} contacts on {S["object"]} (obj frame; color=finger, o distal s middle ^ proximal * palm)', fontsize=8)
            fig.tight_layout(); fig.savefig(a.out / f'contact_{side}_{C["episode"]}_main.png', dpi=80); plt.close(fig)
    except Exception as exc:
        print('image skipped', exc)
    print('T45 CONTACT TABLE DONE')


if __name__ == '__main__':
    main()
