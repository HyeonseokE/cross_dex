"""Table of t43_aspire.py diag runs vs the author episode (numpy + scipy; runs where the run dirs are).

Per (episode, condition): up to the author lift frame L — palm tracking error (measured vs commanded, mean/max mm, max deg),
right-arm joint difference to the author (max |dq| rad over joints, mean over frames / at L), scissors root difference to
the author at the same frame (max before L: mm / deg), palm-in-scissors difference to the author (@X), hinge at L; then our max lift (cm), lifted, cuts, success step.
Usage: python t43_diag_table.py <author_t43_refs.json> <rt_ref dir with {hand}> <run dir> [<run dir> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R


def T7(p):
    p = np.asarray(p, float); m = np.eye(4); m[:3, :3] = R.from_quat(p[[4, 5, 6, 3]]).as_matrix(); m[:3, 3] = p[:3]; return m


def rot_deg(a, b):
    ra = R.from_quat(a[..., [4, 5, 6, 3]]); rb = R.from_quat(b[..., [4, 5, 6, 3]])
    return np.degrees(np.linalg.norm((ra * rb.inv()).as_rotvec(), axis=-1))


refs = json.loads(Path(sys.argv[1]).read_text())
RT = sys.argv[2]          # rt_ref dir with {hand}: author palm (Wuji1) and X
print('| hand | ep (x, y, yaw) | cond | palm err mean/max mm, max deg | arm dq mean/at L rad | scissors diff max mm/deg (to L) | palm-in-scissors diff mean/max mm | h@L | lift cm | cuts | success |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
for run in sys.argv[3:]:
    run = Path(run)
    rows = [json.loads(l) for l in (run / 'results.jsonl').read_text().splitlines() if l.strip()]
    for r in rows:
        d = run / f"{r['episode']}_{r['cond']}" / 'rollout.npz'
        if not d.exists():
            continue
        z = np.load(d)
        ref = refs[r['episode']]
        slow = next((int(o[4:]) for o in r['cond'].split('+') if o.startswith('slow')), 1)
        L = int(ref['lift'] or 0)
        n = min(L * slow, len(z['palm']))
        palm, goal = z['palm'][:n], z['goal'][:n]
        pe = np.linalg.norm(palm[:, :3] - goal[:, :3], axis=1) * 1000
        re_ = rot_deg(palm, goal)
        aq = np.asarray(ref['arm_q'], float)
        q = z['q'][:, 0, :7]
        idx = np.arange(0, min(n, len(q)), slow)
        idx = idx[idx // slow + 1 < len(aq)]
        dq = np.abs(q[idx] - aq[idx // slow + 1]).max(1) if len(idx) else np.array([np.nan])
        sc = np.asarray(ref['scissors'], float)
        F = z['F']
        idx = np.arange(0, min(n, len(F)), slow)
        idx = idx[idx // slow + 1 < len(sc)]
        sd = np.linalg.norm(F[idx, :3] - sc[idx // slow + 1, :3], axis=1) * 1000
        sr = rot_deg(F[idx], sc[idx // slow + 1])
        rz = np.load(Path(RT.format(hand=r['hand'])) / f"{r['episode']}.npz")
        X = np.asarray(json.loads((Path(RT.format(hand=r['hand'])) / f"{r['episode']}.json").read_text())['X']['right'])
        PiF = np.array([np.linalg.solve(T7(F[i]), T7(z['palm'][i]))[:3, 3] for i in idx])
        AiF = np.array([np.linalg.solve(T7(rz['right_tool'][i // slow + 1]), T7(rz['right_palm'][i // slow + 1]) @ X)[:3, 3] for i in idx])
        pd = np.linalg.norm(PiF - AiF, axis=1) * 1000
        hL = float(z['h'][min(n, len(z['h'])) - 1]) if len(z['h']) else float('nan')
        lift = min((F[:, 2].max() - F[0, 2]) * 100, 99)
        x, y = ref['xy']
        print(f"| {r['hand']} | {r['episode'][-4:]} ({x:.2f}, {y:.2f}, {ref['yaw_deg']:.0f}) | {r['cond']} | {pe.mean():.0f}/{pe.max():.0f}, {re_.max():.0f} | "
              f"{dq.mean():.2f}/{dq[-1]:.2f} | {sd.max():.0f}/{sr.max():.0f} | {np.nanmean(pd):.0f}/{np.nanmax(pd):.0f} | {hL:.2f} | {lift:.1f} | {r.get('cuts')} | {r.get('first_success_step')} |")
