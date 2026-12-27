"""Diagnose retargeting-skill rollouts against their author reference (CPU, numpy).

Per episode: tool error in the goal frame during manipulation (live vs author at the same reference frame),
tool slip in the palm (palm-in-tool drift after the grasp), lift, articulation dof (trigger / hinge) live vs author,
anchor-object drift. Usage: python analyze.py <run dir> <ref dir> [--plot]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent))
from envutil import T7  # noqa: E402


def main():
    run, refdir = Path(sys.argv[1]), Path(sys.argv[2])
    plot = '--plot' in sys.argv
    rows = [json.loads(line) for line in (run / 'results.jsonl').read_text().splitlines() if line.strip()]
    out = []
    for r in rows:
        ep = r['episode']
        d = next((p for p in run.glob(f'{ep}_s*') if (p / 'rollout.npz').exists()), None)
        if d is None:
            continue
        z = np.load(d / 'rollout.npz')
        meta = json.loads((refdir / f'{ep}.json').read_text())
        ref = np.load(refdir / f'{ep}.npz')
        bnames, anames = list(z['body_names']), list(z['art_names'])
        tau = z['tau']
        lead = json.loads(str(z['params'])).get('lead', 5)
        rr = np.minimum((tau + lead).astype(int), meta['frames'] - 1)

        def live(side, role):
            name, kind = meta[f'{side}_{role}_name'], meta[f'{side}_{role}_kind']
            return z['bodies'][:, bnames.index(name)] if kind == 'body' else z['arts'][:, anames.index(name)]
        row = dict(episode=ep, success=r['success'], failure=r.get('failure'), steps=len(tau), frames=meta['frames'])
        if 'right_tool' in ref.files:
            tl = live('right', 'tool')
            pr = z['palm_r']
            ph = z['phase_r']
            m0 = np.where(ph == 2)[0]
            if len(m0):
                k0 = m0[0]
                G0 = np.linalg.inv(T7(tl[k0])) @ T7(pr[k0])
                G = [np.linalg.inv(T7(tl[k])) @ T7(pr[k]) for k in range(k0, len(tau))]
                row['slip_mm_max'] = round(float(max(np.linalg.norm(g[:3, 3] - G0[:3, 3]) for g in G) * 1e3), 1)
                row['manip_start_step'] = int(k0)
            if 'right_goal' in ref.files:
                gl = live('right', 'goal')
                e = []
                for k in range(len(tau)):
                    if ph[k] != 2:
                        continue
                    want = np.linalg.inv(T7(ref['right_goal'][rr[k]])) @ T7(ref['right_tool'][rr[k]])
                    got = np.linalg.inv(T7(gl[k])) @ T7(tl[k])
                    e.append((np.linalg.norm(want[:3, 3] - got[:3, 3]),
                              np.degrees((R.from_matrix(want[:3, :3]).inv() * R.from_matrix(got[:3, :3])).magnitude())))
                if e:
                    e = np.array(e)
                    row['tool_in_goal_err_mm'] = [round(float(e[:, 0].mean() * 1e3), 1), round(float(e[-1, 0] * 1e3), 1)]
                    row['tool_in_goal_err_deg'] = [round(float(e[:, 1].mean()), 1), round(float(e[-1, 1]), 1)]
                row['goal_drift_mm'] = round(float(np.linalg.norm(gl[-1, :3] - gl[0, :3]) * 1e3), 1)
            row['lift_mm'] = [round(float((tl[:, 2].max() - tl[0, 2]) * 1e3), 1),
                              round(float((ref['right_tool'][:, 2].max() - ref['right_tool'][0, 2]) * 1e3), 1)]
        if 'dof' in z.files and 'art_dof' in ref.files:
            dl = z['dof'].reshape(len(tau), -1)[:, 0]
            da = ref['art_dof'].reshape(meta['frames'], -1)[:, 0]
            row['dof_max'] = [round(float(dl.max()), 3), round(float(da.max()), 3)]
        if 'left_anchor' in ref.files:
            al = live('left', 'anchor')
            row['anchor_drift_mm'] = [round(float(np.linalg.norm(al[-1, :3] - al[0, :3]) * 1e3), 1),
                                      round(float(np.linalg.norm(ref['left_anchor'][-1, :3] - ref['left_anchor'][0, :3]) * 1e3), 1)]
        out.append(row)
        print(json.dumps(row))
    (run / 'analysis.json').write_text(json.dumps(out, indent=1))
    if plot and out:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        ok = sum(r['success'] for r in out)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        col = ['tab:green' if r['success'] else 'tab:red' for r in out]
        ax[0].bar(range(len(out)), [r.get('tool_in_goal_err_mm', [np.nan, np.nan])[1] for r in out], color=col)
        ax[0].set_title(f'final tool-in-goal error (mm), success {ok}/{len(out)}')
        ax[1].bar(range(len(out)), [r.get('slip_mm_max', np.nan) for r in out], color=col)
        ax[1].set_title('max palm-in-tool slip (mm)')
        fig.tight_layout()
        fig.savefig(run / 'analysis_main.png', dpi=80)


if __name__ == '__main__':
    main()
