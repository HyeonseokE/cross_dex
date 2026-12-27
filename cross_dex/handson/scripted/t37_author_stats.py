"""Per-episode statistics of the Wuji1 t37 author demos (scrub bottle): phase frames, re-grips, start layout, arm-joint
margins. Usage: python t37_author_stats.py <physx_wuji1_states dir> <out.json>"""
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[4] / 'handson' / 'scripts' / 'physx_wuji1'))
from states import read_episode  # noqa: E402

XML = HERE.parents[4] / 'handson' / 'handson' / 'handson' / 'sim' / 'envs' / 'xmls'
FLEX = [0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19]


def arm_limits(side):
    txt = (XML / f'rokae_wuji1_{side}.xml').read_text()
    lim = []
    for m in re.finditer(r'<joint[^>]*name="([^"]+)"[^>]*range="([^"]+)"', txt):
        if 'finger' not in m.group(1):
            lim.append([float(x) for x in m.group(2).split()])
    return np.array(lim[:7])


def yaw(q):
    return float(np.degrees(R.from_quat(np.asarray(q)[[4, 5, 6, 3]]).as_euler('zyx')[0]))


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    lims = {s: arm_limits(s) for s in ('right', 'left')}
    rows = []
    for z in sorted(root.glob('states-*.zip')):
        for name in sorted(n[:-5] for n in zipfile.ZipFile(z).namelist() if n.endswith('.json') and n.startswith('e')):
            meta, st = read_episode(root, name)
            if meta['source_task'] != 'b320_hs005_sink_bottle_stabilized_scrub':
                continue
            sides = meta['robot_sides']
            q = st['physx_robot_joint_position']
            bodies = meta['rigid_body_names']
            bi = next(i for i, n in enumerate(bodies) if n.endswith('Bottle'))
            ri = next(i for i, n in enumerate(bodies) if n.endswith('Brush'))
            bo, br = st['physx_task_rigid_body_state'][:, bi, :7], st['physx_task_rigid_body_state'][:, ri, :7]
            tcp = st['physx_tcp_state'][:, :, :7]
            r = dict(episode=name, frames=int(len(q)), bottle0=bo[0, :3].round(4).tolist(), brush0=br[0, :3].round(4).tolist(),
                     brush_yaw0=round(yaw(br[0]), 1), bottle_yaw0=round(yaw(bo[0]), 1))
            for side in ('right', 'left'):
                si = sides.index(side)
                h = q[:, si, 7:].reshape(-1, 4, 5).transpose(0, 2, 1).reshape(-1, 20)
                c = h[:, FLEX].mean(1)
                cmax = c.max()
                closed = c >= 0.6 * cmax
                g = int(np.argmax(closed)) if closed.any() else -1
                rel = int(len(c) - 1 - np.argmax(closed[::-1])) if closed.any() else -1
                # re-grips: closure drops below 40% of max and closes again (>= 60%) between grasp and release
                regrip, opened = 0, False
                for t in range(max(g, 0), max(rel, 0)):
                    if c[t] < 0.4 * cmax:
                        opened = True
                    elif opened and c[t] >= 0.6 * cmax:
                        regrip += 1; opened = False
                arm = q[:, si, :7]
                L = lims[side]
                margin = np.minimum(arm - L[:, 0], L[:, 1] - arm).min(0)
                r[side] = dict(grasp=g, release=rel, regrip=regrip, cmax=round(float(cmax), 3),
                               arm_margin_rad=np.round(margin, 3).tolist(), palm0=tcp[0, si, :3].round(4).tolist())
            lift = br[:, 2] - br[0, 2]
            r['brush_lift_frame'] = int(np.argmax(lift > 0.02)) if (lift > 0.02).any() else -1
            r['brush_lift_max'] = round(float(lift.max()), 4)
            r['bottle_disp_max'] = round(float(np.linalg.norm(bo[:, :2] - bo[0, :2], axis=1).max()), 4)
            rows.append(r)
    out.write_text(json.dumps(rows, indent=0))
    rg = [r['right']['regrip'] for r in rows]; lg = [r['left']['regrip'] for r in rows]
    order = [r['left']['grasp'] < r['right']['grasp'] for r in rows]
    am = np.array([r['right']['arm_margin_rad'] for r in rows]); lm = np.array([r['left']['arm_margin_rad'] for r in rows])
    print(json.dumps(dict(n=len(rows), frames_median=float(np.median([r['frames'] for r in rows])), frames_max=max(r['frames'] for r in rows),
                          right_regrip_eps=int(sum(x > 0 for x in rg)), left_regrip_eps=int(sum(x > 0 for x in lg)),
                          left_before_right=int(sum(order)), right_grasp_median=float(np.median([r['right']['grasp'] for r in rows])),
                          left_grasp_median=float(np.median([r['left']['grasp'] for r in rows])),
                          lift_frame_median=float(np.median([r['brush_lift_frame'] for r in rows])),
                          right_arm_margin_min=am.min(0).round(3).tolist(), left_arm_margin_min=lm.min(0).round(3).tolist())))


if __name__ == '__main__':
    main()
