"""Quantitative grasp analysis of the released PhysX/Wuji1 t43 (d05_scissors_three_cuts) author demos.

For every author episode: scissors root (= fixed half) pose S, hinge h, both palms (physx_tcp_state = palm link)
and both hands' joints. Hand collision-mesh vertices are placed with MuJoCo FK relative to the palm, then put in
the world with the recorded palm pose, and their distances to the scissors collision capsules (fixed / moving
handle rings and blades, moving half from the hinge angle) give per-frame contact estimates per hand/finger.

Key events: lift = first frame with scissors z >= z0 + 0.035, cut window = first full hinge open(>=0.52) ->
close(<=0.20) cycle after lift until the end. Per episode it reports which hand/finger touches which handle,
palm poses in the scissors-root frame (at grasp and during cuts, also relative to the moving half), finger joints
at hinge-open and hinge-closed frames, and t0 layout (scissors xy/yaw, table height). Aggregates: medians,
chordal-mean rotations and contact frequencies.

Runs on CPU with mujoco + scipy (uv run --with mujoco --with scipy --with numpy python t43_author.py ...).
Usage: python t43_author.py <physx_wuji1_states dir> <out.json> [--max N]
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[4] / 'handson' / 'scripts' / 'physx_wuji1'))
from states import read_episode, read_render_inputs  # noqa: E402

XML_DIR = HERE.parents[4] / 'handson' / 'handson' / 'handson' / 'sim' / 'envs' / 'xmls'
SOURCE_TASK = 'd05_scissors_three_cuts'
HINGE = np.array([-0.0038435, 0.004882, -0.000210])
# collision capsules (d05_scissors_objects.xml): (from, to, radius), fixed-half frame / moving-half frame
FIXED_HANDLE = [((-0.045, -0.076, 0), (-0.045, -0.032, 0)), ((0.005, -0.076, 0), (0.005, -0.032, 0)),
                ((-0.045, -0.032, 0), (0.005, -0.032, 0)), ((-0.045, -0.076, 0), (0.005, -0.076, 0))]
MOVING_HANDLE = [((-0.004, -0.076, 0), (-0.004, -0.032, 0)), ((0.046, -0.076, 0), (0.046, -0.032, 0)),
                 ((-0.004, -0.032, 0), (0.046, -0.032, 0)), ((-0.004, -0.076, 0), (0.046, -0.076, 0))]
FIXED_BLADE = [((-0.004, 0.020, 0), (0.018, 0.096, 0))]
MOVING_BLADE = [((-0.004, 0.020, 0), (-0.018, 0.096, 0))]
HANDLE_R, BLADE_R = 0.006, 0.0035
# ring centres (inside of each finger hole), own-half frame
FIXED_RING_C = np.array([-0.020, -0.054, 0.0])
MOVING_RING_C = np.array([0.021, -0.054, 0.0])
PARTS = ['palm'] + [f'f{f}' for f in range(1, 6)]
CONTACT_M = 0.006   # surface distance below which a hand part counts as touching


def T(p):
    m = np.eye(4)
    m[:3, :3] = R.from_quat(np.asarray(p)[[4, 5, 6, 3]]).as_matrix()
    m[:3, 3] = p[:3]
    return m


def moving_T(S, h):
    M = np.eye(4)
    M[:3, :3] = R.from_rotvec([0, 0, h]).as_matrix()
    M[:3, 3] = HINGE - M[:3, :3] @ HINGE
    return S @ M


def seg_dist(P, segs):
    """Min distance of points P (n,3) to a set of segments."""
    best = np.full(len(P), np.inf)
    for a, b in segs:
        a, b = np.asarray(a, float), np.asarray(b, float)
        ab = b - a
        t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
        d = np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
        best = np.minimum(best, d)
    return best


class HandMesh:
    """Collision-mesh vertices of a hand, per part (palm, f1..f5), in the palm frame for joint values q (hand20)."""

    def __init__(self, hand, side, per_body=150):
        import mujoco
        sys.path.insert(0, str(HERE.parents[4] / 'handson' / 'handson'))
        from handson.sim.envs.hand_specs import native_hand_joint_names
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(XML_DIR / f'rokae_{hand}_{side}.xml'))
        self.d = mujoco.MjData(self.m)
        self.names = list(native_hand_joint_names(hand, side))
        self.qadr = [self.m.joint(n).qposadr[0] for n in self.names]
        self.palm = self.m.body(f'{side}_palm_link').id
        rng = np.random.default_rng(0)
        self.verts = []   # (body id, part, local vertices)
        for g in range(self.m.ngeom):
            if self.m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or self.m.geom_contype[g] == 0 and self.m.geom_conaffinity[g] == 0:
                continue
            b = self.m.geom_bodyid[g]
            bn = self.m.body(b).name
            anc, x = set(), b
            while x > 0:
                anc.add(x); x = self.m.body_parentid[x]
            if bn.startswith(f'{side}_finger'):
                part = 'f' + bn[len(f'{side}_finger')]
            elif self.palm in anc:   # palm link or a non-finger body under it (Wuji2 wrist link mesh)
                part = 'palm'
            else:
                continue
            mid = self.m.geom_dataid[g]
            v = self.m.mesh_vert[self.m.mesh_vertadr[mid]:self.m.mesh_vertadr[mid] + self.m.mesh_vertnum[mid]]
            if len(v) > per_body:
                v = v[rng.choice(len(v), per_body, replace=False)]
            gm = R.from_quat(self.m.geom_quat[g][[1, 2, 3, 0]]).as_matrix()
            self.verts.append((b, part, v @ gm.T + self.m.geom_pos[g]))

    def points(self, q):
        self.d.qpos[:] = 0
        for a, v in zip(self.qadr, q):
            self.d.qpos[a] = v
        self.mj.mj_kinematics(self.m, self.d)
        Pp, Rp = self.d.xpos[self.palm], self.d.xmat[self.palm].reshape(3, 3)
        out = {}
        for b, part, v in self.verts:
            w = (self.d.xmat[b].reshape(3, 3) @ v.T).T + self.d.xpos[b]
            out.setdefault(part, []).append((w - Pp) @ Rp)
        return {k: np.concatenate(v) for k, v in out.items()}


def hand20(q27):
    """physx joint order (7 arm + joint-major interleaved hand) -> EEF52 hand20 order (finger-major)."""
    return q27[..., 7:].reshape(*q27.shape[:-1], 4, 5).swapaxes(-1, -2).reshape(*q27.shape[:-1], 20)


def contacts(mesh, q20, palm_pose, S, Mv):
    """Per part: surface distance to fixed handle, moving handle, blades (m)."""
    pts = mesh.points(q20)
    P = T(palm_pose)
    iS, iM = np.linalg.inv(S), np.linalg.inv(Mv)
    out = {}
    for part, v in pts.items():
        w = (P[:3, :3] @ v.T).T + P[:3, 3]
        lf = (iS[:3, :3] @ w.T).T + iS[:3, 3]
        lm = (iM[:3, :3] @ w.T).T + iM[:3, 3]
        out[part] = dict(fixed=float(seg_dist(lf, FIXED_HANDLE).min() - HANDLE_R),
                         moving=float(seg_dist(lm, MOVING_HANDLE).min() - HANDLE_R),
                         blade=float(min(seg_dist(lf, FIXED_BLADE).min(), seg_dist(lm, MOVING_BLADE).min()) - BLADE_R),
                         # depth through the ring plane of points inside the ring hole (finger inserted)
                         in_fixed=bool(np.any((np.abs(lf[:, 0] - FIXED_RING_C[0]) < 0.019) & (np.abs(lf[:, 1] - FIXED_RING_C[1]) < 0.016) & (np.abs(lf[:, 2]) < 0.006))),
                         in_moving=bool(np.any((np.abs(lm[:, 0] - MOVING_RING_C[0]) < 0.019) & (np.abs(lm[:, 1] - MOVING_RING_C[1]) < 0.016) & (np.abs(lm[:, 2]) < 0.006))))
    return out


def rel6(A, B):
    m = np.linalg.inv(A) @ B
    return m


def chordal(mats):
    pos = np.median(np.stack([m[:3, 3] for m in mats]), 0)
    rot = R.from_matrix(np.stack([m[:3, :3] for m in mats])).mean()
    ang = np.degrees([np.linalg.norm((rot.inv() * R.from_matrix(m[:3, :3])).as_rotvec()) for m in mats])
    out = np.eye(4); out[:3, :3] = rot.as_matrix(); out[:3, 3] = pos
    return dict(T=out.tolist(), pos=pos.tolist(), euler_xyz_deg=R.from_matrix(out[:3, :3]).as_euler('xyz', degrees=True).tolist(),
                pos_std=np.std(np.stack([m[:3, 3] for m in mats]), 0).tolist(),
                rot_dev_deg_median=float(np.median(ang)), rot_dev_deg_p90=float(np.percentile(ang, 90)))


def analyse(meta, st, meshes, stride=2):
    S = st['physx_task_articulation_root_state'][:, 0, :7]
    h = st['physx_task_articulation_dof_position'][:, 0, 0]
    tcp = st['physx_tcp_state'][:, :, :7]
    q = st['physx_robot_joint_position']
    table = st['physx_task_rigid_body_state'][:, 0, :7]
    n = len(S)
    lift = np.where(S[:, 2] - S[0, 2] >= 0.035)[0]
    lift_f = int(lift[0]) if len(lift) else None
    # hinge cycle detection after lift (same thresholds as the predicate, no contact gating)
    cycles, phase, start = [], 0, None
    for i in range(lift_f or n, n):
        if phase == 0 and h[i] >= 0.52:
            phase, start = 1, i
        elif phase == 1 and h[i] <= 0.20:
            cycles.append((start, i)); phase = 0
    cut0 = cycles[0][0] if cycles else None
    frames = list(range(0, n, stride))
    per = {side: {p: dict(fixed=[], moving=[], blade=[], in_fixed=[], in_moving=[]) for p in PARTS} for side in ('right', 'left')}
    for i in frames:
        Si, Mi = T(S[i]), moving_T(T(S[i]), h[i])
        for si, side in enumerate(('right', 'left')):
            c = contacts(meshes[side], hand20(q[i, si]), tcp[i, si], Si, Mi)
            for p in PARTS:
                for k in per[side][p]:
                    per[side][p][k].append(c[p][k])
    fr = np.array(frames)
    win = fr >= (cut0 if cut0 is not None else n)
    pre = (fr >= (lift_f or n) - 20) & (fr < (lift_f or n))   # just before the lift: the grasp
    summ = {}
    for side in ('right', 'left'):
        for p in PARTS:
            d = {k: np.asarray(v) for k, v in per[side][p].items()}
            summ[f'{side}_{p}'] = dict(
                cut_fixed=float(np.mean(d['fixed'][win] < CONTACT_M)) if win.any() else None,
                cut_moving=float(np.mean(d['moving'][win] < CONTACT_M)) if win.any() else None,
                cut_in_fixed=float(np.mean(d['in_fixed'][win])) if win.any() else None,
                cut_in_moving=float(np.mean(d['in_moving'][win])) if win.any() else None,
                grasp_fixed=float(np.mean(d['fixed'][pre] < CONTACT_M)) if pre.any() else None,
                grasp_moving=float(np.mean(d['moving'][pre] < CONTACT_M)) if pre.any() else None,
                min_fixed=float(d['fixed'].min()), min_moving=float(d['moving'].min()))
    # first frame each hand touches each half
    first = {}
    for side in ('right', 'left'):
        for half in ('fixed', 'moving'):
            touch = np.zeros(len(fr), bool)
            for p in PARTS:
                touch |= np.asarray(per[side][p][half]) < CONTACT_M
            first[f'{side}_{half}'] = int(fr[np.argmax(touch)]) if touch.any() else None
    # palm poses relative to the halves
    def palm_rel(i, side, half):
        Si = T(S[i])
        F = Si if half == 'fixed' else moving_T(Si, h[i])
        return rel6(F, T(tcp[i, 1 if side == 'left' else 0]))
    keyf = dict(lift=lift_f, cut_start=cut0)
    gi = max((lift_f or 1) - 3, 0)
    open_f = [i for i in range(cut0 or n, n) if h[i] >= 0.52]
    close_f = [i for i in range(cut0 or n, n) if h[i] <= 0.20]
    S0 = T(S[0])
    yaw0 = float(np.degrees(np.arctan2(S0[1, 0], S0[0, 0])))
    rec = dict(
        episode=meta['episode_index'], frames=n, keyframes=keyf, cycles=cycles, n_cycles=len(cycles),
        first_touch=first, contact=summ,
        t0=dict(scissors=S[0].tolist(), scissors_xy=S[0, :2].tolist(), scissors_z=float(S[0, 2]), yaw_deg=yaw0,
                table=table[0].tolist(), hinge=float(h[0])),
        lift_max_m=float((S[:, 2] - S[0, 2]).max()), hinge_min=float(h[cut0 or 0:].min()), hinge_max=float(h[cut0 or 0:].max()),
        hinge_trace=h[::3].round(3).tolist(), dz_trace=(S[::3, 2] - S[0, 2]).round(3).tolist(),
    )
    for side in ('right', 'left'):
        rec[f'{side}_palm_in_fixed_grasp'] = palm_rel(gi, side, 'fixed').tolist()
        rec[f'{side}_palm_in_moving_grasp'] = palm_rel(gi, side, 'moving').tolist()
        if open_f:
            rec[f'{side}_palm_in_fixed_open'] = np.mean([palm_rel(i, side, 'fixed')[:3, 3] for i in open_f], 0).tolist()
            rec[f'{side}_palm_in_fixed_close'] = np.mean([palm_rel(i, side, 'fixed')[:3, 3] for i in close_f], 0).tolist() if close_f else None
            rec[f'{side}_palm_in_moving_open'] = np.mean([palm_rel(i, side, 'moving')[:3, 3] for i in open_f], 0).tolist()
            rec[f'{side}_palm_in_moving_close'] = np.mean([palm_rel(i, side, 'moving')[:3, 3] for i in close_f], 0).tolist() if close_f else None
            rec[f'{side}_palm_in_fixed_cut'] = palm_rel(open_f[0], side, 'fixed').tolist()
            rec[f'{side}_palm_in_moving_cut'] = palm_rel(open_f[0], side, 'moving').tolist()
        rec[f'{side}_q_grasp'] = hand20(q[gi, 1 if side == 'left' else 0]).tolist()
        rec[f'{side}_q_pregrasp'] = hand20(q[max(gi - 25, 0), 1 if side == 'left' else 0]).tolist()
        if open_f:
            rec[f'{side}_q_open'] = np.median(hand20(q[open_f, 1 if side == 'left' else 0]), 0).tolist()
        if close_f:
            rec[f'{side}_q_close'] = np.median(hand20(q[close_f, 1 if side == 'left' else 0]), 0).tolist()
        # palm trajectory amplitude during cuts (in the world), to see which arm drives the hinge
        if cut0 is not None:
            P = tcp[cut0:, 1 if side == 'left' else 0, :3]
            rec[f'{side}_palm_cut_range_m'] = (P.max(0) - P.min(0)).tolist()
            # correlation of palm-palm distance with hinge
    if cut0 is not None:
        dpp = np.linalg.norm(tcp[cut0:, 0, :3] - tcp[cut0:, 1, :3], axis=1)
        rec['palm_distance_hinge_corr'] = float(np.corrcoef(dpp, h[cut0:])[0, 1]) if np.std(dpp) > 0 else None
        rec['palm_distance_cut_range_m'] = float(dpp.max() - dpp.min())
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--max', type=int, default=10 ** 9)
    ap.add_argument('--stride', type=int, default=2)
    a = ap.parse_args()
    meshes = {s: HandMesh('wuji1', s) for s in ('right', 'left')}
    eps = []
    for z in sorted(a.root.glob('states-*.zip')):
        for name in sorted(n[:-5] for n in zipfile.ZipFile(z).namelist() if n.endswith('.json')):
            if len(eps) >= a.max:
                break
            meta, st = read_episode(a.root, name)
            if meta['source_task'] != SOURCE_TASK:
                continue
            src = read_render_inputs(a.root, meta)
            rec = analyse(meta, st, meshes, a.stride)
            rec.update(construction_seed=src['construction_seed'], reset_seed=src['episode_reset_seed'], name=name)
            eps.append(rec)
            c = rec['contact']
            print(name, rec['frames'], 'lift', rec['keyframes']['lift'], 'cyc', rec['n_cycles'],
                  'R(fix,mov)', [(p, round(c[f'right_{p}']['cut_fixed'] or 0, 2), round(c[f'right_{p}']['cut_moving'] or 0, 2)) for p in PARTS],
                  'L(fix,mov)', [(p, round(c[f'left_{p}']['cut_fixed'] or 0, 2), round(c[f'left_{p}']['cut_moving'] or 0, 2)) for p in PARTS],
                  'corr', rec.get('palm_distance_hinge_corr'), flush=True)
    agg = {}
    ok = [e for e in eps if e['n_cycles'] >= 3]
    for side in ('right', 'left'):
        for key in ('palm_in_fixed_grasp', 'palm_in_moving_grasp', 'palm_in_fixed_cut', 'palm_in_moving_cut'):
            mats = [np.asarray(e[f'{side}_{key}']) for e in ok if e.get(f'{side}_{key}') is not None]
            if mats:
                agg[f'{side}_{key}'] = chordal(mats)
        for key in ('q_pregrasp', 'q_grasp', 'q_open', 'q_close'):
            arr = np.stack([e[f'{side}_{key}'] for e in ok if e.get(f'{side}_{key}') is not None])
            agg[f'{side}_{key}'] = dict(median=np.median(arr, 0).tolist(), std=arr.std(0).tolist())
        for key in ('palm_in_fixed_open', 'palm_in_fixed_close', 'palm_in_moving_open', 'palm_in_moving_close'):
            arr = np.stack([e[f'{side}_{key}'] for e in ok if e.get(f'{side}_{key}') is not None])
            agg[f'{side}_{key}'] = dict(median=np.median(arr, 0).tolist(), std=arr.std(0).tolist())
        for p in PARTS:
            for k in ('cut_fixed', 'cut_moving', 'cut_in_fixed', 'cut_in_moving', 'grasp_fixed', 'grasp_moving'):
                v = [e['contact'][f'{side}_{p}'][k] for e in ok if e['contact'][f'{side}_{p}'][k] is not None]
                agg.setdefault('contact_freq', {})[f'{side}_{p}_{k}'] = float(np.mean(v)) if v else None
    for key in ('frames', 'n_cycles', 'lift_max_m', 'hinge_min', 'hinge_max', 'palm_distance_hinge_corr', 'palm_distance_cut_range_m'):
        v = np.array([e[key] for e in ok if e.get(key) is not None], float)
        agg[key] = dict(median=float(np.median(v)), p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)))
    for key in ('lift', 'cut_start'):
        v = np.array([e['keyframes'][key] for e in ok if e['keyframes'][key] is not None], float)
        agg[f'frame_{key}'] = dict(median=float(np.median(v)), p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)))
    a.out.write_text(json.dumps(dict(n=len(eps), n_ok=len(ok), aggregate=agg, episodes=eps), indent=1))
    print(json.dumps({k: v for k, v in agg.items() if k == 'contact_freq'}, indent=0))


if __name__ == '__main__':
    main()
