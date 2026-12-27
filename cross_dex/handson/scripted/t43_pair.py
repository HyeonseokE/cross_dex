"""t43 paired-demo parameters: per layout, the one author Wuji1 demo of the same layout is read for skill parameters only
(no joint trajectory is replayed). Method after evodex skills/demo_params.py (amp7 .../handson_work/evodex, read only; user rule 12-24).

  t        near (palm < 8 cm from its lift pose), touch (first hand contact with the scissors), lift (last time the
           scissors leave the table: z0 + 1 cm), cut (first hinge opening after the lift starts), end
  contacts while holding (lift .. cut): finger link -> {half (F fixed | M moving), gap, point and outward normal in that
           half's frame} from the hand collision meshes against the scissors collision capsules
  palm     palm in F when the scissors leave the table and while holding; approach: arrival direction in F
  table    scissors motion on the table before the lift (dx, dy, yaw about the start pose; hinge closing frame)
  via/goal scissors pose at 1/3, 2/3 and at the cut start, about the start pose (yaw-aligned start frame)
  cuts     scissors pose range while cutting, cut frames
Usage: python t43_pair.py <physx_wuji1_states dir> --refs author_t43_refs.json --scan author_float_scan.json --episodes a,b --out dir"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[4] / 'handson' / 'scripts' / 'physx_wuji1'))
from t43_author import HandMesh, T, moving_T, hand20, FIXED_HANDLE, MOVING_HANDLE, HANDLE_R  # noqa: E402
from states import read_episode  # noqa: E402


class LinkMesh(HandMesh):
    """Hand collision vertices per link, palm frame: {(finger 1..5, link 1..4) | (0, 0) palm: (n, 3)}."""

    def __init__(self, hand='wuji1', side='right', per_body=600):
        super().__init__(hand, side, per_body)
        self.key = []
        for b, part, _ in self.verts:
            n = self.m.body(b).name
            self.key.append((int(part[1]), int(n[-1])) if part != 'palm' and n[-1].isdigit() else (0, 0))

    def links(self, q):
        self.d.qpos[:] = 0
        for a, v in zip(self.qadr, q):
            self.d.qpos[a] = v
        self.mj.mj_kinematics(self.m, self.d)
        Pp, Rp = self.d.xpos[self.palm], self.d.xmat[self.palm].reshape(3, 3)
        out = {}
        for k, (b, _, v) in zip(self.key, self.verts):
            out.setdefault(k, []).append(((self.d.xmat[b].reshape(3, 3) @ v.T).T + self.d.xpos[b] - Pp) @ Rp)
        return {k: np.concatenate(v) for k, v in out.items()}


def nearest(P, segs, r):
    """Closest hand vertex to a set of capsules -> (gap, point on the capsule surface, outward normal, segment index)."""
    best = (9.0, None, None, -1)
    for i, (a, b) in enumerate(segs):
        a, b = np.asarray(a, float), np.asarray(b, float); ab = b - a
        t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1); c = a + t[:, None] * ab
        d = np.linalg.norm(P - c, axis=1); j = int(np.argmin(d))
        if d[j] - r < best[0]:
            n = (P[j] - c[j]) / max(d[j], 1e-9)
            best = (float(d[j] - r), c[j] + r * n, n, i)
    return best


def touch(mesh, q20, palm, F, h, dmax=0.004):
    out = {}
    iF, iM = np.linalg.inv(F) @ palm, np.linalg.inv(moving_T(F, h)) @ palm
    for k, v in mesh.links(q20).items():
        for half, G, segs in (('F', iF, FIXED_HANDLE), ('M', iM, MOVING_HANDLE)):
            g, p, n, s = nearest(v @ G[:3, :3].T + G[:3, 3], segs, HANDLE_R)
            if g < dmax:
                out[(k[0], k[1], half)] = (g, p, n, s)
    return out


PAD = np.array([[0, 0, .0297]] + [[0, 0, .0255]] * 4)     # Wuji1 fingertip pads in the link4 frames (skills/paired/hand.py)


def pad_points(mesh, q):
    """author fingertip pad centres in the palm frame"""
    mesh.links(q)
    d, m = mesh.d, mesh.m
    Pp, Rp = d.xpos[mesh.palm], d.xmat[mesh.palm].reshape(3, 3)
    b = [m.body(f'right_finger{f}_link4').id for f in range(1, 6)]
    return np.array([(d.xpos[i] + d.xmat[i].reshape(3, 3) @ p - Pp) @ Rp for i, p in zip(b, PAD)])


def yaw_frame(F0):
    Y = np.eye(4); Y[:3, :3] = R.from_euler('z', math.atan2(F0[1, 0], F0[0, 0])).as_matrix(); Y[:3, 3] = F0[:3, 3]
    return Y


def extract(root, ep, ref, mesh):
    meta, st = read_episode(root, ep)
    si = meta['robot_sides'].index('right')
    S = st['physx_task_articulation_root_state'][:, 0, :7]; F = np.array([T(x) for x in S])
    h = st['physx_task_articulation_dof_position'].reshape(len(S), -1)[:, 0]
    P = np.array([T(x) for x in st['physx_tcp_state'][:, si, :7]]); q = hand20(st['physx_robot_joint_position'][:, si])
    n, z = len(S), S[:, 2] - S[0, 2]
    G = np.linalg.inv(F) @ P
    cut = ref['cut_start']
    while cut > 1 and h[cut - 1] < h[cut] - 1e-3:
        cut -= 1                                          # hinge starts to open
    lift = cut
    while lift > 0 and z[lift] > 0.010:
        lift -= 1
    lift += 1
    near = lift
    while near > 0 and np.linalg.norm(G[near][:3, 3] - G[lift][:3, 3]) < 0.08:
        near -= 1
    T_all = [touch(mesh, q[i], P[i], F[i], h[i]) for i in range(n)]
    tc = next((i for i in range(n) if T_all[i]), lift)
    A = {}
    hold = range(lift, max(cut, lift + 3))
    for i in hold:
        for k, v in T_all[i].items():
            A.setdefault(k, []).append(v)
    con = {f'{k[0]}{k[1]}{k[2]}': dict(share=round(len(V) / len(hold), 2), gap=float(np.median([v[0] for v in V])),
                                       p=np.median([v[1] for v in V], 0).tolist(), n=np.mean([v[2] for v in V], 0).tolist())
           for k, V in A.items() if len(V) >= 0.4 * len(hold)}
    Y = yaw_frame(F[0]); rel = lambda i: (np.linalg.inv(Y) @ F[i]).tolist()
    yaw = lambda X: math.atan2(X[1, 0], X[0, 0])
    d = np.linalg.inv(Y) @ F[max(lift - 1, 0)]
    e = G[near][:3, 3] - G[lift][:3, 3]
    closed = next((i for i in range(n) if h[i] < 0.25), None)
    # insertion: last frame before the hinge leaves its start angle for good (or the lift if the author lifts it open)
    ins = lift
    for i in range(tc, lift + 1):
        if h[i] < h[0] - 0.08:
            ins = max(i - 1, tc); break
    pads = lambda i: (lambda Z: (Z @ G[i][:3, :3].T + G[i][:3, 3]).tolist())(pad_points(mesh, q[i]))
    # hang pose: first frame from the cut start on at which the ring plane stands (ring normal 60-120 deg from vertical, the rings
    # hang on the fingers); authors who start cutting with flat scissors turn them like this during the cuts
    up = np.degrees(np.arccos(np.clip(F[:, 2, 2], -1, 1)))
    # among the author's own cut poses: blades highest, ring plane standing (weight on the fingers through the rings, no torque)
    bt = np.degrees(np.arcsin(np.clip(F[:, 2, 1], -1, 1)))
    hang = cut + int(np.argmax(bt[cut:] - .5 * np.abs(up[cut:] - 90)))
    return dict(hang=dict(frame=int(hang), T=(np.linalg.inv(yaw_frame(F[0])) @ F[hang]).tolist(), normal_deg=float(up[hang]), blade_deg=float(bt[hang]), normal_cut_deg=float(up[cut])),
                ins=dict(frame=int(ins), h=float(h[ins]), palm=G[ins].tolist(), pads=pads(ins)), pads_hold=pads(max(cut - 1, lift)), h0=float(h[0]),
                episode=ep, t=dict(near=near, touch=tc, closed=closed, lift=lift, cut=int(cut), n=n, cuts=ref['cycles']),
                contacts=con, palm_lift=G[lift].tolist(), palm_hold=G[max(cut - 1, lift)].tolist(), palm_touch=G[tc].tolist(),
                q1_touch=q[tc].tolist(), q1_lift=q[lift].tolist(), q1_hold=q[max(cut - 1, lift)].tolist(),
                approach=(e / max(np.linalg.norm(e), 1e-9)).tolist(), h=[float(h[i]) for i in (tc, lift, cut)],
                table=dict(dx=float(d[0, 3]), dy=float(d[1, 3]), yaw=float((yaw(F[max(lift - 1, 0)]) - yaw(F[0]) + np.pi) % (2 * np.pi) - np.pi),
                           path=float(np.linalg.norm(np.diff(S[:lift, :2], axis=0), axis=1).sum())),
                via=[rel(int(round(lift + (cut - lift) * f))) for f in (1 / 3, 2 / 3)], goal=rel(int(cut)), F_cut=F[int(cut)].tolist(), F0=F[0].tolist(),
                cut_drift=dict(pos=float(np.linalg.norm(S[cut:, :3] - S[cut, :3], axis=1).max()),
                               rot=float(np.degrees(max((R.from_matrix(F[cut][:3, :3].T @ F[i][:3, :3])).magnitude() for i in range(cut, n))))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path); ap.add_argument('--refs', required=True); ap.add_argument('--scan', required=True)
    ap.add_argument('--episodes', required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    refs = json.loads(Path(a.refs).read_text())
    left = {r['name'] for r in json.loads(Path(a.scan).read_text()) if r.get('left_min_m', 9) < 0.006}
    a.out.mkdir(parents=True, exist_ok=True)
    mesh = LinkMesh()
    for ep in a.episodes.split(','):
        if ep in left:
            print(ep, 'left-hand pickup: excluded'); continue
        P = extract(a.root, ep, refs[ep], mesh)
        (a.out / f'{ep}.json').write_text(json.dumps(P, indent=1))
        g = np.asarray(P['goal']); t = P['t']; tb = P['table']
        tilt = np.degrees(np.arcsin(np.clip(g[2, 1], -1, 1)))
        print(ep, 't', [t[k] for k in ('touch', 'closed', 'lift', 'cut', 'n')], 'table dx/dy cm %.0f %.0f yaw %.0f path %.0f' % (100 * tb['dx'], 100 * tb['dy'], np.degrees(tb['yaw']), 100 * tb['path']),
              'hang frame %d blade %.0f normal %.0f (cut start %.0f)' % (P['hang']['frame'], P['hang']['blade_deg'], P['hang']['normal_deg'], P['hang']['normal_cut_deg']), 'ins %d h %.2f' % (P['ins']['frame'], P['ins']['h']), 'pads thumb/index mm', np.round(1000 * np.array(P['ins']['pads'])[:2]).astype(int).tolist(),
              'h', np.round(P['h'], 2).tolist(), 'goal cm', (100 * g[:3, 3]).round().astype(int).tolist(), 'blade tilt %.0f' % tilt,
              '| contacts', {k: (v['share'], round(1000 * v['gap'], 1), [int(round(1000 * x)) for x in v['p']]) for k, v in sorted(P['contacts'].items())})


if __name__ == '__main__':
    main()
