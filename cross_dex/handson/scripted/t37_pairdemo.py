"""t37 paired-demo parameters: read ONLY skill parameters from the author's Wuji1 demo of the same layout.

Method follows the evodex paired-demo note (METHOD_KO.md, skills/demo_params.py: contacts / palm / approach / goal+via /
timing); this file is a t37 re-implementation (brush + bottle), no joint trajectory leaves it.

Input : the author's PhysX state npz (physx_wuji1_states, e.g. e005965.npz) and the Wuji1 bimanual MJCF.
Output: json with
  contacts_right : finger links touching the brush while it is carried (brush frame point + outward normal, gap)
  contacts_left  : left links touching the bottle while scrubbing (bottle frame)
  palm_in_brush  : right palm pose in the brush frame at close / lift / carry / scrub start
  regrip         : how the brush turns in the hand between close and lift (deg, cm)
  brush_in_bottle: brush pose in the bottle frame at scrub start, at each band, at scrub end, at release
  timing         : close, lift, s0, s1, r_release, n (30 Hz frames)
  fk_check       : palm FK vs physx_tcp_state (mm) -- the MJCF must reproduce the PhysX kinematics
Usage: python t37_pairdemo.py --xml <rokae_wuji1_bimanual.xml> --npz e005965.npz [--npz ...] --out pd.json
"""
import argparse
import json
import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

BRISTLE = np.array([-0.088, 0.0, 0.0])
BOTTLE_R = 0.0347
BANDS = (0.060, 0.125, 0.190)
# collider primitives of the task assets (taskdev/.../generate_asset_layer.py): name, centre, axis, height, radius
BRUSH_COL = (('bristles', (-0.0555, 0, 0), 'X', 0.0765, 0.0135), ('ferrule', (-0.0025, 0, 0), 'X', 0.0310, 0.0140),
             ('handle', (0.1013, 0, 0), 'X', 0.1788, 0.0132))
BOTTLE_COL = (('body', (0, 0, 0.1025), 'Z', 0.2050, 0.0347), ('shoulder', (0, 0, 0.22065), 'Z', 0.0313, 0.0270),
              ('cap', (0, 0, 0.2431), 'Z', 0.0136, 0.0128))


def T7(x):
    """pos + quat wxyz -> 4x4"""
    M = np.eye(4); M[:3, :3] = R.from_quat([x[4], x[5], x[6], x[3]]).as_matrix(); M[:3, 3] = x[:3]; return M


def build(xml):
    sp = mujoco.MjSpec.from_file(xml)
    for name, cols in (('brush', BRUSH_COL), ('bottle', BOTTLE_COL)):
        b = sp.worldbody.add_body(name=name, mocap=True)
        for gname, c, ax, h, r in cols:
            q = [math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0] if ax == 'X' else [1, 0, 0, 0]
            b.add_geom(name=f'{name}_{gname}', type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, h / 2, 0], pos=list(c), quat=q,
                       contype=0, conaffinity=0)
    return sp.compile()


class Scene:
    def __init__(self, xml):
        self.M = M = build(xml); self.D = mujoco.MjData(M)
        self.mocap = {n: M.body_mocapid[M.body(n).id] for n in ('brush', 'bottle')}
        self.obj_geoms = {n: [g for g in range(M.ngeom) if M.geom_bodyid[g] == M.body(n).id] for n in ('brush', 'bottle')}
        self.hand_geoms = {}
        self.sides = [s for s in ('right', 'left') if mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, f'{s}_palm_link') >= 0]
        for s in self.sides:
            ids = {M.body(f'{s}_palm_link').id: (0, 0)}
            for f in range(1, 6):
                for l in range(1, 5):
                    ids[M.body(f'{s}_finger{f}_link{l}').id] = (f, l)
            self.hand_geoms[s] = [(g, ids[M.geom_bodyid[g]]) for g in range(M.ngeom)
                                  if M.geom_bodyid[g] in ids and (M.geom_contype[g] or M.geom_conaffinity[g])]
        self.palm = {s: M.body(f'{s}_palm_link').id for s in self.sides}

    def set(self, z, i):
        M, D = self.M, self.D
        names = self.joint_names
        q = z['physx_robot_joint_position'][i]
        for si, s in enumerate(('right', 'left')):
            if s not in self.sides:
                continue
            for j, n in enumerate(names[s]):
                D.qpos[M.jnt_qposadr[M.joint(n).id]] = q[si, j]
        rb = z['physx_task_rigid_body_state'][i]
        for k, n in ((0, 'bottle'), (1, 'brush')):
            D.mocap_pos[self.mocap[n]] = rb[k, :3]; D.mocap_quat[self.mocap[n]] = rb[k, 3:7]
        mujoco.mj_kinematics(M, D)

    def body(self, bid):
        M = np.eye(4); M[:3, :3] = self.D.xmat[bid].reshape(3, 3); M[:3, 3] = self.D.xpos[bid]; return M

    def touch(self, side, obj, Tobj, dmax=0.006):
        """closest points hand link <-> object: {(finger, link): (gap, point obj frame, outward normal obj frame)}"""
        out = {}; ft = np.zeros(6); Ti = np.linalg.inv(Tobj)
        for g, key in self.hand_geoms[side]:
            for o in self.obj_geoms[obj]:
                d = mujoco.mj_geomDistance(self.M, self.D, g, o, 0.03, ft)
                if d < dmax:
                    v = (ft[:3] - ft[3:]) * (1 if d >= 0 else -1); v /= np.linalg.norm(v) + 1e-9   # object -> hand
                    p = (Ti @ np.r_[ft[3:], 1])[:3]; n = Ti[:3, :3] @ v
                    if key not in out or d < out[key][0]:
                        out[key] = (float(d), p, n)
        return out


def stages(brush, bottle, cr):
    n = len(brush)
    bz = np.array([b[2, 3] for b in brush]); up = bz > bz[0] + 0.02
    lift = int(np.argmax(up)) if up.any() else n // 3
    closed = np.where(cr >= 0.6 * cr.max())[0]; cl = closed[closed <= lift]
    close = int(cl[0]) if len(cl) else max(lift - 10, 0)
    held = np.where(cr >= 0.5 * cr.max())[0]; r_rel = int(held[-1]) if len(held) else n - 1
    on, band = [], []
    for t in range(n):
        p = (np.linalg.inv(bottle[t]) @ brush[t] @ np.r_[BRISTLE, 1])[:3]
        b = [k for k, c in enumerate(BANDS) if abs(p[2] - c) <= 0.035]
        if t > lift and abs(math.hypot(p[0], p[1]) - BOTTLE_R) <= 0.035 and b:
            on.append(t); band.append(b[0])
    s0 = on[0] if on else min(lift + 30, n - 1); s1 = on[-1] if on else min(s0 + 40, n - 1)
    first_band = {}
    for t, b in zip(on, band):
        first_band.setdefault(b, t)
    return dict(n=n, close=close, lift=lift, s0=s0, s1=s1, r_release=r_rel, band_first=first_band)


def pose_json(M):
    return dict(p=[round(float(x), 4) for x in M[:3, 3]], rotvec=[round(float(x), 4) for x in R.from_matrix(M[:3, :3]).as_rotvec()],
                x_axis=[round(float(x), 3) for x in M[:3, 0]], z_axis=[round(float(x), 3) for x in M[:3, 2]])


def agg(sc, z, side, obj, frames, Tobj_of, min_frac=0.6):
    A = {}
    for i in frames:
        sc.set(z, i)
        for k, v in sc.touch(side, obj, Tobj_of(i)).items():
            A.setdefault(k, []).append(v)
    out = []
    for k, V in sorted(A.items()):
        if len(V) >= min_frac * len(frames):
            n = np.mean([v[2] for v in V], 0); n /= np.linalg.norm(n) + 1e-9
            out.append(dict(finger=k[0], link=k[1], frac=round(len(V) / len(frames), 2),
                            gap_mm=round(1e3 * float(np.median([v[0] for v in V])), 1),
                            pt=[round(float(x), 4) for x in np.median([v[1] for v in V], 0)], n=[round(float(x), 3) for x in n]))
    return out


def extract(sc, z, joint_names):
    sc.joint_names = joint_names
    rb = z['physx_task_rigid_body_state']; n = len(rb)
    bottle = [T7(rb[i, 0]) for i in range(n)]; brush = [T7(rb[i, 1]) for i in range(n)]
    palms = {s: [] for s in ('right', 'left')}; fk = []
    tcp = z['physx_tcp_state']
    for i in range(n):
        sc.set(z, i)
        for s in ('right', 'left'):
            palms[s].append(sc.body(sc.palm[s]))
        fk.append([float(np.linalg.norm(palms[s][-1][:3, 3] - tcp[i, k, :3])) for k, s in enumerate(('right', 'left'))])
    # closure proxy = mean of the right finger flex joints (the npz has no closure channel)
    q = z['physx_robot_joint_position'][:, 0, 7:]; cr = q.mean(1); cr = (cr - cr.min()) / (np.ptp(cr) + 1e-9)
    t = stages(brush, bottle, cr)
    pib = lambda i: np.linalg.inv(brush[i]) @ palms['right'][i]
    carry = list(range(t['lift'] + 2, max(t['s0'], t['lift'] + 4)))
    scrub = list(range(t['s0'], t['s1'] + 1))
    hold = [i for i in range(t['close'], t['lift'] + 1)]
    out = dict(timing=t, fk_check_mm=dict(right_med=round(1e3 * float(np.median([f[0] for f in fk])), 1),
                                          left_med=round(1e3 * float(np.median([f[1] for f in fk])), 1),
                                          note='palm_link FK vs physx_tcp_state (a constant offset = different frame)'))
    out['contacts_right_carry'] = agg(sc, z, 'right', 'brush', carry, lambda i: brush[i])
    out['contacts_right_scrub'] = agg(sc, z, 'right', 'brush', scrub, lambda i: brush[i])
    out['contacts_right_close'] = agg(sc, z, 'right', 'brush', [i for i in range(t['close'], min(t['close'] + 5, n))], lambda i: brush[i])
    out['contacts_left_scrub'] = agg(sc, z, 'left', 'bottle', scrub, lambda i: bottle[i])
    out['palm_in_brush'] = {k: pose_json(pib(t[k] if k != 'carry' else carry[len(carry) // 2]))
                            for k in ('close', 'lift', 'carry', 's0')}
    d = np.linalg.inv(pib(t['close'])) @ pib(t['lift'])
    out['regrip_close_to_lift'] = dict(deg=round(float(np.degrees(R.from_matrix(d[:3, :3]).magnitude())), 1),
                                       cm=round(100 * float(np.linalg.norm(pib(t['lift'])[:3, 3] - pib(t['close'])[:3, 3])), 1))
    bib = lambda i: np.linalg.inv(bottle[i]) @ brush[i]
    out['brush_in_bottle'] = {'s0': pose_json(bib(t['s0'])), 's1': pose_json(bib(t['s1'])),
                              'release': pose_json(bib(t['r_release'])), 'end': pose_json(bib(n - 1)),
                              **{f'band{b}': pose_json(bib(i)) for b, i in t['band_first'].items()}}
    out['left_palm_in_bottle_s0'] = pose_json(np.linalg.inv(bottle[t['s0']]) @ palms['left'][t['s0']])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xml', required=True); ap.add_argument('--npz', nargs='+', required=True)
    ap.add_argument('--meta', nargs='*', default=None, help='matching episode json (robot_joint_names); default: <npz>.json')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sc = Scene(a.xml); res = {}
    for k, f in enumerate(a.npz):
        mf = a.meta[k] if a.meta else f[:-4] + '.json'
        m = json.load(open(mf)); names = {s: m['robot_joint_names'][s] for s in ('right', 'left')}
        z = np.load(f); ep = f.split('/')[-1][:-4]
        res[ep] = extract(sc, z, names)
        print(ep, json.dumps(res[ep]['timing']), res[ep]['fk_check_mm'])
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
