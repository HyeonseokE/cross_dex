"""Author (PhysX/Wuji1) t37_scrub_bottle demos: key events, object-relative keyframes, reference video frames.

Events per episode (from measured states only):
  left_grasp   left palm settles relative to the bottle (palm-in-bottle speed < 1.5 mm/frame for 6 frames) after its approach
  right_grasp  last frame before the brush starts moving (brush displacement > 3 mm)
  lift         brush raised 3 cm above its reset height
  scrub_low/mid/high  first frame the predicate-style bristle point (brush-local (-0.088,0,0)) is within 3.5 cm of the
               bottle surface and inside band 0/1/2 (bottle-local z 0.060/0.125/0.190 +- 0.035)
  scrub_end    last such in-band frame
  release      first frame after scrub_end with the brush falling or the right palm leaving the brush (>4 cm drift)
Keyframes (object frames): left palm in bottle frame during the hold, right palm in brush frame during the grasp,
brush pose in the bottle frame (bottle position + world axes; the bottle is a yaw-symmetric cylinder) along the scrub (resampled to N knots), hand20 joints (EEF52 order) at each event.

Usage:
  python t37_author.py keyframes <states dir> <out.json>
  python t37_author.py frames <states dir> <video dir> <keyframes.json> <out dir> <episode> [<episode> ...]
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'handson' / 'scripts' / 'physx_wuji1'))
from states import read_episode, read_render_inputs  # noqa: E402

SOURCE = 'b320_hs005_sink_bottle_stabilized_scrub'
BRISTLE_LOCAL = np.array([-0.088, 0.0, 0.0])
BOTTLE_RADIUS, BAND_CENTERS, BAND_HALF, RAD_TOL = 0.0347, np.array([0.060, 0.125, 0.190]), 0.035, 0.035
N_KNOTS = 24
N_GRASP = 16


def T(p):
    m = np.eye(4)
    m[:3, :3] = R.from_quat(np.asarray(p)[[4, 5, 6, 3]]).as_matrix()
    m[:3, 3] = p[:3]
    return m


def inv(m):
    return np.linalg.inv(m)


def hand20(q):
    """PhysX interleaved hand joints (f1j1..f5j1, f1j2..) -> EEF52 hand20 order (f1j1..f1j4, f2j1..)."""
    return np.asarray(q)[..., 7:].reshape(*np.shape(q)[:-1], 4, 5).swapaxes(-1, -2).reshape(*np.shape(q)[:-1], 20)


def cyl(phi):
    """Cylindrical frame around the bottle axis at azimuth phi: x = outward radial, y = tangential, z = up."""
    c, s_ = np.cos(phi), np.sin(phi)
    m = np.eye(4); m[:3, :3] = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
    return m


def hframe(Bm):
    x = Bm[:3, 0].copy(); x[2] = 0; x /= np.linalg.norm(x)
    z = np.array([0.0, 0.0, 1.0]); y = np.cross(z, x)
    m = np.eye(4); m[:3, :3] = np.stack([x, y, z], 1); m[:3, 3] = Bm[:3, 3]
    return m


def agg(mats):
    mats = np.asarray(mats)
    pos = np.median(mats[:, :3, 3], 0)
    rot = R.from_matrix(mats[:, :3, :3]).mean()
    ang = np.degrees([np.linalg.norm((rot.inv() * R.from_matrix(m[:3, :3])).as_rotvec()) for m in mats])
    out = np.eye(4); out[:3, :3] = rot.as_matrix(); out[:3, 3] = pos
    return out, dict(pos_std=mats[:, :3, 3].std(0).tolist(), rot_dev_deg_median=float(np.median(ang)),
                     rot_dev_deg_p90=float(np.percentile(ang, 90)))


def analyse(meta, st):
    bot = st['physx_task_rigid_body_state'][:, 0, :7]
    bru = st['physx_task_rigid_body_state'][:, 1, :7]
    tcp = st['physx_tcp_state'][:, :, :7]          # sides: right, left
    q = st['physx_robot_joint_position']           # (n, 2, 27)
    n = len(bot)
    # bottle frame without its (symmetric, randomized) yaw/tilt: bottle position + world axes
    B = np.stack([T(np.r_[x[:3], 1.0, 0, 0, 0]) for x in bot]); Br = np.stack([T(x) for x in bru])
    Rp = np.stack([T(x) for x in tcp[:, 0]]); Lp = np.stack([T(x) for x in tcp[:, 1]])
    L_in_B = np.stack([inv(B[i]) @ Lp[i] for i in range(n)])
    R_in_Br = np.stack([inv(Br[i]) @ Rp[i] for i in range(n)])
    Br_in_B = np.stack([inv(B[i]) @ Br[i] for i in range(n)])
    bl = np.stack([(inv(B[i]) @ Br[i] @ np.r_[BRISTLE_LOCAL, 1])[:3] for i in range(n)])
    rad = np.abs(np.linalg.norm(bl[:, :2], axis=1) - BOTTLE_RADIUS)
    band = np.full(n, -1)
    for i in range(n):
        d = np.abs(BAND_CENTERS - bl[i, 2]); k = int(np.argmin(d))
        if d[k] <= BAND_HALF and rad[i] <= RAD_TOL:
            band[i] = k
    ev = {}
    # left grasp: left palm-in-bottle speed small for 6 frames, after having moved >5 cm from its start
    sp = np.r_[np.inf, np.linalg.norm(np.diff(L_in_B[:, :3, 3], axis=0), axis=1)]
    moved = np.linalg.norm(L_in_B[:, :3, 3] - L_in_B[0, :3, 3], axis=1) > 0.05
    lg = None
    for i in range(n - 6):
        if moved[i] and np.all(sp[i:i + 6] < 0.0015):
            lg = i; break
    ev['left_grasp'] = lg
    bd = np.linalg.norm(bru[:, :3] - bru[0, :3], axis=1)
    mv = np.where(bd > 0.003)[0]
    ev['right_grasp'] = int(mv[0] - 1) if len(mv) else None
    up = np.where(bru[:, 2] - bru[0, 2] > 0.03)[0]
    ev['lift'] = int(up[0]) if len(up) else None
    for k, name in enumerate(('scrub_low', 'scrub_mid', 'scrub_high')):
        w = np.where(band == k)[0]
        ev[name] = int(w[0]) if len(w) else None
    inb = np.where(band >= 0)[0]
    ev['scrub_end'] = int(inb[-1]) if len(inb) else None
    rel = None
    if ev['scrub_end'] is not None:
        g = R_in_Br[ev['scrub_end'], :3, 3]
        for i in range(ev['scrub_end'], n):
            if np.linalg.norm(R_in_Br[i, :3, 3] - g) > 0.04 or (i > 0 and bru[i, 2] - bru[i - 1, 2] < -0.004):
                rel = i; break
    ev['release'] = rel
    ev['end'] = n - 1
    ordered = all(ev[k] is not None for k in ('scrub_low', 'scrub_mid', 'scrub_high')) and \
        ev['scrub_low'] <= ev['scrub_mid'] <= ev['scrub_high']
    out = dict(frames=n, events=ev, ordered_bands=bool(ordered),
               bottle0=bot[0].tolist(), brush0=bru[0].tolist(),
               bottle_max_disp=float(np.max(np.linalg.norm(bot[:, :3] - bot[0, :3], axis=1))),
               bottle_min_up=float(np.min([T(x)[2, 2] for x in bot])))
    if lg is not None and ev['scrub_end'] is not None and ev['scrub_end'] > lg:
        seg = range(lg + 3, ev['scrub_end'])
        out['L_in_bottle_hold'] = agg([L_in_B[i] for i in seg])[0].tolist()
        lh = np.asarray(out['L_in_bottle_hold'])
        out['L_phi'] = float(np.arctan2(lh[1, 3], lh[0, 3]))
        out['L_in_cyl_hold'] = (inv(cyl(out['L_phi'])) @ lh).tolist()
        out['qL_hold'] = np.median(hand20(q[list(seg), 1]), 0).tolist()
    if lg is not None:
        out['L_in_bottle_pre'] = L_in_B[max(lg - 12, 0)].tolist()
        if 'L_phi' in out:
            out['L_in_cyl_pre'] = (inv(cyl(out['L_phi'])) @ L_in_B[max(lg - 12, 0)]).tolist()
        out['qL_pre'] = hand20(q[max(lg - 12, 0), 1]).tolist()
    rg = ev['right_grasp']
    if rg is not None and ev['scrub_end'] is not None:
        seg = range(rg + 6, ev['scrub_end'])
        if len(seg):
            out['R_in_brush_hold'] = agg([R_in_Br[i] for i in seg])[0].tolist()
            out['qR_hold'] = np.median(hand20(q[list(seg), 0]), 0).tolist()
        out['R_in_brush_grasp'] = R_in_Br[rg].tolist()
        # author grasp motion: right palm in the *initial* brush frame and right hand joints, from 20 frames before the
        # brush first moves until 6 frames after it is lifted (the brush is swept/rotated into the hand), N_GRASP knots
        if ev['lift'] is not None and ev['lift'] > rg:
            gi = np.linspace(max(rg - 20, 0), min(ev['lift'] + 6, n - 1), N_GRASP).round().astype(int)
            out['grasp_palm_in_brush0'] = [(inv(Br[0]) @ Rp[i]).tolist() for i in gi]
            out['grasp_q'] = hand20(q[gi, 0]).tolist()
            out['grasp_frames'] = int(gi[-1] - gi[0])
            out['R_in_brush_lift'] = R_in_Br[min(ev['lift'] + 2, n - 1)].tolist()
            # roll-free handle frame H (brush origin, x = horizontal brush axis, z = world up) at the lift
            fl = min(ev['lift'] + 2, n - 1)
            out['R_in_H_lift'] = (inv(hframe(Br[fl])) @ Rp[fl]).tolist()
            out['qR_lift'] = hand20(q[fl, 0]).tolist()
            out['brush_yaw_change_deg'] = float(np.degrees(np.arctan2(Br[fl, 1, 0], Br[fl, 0, 0]) - np.arctan2(Br[0, 1, 0], Br[0, 0, 0])))
        out['qR_grasp'] = hand20(q[rg, 0]).tolist()
        out['R_in_brush_pre'] = R_in_Br[max(rg - 12, 0)].tolist()
        out['qR_pre'] = hand20(q[max(rg - 12, 0), 0]).tolist()
    if ordered and ev['scrub_end'] is not None:
        a, b = ev['scrub_low'], ev['scrub_end']
        idx = np.linspace(a, b, N_KNOTS).round().astype(int)
        out['brush_in_bottle_scrub'] = [Br_in_B[i].tolist() for i in idx]
        # cylindrical: bristle azimuth phi per knot, brush pose in cyl(phi) (consistent across azimuths)
        phis = np.arctan2(bl[idx, 1], bl[idx, 0])
        out['scrub_phi'] = phis.tolist()
        out['brush_in_cyl_scrub'] = [(inv(cyl(p)) @ Br_in_B[i]).tolist() for p, i in zip(phis, idx)]
        pp = np.arctan2(bl[max(a - 10, 0), 1], bl[max(a - 10, 0), 0])
        out['brush_in_cyl_prescrub'] = (inv(cyl(phis[0])) @ Br_in_B[max(a - 10, 0)]).tolist()
        # roll-free description: bristle point (r, z) and brush long-axis direction (+x_brush, towards the handle) in cyl(phi)
        out['scrub_bristle_rz'] = [[float(np.hypot(*bl[i, :2])), float(bl[i, 2])] for i in idx]
        out['scrub_axis_cyl'] = [(cyl(p)[:3, :3].T @ Br_in_B[i, :3, 0]).tolist() for p, i in zip(phis, idx)]
        j = max(a - 10, 0)
        out['prescrub_bristle_rz'] = [float(np.hypot(*bl[j, :2])), float(bl[j, 2])]
        out['prescrub_axis_cyl'] = (cyl(phis[0])[:3, :3].T @ Br_in_B[j, :3, 0]).tolist()
        out['prescrub_dphi'] = float(np.arctan2(bl[j, 1], bl[j, 0]) - phis[0])
        out['bristle_in_bottle_scrub'] = bl[idx].tolist()
        out['scrub_frames'] = int(b - a)
        # approach: brush in bottle frame 10 frames before band 0
        out['brush_in_bottle_prescrub'] = Br_in_B[max(a - 10, 0)].tolist()
        path = np.sum(np.linalg.norm(np.diff(bl[a:b + 1], axis=0), axis=1))
        out['bristle_path_m'] = float(path)
    return out


def keyframes(root, outp):
    eps = []
    for z in sorted(Path(root).glob('states-*.zip')):
        for name in sorted(n[:-5] for n in zipfile.ZipFile(z).namelist() if n.endswith('.json')):
            meta, st = read_episode(root, name)
            if meta['source_task'] != SOURCE:
                continue
            src = read_render_inputs(root, meta)
            e = analyse(meta, st)
            e.update(episode=name, construction_seed=src['construction_seed'], reset_seed=src['episode_reset_seed'])
            eps.append(e)
    agg_out = {}
    for key in ('L_in_bottle_hold', 'L_in_bottle_pre', 'R_in_brush_hold', 'R_in_brush_grasp', 'R_in_brush_pre', 'R_in_brush_lift', 'R_in_H_lift',
                'brush_in_bottle_prescrub', 'L_in_cyl_hold', 'L_in_cyl_pre', 'brush_in_cyl_prescrub'):
        ms = [np.asarray(e[key]) for e in eps if key in e]
        m, s = agg(ms)
        agg_out[key] = dict(T=m.tolist(), n=len(ms), **s)
    for key in ('qL_hold', 'qL_pre', 'qR_hold', 'qR_grasp', 'qR_pre', 'qR_lift'):
        a = np.stack([e[key] for e in eps if key in e])
        agg_out[key] = dict(median=np.median(a, 0).tolist(), std=a.std(0).tolist(), n=len(a))
    sc = [np.asarray(e['brush_in_bottle_scrub']) for e in eps if 'brush_in_bottle_scrub' in e]
    agg_out['brush_in_bottle_scrub'] = dict(T=[agg(list(np.stack(sc)[:, k]))[0].tolist() for k in range(N_KNOTS)], n=len(sc))
    cs = [np.asarray(e['brush_in_cyl_scrub']) for e in eps if 'brush_in_cyl_scrub' in e]
    agg_out['brush_in_cyl_scrub'] = dict(T=[agg(list(np.stack(cs)[:, k]))[0].tolist() for k in range(N_KNOTS)],
                                         rot_dev_deg_median=[agg(list(np.stack(cs)[:, k]))[1]['rot_dev_deg_median'] for k in range(N_KNOTS)])
    gp = [np.asarray(e['grasp_palm_in_brush0']) for e in eps if 'grasp_palm_in_brush0' in e]
    gk = [agg(list(np.stack(gp)[:, k])) for k in range(N_GRASP)]
    agg_out['grasp_palm_in_brush0'] = dict(T=[g[0].tolist() for g in gk], pos_std=[g[1]['pos_std'] for g in gk],
                                           rot_dev_deg_median=[g[1]['rot_dev_deg_median'] for g in gk], n=len(gp))
    agg_out['grasp_q'] = np.median(np.stack([e['grasp_q'] for e in eps if 'grasp_q' in e]), 0).tolist()
    agg_out['grasp_frames'] = float(np.median([e['grasp_frames'] for e in eps if 'grasp_frames' in e]))
    for k in range(0, N_GRASP, 3):
        print('grasp knot', k, np.round(gk[k][0][:3, 3], 3), 'std', np.round(gk[k][1]['pos_std'], 3), 'rotdev', round(gk[k][1]['rot_dev_deg_median'], 1),
              'q', np.round(np.asarray(agg_out['grasp_q'][k])[[0, 4, 8, 12, 16]], 2))

    def unit_mean(v):
        v = np.asarray(v).mean(0)
        return (v / np.linalg.norm(v)).tolist()
    ax = np.stack([e['scrub_axis_cyl'] for e in eps if 'scrub_axis_cyl' in e])
    rz = np.stack([e['scrub_bristle_rz'] for e in eps if 'scrub_bristle_rz' in e])
    agg_out['scrub_axis_cyl'] = [unit_mean(ax[:, k]) for k in range(N_KNOTS)]
    agg_out['scrub_axis_spread_deg'] = [float(np.median(np.degrees(np.arccos(np.clip(ax[:, k] @ np.asarray(agg_out['scrub_axis_cyl'][k]), -1, 1))))) for k in range(N_KNOTS)]
    agg_out['scrub_bristle_rz'] = np.median(rz, 0).tolist()
    agg_out['prescrub_axis_cyl'] = unit_mean([e['prescrub_axis_cyl'] for e in eps if 'prescrub_axis_cyl' in e])
    agg_out['prescrub_bristle_rz'] = np.median([e['prescrub_bristle_rz'] for e in eps if 'prescrub_bristle_rz' in e], 0).tolist()
    agg_out['prescrub_dphi'] = float(np.median([e['prescrub_dphi'] for e in eps if 'prescrub_dphi' in e]))
    ph = np.stack([e['scrub_phi'] for e in eps if 'scrub_phi' in e])
    agg_out['scrub_phi'] = dict(median=np.median(ph, 0).tolist(), p10=np.percentile(ph, 10, 0).tolist(), p90=np.percentile(ph, 90, 0).tolist())
    lp = np.array([e['L_phi'] for e in eps if 'L_phi' in e])
    agg_out['L_phi'] = dict(median=float(np.median(lp)), p10=float(np.percentile(lp, 10)), p90=float(np.percentile(lp, 90)))
    agg_out['bristle_in_bottle_scrub'] = np.median(np.stack([e['bristle_in_bottle_scrub'] for e in eps if 'bristle_in_bottle_scrub' in e]), 0).tolist()
    for key in ('scrub_frames', 'bristle_path_m', 'frames', 'bottle_max_disp', 'bottle_min_up'):
        a = np.array([e[key] for e in eps if key in e], float)
        agg_out[key] = dict(median=float(np.median(a)), p10=float(np.percentile(a, 10)), p90=float(np.percentile(a, 90)))
    for k in eps[0]['events']:
        a = np.array([e['events'][k] for e in eps if e['events'][k] is not None], float)
        agg_out['event_' + k] = dict(median=float(np.median(a)), p10=float(np.percentile(a, 10)), p90=float(np.percentile(a, 90)), n=len(a))
    agg_out['ordered_bands'] = int(sum(e['ordered_bands'] for e in eps))
    Path(outp).write_text(json.dumps(dict(n=len(eps), aggregate=agg_out, episodes=eps), indent=1))
    print(json.dumps({k: v for k, v in agg_out.items() if k.startswith('event_') or k in ('scrub_frames', 'bristle_path_m', 'ordered_bands', 'bottle_max_disp')}, indent=0))
    print('scrub_phi deg', np.round(np.degrees(agg_out['scrub_phi']['median']), 0), 'L_phi deg', np.degrees(agg_out['L_phi']['median']))
    for k in range(0, N_KNOTS, 3):
        print('knot', k, 'bristle r,z', np.round(agg_out['scrub_bristle_rz'][k], 3), 'axis(cyl)', np.round(agg_out['scrub_axis_cyl'][k], 2),
              'spread deg', round(agg_out['scrub_axis_spread_deg'][k], 1))
    print('prescrub r,z', np.round(agg_out['prescrub_bristle_rz'], 3), 'axis', np.round(agg_out['prescrub_axis_cyl'], 2), 'dphi', np.degrees(agg_out['prescrub_dphi']))
    yc = np.array([e['brush_yaw_change_deg'] for e in eps if 'brush_yaw_change_deg' in e])
    yc = (yc + 180) % 360 - 180
    print('brush yaw change during author grasp deg: median', np.median(yc), 'p10', np.percentile(yc, 10), 'p90', np.percentile(yc, 90))
    for key in ('R_in_H_lift', 'L_in_cyl_hold', 'L_in_cyl_pre', 'brush_in_cyl_prescrub', 'L_in_bottle_hold', 'R_in_brush_hold', 'R_in_brush_grasp', 'R_in_brush_pre'):
        m = np.asarray(agg_out[key]['T'])
        print(key, np.round(m[:3, 3], 3), 'rotvec', np.round(R.from_matrix(m[:3, :3]).as_rotvec(), 2), 'std', np.round(agg_out[key]['pos_std'], 3), 'rotdev', round(agg_out[key]['rot_dev_deg_median'], 1))


def frames(root, vdir, kf, outdir, episodes):
    import cv2
    kfd = {e['episode']: e for e in json.loads(Path(kf).read_text())['episodes']}
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    rows = {}
    for ep in episodes:
        ev = dict(kfd[ep]['events']); ev['approach'] = max((ev['left_grasp'] or 20) - 15, 0)
        idx = int(ep[1:])
        caps = {}
        for cam in ('front', 'wrist_left', 'wrist_right'):
            cap = cv2.VideoCapture(str(Path(vdir) / f'{cam}_{idx:06d}.mp4'))
            fr = []
            while True:
                ok, im = cap.read()
                if not ok:
                    break
                fr.append(im)
            caps[cam] = fr
        for name, f in ev.items():
            if f is None:
                continue
            ims = [caps[c][min(f, len(caps[c]) - 1)] for c in ('front', 'wrist_left', 'wrist_right')]
            ims = [cv2.resize(im, (640, 360)) for im in ims]
            tile = np.concatenate(ims, axis=1)
            cv2.putText(tile, f'{ep} {name} frame {f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            rows.setdefault(name, []).append(tile)
            cv2.imwrite(str(outdir / f'{ep}_{name}.png'), tile)
    for name, tiles in rows.items():
        cv2.imwrite(str(outdir / f'ref_{name}_main.png'), np.concatenate(tiles[:5], axis=0)[::2, ::2])
    print('wrote', sorted(rows))


if __name__ == '__main__':
    if sys.argv[1] == 'keyframes':
        keyframes(sys.argv[2], sys.argv[3])
    else:
        frames(*sys.argv[2:6], sys.argv[6:])
