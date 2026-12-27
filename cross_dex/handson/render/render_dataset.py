"""Camera videos for a LeRobot set whose PhysX states are stored (physx_<hand>_states/e*.npz + json), any task, any hand.
No physics: every frame writes the recorded robot joints and task objects back and draws the three recording cameras, with the
camera jitter, room (floor, table, light) and seeds of the PAIRED AUTHOR EPISODE (render-inputs.zip), so that the same layout has
the same background for every hand. Method and pose checks: scripts/physx_wuji1/render_rgbd.py (author tool); no depth here.

  frames  run.sh render_dataset.py --root <set> --author <physx_wuji1_states> --episodes 0,5 --out <dir> --frames 0,80,120   PNGs
  videos  run.sh render_dataset.py --root <set> --author <..> --episodes 0-49 --out <dir>      <dir>/<view>/episode_XXXXXX.mp4
The set names its paired author episode in source_manifest.jsonl (reference_wuji1_episode); with --author-set the root itself is
the author state folder and --episodes are public indices (check of this tool against the original videos).
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4] / 'handson'
sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parents[1] / 'scripted'), str(REPO / 'scripts' / 'physx_wuji1')]
VIEWS = dict(main='front', wrist_left='wrist_left', wrist_right='wrist_right')
SITES = re.compile(r'finger\d_tip$|attachment_site|optical_site|_site$')


def load(root, i, author, author_set):
    """-> (meta, states, render inputs of the paired author episode)"""
    from states import read_episode, read_render_inputs
    if author_set:
        m, s = read_episode(author, f'e{i:06d}')
        return m, s, read_render_inputs(author, m)
    d = next(root.glob('physx_*_states'))
    m = json.loads((d / f'e{i:06d}.json').read_text())
    b = (d / f'e{i:06d}.npz').read_bytes()
    assert hashlib.sha256(b).hexdigest() == m['npz_sha256'], i
    s = dict(np.load(d / f'e{i:06d}.npz'))
    row = next(r for r in map(json.loads, open(root / 'source_manifest.jsonl')) if r['episode_index'] == i)
    am, _ = read_episode(author, f"e{row['reference_wuji1_episode']:06d}")
    return m, s, read_render_inputs(author, am)


class Cameras:
    """three role cameras at the author's sampled poses, six render passes per view as in the recordings"""

    def __init__(self, env):
        from handson.evaluation import cameras, camera_contracts
        from handson.sim.isaaclab import calibrated_cameras, recording_cameras
        self.env, self.C = env, cameras
        self.contract = camera_contracts.current()
        self.products = cameras.role_render_products(env._cameras)
        self.mask = recording_cameras.wrist_obstruction_visibility_records(env._stage)
        cameras.prepare_toggle_safe_annotators(env._cameras, self.products)
        cameras.canonicalize_stage_lights(env, self.products)
        calibrated_cameras.verify(env._cameras)

    def episode(self, source):
        self.mounts = {}
        for role in self.C.SENSORS:
            spec, draw = self.contract['cameras'][role], source['cameras'][role]
            assert np.allclose(draw['intrinsic_matrix'][0], spec['K_effective'], atol=1e-3, rtol=0), role
            nominal = spec['nominal_world_pose_opengl' if role == 'main' else 'nominal_camera_to_palm_opengl']
            self.mounts[role] = np.asarray(nominal) @ self.C.pose_matrix(draw['translation_m'], draw['quaternion_wxyz'])

    def place(self, palms, roles):
        from scipy.spatial.transform import Rotation
        from handson.sim.isaaclab.compat import quat_wxyz_to_isaaclab
        from handson.sim.isaaclab.wrist_cable_visuals import update_wrist_cables
        env = self.env
        update_wrist_cables(env)
        for role in roles:
            cam, T = env._cameras[self.C.SENSORS[role]], self.mounts[role]
            if role != 'main':
                p = palms[role.removeprefix('wrist_')]
                T = self.C.pose_matrix(p[:3], p[3:7]) @ T
            q = Rotation.from_matrix(T[:3, :3]).as_quat()[[3, 0, 1, 2]]
            kw = dict(device=cam.device, dtype=env._torch.float32)
            cam._handson_sampled_pose = True
            try:
                cam.set_world_poses(env._torch.tensor(T[None, :3, 3], **kw), env._torch.tensor(np.asarray(quat_wxyz_to_isaaclab(q))[None], **kw), convention='opengl')
            finally:
                cam._handson_sampled_pose = False

    def split(self, one, roles):
        """one(role) under that view's exposure and wrist-obstruction mask"""
        import carb.settings
        from handson.sim.isaaclab import recording_cameras
        env, every = self.env, self.C.SENSORS
        try:
            self.C.SENSORS = {r: n for r, n in every.items() if r in roles}
            images, _ = self.C.capture_split_views(one, lambda side: recording_cameras.set_wrist_obstructions_hidden(env._stage, self.mask, bool(side)),
                                                   carb.settings.get_settings(), self.contract['photometry'])
        finally:
            self.C.SENSORS = every
            for product in self.products.values():
                product.set_updates_enabled(True)
        return images

    def __call__(self, palms, passes=6, roles=None):
        """roles: only these views (default all)"""
        env, roles = self.env, list(roles or self.C.SENSORS)
        self.place(palms, roles)

        def one(role):
            cam = env._cameras[self.C.SENSORS[role]]
            for other, product in self.products.items():
                product.set_updates_enabled(other == role)
            for _ in range(passes):
                env._sim.render()
                ready = self.C.has_frame(cam)
                if ready:
                    cam.update(0., force_recompute=True)
            assert ready, role
            rgb = cam.data.output['rgb'][0].detach().cpu().numpy()[..., :3]
            assert list(rgb.shape) == self.contract['cameras'][role]['image_hwc'] and rgb.dtype == np.uint8 and rgb.max() > rgb.min(), role
            return rgb
        return self.split(one, roles)


BEAT = [time.monotonic()]
BLACK = dict(ok=False, n={})        # wholly black pictures are an error (nothing drawn) unless the output folder holds a file 'allow_black': t37, the lens passes under the counter, 60 of 100 author demos have them too. Counted in render.jsonl


def watchdog(limit_s):
    """Kit sometimes hangs inside a render call: leave with code 3 so that the caller restarts (finished videos are skipped)"""
    import threading

    def loop():
        while time.monotonic() - BEAT[0] < limit_s:
            time.sleep(5)
        print(f'STALLED: no frame for {limit_s} s', flush=True)
        os._exit(3)
    threading.Thread(target=loop, daemon=True).start()


def stream(cam, role, ks, put_state, sink, lag=0):
    """One view, one render pass per frame: the image of frame k comes out `lag` passes later, so switching views (3 passes per
    frame and view) is avoided. put_state(k) writes frame k and returns the palm poses; sink(k, rgb) gets the frames in order."""
    env, out = cam.env, []

    def one(r):
        c = env._cameras[cam.C.SENSORS[r]]
        for other, product in cam.products.items():
            product.set_updates_enabled(other == r)
        seq = [ks[0]] * 6 + list(ks) + [ks[-1]] * lag       # 6: fill the buffers after a view switch
        for n, k in enumerate(seq):
            cam.place(put_state(k), [r])
            env._sim.render()
            if cam.C.has_frame(c):
                c.update(0., force_recompute=True)
            j = n - 6 - lag
            if j >= 0:
                rgb = c.data.output['rgb'][0].detach().cpu().numpy()[..., :3].copy()
                if BLACK['ok'] and rgb.max() == rgb.min() and rgb.max() < 16:
                    BLACK['n'].setdefault(r, []).append(int(ks[j]))
                else:
                    assert rgb.max() > rgb.min(), (r, ks[j])
                assert list(rgb.shape) == cam.contract['cameras'][r]['image_hwc'], (r, ks[j])
                sink(ks[j], rgb)
            BEAT[0] = time.monotonic()
        out.append(rgb)
        return rgb
    cam.split(one, [role])


class Video:
    def __init__(self, path, w, h, fps, crf):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.tmp = path, path.with_suffix('.part.mp4')
        self.p = subprocess.Popen(['ffmpeg', '-nostdin', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{w}x{h}',
                                   '-framerate', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', str(crf), '-pix_fmt', 'yuv420p',
                                   '-movflags', '+faststart', str(self.tmp)], stdin=subprocess.PIPE, env={'PATH': '/usr/bin:/bin'})

    def add(self, im):
        self.p.stdin.write(np.ascontiguousarray(im).tobytes())

    def close(self):
        self.p.stdin.close()
        assert self.p.wait() == 0, self.path
        self.tmp.rename(self.path)


def build(hand, source, out, spp):
    """same construction as the author tool; the packaged Wuji1 surfaces are kept off other hands"""
    import common
    import render_rgbd
    os.environ['CROSSHAND_HAND_TYPE'] = hand
    from handson.sim.isaaclab.abc_collection_env import HandsOnABCIsaacLabEnv
    if hand != 'wuji1':
        from handson.sim.isaaclab import default_appearance
        default_appearance.apply_robot = lambda stage, roots: dict(links=0, link_names=[], attached=[])
    common.pin_gpu(HandsOnABCIsaacLabEnv)
    if spp:                 # quality / time trade-off: samples per pixel of one render pass (author: 32)
        up = os.environ.update
        def update(*a, **k):
            for key in ('HANDSON_ISAACSIM_PATH_TRACING_SPP', 'HANDSON_ISAACSIM_PATH_TRACING_TOTAL_SPP'):
                if key in k:
                    k[key] = str(spp)
            return up(*a, **k)
        os.environ.update = update
    env, wrapped, trace = render_rgbd.build(source, None, out)
    n = arm = 0
    if hand != 'wuji1':     # MJCF site markers (coloured fingertip / flange dots) are not part of the robot
        from pxr import UsdGeom
        for prim in env._stage.Traverse():
            if ('/HandsOnRobots/' in str(prim.GetPath()) or '/World/env' in str(prim.GetPath())) and SITES.search(prim.GetName()) and prim.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(prim).MakeInvisible(); n += 1
        arm = arm_surfaces(env, out)
    print('BUILT', hand, 'hidden sites', n, 'author arm surfaces', arm, flush=True)
    return env, wrapped, trace


def arm_surfaces(env, work):
    """the author's surfaces of the arm links 0-7 (same arm for every hand); hand and flange keep their own model"""
    import shutil
    from handson.sim.isaaclab.blender_visual_layer import apply_blender_visual_bundle
    from handson.sim.isaaclab.render_assets import validate_assets
    src, dst = validate_assets() / 'robot', work / 'arm_bundle'
    m = json.loads((src / 'manifest.json').read_text())
    m['links'] = [x for x in m['links'] if re.fullmatch(r'link[0-7]_(left|right)', x['link_name'])]
    for x in [*m['links'], *m.get('dependencies', [])]:
        (dst / x['asset']).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / x['asset'], dst / x['asset'])
    (dst / 'manifest.json').write_text(json.dumps(m))
    return apply_blender_visual_bundle(env._stage, dst, tuple(env._reference_robot_visual_roots))['links']


def match_bodies(trace, meta, f):
    """recordings may list a task articulation among the rigid bodies too (or not): keep the live names, in recorded order"""
    live = [e.name for e in trace.rigid_bodies]
    keep = [i for i, n in enumerate(meta['rigid_body_names']) if n in live]
    m = dict(meta, rigid_body_names=[meta['rigid_body_names'][i] for i in keep], rigid_body_sources=[meta['rigid_body_sources'][i] for i in keep])
    return m, keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True); ap.add_argument('--author', type=Path, required=True)
    ap.add_argument('--author-set', action='store_true'); ap.add_argument('--episodes', required=True, help='0,3,10-19')
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--frames', default='', help='PNG of these frames only (negative: from the end)')
    ap.add_argument('--hand', default='', help='default: hand_type of the set'); ap.add_argument('--crf', type=int, default=18)
    ap.add_argument('--spp', type=int, default=0); ap.add_argument('--passes', type=int, default=3, help='render passes per view: 3 gives the same image as 6 (author), 2 mixes in the previous frame')
    ap.add_argument('--hold', default='', help='view=n of an arm that stays still, e.g. wrist_left=15')
    ap.add_argument('--stream', type=int, default=0, help='1: view by view with one pass per frame (same images, ~3x faster)')
    ap.add_argument('--lag', type=int, default=0, help='passes until a state shows up in the image; measured 0 within one view')
    ap.add_argument('--hold-db', type=float, default=45., help='two drawn frames count as the same view from this PSNR on')
    ap.add_argument('--stall-s', type=float, default=240)
    a = ap.parse_args()
    import render_rgbd
    eps = [k for x in a.episodes.split(',') for k in (range(int(x.split('-')[0]), int(x.split('-')[1]) + 1) if '-' in x else [int(x)])]
    hand = a.hand or ('wuji1' if a.author_set else next(a.root.glob('physx_*_states')).name.split('_')[1])
    a.out.mkdir(parents=True, exist_ok=True)
    work = a.out / f'work_{os.getpid()}'; work.mkdir()
    from handson.evaluation import camera_contracts
    from handson.replay.runtime import restore_episode_appearance
    env = cam = None
    first = True
    watchdog(a.stall_s)
    try:
        for i in eps:
            if not a.frames and all((a.out / v / f'episode_{i:06d}.mp4').exists() for v in VIEWS.values()):
                continue
            lock = a.out / 'lock' / str(i)          # several processes may share one output folder
            if not a.frames:
                lock.parent.mkdir(exist_ok=True)
                if lock.exists() and lock.read_text() != str(os.getpid()) and Path(f'/proc/{lock.read_text()}').exists():
                    continue
                lock.write_text(str(os.getpid()))
            meta, states, source = load(a.root, i, a.author, a.author_set)
            t0 = time.monotonic()
            if env is None:
                ctx = camera_contracts.use(source['public_task'], None); ctx.__enter__()
                task = source['public_task']
                env, _w, trace = build(hand, source, work, a.spp)
                cam = Cameras(env)
            else:
                assert source['public_task'] == task
                env.reset(seed=source['episode_reset_seed'])
                restore_episode_appearance(env, dict(profile=source['appearance'], assets_manifest_sha256=source['appearance_assets_manifest_sha256'],
                                                     source_metadata_sha256=source['render_metadata_sha256']))
            cam.episode(source)
            t1, n = time.monotonic(), meta['frames']
            idx = [int(x) % n for x in a.frames.split(',')] if a.frames else range(n)
            m2, keep = match_bodies(trace, meta, None)
            V, worst = {}, 0.
            BLACK.update(ok=(a.out / 'allow_black').exists(), n={})
            def put(role, k, im):
                v = VIEWS[role]
                if a.frames:
                    from PIL import Image
                    (a.out / v).mkdir(exist_ok=True)
                    Image.fromarray(im).save(a.out / v / f'e{i:06d}_f{k:04d}.png')
                else:
                    if v not in V:
                        V[v] = Video(a.out / v / f'episode_{i:06d}.mp4', im.shape[1], im.shape[0], meta['fps'], a.crf)
                    V[v].add(im)

            def draw(k, roles=None, warm=0):
                nonlocal worst
                f = {key: v[k] for key, v in states.items() if key.startswith('physx_')}
                for key in ('physx_task_rigid_body_state', 'physx_task_rigid_body_valid'):
                    if key in f:
                        f[key] = f[key][keep]
                trace.restore(f, {'physx': m2}, sync=True)
                worst = max(worst, max(render_rgbd.validate_pose(trace, m2, f).values()))
                palms = dict(zip(meta['robot_sides'], f['physx_tcp_state']))
                for _ in range(warm):
                    cam(palms, a.passes)
                im = cam(palms, a.passes, roles)
                BEAT[0] = time.monotonic()
                return im
            # a view of an arm that does not move (--hold) is drawn every n-th frame only; when two drawn frames differ, the
            # frames between them are drawn after all, so nothing that moves is lost
            if a.stream and not a.frames:
                def put_state(k):
                    nonlocal worst
                    f = {key: v[k] for key, v in states.items() if key.startswith('physx_')}
                    for key in ('physx_task_rigid_body_state', 'physx_task_rigid_body_valid'):
                        if key in f:
                            f[key] = f[key][keep]
                    trace.restore(f, {'physx': m2}, sync=True)
                    worst = max(worst, max(render_rgbd.validate_pose(trace, m2, f).values()))
                    return dict(zip(meta['robot_sides'], f['physx_tcp_state']))
                for _ in range(3 if first else 0):
                    draw(0)
                first = False
                same = lambda x, y: 10 * np.log10(255 ** 2 / max(float(np.mean((x.astype(float) - y) ** 2)), 1e-9)) >= a.hold_db \
                    and float((np.abs(x.astype(int) - y).max(2) > 25).mean()) < 5e-4  # noqa: E731
                H = {r: int(n) for r, n in (x.split('=') for x in a.hold.split(',') if x)}
                redrawn = 0
                for r in VIEWS:
                    if r in H:
                        key = sorted({*range(0, n, H[r]), n - 1})
                        im = {}
                        stream(cam, r, key, put_state, lambda k, x: im.__setitem__(k, x), a.lag)
                        moved = [(p, q) for p, q in zip(key, key[1:]) if not same(im[p], im[q])]
                        if moved:
                            more = [k for p, q in moved for k in range(p + 1, q)]
                            redrawn += len(more)
                            stream(cam, r, more, put_state, lambda k, x: im.__setitem__(k, x), a.lag)
                        for k in range(n):
                            put(r, k, im[k] if k in im else im[max(q for q in key if q <= k)])
                    else:
                        stream(cam, r, list(range(n)), put_state, lambda k, x: put(r, k, x), a.lag)
                idx, t2 = range(0), t1
            hold = {} if a.frames else {r: int(n) for r, n in (x.split('=') for x in a.hold.split(',') if x)}
            last, wait, redrawn = {}, {r: [] for r in hold}, 0
            for c, k in enumerate(idx):
                now = [r for r in VIEWS if r not in hold or c % hold[r] == 0 or c == len(idx) - 1]
                images = draw(k, None if len(now) == 3 else now, warm=3 if c == 0 else 0)
                for r in VIEWS:
                    if r not in images:
                        wait[r].append(k)
                        continue
                    if r in hold:
                        if wait[r]:
                            d = images[r].astype(float) - last[r]
                            same = 10 * np.log10(255 ** 2 / max(float(np.mean(d * d)), 1e-9)) >= a.hold_db and float((np.abs(d).max(2) > 25).mean()) < 5e-4
                            for q in wait[r]:
                                if same:
                                    put(r, q, last[r])
                                else:
                                    put(r, q, draw(q, [r])[r]); redrawn += 1
                            wait[r] = []
                        last[r] = images[r]
                    put(r, k, images[r])
                if c == 2:
                    t2 = time.monotonic()
            for x in V.values():
                x.close()
            dt = time.monotonic() - t1
            done = len(idx) or n
            per = (time.monotonic() - t2) / max(len(idx) - 3, 1) if len(idx) > 3 else dt / done
            row = dict(episode=i, frames=done, stream=bool(a.stream), setup_s=round(t1 - t0, 1), s_per_frame=round(per, 3), max_pose_error=worst, hold=a.hold, redrawn=redrawn, passes=a.passes, spp=a.spp or 32,
                       black={r: len(x) for r, x in BLACK['n'].items()}, appearance_from=source['episode_index'])
            with open(a.out / 'render.jsonl', 'a') as fh:
                fh.write(json.dumps(row) + '\n')
            print('RENDERED', json.dumps(row), flush=True)
        print('RENDER DONE', len(eps), flush=True)
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    import faulthandler
    import signal
    faulthandler.register(signal.SIGUSR1)       # kill -USR1 <pid> prints where it is
    code = 0
    try:
        main()
    except Exception:
        traceback.print_exc(); code = 1
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)
