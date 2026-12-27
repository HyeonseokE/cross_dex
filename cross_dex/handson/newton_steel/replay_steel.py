"""Physical replay of a HandsOn Sharpa W02 Newton recording with SolverSteel (pure Newton, no Isaac Sim).

What is taken from where
  * Solver: newton 1.9.0.dev0 @ f29662be (recorded revision; recorded Steel/collision/controller source
    hashes match), SolverSteel with the recorded options (iterations 12, drive rows, joint limits,
    velocity limits, joint friction, constraint capacities, no sleeping); physics dt 1/150 s, 5 substeps
    per 30 Hz action.
  * Task geometry: native HandsOn scene exported by export_scene.py (public Isaac Lab constructor), robots
    and its head rig ignored.
  * Robots: rokae_sharpa_{right,left}.xml (Sharpa kinematics fitted to the recording) placed so that the
    recorded link0 poses are reproduced.
  * Object mass / friction / restitution, robot friction classes, finger PD gains, effort and velocity
    limits, contact gap: recorded physics_config. Arm PD gains (160/16, 80/8) identified from the recorded
    per-substep explicit arm effort (fit_arm_gains.py, residual < 3e-6 N m).
  * Drive: recorded next_newton_substep_robot_joint_target applied at each physics substep; arms get the
    explicit PD + model gravity clamped to the effort limit (recorded contract), fingers an implicit Steel
    drive row whose target is biased by gravity/Kp (recorded contract), gravity recomputed every substep.
  * Initial state: recorded t0 robot joints, task rigid bodies and articulations (a state write before
    action 0; the original contract instead re-runs the seeded reset in the collector, which is not public).

Usage: python replay_steel.py <episode_dir> <scene_dir> <out_dir> [--device cuda:0] [--max-actions N]
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parents[4] / 'handson'
XMLS = REPO / 'handson' / 'handson' / 'sim' / 'envs' / 'xmls'
ARM_KP = [160.0] * 4 + [80.0] * 3
ARM_KD = [16.0] * 4 + [8.0] * 3
# Arm armature is not recorded. Without it the explicit 160/16 and 80/8 PD is unstable at 150 Hz on the
# wrist. 0.1 (joints 1-4) / 0.05 (5-7) best reproduce the recorded per-substep arm velocities of t43 from
# the recorded t0 state (grid 0.05..0.5); the public Newton B03 values are 0.5 / 0.2. Velocity limits:
# public _B03_NEWTON_ARM_{PROXIMAL,DISTAL}_VELOCITY_LIMIT.
ARM_ARMATURE = [float(os.environ.get('STEEL_ARM_ARMATURE_PROX', 0.1))] * 4 + [float(os.environ.get('STEEL_ARM_ARMATURE_DIST', 0.05))] * 3
ARM_VEL_LIMIT = [2.0] * 4 + [3.0] * 3


def load_episode(folder, keys=None):
    import zarr
    store = zarr.storage.ZipStore(str(Path(folder) / 'replay.zarr.zip'), mode='r')
    data = zarr.open(store, mode='r')['data']
    schema = json.loads((Path(folder) / 'recording_schema.json').read_text())
    manifest = json.loads((Path(folder) / 'replay_manifest.json').read_text())
    keys = keys or [k for k in data.keys() if not k.startswith(('newton_substep_tactile', 'next_newton_substep_tactile',
                                                                  'newton_rng', 'next_newton_rng'))]
    rec = {k: np.asarray(data[k]) for k in keys if k in data}
    return rec, schema['environment_schema']['newton'], manifest


def leaf(path):
    return str(path).rstrip('/').rsplit('/', 1)[-1]


def jkey(name):
    name = leaf(name)
    return name[:-2] if name.startswith('joint') and name.endswith('_1') else name


def quat_wxyz_to_xyzw(q):
    return np.asarray([q[1], q[2], q[3], q[0]], dtype=np.float64)


def quat_mul(a, b):  # xyzw
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def quat_inv(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quat_rot(q, v):
    qv = np.array([v[0], v[1], v[2], 0.0])
    return quat_mul(quat_mul(q, qv), quat_inv(q))[:3]


def tf_mul(a, b):  # (p, q_xyzw)
    return a[0] + quat_rot(a[1], b[0]), quat_mul(a[1], b[1])


def tf_inv(a):
    qi = quat_inv(a[1])
    return -quat_rot(qi, a[0]), qi


def quat_angle(a, b):
    d = abs(float(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b))))
    return 2.0 * np.arccos(min(1.0, d))


class Replay:
    def __init__(self, episode, scene_dir, device, robot_xml_dir=XMLS, log=print):
        import warp as wp
        import newton
        self.wp, self.newton, self.log = wp, newton, log
        self.rec, self.sch, self.manifest = load_episode(episode)
        self.pc = self.sch['physics_config']
        self.device = device
        self.scene_dir = Path(scene_dir)
        self.info = dict(episode=Path(episode).name, task=self.manifest['task']['name'], device=device,
                         newton=newton.__version__, warp=wp.__version__)
        self._build(robot_xml_dir)

    # ------------------------------------------------------------------ model
    def _build(self, robot_xml_dir):
        wp, newton = self.wp, self.newton
        rec, sch, pc = self.rec, self.sch, self.pc
        b = newton.ModelBuilder(up_axis=newton.Axis.Z)
        n0 = b.body_count
        b.add_usd(str(self.scene_dir / 'scene.usdc'), ignore_paths=['/World/HandsOnRobots.*'],
                  load_visual_shapes=False, load_static_visual_shapes=False, load_sites=False,
                  collapse_fixed_joints=False, enable_self_collisions=False)
        self.task_bodies = {b.body_label[i]: i for i in range(n0, b.body_count)}
        self.log('task bodies', list(self.task_bodies))
        # robots
        self.robot = {}
        sides = sch['robot_sides']
        for side in sides:
            start_body, start_joint, start_dof, start_coord = b.body_count, b.joint_count, b.joint_dof_count, b.joint_coord_count
            b.add_mjcf(str(Path(robot_xml_dir) / f'rokae_sharpa_{side}.xml'), floating=False,
                       parse_visuals=False, parse_sites=False, enable_self_collisions=False,
                       ignore_inertial_definitions=False)
            bodies = {leaf(b.body_label[i]): i for i in range(start_body, b.body_count)}
            joints = {jkey(b.joint_label[i]): i for i in range(start_joint, b.joint_count)}
            self.robot[side] = dict(bodies=bodies, joints=joints, root_joint=start_joint)
        # joint index maps in recorded order (2 x 27)
        self.rec_joint_names = {s: [jkey(n) for n in sch['robot_joint_names'][s]] for s in sides}
        self.dof_of = {}
        for s in sides:
            idx = []
            for n in self.rec_joint_names[s]:
                j = self.robot[s]['joints'][n]
                idx.append(b.joint_qd_start[j])
            self.dof_of[s] = np.asarray(idx)
        # place each robot so that its recorded link0 pose is reproduced
        labels = sch['recorded_visual_state']['body_labels']
        vis0 = np.asarray(rec['newton_visual_body_pose'][0], dtype=np.float64)
        for s in sides:
            li = [i for i, l in enumerate(labels) if leaf(l) == f'link0_{s}']
            j = self.robot[s]['root_joint']
            if b.joint_type[j] != newton.JointType.FIXED or b.joint_parent[j] != -1:
                raise RuntimeError(f'unexpected robot root joint for {s}')
            # link0 is the child of base (fixed); compose: world <- base (root joint X_p) <- link0
            target = (vis0[li[0], :3], vis0[li[0], 3:7])
            base_body = b.joint_child[j]
            link0 = self.robot[s]['bodies'][f'link0_{s}']
            # find the joint whose child is link0
            jl = [k for k in range(b.joint_count) if b.joint_child[k] == link0][0]
            Xp = b.joint_X_p[jl]
            Xc = b.joint_X_c[jl]
            base_to_link0 = tf_mul((np.array(Xp.p), np.array(Xp.q)), tf_inv((np.array(Xc.p), np.array(Xc.q))))
            Xc0 = b.joint_X_c[j]
            world_base = tf_mul(target, tf_inv(base_to_link0))
            world_base_joint = tf_mul(world_base, (np.array(Xc0.p), np.array(Xc0.q)))
            b.joint_X_p[j] = wp.transform(wp.vec3(*world_base_joint[0]), wp.quat(*world_base_joint[1]))
            self.info.setdefault('robot_root_xform', {})[s] = [world_base_joint[0].tolist(), world_base_joint[1].tolist()]
        # --- recorded state mapping for task bodies
        self.rigid_map, self.art_map = {}, {}
        lab_by_leaf = {}
        for lbl, i in self.task_bodies.items():
            lab_by_leaf.setdefault(leaf(lbl), []).append(i)
        for ri, name in enumerate(sch.get('rigid_body_names', [])):
            c = lab_by_leaf.get(leaf(name), [])
            if len(c) != 1:
                raise RuntimeError(f'recorded rigid body {name} matches {c}')
            self.rigid_map[ri] = c[0]
        for ai, name in enumerate(sch.get('articulation_names', [])):
            c = lab_by_leaf.get(leaf(name), [])
            if len(c) != 1:
                raise RuntimeError(f'recorded articulation {name} matches {c}')
            dofs = []
            for dn in sch['articulation_dof_names'].get(name, []):
                js = [k for k in range(b.joint_count) if leaf(b.joint_label[k]) == dn]
                if len(js) != 1:
                    raise RuntimeError(f'articulation dof {dn} matches {js}')
                dofs.append(js[0])
            self.art_map[ai] = (c[0], dofs)
        # fixed / kinematic task bodies: move their world anchor to the recorded t0 pose
        st0 = rec.get('newton_task_rigid_body_state')
        self.fixed_task = []
        for ri, bi in self.rigid_map.items():
            js = [k for k in range(b.joint_count) if b.joint_child[k] == bi]
            if js and b.joint_type[js[0]] == newton.JointType.FIXED and b.joint_parent[js[0]] == -1:
                p = st0[0][ri][:3]
                q = quat_wxyz_to_xyzw(st0[0][ri][3:7])
                Xc = b.joint_X_c[js[0]]
                X = tf_mul((p, q), (np.array(Xc.p), np.array(Xc.q)))
                b.joint_X_p[js[0]] = wp.transform(wp.vec3(*X[0]), wp.quat(*X[1]))
                self.fixed_task.append(leaf(b.body_label[bi]))
        # kinematic task bodies: everything recorded as fixed (no recorded mass) or not part of the recorded
        # dynamic state (head rig, target markers) keeps its pose; recorded dynamic bodies stay dynamic.
        dynamic = set(self.rigid_map.values()) | {bi for bi, _ in self.art_map.values()}
        for path, prop in pc['object_properties']['bodies'].items():
            c = lab_by_leaf.get(leaf(path), [])
            if len(c) == 1 and not prop.get('mass_kg'):
                dynamic.discard(c[0])
        # bodies of recorded articulations (all links) stay dynamic
        art_links = set()
        for bi, _ in self.art_map.values():
            root = b.body_label[bi].rsplit('/', 1)[0]
            art_links |= {i for l, i in self.task_bodies.items() if l.startswith(root + '/')}
        self.kinematic = []
        for lbl, bi in self.task_bodies.items():
            if bi in dynamic or bi in art_links:
                continue
            b.body_flags[bi] = int(newton.BodyFlags.KINEMATIC)
            self.kinematic.append(leaf(lbl))
        self.info['kinematic_task_bodies'] = self.kinematic
        # --- material, mass
        op = pc['object_properties']
        shape_body = np.asarray(b.shape_body)
        mu = list(b.shape_material_mu)
        rest = list(b.shape_material_restitution)
        applied = {}
        for path, prop in op['bodies'].items():
            cands = lab_by_leaf.get(leaf(path), [])
            if len(cands) != 1:
                applied[path] = 'unmatched'
                continue
            bi = cands[0]
            sh = np.nonzero(shape_body == bi)[0]
            for si in sh:
                mu[si] = prop['friction']
                rest[si] = prop.get('restitution', 0.0)
            if prop.get('mass_kg') and b.body_mass[bi] > 0:
                scale = prop['mass_kg'] / b.body_mass[bi]
                b.body_mass[bi] = prop['mass_kg']
                b.body_inv_mass[bi] = 1.0 / prop['mass_kg']
                I = np.array(b.body_inertia[bi]).reshape(3, 3) * scale
                b.body_inertia[bi] = wp.mat33(*I.ravel())
                b.body_inv_inertia[bi] = wp.mat33(*np.linalg.inv(I).ravel()) if np.linalg.det(I) > 0 else b.body_inv_inertia[bi]
            applied[path] = dict(shapes=len(sh), recorded_shapes=prop.get('shapes'), mass=prop.get('mass_kg'))
        # static shapes (body -1): recorded static entries by name substring
        static_ids = np.nonzero(shape_body == -1)[0]
        for name, prop in op.get('static', {}).items():
            key = leaf(name)
            hit = [si for si in static_ids if key.lower() in b.shape_label[si].lower()]
            for si in hit:
                mu[si] = prop['friction']
                rest[si] = prop.get('restitution', 0.0)
            applied['static:' + name] = dict(shapes=len(hit), recorded_shapes=prop.get('shapes'))
        robot_bodies = {bi: (s, n) for s in sides for n, bi in self.robot[s]['bodies'].items()}
        rp = op['robot']
        counts = dict(arm_shell=0, fingertip_pad=0, hand_skin=0)
        gap = float(pc.get('sharpa_grasp', {}).get('contact_gap_m', 0.0))
        gaps = list(b.shape_gap)
        for si in range(b.shape_count):
            bi = shape_body[si]
            if bi not in robot_bodies:
                continue
            s, n = robot_bodies[bi]
            if re.search(r'finger\d_link4', n):
                cls = 'fingertip_pad'
            elif 'palm' in n or 'finger' in n:
                cls = 'hand_skin'
            else:
                cls = 'arm_shell'
            counts[cls] += 1
            mu[si] = rp[cls]['friction']
            rest[si] = rp[cls]['restitution']
            if cls != 'arm_shell' and gap > 0:
                gaps[si] = gap
        # Object/arm contact gap is not recorded; the USD import carries PhysX contactOffset (0.1 m here),
        # which makes the mesh narrow phase enumerate huge triangle sets. Cap it (speculative distance only).
        cap = float(os.environ.get('STEEL_GAP_CAP', 0.01))
        gaps = [min(g_, cap) for g_ in gaps]
        self.info['gap_cap_m'] = cap
        b.shape_material_mu = mu
        b.shape_material_restitution = rest
        b.shape_gap = gaps
        applied['robot_shape_classes'] = dict(ours=counts, recorded={k: v['shapes'] for k, v in rp.items()})
        self.info['properties'] = applied
        # --- drives
        sg = pc['sharpa_grasp']
        self.arm_dofs, self.finger_dofs = [], []
        ke, kd = list(b.joint_target_ke), list(b.joint_target_kd)
        eff, vel = list(b.joint_effort_limit), list(b.joint_velocity_limit)
        mode = list(b.joint_target_mode)
        arm_arm = list(b.joint_armature)
        self.arm_kp, self.arm_kd, self.arm_lim, self.finger_kp = [], [], [], []
        tel = self.sch['steel_drive_telemetry']
        lim54 = np.asarray(tel['effort_limit_nm'])
        for si_, s in enumerate(sides):
            for k, n in enumerate(self.rec_joint_names[s]):
                d = self.dof_of[s][k]
                if k < 7:
                    ke[d], kd[d] = 0.0, 0.0
                    mode[d] = int(newton.JointTargetMode.EFFORT)
                    eff[d] = float(lim54[si_ * 27 + k])
                    arm_arm[d] = ARM_ARMATURE[k]
                    vel[d] = ARM_VEL_LIMIT[k]
                    self.arm_dofs.append(d)
                    self.arm_kp.append(ARM_KP[k]); self.arm_kd.append(ARM_KD[k])
                    self.arm_lim.append(float(lim54[si_ * 27 + k]))
                else:
                    ke[d] = float(sg['stiffness_nm_per_rad'][n])
                    kd[d] = float(sg['damping_nm_s_per_rad'][n])
                    eff[d] = float(sg['effort_limit_sim_nm'][n])
                    vel[d] = float(sg['velocity_limit_rad_s'][n])
                    mode[d] = int(newton.JointTargetMode.POSITION)
                    self.finger_dofs.append(d)
                    self.finger_kp.append(ke[d])
        b.joint_target_ke, b.joint_target_kd = ke, kd
        b.joint_effort_limit, b.joint_velocity_limit = eff, vel
        b.joint_target_mode = mode
        b.joint_armature = arm_arm
        self.model = b.finalize(device=self.device)
        m = self.model
        self.info['model'] = dict(bodies=m.body_count, shapes=m.shape_count, joints=m.joint_count, dofs=m.joint_dof_count,
                                  fixed_task_bodies=self.fixed_task)
        S = pc['solver']
        self.solver = newton.solvers.SolverSteel(
            m, iterations=int(S['iterations']), drive_mode=S['drive_mode'],
            enable_joint_limits=bool(S['enable_joint_limits']),
            enable_joint_velocity_limits=bool(S['enable_joint_velocity_limits']),
            # Steel's CPU fallback lacks joint friction: CPU runs are structural debug runs only
            enable_joint_friction=bool(S['enable_joint_friction']) and not str(self.device).startswith('cpu'),
            articulation_constraint_max=int(S['articulation_constraint_max']),
            free_body_constraint_max=int(S['free_body_constraint_max']),
            enable_sleeping=bool(S['enable_sleeping']))
        self.s0, self.s1 = m.state(), m.state()
        self.control = m.control()
        self.pipeline = newton.CollisionPipeline(m)
        self.contacts = self.pipeline.contacts()
        self.obs = self.solver.observables(['contact_f'], contacts=self.contacts)
        self.shape_body_np = m.shape_body.numpy()
        self.body_leaf = [leaf(l) for l in m.body_label]
        self.joint_leaf = [leaf(l) for l in m.joint_label]
        self.dt = float(self.sch['physics_dt'])
        self.nsub = int(self.sch['n_substeps'])
        wpa = lambda x, dt=wp.float32: wp.array(np.asarray(x), dtype=dt, device=self.device)
        self.arm_idx = np.asarray(self.arm_dofs)
        self.fin_idx = np.asarray(self.finger_dofs)
        self.grav = wp.zeros(m.joint_dof_count, dtype=wp.float32, device=self.device)
        self.robot_mask = None

    # ------------------------------------------------------------------ state
    def set_initial_state(self):
        newton = self.newton
        m, rec, sch = self.model, self.rec, self.sch
        jqs = m.joint_q_start.numpy()
        jqds = m.joint_qd_start.numpy()
        jts = m.joint_target_q_start.numpy() if hasattr(m, 'joint_target_q_start') else jqs
        jchild = m.joint_child.numpy()
        jtype = m.joint_type.numpy()
        jdof = {}
        for j in range(m.joint_count):
            for k in range(jqds[j + 1] - jqds[j]):
                jdof[jqds[j] + k] = (j, k)
        # per recorded robot joint: (dof, coord, target) indices
        self.idx = {s: [(d, jqs[jdof[d][0]] + jdof[d][1], jts[jdof[d][0]] + jdof[d][1]) for d in self.dof_of[s]]
                    for s in sch['robot_sides']}
        q = m.joint_q.numpy().copy()
        qd = np.zeros(m.joint_dof_count)
        pos0 = rec['newton_robot_joint_position'][0]
        vel0 = rec['newton_robot_joint_velocity'][0]
        for si, s in enumerate(sch['robot_sides']):
            for k, (d, c, _) in enumerate(self.idx[s]):
                q[c] = pos0[si, k]
                qd[d] = vel0[si, k]

        def set_free(body, st):
            js = np.nonzero(jchild == body)[0]
            if not len(js) or jtype[js[0]] != int(newton.JointType.FREE):
                return False
            j = js[0]
            q[jqs[j]:jqs[j] + 3] = st[:3]
            q[jqs[j] + 3:jqs[j] + 7] = quat_wxyz_to_xyzw(st[3:7])
            qd[jqds[j]:jqds[j] + 3] = st[7:10]
            qd[jqds[j] + 3:jqds[j] + 6] = st[10:13]
            return True
        written = []
        if 'newton_task_rigid_body_state' in rec:
            for ri, bi in self.rigid_map.items():
                if set_free(bi, rec['newton_task_rigid_body_state'][0][ri]):
                    written.append(ri)
        for ai, (bi, dofs) in self.art_map.items():
            set_free(bi, rec['newton_task_articulation_root_state'][0][ai])
            for k, j in enumerate(dofs):
                q[jqs[j]] = rec['newton_task_articulation_dof_position'][0][ai, k]
                qd[jqds[j]] = rec['newton_task_articulation_dof_velocity'][0][ai, k]
        self.s0.joint_q.assign(q.astype(np.float32))
        self.s0.joint_qd.assign(qd.astype(np.float32))
        newton.eval_fk(m, self.s0.joint_q, self.s0.joint_qd, self.s0)
        self.info['initial_free_bodies_written'] = written
        self.base_target = self.control.joint_target_q.numpy().copy()
        # hold every non-robot target at its initial coordinate
        for j in range(m.joint_count):
            n = jqs[j + 1] - jqs[j] if j + 1 < len(jqs) else 0
            self.base_target[jts[j]:jts[j] + n] = q[jqs[j]:jqs[j] + n]
        self.control.joint_target_q.assign(self._targets(rec['newton_robot_joint_target'][0]))

    def _targets(self, tgt):
        t = self.base_target.copy()
        for si, s in enumerate(self.sch['robot_sides']):
            for k, (_, _, ti) in enumerate(self.idx[s]):
                t[ti] = tgt[si, k]
        return t

    # ------------------------------------------------------------------ step
    def gravity_force(self, state):
        from newton._src.sim.inverse_dynamics import eval_inverse_dynamics_passive
        self.grav.zero_()
        eval_inverse_dynamics_passive(self.model, state, gravity_force=self.grav)
        return self.grav.numpy()

    def substep(self, target):  # target (2,27) recorded order
        m = self.model
        q = self.s0.joint_q.numpy()
        qd = self.s0.joint_qd.numpy()
        g = self.gravity_force(self.s0)
        jf = np.zeros(m.joint_dof_count, np.float32)
        t = self._targets(target)
        for si, s in enumerate(self.sch['robot_sides']):
            for k, (d, c, ti) in enumerate(self.idx[s]):
                if k < 7:
                    e = ARM_KP[k] * (target[si, k] - q[c]) - ARM_KD[k] * qd[d]
                    lim = self.arm_lim[si * 7 + k]
                    jf[d] = np.clip(e + g[d], -lim, lim)
                else:
                    t[ti] = target[si, k] + g[d] / self.finger_kp[si * 20 + k - 7]
        self.control.joint_f.assign(jf)
        self.control.joint_target_q.assign(t.astype(np.float32))
        if os.environ.get('STEEL_NOCOLLIDE'):
            self.solver.step(self.s0, self.s1, self.control, None, self.dt)
        else:
            self.pipeline.collide(self.s0, self.contacts)
            self.solver.step(self.s0, self.s1, self.control, self.contacts, self.dt, observables=self.obs)
        self.s0, self.s1 = self.s1, self.s0
        return g

    # ------------------------------------------------------------------ success inputs
    def setup_success(self, checker_cls):
        m = self.model
        nb = m.body_count
        self.groups = {}
        for g, pred in checker_cls.groups.items():
            mask = np.zeros(nb + 1, bool)  # last entry = static (-1)
            for bi, n in enumerate(self.body_leaf):
                mask[bi] = pred(n)
            self.groups[g] = mask
        self.group_sizes = {g: int(v.sum()) for g, v in self.groups.items()}
        self.pairs = checker_cls.pairs
        jqs = m.joint_q_start.numpy()
        self.jcoord = {n: int(jqs[j]) for j, n in enumerate(self.joint_leaf)}
        self.bidx = {}
        for bi, n in enumerate(self.body_leaf):
            self.bidx.setdefault(n, bi)
        self.hand_links = {s: [bi for bi, n in enumerate(self.body_leaf) if n == f'{s}_palm_link' or n.startswith(f'{s}_finger')]
                           for s in ('left', 'right')}

    def success_state(self, step):
        bq = self.s0.body_q.numpy()
        bqd = self.s0.body_qd.numpy()
        q = self.s0.joint_q.numpy()
        force = {p: 0.0 for p in self.pairs}
        if self.contacts is not None and not os.environ.get('STEEL_NOCOLLIDE'):
            n = int(self.contacts.rigid_contact_count.numpy()[0])
            if n:
                s0 = self.contacts.rigid_contact_shape0.numpy()[:n]
                s1 = self.contacts.rigid_contact_shape1.numpy()[:n]
                b0 = np.where(s0 >= 0, self.shape_body_np[np.maximum(s0, 0)], -1)
                b1 = np.where(s1 >= 0, self.shape_body_np[np.maximum(s1, 0)], -1)
                f = np.linalg.norm(self.obs.contact_f.numpy()[:n, :3], axis=-1)
                for (a, b) in self.pairs:
                    A, B = self.groups[a], self.groups[b]
                    mk = (A[b0] & B[b1]) | (B[b0] & A[b1])
                    force[(a, b)] = float(f[mk].sum())
        names = self.bidx
        return dict(step=step, force=force,
                    pose={k: bq[i][:3] for k, i in names.items()},
                    pose_full={k: (bq[i][:3], bq[i][3:7]) for k, i in names.items()},
                    vel={k: bqd[i] for k, i in names.items()},
                    dof={k: float(q[c]) for k, c in self.jcoord.items()},
                    links={s: [bq[i][:3] for i in v] for s, v in self.hand_links.items()})

    # ------------------------------------------------------------------ readback
    def read(self):
        rec, m = self.rec, self.model
        body_q = self.s0.body_q.numpy()
        q = self.s0.joint_q.numpy()
        out = {}
        out['rigid'] = {ri: body_q[bi].copy() for ri, bi in self.rigid_map.items()}
        out['art_root'] = {ai: body_q[bi].copy() for ai, (bi, _) in self.art_map.items()}
        jqs = m.joint_q_start.numpy()
        out['art_dof'] = {ai: [float(q[jqs[j]]) for j in dofs] for ai, (_, dofs) in self.art_map.items()}
        out['robot_q'] = np.stack([[q[c] for (_, c, _) in self.idx[s]] for s in self.sch['robot_sides']])
        return out


def run(args):
    import warp as wp
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    R = Replay(args.episode, args.scene, args.device)
    R.set_initial_state()
    rec = R.rec
    T = len(rec['next_newton_substep_robot_joint_target'])
    if args.max_actions:
        T = min(T, args.max_actions)
    # gravity model check at recorded t0 (compare with recorded steel gravity request)
    g = R.gravity_force(R.s0)
    tel = np.asarray(rec['newton_steel_drive_gravity_effort'][0]) if 'newton_steel_drive_gravity_effort' in rec else None
    if tel is not None:
        ours = np.concatenate([g[R.dof_of[s]] for s in R.sch['robot_sides']])
        R.info['gravity_check_t0'] = dict(max_abs_err=float(np.abs(ours - tel).max()),
                                          arm_ours=ours[:7].round(3).tolist(), arm_rec=tel[:7].round(3).tolist())
    tg = rec['next_newton_substep_robot_joint_target']
    hist = dict(rigid=[], art_root=[], art_dof=[], robot_q=[])
    import success as SC  # same directory as this script
    src = R.info.get('task_source') or ''
    cls = next((c for k, c in SC.TASKS.items() if k in src or k in str(args.episode)), None)
    checker = None
    if cls is not None:
        R.setup_success(cls)
        s_init = R.success_state(-1)
        checker = cls(dict(dof0=s_init['dof']))
        R.info['success_groups'] = R.group_sizes
        R.info['success_checker'] = cls.__name__
    for i in range(T):
        for j in range(R.nsub):
            R.substep(tg[i, j])
            if checker is not None:
                checker.substep(R.success_state(i))
        if checker is not None:
            checker.control(i, R.success_state(i))
        r = R.read()
        if os.environ.get('STEEL_DEBUG') and i < 3:
            rq = rec['next_newton_robot_joint_position'][i]
            print('DBG step', i, 'arm err R', np.round(r['robot_q'][0, :7] - rq[0, :7], 4).tolist(),
                  'L', np.round(r['robot_q'][1, :7] - rq[1, :7], 4).tolist(), flush=True)
            print('DBG hand err R', np.round(r['robot_q'][0, 7:] - rq[0, 7:], 3).tolist(), flush=True)
            if R.contacts is not None:
                n = int(R.contacts.rigid_contact_count.numpy()[0])
                sh = R.contacts.rigid_contact_shape0.numpy()[:n], R.contacts.rigid_contact_shape1.numpy()[:n]
                bodies = R.model.shape_body.numpy()
                lab = R.model.body_label
                pairs = sorted({(leaf(lab[bodies[a]]) if bodies[a] >= 0 else 'static', leaf(lab[bodies[b]]) if bodies[b] >= 0 else 'static') for a, b in zip(*sh)})
                print('DBG contacts', n, pairs[:30], flush=True)
        hist['rigid'].append([r['rigid'][k] for k in sorted(r['rigid'])])
        hist['art_root'].append([r['art_root'][k] for k in sorted(r['art_root'])])
        hist['art_dof'].append([r['art_dof'][k] for k in sorted(r['art_dof'])])
        hist['robot_q'].append(r['robot_q'])
        if not np.isfinite(r['robot_q']).all():
            R.info['nonfinite_at'] = i
            break
    n = len(hist['robot_q'])
    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in hist.items()}
    # errors vs recording (positions after action i)
    err = {}
    if arrays['rigid'].size:
        recp = rec['next_newton_task_rigid_body_state'][:n, :, :3]
        err['rigid_pos_m'] = np.linalg.norm(arrays['rigid'][:, :, :3] - recp, axis=-1)
    if arrays['art_root'].size:
        recp = rec['next_newton_task_articulation_root_state'][:n, :, :3]
        err['art_root_pos_m'] = np.linalg.norm(arrays['art_root'][:, :, :3] - recp, axis=-1)
        err['art_dof'] = np.abs(arrays['art_dof'] - rec['next_newton_task_articulation_dof_position'][:n])
    rq = rec['next_newton_robot_joint_position'][:n]
    rv = rec['newton_robot_joint_valid'][0].astype(bool)
    e = np.abs(arrays['robot_q'] - rq)
    err['arm_rad'] = np.stack([e[:, s, :7].max(-1) for s in range(e.shape[1])], 1)
    err['hand_rad'] = np.stack([np.where(rv[s, 7:], e[:, s, 7:], 0).max(-1) for s in range(e.shape[1])], 1)
    np.savez_compressed(out / 'replay.npz', **arrays, **{'err_' + k: v for k, v in err.items()})
    summ = {k: dict(final=np.round(v[-1], 4).tolist(), max=np.round(v.max(0), 4).tolist()) for k, v in err.items()}
    if checker is not None:
        R.info['success'] = dict(success=checker.success_step is not None, first_success_action=checker.success_step,
                                 failure=checker.failure, failure_action=checker.failure_step,
                                 last_metrics=checker.trace[-1] if checker.trace else None)
        (out / 'success_trace.json').write_text(json.dumps(checker.trace[::5], default=float) + '\n')
    R.info.update(actions=n, requested=T, wall_s=round(time.monotonic() - t0, 1), errors=summ,
                  recorded_first_success=int(np.argmax(rec['succeed'])) if rec['succeed'].any() else None)
    (out / 'RESULT.json').write_text(json.dumps(R.info, indent=1, default=float) + '\n')
    print('STEEL RESULT ' + json.dumps(dict(task=R.info['task'], actions=n, success=R.info.get('success'),
                                            recorded_first_success=R.info['recorded_first_success'], errors=summ), default=float), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('episode')
    p.add_argument('scene')
    p.add_argument('output')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--max-actions', type=int, default=0)
    run(p.parse_args())


if __name__ == '__main__':
    main()
