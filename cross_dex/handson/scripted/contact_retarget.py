"""Contact-based retargeting of author demos (task independent).

Pipeline (each stage runs in the env that has its dependencies):
  1. dump_object_meshes(env, names)          [Isaac PhysX env]  object meshes in their rigid-body frame (npz)
  2. HandGeom(hand, side)                     [mujoco env]       hand link surface points (collision geoms) + FK
     extract_contacts(...)                                        per frame: hand part x object-frame point, distance, normal
  3. map_contacts(...) / contact_ik(...)                          same object-frame points with the corresponding target links
Part names: thumb/index/middle/ring/little x proximal/middle/distal, palm.  finger k = link{k}: link2 proximal, link3 middle, link4 distal
(link1 is the abduction knuckle, counted as proximal).
"""
import numpy as np

FINGERS = ('thumb', 'index', 'middle', 'ring', 'little')
SEGMENTS = {1: 'proximal', 2: 'proximal', 3: 'middle', 4: 'distal'}


# ----------------------------------------------------------------------------- stage 1 (Isaac)
def dump_object_meshes(env, names):
    """Return {name: dict(V=(n,3) body-frame verts, F=(m,3) tris, coll=(m,) bool collision mesh, paths=[...])}.
    The mesh-to-body transform is read from USD (static under the rigid-body prim), so it does not depend on the physics pose."""
    from pxr import Usd, UsdGeom, UsdPhysics
    out = {}
    for name in names:
        prim = env._find_rigid_body_prim(name)
        Mb = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        Mb_inv = np.linalg.inv(Mb)
        Vs, Fs, Cs, paths, off = [], [], [], [], 0
        for p in Usd.PrimRange(prim):
            if not p.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(p)
            v = np.asarray(mesh.GetPointsAttr().Get() or [], np.float64)
            cnt = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], int)
            idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], int)
            if not len(v) or not len(cnt):
                continue
            M = Mb_inv @ np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            v = v @ M[:3, :3].T + M[:3, 3]
            tris, s = [], 0
            for c in cnt:  # fan triangulation
                f = idx[s:s + c]
                tris += [(f[0], f[i], f[i + 1]) for i in range(1, c - 1)]
                s += c
            tris = np.asarray(tris, int) + off
            is_coll = p.HasAPI(UsdPhysics.CollisionAPI) or 'collision' in str(p.GetPath()).lower()
            Vs.append(v); Fs.append(tris); Cs.append(np.full(len(tris), is_coll)); paths.append(f'{p.GetPath()} coll={is_coll}')
            off += len(v)
        out[name] = dict(V=np.concatenate(Vs), F=np.concatenate(Fs), coll=np.concatenate(Cs), paths=paths)
    return out


def sample_surface(V, F, spacing=0.0015, seed=0):
    """Area-uniform surface samples with face normals (~1 point per spacing^2)."""
    rng = np.random.default_rng(seed)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    keep = area > 1e-12
    a, b, c, cr, area = a[keep], b[keep], c[keep], cr[keep], area[keep]
    n = int(min(max(area.sum() / spacing ** 2, 2000), 400000))
    fi = rng.choice(len(area), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    P = a[fi] + u[:, None] * (b[fi] - a[fi]) + v[:, None] * (c[fi] - a[fi])
    N = cr[fi] / (2 * area[fi])[:, None]
    return P, N


# ----------------------------------------------------------------------------- stage 2 (mujoco)
class HandGeom:
    """MuJoCo hand (rokae_<hand>_<side>.xml): FK with the palm link placed at a given world pose; per-link surface samples
    of the collision geoms (falls back to all geoms of the link). Points are kept in link frames."""

    def __init__(self, hand, side, xml_dir, spacing=0.002):
        import mujoco
        from handson.sim.envs.hand_specs import native_hand_joint_names
        self.mj, self.side = mujoco, side
        self.m = mujoco.MjModel.from_xml_path(str(xml_dir / f'rokae_{hand}_{side}.xml'))
        self.d = mujoco.MjData(self.m)
        self.names = list(native_hand_joint_names(hand, side))
        self.qadr = [self.m.joint(n).qposadr[0] for n in self.names]
        self.lo = np.array([self.m.joint(n).range[0] for n in self.names])
        self.hi = np.array([self.m.joint(n).range[1] for n in self.names])
        self.palm = self.m.body(f'{side}_palm_link').id
        self.parts = {'palm': self.palm}
        for f in range(1, 6):
            for k in range(1, 5):
                nm = f'{side}_finger{f}_link{k}'
                try:
                    self.parts[f'{FINGERS[f - 1]}_{k}'] = self.m.body(nm).id
                except KeyError:
                    pass
        self.pts = {}
        for part, b in self.parts.items():
            P, N = [], []
            geoms = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == b and self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
            coll = [g for g in geoms if self.m.geom_contype[g] or self.m.geom_conaffinity[g]]
            for g in (coll or geoms):
                mid = self.m.geom_dataid[g]
                V = self.m.mesh_vert[self.m.mesh_vertadr[mid]:self.m.mesh_vertadr[mid] + self.m.mesh_vertnum[mid]].astype(np.float64)
                F = self.m.mesh_face[self.m.mesh_faceadr[mid]:self.m.mesh_faceadr[mid] + self.m.mesh_facenum[mid]].astype(int)
                p, n = sample_surface(V, F, spacing)
                gm = _quat_mat(self.m.geom_quat[g])
                P.append(p @ gm.T + self.m.geom_pos[g]); N.append(n @ gm.T)
            if P:
                self.pts[part] = (np.concatenate(P), np.concatenate(N))

    def segment(self, part):
        if part == 'palm':
            return 'palm'
        f, k = part.rsplit('_', 1)
        return f'{f}_{SEGMENTS[int(k)]}'

    def fk(self, q, palm_T):
        """Link world transforms {part: 4x4} with the palm link at palm_T (4x4 world)."""
        self.d.qpos[:] = 0
        for a, v in zip(self.qadr, q):
            self.d.qpos[a] = v
        self.mj.mj_kinematics(self.m, self.d)
        Tp = _T(self.d.xpos[self.palm], self.d.xmat[self.palm].reshape(3, 3))
        G = palm_T @ np.linalg.inv(Tp)
        return {part: G @ _T(self.d.xpos[b], self.d.xmat[b].reshape(3, 3)) for part, b in self.parts.items()}


def _quat_mat(wxyz):
    from scipy.spatial.transform import Rotation as R
    w, x, y, z = wxyz
    return R.from_quat([x, y, z, w]).as_matrix()


def _T(p, Rm):
    m = np.eye(4); m[:3, :3] = Rm; m[:3, 3] = p
    return m


class ObjectField:
    """Object surface samples in the body frame with a KD-tree; signed distance ~ (x - nearest) . normal."""

    def __init__(self, V, F, spacing=0.0012):
        from scipy.spatial import cKDTree
        self.P, self.N = sample_surface(V, F, spacing)
        self.tree = cKDTree(self.P)

    def query(self, X):
        d, i = self.tree.query(X)
        s = np.einsum('ij,ij->i', X - self.P[i], self.N[i])
        return d, np.where(s < 0, -d, d), i


def extract_contacts(hand, q, palm_T, obj_T, field, contact_m=0.003, near_m=0.010):
    """One frame. Returns list of dict(part, segment, link_pt (link frame), obj_pt, obj_normal, dist) for every part whose
    closest sample is within near_m. dist < contact_m = contact (recorded as 'contact'), else 'near'."""
    Tw = hand.fk(q, palm_T)
    Oinv = np.linalg.inv(obj_T)
    rows = []
    for part, (P, N) in hand.pts.items():
        M = Oinv @ Tw[part]
        X = P @ M[:3, :3].T + M[:3, 3]
        d, sd, idx = field.query(X)
        j = int(np.argmin(d))  # unsigned (mesh normals may be inconsistent); sd only reported
        if d[j] > near_m:
            continue
        close = d < contact_m
        sel = close if close.any() else (np.arange(len(d)) == j)
        rows.append(dict(part=part, segment=hand.segment(part), kind='contact' if d[j] < contact_m else 'near',
                         dist=float(d[j]), signed=float(sd[j]), n_pts=int(close.sum()),
                         link_pt=P[sel].mean(0), obj_pt=field.P[idx[sel]].mean(0), obj_normal=field.N[idx[j]]))
    return rows
