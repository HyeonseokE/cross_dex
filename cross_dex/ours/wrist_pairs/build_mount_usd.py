"""Hand assets with the arm-mounting parts (RSS2027, 2026-11-24).

The DexVerse floating hands stop at the palm: Shadow has no forearm / wrist link, Sharpa no flange / wrist. This writes a
NEW asset next to the original one (the original is not touched):
  <robot_agents>/shadow/floating_shadow_right_mount/floating_shadow_right_mount.usd
  <robot_agents>/sharpa/floating_sharpa_wave_right_mount/floating_sharpa_wave_right_mount.usda
= the original stage as a sublayer + meshes fixed to the palm link (visual, and a convex-hull collider per part). No joint,
link or mass is added or changed (the palm mass is explicit), so the joint order and the kinematics are the original ones.
Part poses (palm link frame), sources as in mount_flange.json:
  shadow  wrist  = palm o T(0, 0, -0.034)          forearm = wrist o T(0, 0.010, -0.21301)   (WRJ1 = WRJ2 = 0; forearm origin = arm flange)
  sharpa  wrist  = C_MC o T(0, 0, -0.029)          flange  = wrist o T(0, 0, -0.0005)
Run with a python that has pxr and trimesh:
  python build_mount_usd.py --robot_agents <dir> --shadow_forearm forearm_E3M5.obj --shadow_wrist wrist_E3M5.obj --sharpa_flange flange_B.STL --sharpa_wrist wrist_B.STL
"""
import argparse
import os

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


def T(x, y, z):
    M = np.eye(4); M[:3, 3] = (x, y, z); return M


def build(src, out, link, parts, color):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        os.remove(out)
    st = Usd.Stage.CreateNew(out); st.GetRootLayer().subLayerPaths.append(os.path.relpath(src, os.path.dirname(out)))
    s0 = Usd.Stage.Open(src); dp = s0.GetDefaultPrim().GetPath(); st.SetDefaultPrim(st.GetPrimAtPath(dp))
    UsdGeom.SetStageUpAxis(st, UsdGeom.GetStageUpAxis(s0)); UsdGeom.SetStageMetersPerUnit(st, UsdGeom.GetStageMetersPerUnit(s0))
    base = dp.AppendChild(link); assert st.GetPrimAtPath(base).IsValid(), base
    mat = UsdShade.Material.Define(st, dp.AppendPath("Looks/mount_part")); sh = UsdShade.Shader.Define(st, mat.GetPath().AppendChild("surface")); sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color)); sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.1); mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdGeom.Xform.Define(st, base.AppendChild("mount_visuals")); UsdGeom.Xform.Define(st, base.AppendChild("mount_collisions"))
    for name, path, scale, M in parts:
        m = trimesh.load(path, force="mesh", process=True); v = np.asarray(m.vertices, float) * scale @ M[:3, :3].T + M[:3, 3]; f = np.asarray(m.faces)
        g = UsdGeom.Mesh.Define(st, base.AppendPath(f"mount_visuals/{name}")); g.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in v])
        g.CreateFaceVertexCountsAttr([3] * len(f)); g.CreateFaceVertexIndicesAttr(f.flatten().tolist()); g.CreateSubdivisionSchemeAttr("none")
        g.CreateDisplayColorAttr([Gf.Vec3f(*color)]); UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
        h = trimesh.Trimesh(v, f, process=False).convex_hull; hv, hf = np.asarray(h.vertices), np.asarray(h.faces)
        c = UsdGeom.Mesh.Define(st, base.AppendPath(f"mount_collisions/{name}")); c.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in hv])
        c.CreateFaceVertexCountsAttr([3] * len(hf)); c.CreateFaceVertexIndicesAttr(hf.flatten().tolist()); c.CreateSubdivisionSchemeAttr("none"); c.CreatePurposeAttr("guide")
        UsdPhysics.CollisionAPI.Apply(c.GetPrim()); UsdPhysics.MeshCollisionAPI.Apply(c.GetPrim()).CreateApproximationAttr("convexHull")
        print(f"  {name}: verts {len(v)} faces {len(f)} hull verts {len(hv)}  bbox mm {np.round(v.min(0) * 1e3).tolist()} {np.round(v.max(0) * 1e3).tolist()}")
    st.GetRootLayer().Save(); print("wrote", out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--robot_agents", required=True); [ap.add_argument("--" + k, default="") for k in ("shadow_forearm", "shadow_wrist", "sharpa_flange", "sharpa_wrist")]
    a = ap.parse_args(); R = a.robot_agents
    if a.shadow_forearm:
        wr = T(0, 0, -0.034); fa = wr @ T(0, 0.010, -0.21301)
        build(f"{R}/shadow/floating_shadow_right/floating_shadow_right.usd", f"{R}/shadow/floating_shadow_right_mount/floating_shadow_right_mount.usd", "palm",
              [("forearm", a.shadow_forearm, 0.001, fa), ("wrist", a.shadow_wrist, 0.001, wr)], (0.12, 0.12, 0.13))
    if a.sharpa_flange:
        wr = T(0, 0, -0.029); fl = wr @ T(0, 0, -0.0005)
        build(f"{R}/sharpa/floating_sharpa_wave_right/floating_sharpa_wave_right_mitmode.usda", f"{R}/sharpa/floating_sharpa_wave_right_mount/floating_sharpa_wave_right_mount.usda",
              "right_hand_C_MC", [("flange", a.sharpa_flange, 1.0, fl), ("wrist", a.sharpa_wrist, 1.0, wr)], (0.55, 0.57, 0.60))


if __name__ == "__main__":
    main()
