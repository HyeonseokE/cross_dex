"""USD joint table of a floating hand in the format of the colleague's metadata/raw_kin/<hand>.json (RSS2027, 2026-11-25).

Their repo (xhand-wrist-offset-f) ships the table for allegro / leap / shadow / sharpa / wuji only; this writes the same
fields from a DexVerse hand USD so Inspire can be added: usd, bodies, joints [{name, path, type, body0, body1, pos0, rot0
(wxyz), pos1, rot1, excluded, schemas, axis, lower, upper}] (revolute limits in rad, prismatic in stage units), body_scale,
tendon_prims. Check: `--compare <their json>` prints the largest difference of every numeric field for the same hand.

  python usd_kin_dump.py <hand.usd> <out.json> [--compare <raw_kin/<hand>.json>]        (python with pxr)
"""
import json
import math
import sys

from pxr import Usd, UsdGeom, UsdPhysics


def dump(path):
    st = Usd.Stage.Open(path); bodies, joints, scale, tendons = [], [], {}, []
    for p in st.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(str(p.GetPath())); s = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            scale[str(p.GetPath())] = [float(s.GetRow3(i).GetLength()) for i in range(3)]
        if any("Tendon" in a for a in p.GetAppliedSchemas()):
            tendons.append({"path": str(p.GetPath()), "schemas": list(p.GetAppliedSchemas())})
        if p.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(p); b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
            q0, q1 = j.GetLocalRot0Attr().Get(), j.GetLocalRot1Attr().Get(); ex = j.GetExcludeFromArticulationAttr().Get()
            d = {"name": p.GetName(), "path": str(p.GetPath()), "type": p.GetTypeName(), "body0": str(b0[0]) if b0 else None, "body1": str(b1[0]) if b1 else None,
                 "pos0": [float(x) for x in j.GetLocalPos0Attr().Get()], "rot0": [float(q0.GetReal()), *map(float, q0.GetImaginary())],
                 "pos1": [float(x) for x in j.GetLocalPos1Attr().Get()], "rot1": [float(q1.GetReal()), *map(float, q1.GetImaginary())],
                 "excluded": bool(ex) if ex is not None else False, "schemas": list(p.GetAppliedSchemas())}
            if p.IsA(UsdPhysics.RevoluteJoint):
                r = UsdPhysics.RevoluteJoint(p); d["axis"] = r.GetAxisAttr().Get(); lo, hi = r.GetLowerLimitAttr().Get(), r.GetUpperLimitAttr().Get()
                d["lower"], d["upper"] = (math.radians(lo) if lo is not None else None), (math.radians(hi) if hi is not None else None)
            elif p.IsA(UsdPhysics.PrismaticJoint):
                r = UsdPhysics.PrismaticJoint(p); d["axis"] = r.GetAxisAttr().Get(); d["lower"], d["upper"] = r.GetLowerLimitAttr().Get(), r.GetUpperLimitAttr().Get()
            joints.append(d)
    return {"usd": path, "bodies": bodies, "joints": joints, "body_scale": scale, "tendon_prims": tendons}


if __name__ == "__main__":
    out = dump(sys.argv[1]); json.dump(out, open(sys.argv[2], "w"), indent=1)
    print("bodies", len(out["bodies"]), "joints", len(out["joints"]), {t: sum(j["type"] == t for j in out["joints"]) for t in sorted({j["type"] for j in out["joints"]})},
          "root joints (body0 None):", [j["name"] for j in out["joints"] if j["body0"] is None], "excluded:", [j["name"] for j in out["joints"] if j["excluded"]], "tendons", len(out["tendon_prims"]))
    if "--compare" in sys.argv:
        ref = json.load(open(sys.argv[sys.argv.index("--compare") + 1])); A = {j["name"]: j for j in out["joints"]}; B = {j["name"]: j for j in ref["joints"]}
        print("joint names equal", sorted(A) == sorted(B), "| only here", sorted(set(A) - set(B)), "| only ref", sorted(set(B) - set(A)))
        worst = {}
        for n in set(A) & set(B):
            for k in ("pos0", "rot0", "pos1", "rot1", "lower", "upper"):
                a, b = A[n].get(k), B[n].get(k)
                if a is None or b is None:
                    if a != b:
                        worst[k] = float("inf")
                    continue
                d = max(abs(x - y) for x, y in zip(a, b)) if isinstance(a, list) else abs(a - b); worst[k] = max(worst.get(k, 0.0), d)
            for k in ("type", "axis", "excluded"):
                if A[n].get(k) != B[n].get(k):
                    worst[k + "_mismatch"] = worst.get(k + "_mismatch", 0) + 1
            if (A[n]["body0"] or "").split("/")[-1] != (B[n]["body0"] or "").split("/")[-1] or A[n]["body1"].split("/")[-1] != B[n]["body1"].split("/")[-1]:
                worst["body_mismatch"] = worst.get("body_mismatch", 0) + 1
        print("max differences vs reference:", worst)
