"""Build ``rokae_sharpa_{right,left}.xml`` (ROKAE AR5 + Sharpa Wave W02) for HandsOn.

Inputs (all in this repository):
  * ``handson/handson/sim/envs/xmls/rokae_wuji2_{side}.xml``: ROKAE arm, wrist
    flange/camera and the ``attachment_{side}`` -> ``{side}_hand_mount`` chain.
    The Newton Sharpa recordings use the same mount chain (attachment at
    z=0.09 on link7, hand_mount quat (0.7071, 0, 0, -/+0.7071), palm at identity
    under hand_mount; measured from ``newton_visual_body_pose``, std < 3e-8 m).
  * ``recorded_kinematics.json``: hand kinematics identified from the recorded
    link poses (collection model MZ-POC2-20260817-URDF-v5, thumb MCP_AA welded).
    Every joint sits at its child body origin and turns about child +z
    (rotation residual < 3e-7 rad).
  * ``joint_ranges.json``: official joint ranges widened (0.02 rad margin, exceeded
    side only) so the recorded Newton demos fit; used for range and ctrlrange.
  * Official Sharpa W02 MJCF (``d01/ha2.0/d01-w-w02/mjcf/D01W-W02-T5-WF-FTX-01.xml``,
    sharpa-robotics/sharpa-urdf-usd-xml, Apache-2.0): meshes, inertials, joint
    ranges and effort limits.  Its link frames differ from the recording model
    (MZ-POC2 revision), so each official body is attached to the recorded link
    with the constant offset that makes both models coincide at q = 0.  The
    official C_MC frame sits at +2 mm x in the recorded palm frame.

Run from the repository root: ``python3 cross_dex/handson/assets/sharpa_w02/build_rokae_sharpa.py``.
"""
from __future__ import annotations

import copy
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4] / "handson"
XML_DIR = REPO / "handson" / "handson" / "sim" / "envs" / "xmls"
OFFICIAL = REPO / "crosshand" / "assets" / "sharpa_w02" / "d01" / "ha2.0" / "d01-w-w02" / "mjcf" / "D01W-W02-T5-WF-FTX-01.xml"
KINEMATICS = HERE / "recorded_kinematics.json"
# Official ranges widened to cover the recorded demos (see joint_ranges.json "rule").
RANGES = HERE / "joint_ranges.json"
PALM_FROM_CMC = (np.array([0.002, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]))

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# Recorded joint suffix -> official joint suffix, in EEF52 order per finger.
JOINTS = {
    "thumb": (("cmc_fe", "CMC_FE"), ("cmc_aa", "CMC_AA"), ("mcp_fe", "MCP_FE"), ("ip", "IP")),
    "other": (("mcp_fe", "MCP_FE"), ("mcp_aa", "MCP_AA"), ("pip", "PIP"), ("dip", "DIP")),
}
# Recorded link k (1..4) -> official bodies merged into it (first one is the frame owner).
BODIES = {
    "thumb": (("CMC_VL",), ("MC",), ("MCP_VL", "PP"), ("DP", "elastomer")),
    "other": (("MCP_VL",), ("PP",), ("MP",), ("DP", "elastomer")),
}
# Newton collection drive gains (recording_schema physics_config.sharpa_grasp).
KP = {"cmc_fe": 1.65, "cmc_aa": 1.65, "mcp_fe": 0.932, "mcp_aa": 0.932, "ip": 0.319, "pip": 0.319, "dip": 0.18}
KV = {"cmc_fe": 0.0621709257, "cmc_aa": 0.0621709257, "mcp_fe": 0.0467254312, "mcp_aa": 0.0467254312,
      "ip": 0.0273363611, "pip": 0.0273363611, "dip": 0.0205343809}
# Authored collection contact parameters (sharpa_grasp.authored_mjwarp_contact_parameters).
COLLISION = dict(contype="2", conaffinity="5", friction="4.5 0.5 0.002", condim="4",
                 solref="0.004 1", solimp="0.95 0.99 0.001 0.5 2", priority="1")
VISUAL_RGBA = {"shell": "0.79 0.82 0.93 1", "pad": "0.87 0.87 0.89 1", "palm": "0.87 0.87 0.89 1"}


# ---------------------------------------------------------------- math
def qmat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mquat(m):
    t = np.trace(m)
    if t > 0:
        s = 2 * np.sqrt(t + 1)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + m[i, i] - m[j, j] - m[k, k])
        q = [0.0] * 4
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    q = np.array(q)
    return q * (1 if q[0] >= 0 else -1)


def tf(pos=None, quat=None):
    t = np.eye(4)
    if quat is not None:
        t[:3, :3] = qmat(quat)
    if pos is not None:
        t[:3, 3] = pos
    return t


def vec(text, default):
    return np.array([float(v) for v in (text or default).split()])


def fmt(values, digits=9):
    return " ".join(format(float(v) + 0.0, f".{digits}g") for v in values)


def body_tf(body):
    return tf(vec(body.get("pos"), "0 0 0"), vec(body.get("quat"), "1 0 0 0"))


def full_inertia(text):
    xx, yy, zz, xy, xz, yz = vec(text, "")
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def merge_inertials(parts):
    """parts: list of (mass, com[3], I[3x3] about com, all in the link frame)."""
    mass = sum(m for m, _, _ in parts)
    com = sum(m * c for m, c, _ in parts) / mass
    inertia = np.zeros((3, 3))
    for m, c, i in parts:
        d = c - com
        inertia += i + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return mass, com, inertia


# ---------------------------------------------------------------- official model
class Official:
    def __init__(self, path):
        self.root = ET.parse(path).getroot()
        self.bodies = {b.get("name"): b for b in self.root.iter("body")}
        self.meshes = {m.get("name"): m for m in self.root.iter("mesh")}
        self.parent = {c: p for p in self.root.iter("body") for c in p.findall("body")}

    def palm_frame(self, side, name):
        """Pose of an official body in the recorded palm frame at q = 0."""
        chain = []
        body = self.bodies[name]
        while body.get("name") != f"{side}_hand_C_MC":
            chain.append(body)
            body = self.parent[body]
        t = tf(*PALM_FROM_CMC)
        for b in reversed(chain):
            t = t @ body_tf(b)
        return t


def recorded_palm_frames(links):
    frames = {}
    for link in links:
        parent = frames.get(link["parent"], np.eye(4))
        frames[link["body"]] = parent @ tf(link["pos"], link["quat"])
    return frames


# ---------------------------------------------------------------- builder
def joint_range(joint_name, off_joint):
    entry = json.loads(RANGES.read_text())["joints"][joint_name]
    official = [float(v) for v in off_joint.get("range").split()]
    assert np.allclose(official, entry["official"]), (joint_name, official, entry["official"])
    return fmt(entry["range"])


def build(side):
    pre = side[0]
    official = Official(OFFICIAL)
    kin = json.loads(KINEMATICS.read_text())["sides"][side]
    rec_frames = recorded_palm_frames(kin)
    rec_by_body = {link["body"]: link for link in kin}

    template = ET.parse(XML_DIR / f"rokae_wuji2_{side}.xml").getroot()
    root = ET.Element("mujoco", {"model": f"rokae_sharpa_{side}"})
    for tag in ("compiler", "option"):
        root.append(copy.deepcopy(template.find(tag)))

    # ---- assets: arm + flange meshes from the template, Sharpa meshes from the vendored official model
    asset = ET.SubElement(root, "asset")
    for mesh in template.find("asset"):
        if mesh.get("file", "").startswith(("rokae_arm/", "wrist_fisheye/")):
            asset.append(copy.deepcopy(mesh))
    mesh_files = {}

    def mesh_name(official_mesh):
        src = official.meshes[official_mesh]
        path = (OFFICIAL.parent / src.get("file")).resolve()
        name = "sharpa_" + path.stem
        if name not in mesh_files:
            rel = os.path.relpath(path, XML_DIR)
            mesh_files[name] = rel
            ET.SubElement(asset, "mesh", {"name": name, "file": rel.replace(os.sep, "/")})
        return name

    # ---- worldbody: template arm, hand mount emptied and refilled
    worldbody = copy.deepcopy(template.find("worldbody"))
    root.append(worldbody)
    mount = next(b for b in worldbody.iter("body") if b.get("name") == f"{side}_hand_mount")
    for child in list(mount):
        mount.remove(child)
    mount.attrib.pop("childclass", None)

    def add_geoms(target, official_body, offset):
        """Copy visual/collision geoms of an official body into ``target`` (offset: target<-official)."""
        for geom in official_body.findall("geom"):
            local = offset @ tf(vec(geom.get("pos"), "0 0 0"), vec(geom.get("quat"), "1 0 0 0"))
            mesh = mesh_name(geom.get("mesh"))
            is_collision = geom.get("contype", "1") != "0"
            base = geom.get("name").replace("right_", "").replace("left_", "")
            attrs = {"name": f"{target.get('name')}_{base}", "type": "mesh", "mesh": mesh,
                     "pos": fmt(local[:3, 3]), "quat": fmt(mquat(local[:3, :3]))}
            if is_collision:
                attrs.update(group="2", rgba="0.20 0.35 0.90 0.18", **COLLISION)
            else:
                kind = "pad" if ("elastomer" in mesh or "pads" in mesh) else "palm" if "C_MC" in mesh else "shell"
                attrs.update(group="1", contype="0", conaffinity="0", density="0", rgba=VISUAL_RGBA[kind])
            ET.SubElement(target, "geom", attrs)

    def inertial_part(official_body, offset):
        inertial = official_body.find("inertial")
        if inertial is None:
            return None
        rot = offset[:3, :3]
        com = offset[:3, :3] @ vec(inertial.get("pos"), "0 0 0") + offset[:3, 3]
        i_body = full_inertia(inertial.get("fullinertia"))
        if inertial.get("quat"):
            r = qmat(vec(inertial.get("quat"), ""))
            i_body = r @ i_body @ r.T
        return float(inertial.get("mass")), com, rot @ i_body @ rot.T

    def set_inertial(target, parts):
        mass, com, inertia = merge_inertials([p for p in parts if p is not None])
        target.insert(0, ET.Element("inertial", {
            "pos": fmt(com), "mass": fmt([mass]),
            "fullinertia": fmt([inertia[0, 0], inertia[1, 1], inertia[2, 2],
                                inertia[0, 1], inertia[0, 2], inertia[1, 2]])}))

    palm = ET.SubElement(mount, "body", {"name": f"{side}_palm_link"})
    cmc = official.bodies[f"{side}_hand_C_MC"]
    palm_offset = official.palm_frame(side, cmc.get("name"))
    set_inertial(palm, [inertial_part(cmc, palm_offset)])
    add_geoms(palm, cmc, palm_offset)

    joint_rows = []
    bodies_by_name = {f"{side}_palm_link": palm}
    for f_index, finger in enumerate(FINGERS, 1):
        kind = "thumb" if finger == "thumb" else "other"
        for k in range(1, 5):
            name = f"{side}_finger{f_index}_link{k}"
            link = rec_by_body[name]
            parent = bodies_by_name[link["parent"]]
            body = ET.SubElement(parent, "body", {"name": name, "pos": fmt(link["pos"]), "quat": fmt(link["quat"])})
            bodies_by_name[name] = body
            rec_suffix, off_suffix = JOINTS[kind][k - 1]
            joint_name = f"{pre}_sharpa_{finger}_{rec_suffix}"
            assert joint_name == link["joint"], (joint_name, link["joint"])
            off_joint = next(j for j in official.root.iter("joint") if j.get("name") == f"{side}_{finger}_{off_suffix}")
            ET.SubElement(body, "joint", {
                "name": joint_name, "type": "hinge", "pos": "0 0 0", "axis": "0 0 1",
                "range": joint_range(joint_name, off_joint), "actuatorfrcrange": off_joint.get("actuatorfrcrange")})
            joint_rows.append((joint_name, rec_suffix, off_joint))
            link_inv = np.linalg.inv(rec_frames[name])
            parts = []
            for suffix in BODIES[kind][k - 1]:
                ob = official.bodies[f"{side}_{finger}_{suffix}"]
                offset = link_inv @ official.palm_frame(side, ob.get("name"))
                parts.append(inertial_part(ob, offset))
                add_geoms(body, ob, offset)
            set_inertial(body, parts)
            if k == 4:
                tip = official.bodies[f"{side}_{finger}_fingertip"]
                tip_pose = link_inv @ official.palm_frame(side, tip.get("name"))
                ET.SubElement(body, "site", {"name": f"{side}_finger{f_index}_tip", "pos": fmt(tip_pose[:3, 3]),
                                             "quat": fmt(mquat(tip_pose[:3, :3])), "group": "3",
                                             "size": "0.002", "rgba": "1 0 0 1"})

    # ---- contact: template arm excludes + Sharpa palm/proximal excludes
    contact = ET.SubElement(root, "contact")
    for ex in template.find("contact"):
        if "wuji2" not in (ex.get("body1", "") + ex.get("body2", "")):
            contact.append(copy.deepcopy(ex))
    ET.SubElement(contact, "exclude", {"body1": f"attachment_{side}", "body2": f"{side}_palm_link"})
    ET.SubElement(contact, "exclude", {"body1": f"link7_{side}", "body2": f"{side}_palm_link"})
    for f_index in range(1, 6):
        for k in (2, 3) if f_index == 1 else (2,):
            ET.SubElement(contact, "exclude", {"body1": f"{side}_palm_link", "body2": f"{side}_finger{f_index}_link{k}"})

    # ---- actuators: template arm motors + Sharpa position drives (collection gains)
    actuator = ET.SubElement(root, "actuator")
    for act in template.find("actuator"):
        if act.tag == "motor":
            actuator.append(copy.deepcopy(act))
    for joint_name, suffix, off_joint in joint_rows:
        ET.SubElement(actuator, "position", {
            "name": f"{joint_name}_actuator", "joint": joint_name, "kp": fmt([KP[suffix]]), "kv": fmt([KV[suffix]]),
            "ctrlrange": joint_range(joint_name, off_joint), "forcerange": off_joint.get("actuatorfrcrange")})

    # ---- sensors: template arm/flange sensors + Sharpa joint positions
    sensor = ET.SubElement(root, "sensor")
    for s in template.find("sensor"):
        if not s.get("name", "").startswith("wuji2_"):
            sensor.append(copy.deepcopy(s))
    for joint_name, _, _ in joint_rows:
        ET.SubElement(sensor, "jointpos", {"name": f"sharpa_{side}/{joint_name}_pos", "joint": joint_name})

    ET.indent(root, space="  ")
    out = XML_DIR / f"rokae_sharpa_{side}.xml"
    header = (
        f"<!-- Generated by cross_dex/handson/assets/sharpa_w02/build_rokae_sharpa.py. ROKAE arm from rokae_wuji2_{side}.xml;\n"
        "     Sharpa W02 kinematics from recorded_kinematics.json (Newton recording model MZ-POC2-20260817-URDF-v5,\n"
        "     thumb MCP_AA welded at 0); meshes, inertials and effort limits from the official\n"
        "     sharpa-robotics/sharpa-urdf-usd-xml W02 MJCF (Apache-2.0); joint ranges = official widened to the\n"
        "     recorded demos (joint_ranges.json). Do not edit by hand. -->\n")
    text = ET.tostring(root, encoding="unicode")
    out.write_text("<?xml version='1.0' encoding='utf-8'?>\n" + header + text + "\n")
    return out


if __name__ == "__main__":
    for s in ("right", "left"):
        print(build(s))
