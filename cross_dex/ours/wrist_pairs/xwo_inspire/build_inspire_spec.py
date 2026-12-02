"""Inspire hand spec for the colleague's f code (xhand-wrist-offset-f), built the way their prepare_metadata.py adds LEAP
(RSS2027, 2026-11-25). Their repo has no Inspire; the tactile pad definition (tactile_pads/floating_inspire_right.npz, from
DexVerse) is already there. Writes <metadata>/raw_kin/inspire.json (copy of the usd_kin_dump.py table) and <metadata>/hands/inspire.json:
  palm_body = wrist_kp_body = hand_base_link (the hand's base = its arm mounting face), palm keypoints = wrist (origin) and the
  index / middle / ring proximal joint origins, fingertips = *_tip link origins (B_offset_tip 0), finger order thumb, index,
  middle, ring, little (pinky).

  python build_inspire_spec.py <repo> <inspire_raw_kin.json>          (run with the repo on PYTHONPATH)
"""
import json
import shutil
import sys

import numpy as np

repo, raw = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
from xhand_latent.reference_kin import HandKin  # noqa: E402

shutil.copy(raw, f"{repo}/metadata/raw_kin/inspire.json")
kin = HandKin("inspire", usd_json=f"{repo}/metadata/raw_kin/inspire.json")
poses = {k: v[0] for k, v in kin.fk(np.zeros((1, len(kin.joint_order)))).items()}
palm = wrist = "hand_base_link"
tips = dict(zip(("thumb", "index", "middle", "ring", "little"), ("thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip")))
kp = {"wrist": poses[wrist][:3, 3]}
for finger, joint in (("index", "index_proximal_joint"), ("middle", "middle_proximal_joint"), ("ring", "ring_proximal_joint")):
    body = next(b for b, j in kin.joint.items() if j["name"] == joint); j = kin.joint[body]
    kp[finger] = (poses[j["parent"]] @ j["T0"])[:3, 3]
inv_palm = np.linalg.inv(poses[palm]); kp = {k: (inv_palm @ np.r_[p, 1])[:3].tolist() for k, p in kp.items()}
wrist_names = kin.chain_joints(palm); finger_joints = [n for n in kin.joint_order if n not in wrist_names]
fingers = {f: {"tip_link": tip, "B_offset_tip": [0., 0., 0.], "chain_joints": [n for n in kin.chain_joints(tip) if n not in wrist_names]} for f, tip in tips.items()}
limits = dict(zip(kin.joint_order, np.stack([kin.lower, kin.upper], axis=1).tolist()))
spec = {"hand": "inspire", "robot_type": "floating_inspire_right", "fingers": list(tips), "finger_valid": [True] * 5, "finger": fingers,
        "palm_body": palm, "wrist_kp_body": wrist, "palm_keypoints_in_palm_body": kp,
        "palm_frame_def": "origin=wrist kp; x=normalize(middle_mcp - wrist); y=index_mcp - ring_mcp orthogonalised to x; z=x cross y",
        "wrist_joints": wrist_names, "finger_joints": finger_joints, "usd_joint_order": kin.joint_order, "articulation_joint_names": kin.joint_order,
        "action_joint_names": ["x_translation_joint", "y_translation_joint", "z_translation_joint", "z_rotation_joint", "y_rotation_joint", "x_rotation_joint"] + finger_joints,
        "joint_limits_isaac": limits,
        "provenance": "Added 2026-11-25 (cross_dex/ours/wrist_pairs/xwo_inspire): DexVerse floating_inspire_hand_right.usd joint table, built like prepare_metadata.py's LEAP. Runtime joint ordering/offsets must be read from the live environment before replay.",
        "robotmeta": None}
json.dump(spec, open(f"{repo}/metadata/hands/inspire.json", "w"), indent=2)
print("wrist joints", wrist_names); print("finger joints", finger_joints); print("palm keypoints (palm body, mm)", {k: np.round(np.array(v) * 1e3, 1).tolist() for k, v in kp.items()})
print("finger chains", {f: v["chain_joints"] for f, v in fingers.items()})
