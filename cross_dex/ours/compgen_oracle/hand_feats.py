"""ours: a fixed descriptor of each robot hand from its URDF and pad meshes, in place of the hand one-hot of M2 (2026-11-28).

From the colleague's hand model (pd2: URDF kinematics + tactile pad meshes) and fk_offset.py's palm -> wrist transform:
  pad centres of the 5 fingers at three curl levels (open / half / full curl_pose), canonical palm frame   45
  pad mean normals at the open pose                                                                       15
  pad thickness and size (pad mesh)                                                                       10
  palm surface centre and palmar normal (palm pad mesh)                                                    6
  finger present mask, number of finger joints                                                             6
  canonical palm -> dataset wrist transform T_h (position 3, rot6d 6)                                      9
Missing fingers are zeros. The descriptor is a property of the hand only (no demo enters).

  dexlatent python hand_feats.py --xwo <repo> --inspire inspire_bridge.json --fk fk_offsets.npz --out hand_feats.npz
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

WP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wrist_pairs")
sys.path.insert(0, WP)


def main():
    ap = argparse.ArgumentParser()
    for k in ("xwo", "inspire", "fk", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    import train_f_cmp as T
    C, _ = T.load_pd2(os.path.abspath(a.xwo))
    from xwo_inspire.coupling import couple
    bridge = json.load(open(a.inspire)); bridge["mimic"] = {k: tuple(v) for k, v in bridge["mimic"].items()}
    F = np.load(a.fk); EH = [str(h) for h in F["hands"]]
    feats, names = [], None
    for hi, h in enumerate(EH):
        H = C.Hand(h, "cpu")
        if h == "inspire":
            couple(H.fk, bridge["mimic"])
        cols, nm = [], []
        for frac in (0.0, 0.5, 1.0):
            q = np.asarray(H.curl_pose(frac), np.float32)[None]
            with torch.no_grad():
                fing, mask, palm = H.features(torch.tensor(q))
            cols.append(fing[0, :, :3].numpy().ravel()); nm += [f"pad{f}_{x}_curl{frac}" for f in range(5) for x in "xyz"]
            if frac == 0.0:
                cols.append(fing[0, :, 3:6].numpy().ravel()); nm += [f"padn{f}_{x}" for f in range(5) for x in "xyz"]
                cols.append(fing[0, :, 6:8].numpy().ravel()); nm += [f"pad{f}_{k}" for f in range(5) for k in ("thick", "size")]
                cols.append(palm[0].numpy()); nm += ["palm_cx", "palm_cy", "palm_cz", "palm_nx", "palm_ny", "palm_nz"]
        cols.append(H.valid.astype(np.float32)); nm += [f"finger{f}_present" for f in range(5)]
        cols.append(np.array([H.dof], np.float32)); nm += ["dof"]
        Th = F["T"][hi]
        cols.append(np.r_[Th[:3, 3], Th[:3, 0], Th[:3, 1]].astype(np.float32)); nm += ["T_px", "T_py", "T_pz"] + [f"T_r{i}" for i in range(6)]
        feats.append(np.concatenate(cols)); names = nm
        print(f"{h:8s} dof {H.dof:2d} fingers {int(H.valid.sum())} open-pose pad span {np.ptp(cols[0].reshape(5, 3)[H.valid], 0).round(3)} m", flush=True)
    feats = np.stack(feats).astype(np.float64)
    np.savez(a.out, hands=np.array(EH), feats=feats, names=np.array(names))
    d = np.linalg.norm(feats[:, None] - feats[None], axis=-1)
    print("descriptor distance between hands (raw units):"); [print(f"  {h:8s} " + " ".join(f"{x:6.2f}" for x in r)) for h, r in zip(EH, d)]
    print(f"HAND FEATS DONE {feats.shape} -> {a.out}")


if __name__ == "__main__":
    main()
