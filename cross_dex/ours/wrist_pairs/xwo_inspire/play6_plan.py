"""Kinematic grasp plan of the colleague's play_data2 for Inspire, with the finger coupling (RSS2027, 2026-11-25).

Runs their pd2.plan unchanged (same scenes.npz, seed, iterations) on a Hand whose FK is wrapped by coupling.couple.
  python play6_plan.py --xwo <repo> --bridge inspire_bridge.json --scenes scenes.npz --out plan_inspire_v4.npz [--device cuda]
(run from the folder that has train_f_cmp.py; lerobot env)
"""
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser()
for k in ("xwo", "bridge", "scenes", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--device", default="cuda"); ap.add_argument("--hand", default="inspire"); ap.add_argument("--iters", default="300"); ap.add_argument("--chunk", default="1024")
a = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_f_cmp as T  # noqa: E402
from coupling import couple  # noqa: E402

C, _ = T.load_pd2(os.path.abspath(a.xwo)); mimic = {k: tuple(v) for k, v in json.load(open(a.bridge))["mimic"].items()}
import pd2.plan as PL  # noqa: E402

Hand0 = C.Hand


def Hand(hand, device="cpu"):
    H = Hand0(hand, device)
    if hand == "inspire":
        couple(H.fk, mimic); print("[plan6] inspire coupling on", sorted(mimic), flush=True)
    return H


PL.Hand = Hand
sys.argv = ["pd2.plan", "--scenes", a.scenes, "--hand", a.hand, "--out", a.out, "--device", a.device, "--iters", a.iters, "--chunk", a.chunk]
PL.main()
