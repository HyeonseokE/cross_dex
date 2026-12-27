"""Paired-demo skills: read a few skill parameters from the author demo of the SAME layout, solve the grasp per hand from
contact points, run a closed-loop skill on the object pose, and tune the parameters per layout in MuJoCo (CEM).

Ported from amp7:/mnt/data/sanhak_dex/work/handson_work/evodex (skills/demo_params.py, t50_skill.py, tune50.py,
tune_multi.py, imag/sim50.py, simw2.py); task and hand specifics became arguments. Needs mujoco + scipy (no Isaac).

  se3.py     (position, Rotation) pose algebra, easing
  sim.py     ArmHandSim: right/left arm + any hand + task objects with the env's control law (30 Hz EEF command, DLS IK, PD)
  hand.py    HAND specs (wuji1 | wuji2 | sharpa: joints, fingertip pads, drives) and PadHand (pad FK / jacobian / reach)
  demo.py    load_demo + parameters: hold contacts, palm, approach, via points, last lift, moves on the table
  ik.py      contact_ik: same finger on the same object spot, near the demo palm, clear of object and table
  follow.py  ObjectFollower (object pose is the goal, measured in-hand pose), ViaPath, StageClock
  cem.py     Space + cem(): nominal search, then risk-averse choice (mean + 0.5 std) over physics hypotheses
Example of a complete task: cross_dex/handson/scripted/t50_paired.py. Checks against the originals: tests/check_port.py.
"""
