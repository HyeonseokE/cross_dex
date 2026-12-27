# t45 left-hand pre-push / guard reachability (IK + collision only, no sim)

Input: `T45_LPUSH_NPZ` (default `t45_lpush.npz` in cwd). Per hand and episode it holds first-frame spoon/pot/palm poses and
`q` = sub_q[:, -1] (side 0 = right, 1 = left; arm joints 0..6), dumped from the v9h2 (Sharpa) and v9k (Wuji2) rollouts.
Arm models are `handson/handson/sim/envs/xmls/rokae_{hand}_{left,right}.xml` (their world frame = env world, checked).
Pot model is from pot_base.usd (scale 0.78): body r 7.2 cm, h 10.5 cm, handles at +-9 cm.

- `lpush2.py`: helpers (tip IK, pot clearance). The other scripts exec its first part.
- `final.py <hand>`: left-only pre-push (rotate + slide) per seed: rot_ok, slide_frac, margins, clearances, step estimate.
- `guard.py <hand>`: fingertip guard beside the bowl, following the right-hand slide, on both sides.
- `hguard.py <hand>`: guard on the handle (local z -0.03 / 0.03 / 0.08) on the side the neck swings to.
Run: `uv run --with mujoco --with numpy --with scipy python <script> <hand>` (cwd = this folder).
