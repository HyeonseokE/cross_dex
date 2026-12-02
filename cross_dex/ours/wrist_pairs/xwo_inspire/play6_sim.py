"""Physics step of the colleague's play_data2 (pd2.sim_gen) on our servers, for Inspire (RSS2027, 2026-11-25).

Their script is executed unchanged except for three path lines of their container: the repo root (LC), the pd2 package
location, and the robot USD override (their machine lacked some USDs; here the DexVerse asset of the robot config is used
as is). pd2.common is loaded through train_f_cmp.load_pd2 (pad / metadata paths of the repo copy). Inspire's 6 mimic joints
are driven by the PhysX mimic coupling of the DexVerse asset (zero-gain actuators), so targets on them have no effect.
  XWO=<repo> python play6_sim.py --hand inspire --scenes scenes.npz --plan plan_inspire_v4.npz --out sim [--batches all] [--device cuda:0]
(DexVerse simulator env; run from the folder that has train_f_cmp.py)
"""
import os
import sys

here = os.path.dirname(os.path.abspath(__file__)); xwo = os.path.abspath(os.environ["XWO"])
sys.path.insert(0, here); sys.path.insert(0, os.path.dirname(here))
src = open(f"{xwo}/play_data2/code/pd2/sim_gen.py").read()
rep = [('LC = "/workspace/xhand/latent_codec_v1"', f'LC = "{xwo}"'),
       ('    sys.path.insert(0, "/workspace/xhand/play_data2/code")\n    from pd2.common import Hand',
        f'    import train_f_cmp as _T\n    _T.load_pd2("{xwo}")\n    from pd2.common import Hand'),
       ('        robot_cfg.spawn.usd_path = f"/workspace/xhand/play_data2/assets/robot_agents/{rel}"', '        pass')]
for a, b in rep:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
exec(compile(src, "pd2/sim_gen.py", "exec"), {"__name__": "__main__", "__file__": f"{xwo}/play_data2/code/pd2/sim_gen.py"})
