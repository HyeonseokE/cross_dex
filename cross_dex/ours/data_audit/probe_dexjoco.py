"""Probe: object free bodies after reset + native.npz state layout vs runtime observation (run from DexJoCo-X root)."""
import json, sys
import numpy as np
import mujoco
sys.path.insert(0, 'evaluation')
from runtime import Runtime
D = sys.argv[1]
for task in ['single_hand_hanoi', 'hammer_nail', 'pick_bucket']:
    m = json.load(open(f'{D}/bundle/manifests/{task}.json'))
    for hand in ['inspire', 'allegro']:
        r = [x for x in m if x['hand'] == hand][0]
        rt = Runtime(task, hand, r['seed'], 'arm40_v1', 'native', render=False)
        M, d = rt.m, rt.d
        frees = [j for j in range(M.njnt) if M.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        print(task, hand, r['scene_id'], r['seed'])
        for j in frees:
            b = M.jnt_bodyid[j]; a = M.jnt_qposadr[j]
            print('   free', M.body(b).name, np.round(d.qpos[a:a+7], 4))
        o = rt.observation()['state']
        z = np.load(f"{D}/bundle/{r['tensor']}")
        print('   obs state[0:12]', np.round(o[:12], 4))
        print('   npz state[0,0,:12]', np.round(z['state'][0, 0, :12], 4), 'mask', z['state_mask'][0, 0].sum(), 'act mask', z['action_mask'][0, 0].sum())
        rt.close()
