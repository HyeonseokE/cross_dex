"""Download DexVerse bimanual teleop episodes (dv-demos-v0 v0/teleop, 4 tasks x 6 hands) and merge each cell into one
dexverse_trajectory pkl for audit_dexverse.py.  HF token is read from the first stdin line (never stored).
  echo <token> | python dl_dexverse_bimanual.py <dst> <merged_out>
"""
import glob
import os
import pickle
import sys
import time

from huggingface_hub import snapshot_download

tok = sys.stdin.readline().strip()
dst, out = sys.argv[1], sys.argv[2]
TASKS = ['Dexverse-BimanualLiftCarton-v0', 'Dexverse-BimanualLiftTray-v0', 'Dexverse-OpenFlatFolder-v1', 'Dexverse-SlideUtilityKnife-v1']
t0 = time.time()
snapshot_download('Dexverse-CSI/dv-demos-v0', repo_type='dataset', token=tok, local_dir=dst,
                  allow_patterns=[f'v0/teleop/*/{t}/*/*' for t in TASKS], max_workers=16)
print('download s', round(time.time() - t0), flush=True)
for d in sorted(glob.glob(f'{dst}/v0/teleop/*/*/*')):
    eps = sorted(glob.glob(f'{d}/ep*.pkl'))
    if not eps:
        continue
    xs = [pickle.load(open(f, 'rb')) for f in eps]
    m = {k: v for k, v in xs[0].items() if k != 'episodes'}
    m['episodes'] = [x['episodes'][0] for x in xs]
    m['num_episodes'] = len(m['episodes'])
    cat, task, rt = d.split('/')[-3:]
    os.makedirs(f'{out}/{cat}/{task}', exist_ok=True)
    pickle.dump(m, open(f'{out}/{cat}/{task}/{task}_hf_{rt}.pkl', 'wb'))
    print(task, rt, len(eps), 'seed', m.get('seed'), 'arm joints', m.get('arm_joint_names'),
          'reset ids', [e['reset_id'] for e in m['episodes']][:6], flush=True)
