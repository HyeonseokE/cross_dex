"""Isaac stage of contact retargeting for t45: object meshes (dutch_oven, spoon) in their rigid-body frames -> npz.
Usage: run.sh t45_contact_dump.py --hand wuji2 --out <dir>"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t45_common import build_env  # noqa: E402
from contact_retarget import dump_object_meshes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', default='wuji2')
    ap.add_argument('--out', required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    env, _, _ = build_env(a.hand, a.out, cameras=False)
    meshes = dump_object_meshes(env, ('dutch_oven', 'spoon'))
    flat = {}
    for n, m in meshes.items():
        flat[f'{n}_V'] = m['V'].astype(np.float32); flat[f'{n}_F'] = m['F'].astype(np.int32); flat[f'{n}_coll'] = m['coll']
        print('MESH', n, m['V'].shape, m['F'].shape, 'coll faces', int(m['coll'].sum()), 'bbox', m['V'].min(0).round(3), m['V'].max(0).round(3), flush=True)
        for p in m['paths'][:8]:
            print('  ', p, flush=True)
    np.savez_compressed(a.out / 'object_meshes.npz', **flat)
    print('T45 MESH DUMP DONE', flush=True)
    import os
    os._exit(0)


if __name__ == '__main__':
    main()
