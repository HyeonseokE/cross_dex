"""Dump t0 drill/wood poses and construction/reset seeds of the released PhysX/Wuji1 t47 (ycb05) demos.
Usage: python author_layouts.py <physx_wuji1_states dir> <out.json>"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'handson' / 'scripts' / 'physx_wuji1'))
from states import read_episode, read_render_inputs  # noqa: E402

root, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for z in sorted(root.glob('states-*.zip')):
    names = sorted(n[:-5] for n in zipfile.ZipFile(z).namelist() if n.endswith('.json'))
    for ep in names:
        meta, st = read_episode(root, ep)
        if meta['source_task'] != 'ycb05_drill_point_and_trigger':
            continue
        src = read_render_inputs(root, meta)
        rows.append(dict(episode=ep, frames=meta['frames'], construction_seed=src['construction_seed'],
                         reset_seed=src['episode_reset_seed'],
                         drill=st['physx_task_articulation_root_state'][0, 0, :7].tolist(),
                         wood=st['physx_task_rigid_body_state'][0, 1, :7].tolist(),
                         table=st['physx_task_rigid_body_state'][0, 0, :7].tolist()))
out.write_text(json.dumps(rows, indent=1))
print(len(rows), 'episodes;', 'unique construction seeds', len({r['construction_seed'] for r in rows}))
