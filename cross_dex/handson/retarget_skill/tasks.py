"""Per-task description for the kinematic-retargeting track (author episode ranges, object roles, sides).

Object references are (kind, name-suffix): kind 'body' -> physx_task_rigid_body_state by rigid_body_names,
'art' -> physx_task_articulation_root_state by articulation_names. Names are matched by suffix so the same
spec serves the recorded supplement and the live PhysX trace (same USD prim paths).

roles per side:
  tool   object the hand grasps and moves (palm re-anchored to it until it is grasped)
  goal   object the tool is brought to (tool trajectory replayed in this frame); None -> tool's live t0 frame
  anchor (stabilizing hand) object whose frame the palm trajectory is replayed in for the whole episode
"""

TASKS = {
    't47': dict(task='t47_trigger_drill_on_block', source='ycb05_drill_point_and_trigger', first=16800, count=100,
                sides={'right': dict(tool=('art', 'ycb05_power_drill/ycb05_power_drill'),
                                     goal=('body', 'ycb05_wood_block/ycb05_wood_block'))}),
    't50': dict(task='t50_water_plant', source='c04_water_plant', first=9100, count=500,
                sides={'right': dict(tool=('art', 'link_2/link_2'), goal=('body', 'plant/plant'))}),
    't43': dict(task='t43_squeeze_scissors', source='d05_scissors_three_cuts', first=12200, count=500,
                sides={'right': dict(tool=('art', None), goal=None)}),
    't45': dict(task='t45_stir_pot', source='b320_dutch_oven_stabilized_stirring', first=5600, count=300,
                sides={'right': dict(tool=('body', 'B320Benchmark/spoon'), goal=('body', 'B320Benchmark/dutch_oven')),
                       'left': dict(anchor=('body', 'B320Benchmark/dutch_oven'))}),
    't37': dict(task='t37_scrub_bottle', source='b320_hs005_sink_bottle_stabilized_scrub', first=5900, count=100,
                sides={'right': dict(tool=('body', 'HS005Assets/Brush'), goal=('body', 'HS005Assets/Bottle')),
                       'left': dict(anchor=('body', 'HS005Assets/Bottle'))}),
}
ORDER = ['t47', 't50', 't43', 't45', 't37']


def resolve(ref, body_names, art_names):
    """(kind, suffix) -> (kind, index into the recorded/live arrays). '@i' = recorded index i (resolved to a name
    by the reference builder and stored), None suffix -> first articulation."""
    kind, suf = ref
    names = body_names if kind == 'body' else art_names
    if suf is None:
        return kind, 0, names[0]
    if suf.startswith('@'):
        i = int(suf[1:])
        return kind, i, names[i]
    hits = [i for i, n in enumerate(names) if n.endswith(suf)]
    if len(hits) != 1:
        raise ValueError(f'object {ref} not unique in {names}')
    return kind, hits[0], names[hits[0]]
