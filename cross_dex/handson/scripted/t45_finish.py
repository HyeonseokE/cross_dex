"""t45: layouts.json, known_differences.json, confirmed_indices.json of a finished set, all numbers read from the set and from a fresh run of natural.py on it.
Usage: t45_finish.py <set> <hand> <select.json> <confirmed.json> <natural right csv> <natural left csv>"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cross_dex.handson.scripted.t45_paired import load  # noqa: E402
from cross_dex.handson.scripted.t45_select import start  # noqa: E402

LIM, OV = dict(hyper=10, idle=60, spread=12, jump=50), ('overlap', 'palm', 'hands', 'arms')


def main():
    root, hand, S, C = Path(sys.argv[1]), sys.argv[2], json.loads(Path(sys.argv[3]).read_text()), json.loads(Path(sys.argv[4]).read_text())
    M = [json.loads(x) for x in open(root / 'source_manifest.jsonl')]
    deep, bad = {}, []
    for f, side in ((sys.argv[5], 'right'), (sys.argv[6], 'left')):
        R = list(csv.DictReader(open(f)))
        assert len(R) == len(M), (f, len(R))
        for r in R:
            i = int(Path(r['path']).stem[1:])
            bad += [(i, side, k, float(r[k])) for k, m in LIM.items() if float(r[k]) > m]
            v = max(float(r.get(k + '_mm') or 0) for k in OV)
            deep[i] = max(deep.get(i, 0), v)
            bad += [(i, side, 'overlap', v)] * (v > 5)
    print(hand, 'limits exceeded in the finished set:', bad)
    n, a = np.array([m['frames'] for m in M]), np.array([len(load(m['reference_wuji1_episode'])['obj']) for m in M])
    d = np.array([deep[i] for i in range(len(M))])
    rep = [i for i, m in enumerate(M) if C[hand][str(m['reference_wuji1_episode'])].get('again', 0) > 0]
    q = lambda x: dict(median=round(float(np.median(x)), 1), min=round(float(np.min(x)), 1), max=round(float(np.max(x)), 1))  # noqa: E731
    own = [i for i, m in enumerate(M) if (m['skill_parameters'].get('drop') or {}).get('demo') == m['reference_wuji1_episode']]
    pk = {}
    for m in M:
        k = str((m['skill_parameters'].get('pick') or {}).get('base'))
        pk[k] = pk.get(k, 0) + 1
    K = dict(limits='official PhysX success of the task; executed finger, palm, hand-hand and arm overlap <= 5 mm; hyperextension <= 10 deg, idle finger <= 60 deg and spread <= 12 mm beyond the author; jump <= 50 deg/step. '
                    'A thumb crossing over other fingers has no automatic check (pictures of some recordings only)',
             layouts='the same 100 author layouts for wuji2 and sharpa, 111 were confirmed for both; chosen by (1) spread of the start poses as in the 300 author demos, (2) at most 628 steps, (3) handle taken at once, (4) small finger overlap; see layouts.json',
             frames=dict(this_set=q(n), author_same_layouts=q(a), over_628_the_longest_author_demo=[int(i) for i in np.where(n > 628)[0]]),
             finger_overlap_mm=dict(q(d), over_3mm=int((d > 3).sum())),
             repeated_handle_grasp=dict(note='the handle slipped or was missed and was taken again within the recording', episodes=rep, share_percent=round(100 * len(rep) / len(M))),
             pick=dict(note='grasps on the lying spoon that were checked in PhysX, shared by many layouts; the author picks every layout differently', episodes_per_grasp=pk),
             way_and_drop=dict(note='way-points and drop start from an author demo: of the same layout where the arm could follow, else of a near one' + ('; for sharpa they are then planned again during the recording from the real pose of the spoon in the hand (turned about the pot and about the handle), so they differ more from the demo' if hand == 'sharpa' else ''), episodes_with_the_own_demo=len(own)),
             left_hand='takes the rim once the right hand holds the handle, the right hand waits for it before it stirs (author: about at the same time)' if hand == 'sharpa' else 'takes the rim while the right hand goes to the handle, as the author',
             spoon='let go into the pot and taken again at the handle; some author demos turn it within the hand instead',
             wrist_cameras='the cameras have no collision shape; in all recordings both lenses stay over the table top (least 15 mm; author down to -3 mm) and outside the pot wall (t45_camera_room.py); three layouts were exchanged for this, see layouts.json',
             videos='not in this set; see the folder with _video')
    B = {e: start(e) for e in S['layouts']}
    L = dict(rule='greedy choice with exchanges, weight of the terms in the order above (t45_select.py)', table=S['table'], confirmed_for_both=S['common'],
             episodes=[dict(episode_index=i, author_episode=m['reference_wuji1_episode'], reset_seed=m['reset_seed'], frames=m['frames'], handle_grasps_repeated=i in rep, max_overlap_mm=round(float(deep[i]), 1),
                            spoon_xy_mm=[round(x) for x in B[m['reference_wuji1_episode']][:2]], handle_deg=round(B[m['reference_wuji1_episode']][2]), pot_xy_mm=[round(x) for x in B[m['reference_wuji1_episode']][3:]]) for i, m in enumerate(M)],
             exchanged_after_the_choice=S.get('exchanged', []), not_chosen=[dict(author_episode=e, reason='confirmed for both hands; the start-pose bins, length, repeats or overlap were better without it') for e in S['common'] if e not in S['layouts']])
    out = [i for i in range(len(M)) if i not in {b[0] for b in bad}]
    for f, x in (('known_differences.json', K), ('layouts.json', L), ('confirmed_indices.json', out)):
        (root / f).write_text(json.dumps(x, indent=1) + '\n')
    print(json.dumps({k: K[k] for k in ('frames', 'finger_overlap_mm', 'repeated_handle_grasp', 'pick', 'way_and_drop')}))


if __name__ == '__main__':
    main()
