"""t37: layouts.json, known_differences.json, confirmed_indices.json of a finished set. Numbers are read from the set, from a fresh run of natural.py on it (both sides) and from the measurements of the
chosen recordings (extra.json of the collection: overlap, top band, path difference of second demos, darkness).
Usage: t37_finish.py <set> <hand> <extra.json> <natural right csv> <natural left csv> [<dark report.json>]"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cross_dex.handson.scripted.t37_paired import load  # noqa: E402

LIM, OV = dict(hyper=10, idle=60, spread=12, jump=50), ('overlap', 'palm', 'hands', 'arms')


def main():
    root, hand, X = Path(sys.argv[1]), sys.argv[2], json.loads(Path(sys.argv[3]).read_text())
    M = [json.loads(x) for x in open(root / 'source_manifest.jsonl')]
    P = [m['skill_parameters'] for m in M]
    deep, bad, left = {}, [], []
    for f, side in ((sys.argv[4], 'right'), (sys.argv[5], 'left')):
        R = list(csv.DictReader(open(f)))
        assert len(R) == len(M), (f, len(R))
        for r in R:
            i = int(Path(r['path']).stem[1:])
            if side == 'right':
                bad += [(i, side, k, float(r[k])) for k, m in LIM.items() if float(r[k]) > m]
            else:
                left.append({k: float(r[k]) for k in LIM} | dict(joint=r['hyper_tag'], finger=r['hyper_finger'], phase=r['hyper_phase']))
            v = max(float(r.get(k + '_mm') or 0) for k in OV)
            deep[i] = max(deep.get(i, 0), v)
            bad += [(i, side, 'overlap', v)] * (round(v, 1) > 5)
    print(hand, 'limits exceeded in the finished set:', bad)
    q = lambda x: dict(median=round(float(np.median(x)), 1), min=round(float(np.min(x)), 1), max=round(float(np.max(x)), 1))  # noqa: E731
    d10 = lambda x: {f'p{p}': round(float(np.percentile(x, p)), 1) for p in (0, 10, 25, 50, 75, 90, 100)}  # noqa: E731
    lay = [m['reference_wuji1_episode'] for m in M]
    n, a = np.array([m['frames'] for m in M]), np.array([len(load(e)['obj']) for e in sorted(set(lay))])
    E = [X['demos'][p['recording']] for p in P]
    top = np.array([e['top'] for e in E], float)
    own, lown = [p['stroke_of'] == f'e{e:06d}' for p, e in zip(P, lay)], [p['left_hand_of'] == f'e{e:06d}' for p, e in zip(P, lay)]
    two = sorted(e for e, c in Counter(lay).items() if c == 2)
    J = X['judge_points'][hand]
    K = dict(
        success='official PhysX success of the task (hs005: three bands in order with brush, bottle and both hands in contact, way > 80 mm, both hands off, bottle upright and still)',
        judge=dict(note='the task reads fixed points of the author hand as finger tips; for this hand they were replaced by its own finger tips, everything else of the judge is unchanged', counted_with_own_tips=len(M),
                   also_success_with_the_original_points=int(sum(bool(p['original_judge_success']) for p in P)), distance_of_the_original_points_from_the_real_tips_mm=J),
        limits='executed finger, palm, hand-hand and arm overlap <= 5 mm (both hands); right hand: hyperextension <= 10 deg, idle finger <= 60 deg and spread <= 12 mm beyond the author; jump <= 50 deg/step; the brush does not leave the hand before the hand '
               'opens (more than 46 mm in 5 steps; the author, still holding, up to 45.3 mm) and does not end on the floor. A thumb crossing over other fingers has no automatic check (pictures of some recordings only)',
        layouts=dict(note='the same author layouts in the same order for wuji2 and sharpa; %d layouts, %d of them with two demos (the second with the stroke of another author demo)' % (len(set(lay)), len(two)), different_layouts=len(set(lay)), second_demos=len(two),
                     not_reached='the other author layouts gave no confirmed demo for both hands'),
        second_demos_differ_mm=dict(X['second'][hand], note='mean distance of the two demos of a layout after time alignment; the way to the brush and the grasp are nearly the same, only the rubbing differs'),
        frames=dict(this_set=q(n), author_same_layouts=q(a)),
        finger_overlap_mm=dict(q(np.array([deep[i] for i in range(len(M))])), over_3mm=int(sum(deep[i] > 3 for i in deep))),
        strokes=dict(note='brush path of an author demo carried to this hand; where the arm could not follow the one of the same layout, one of another layout was taken (the bottle is round)',
                     share_of_the_own_layout_percent=round(100 * float(np.mean(own))), demos_per_stroke=dict(Counter(p['stroke_of'] for p in P).most_common())),
        left_hand=dict(note='brace of the author demo of the same layout, or of another one with a lower or better reachable brace; lowered where it was in the way of the brush', borrowed_from_another_layout_percent=round(100 * (1 - float(np.mean(lown)))),
                       lowered=int(sum(p['left_lowered_mm'] > 0 for p in P)), lowered_mm=q([p['left_lowered_mm'] for p in P if p['left_lowered_mm'] > 0] or [0])),
        left_hand_naturalness=dict(note='the limits for the shape of the fingers were only applied to the right hand; in most demos one finger of the bracing left hand bends further backwards than the author does (carried over with the brace)',
                                   demos_above_10_deg_beyond_the_author=int(sum(x['hyper'] > 10 for x in left)), bent_backwards_beyond_the_author_deg=q([x['hyper'] for x in left]), finger=dict(Counter(x['finger'] for x in left if x['hyper'] > 10)),
                                   joint=dict(Counter(x['joint'].split()[0] for x in left if x['hyper'] > 10)), phase=dict(Counter(x['phase'] for x in left if x['hyper'] > 10)), decision='not a criterion for the left hand (12-25: 12 .. 16 deg were seen then; up to 22 deg in the finished set)',
                                   idle_finger=dict(note='middle finger curled more than any limit of the right hand allows (60 deg beyond the author), near the end when the left hand leaves; sum of the bend of its joints', demos=int(sum(x['idle'] > 60 for x in left)),
                                                    beyond_the_author_deg=round(max(x['idle'] for x in left), 1), total_bend_deg=135, author_left_hand_deg=dict(share_99_5_percent_of_the_steps_below=72, largest=116))),
        top_band=dict(note='rubbing in the top band (bristle point 157.5 .. 225 mm above the foot of the bottle, brush nearer than 0.5 mm; from the poses, the author demos have no contact force). The lower and the middle band are rubbed longer; '
                           'some demos lift the brush off the bottle between the middle and the top band', steps=d10(top[:, 0]), way_mm=d10(top[:, 1]), author=X['author_top']),
        brush_grip='held by a force controller (finger forces from the measured contacts); the brush may turn some degrees in the hand, the author holds it still or turns it on purpose',
        settings=dict(note='collected with several versions of the skill', demos_per_setting=dict(Counter(e['cfg'] for e in E).most_common())),
        wrist_cameras=dict(X['camera'][hand], note='clearance of the lenses to the sink floor, brush and bottle (cross_dex/handson/skills/paired/camera_room.py); the sink walls are not in that model'),
        videos='not in this set; see the folder with _video')
    if len(sys.argv) > 6:
        d = json.loads(Path(sys.argv[6]).read_text())
        assert hand not in d['beyond'], d['beyond']
        K['dark_frames'] = dict(measure=d['measure'], rule=d['rule'], author_demos=d['author_demos'], author=d['author'], this_set=d['ours'][hand],
                                note='the pictures are dark where the wrist lens is under or in front of the counter; the longest runs are longer than those of the author because the demos are about twice as long',
                                left_wrist_dark_most_of_the_time=dict(note='more than half of the frames: may be left out for training. The brace came from an author demo that is as dark', episodes=d['mostly_dark_left_wrist'].get(hand, []), author_demos_of_100=d['mostly_dark_left_wrist']['author_demos']))
    L = dict(rule='every layout confirmed for both hands once, then second demos (confirmed for both hands with another stroke) until 100', confirmed_for_both=X['common'],
             episodes=[dict(episode_index=i, author_episode=m['reference_wuji1_episode'], demo_of_layout=m['demo_of_layout'], reset_seed=m['reset_seed'], frames=m['frames'], stroke_of=p['stroke_of'], left_hand_of=p['left_hand_of'],
                            left_lowered_mm=p['left_lowered_mm'], max_overlap_mm=round(float(deep[i]), 1), top_band_steps=int(top[i, 0]), top_band_mm=float(top[i, 1]), recording=p['recording']) for i, (m, p) in enumerate(zip(M, P))])
    out = [i for i in range(len(M)) if i not in {b[0] for b in bad}]
    for f, x in (('known_differences.json', K), ('layouts.json', L), ('confirmed_indices.json', out)):
        (root / f).write_text(json.dumps(x, indent=1) + '\n')
    print(json.dumps({k: K[k] for k in ('judge', 'layouts', 'second_demos_differ_mm', 'frames', 'finger_overlap_mm', 'strokes', 'left_hand', 'left_hand_naturalness', 'top_band')}, indent=0))


if __name__ == '__main__':
    main()
