"""The author's PhysX evaluator (handson.evaluation, unchanged) with the judge of t37 fitted to the evaluated hand (user, 12-27: collection and policy evaluation use the same judge).

Only t37_scrub_bottle with another hand than wuji1 is touched: before the environment is built the finger tip points that the task's grasp check reads are replaced by this hand's own
(scripted/t37_predicate.install), afterwards the value with the author's points is computed beside it (attach_shadow). RESULT.json then holds
  success        this hand's own points          orig_success   the author's points (approximation, see t37_predicate)          judge   name, hand, file and sha256 of the points
wuji1 and every other task: nothing is replaced, no call is changed, RESULT.json as the author's (t37 with wuji1: only `judge` is added, name 'original')."""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = 't37_scrub_bottle'
STATE = dict(judge=None, shadow=None)


def hand():
    return os.environ.get('CROSSHAND_HAND_TYPE', 'wuji1')


def tips_file():
    return Path(os.environ.get('CROSSHAND_T37_TIPS', str(HERE / 't37_tips_{hand}.json')).format(hand=hand()))


def predicate():
    p = str(HERE.parent / 'scripted')
    if p not in sys.path:
        sys.path.append(p)
    import t37_predicate
    return t37_predicate


def before(task):
    """before the environment exists -> what judges this run (None: not our business)"""
    STATE.update(judge=None, shadow=None)
    if task != TASK:
        return None
    if hand() == 'wuji1':
        STATE['judge'] = dict(name='original', hand='wuji1')
        return STATE['judge']
    f = tips_file()
    b = f.read_bytes()
    used = predicate().install(hand(), json.loads(b) and {s: json.loads(b)[s]['predicate_tip_offsets'] for s in ('right', 'left')})
    assert used, f
    import handson.sim.isaaclab.abc_collection_env as abc
    for side, const in predicate().CONSTS:              # really in the module the task reads
        for k, v in used[side].items():
            assert getattr(abc, const)[k][1].tolist() == list(v), (side, k)
    STATE['judge'] = dict(name='t37_hand_tips', hand=hand(), tips_file=f.name, tips_sha256=hashlib.sha256(b).hexdigest(), tip_points_m=used,
                          changed='finger tip points of the grasp check only; conditions, thresholds and time limit as in the task')
    return STATE['judge']


def after(env):
    if (STATE['judge'] or {}).get('name') == 't37_hand_tips':
        STATE['shadow'] = predicate().attach_shadow(env)


def install():
    from handson.evaluation import native, rollout
    construct, run = native.construct, rollout.run

    def construct_(task, *a, **k):
        before(task)
        out = construct(task, *a, **k)
        after(out[0])
        return out

    def run_(env, job, output, number, seed, capture):
        if STATE['judge'] is None:
            return run(env, job, output, number, seed, capture)
        if STATE['shadow'] is not None:
            STATE['shadow'].reset()                     # the settling before the first command does not count
        r = run(env, job, output, number, seed, capture)
        r['judge'] = STATE['judge']
        if STATE['shadow'] is not None:
            s = STATE['shadow'].summary(bool(r['success']))
            r['orig_success'] = s.pop('orig_success'); r['judge'] = dict(STATE['judge'], original_beside_it=s)
        (Path(output) / f'policy_{number:03d}' / 'JUDGE.json').write_text(json.dumps(dict(success=r['success'], orig_success=r.get('orig_success', r['success']), judge=r['judge']), indent=1, default=str))
        return r
    native.construct, rollout.run = construct_, run_
