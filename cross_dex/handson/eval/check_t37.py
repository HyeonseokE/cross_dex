"""Recorded actions through the evaluator (check of judge.py): the policy is replaced by the 52 numbers per step of a recording, everything else is the author's run_episode.
  python -m cross_dex.handson.eval.check_t37 --hand sharpa --rollout <run>/v/e005953_*/rollout.npz --reset-seed 673163962 --out <new dir>      (run of the skill; poses and judge values compared step by step)
  python -m cross_dex.handson.eval.check_t37 --hand wuji1 --actions <actions of an author episode>.npy --reset-seed .. --construction-seed .. --out <dir> [--plain]      --plain: without judge.py
  ... --rollout <run>/.../rollout.npz --skill <variant json of that run> --episode e005953      closed loop: the collection program itself is the policy (it reads the state after every step), so that the contacts go as they did
Writes CHECK.json: success, orig_success, judge, first step where brush or bottle are > 5 mm from the recording, judge values that differ from the recorded ones before that step."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hand', required=True); ap.add_argument('--rollout'); ap.add_argument('--actions', help='.npy, 52 numbers per step'); ap.add_argument('--reset-seed', type=int, required=True)
    ap.add_argument('--construction-seed', type=int, default=673163827); ap.add_argument('--out', type=Path, required=True); ap.add_argument('--plain', action='store_true')
    ap.add_argument('--skill'); ap.add_argument('--episode'); ap.add_argument('--data', default='', help='scripted_collect/t37 folder')
    ap.add_argument('--render-stride', type=int, default=30)
    a = ap.parse_args()
    os.environ['CROSSHAND_HAND_TYPE'] = a.hand
    if a.rollout:
        z = np.load(a.rollout, allow_pickle=True); A = z['action'].astype(np.float64)
    else:
        z = None; A = np.load(a.actions).astype(np.float64)
    from handson.evaluation import native, rollout, settings
    from . import judge
    if not a.plain:
        judge.install()
    if os.environ.get('CROSSHAND_GPU'):
        sys.path.append(str(judge.HERE.parent / 'retarget_skill'))
        from envutil import pin_gpu
        pin_gpu()
    select, construct, native_return, L, E = settings.select_setting, native.construct, rollout.native_return, [], {}

    def select_(*x, **k):                               # the reset of the recording instead of the one drawn from the master seed
        s = select(*x, **k); s['seeds'] = dict(s['seeds'], reset=a.reset_seed)
        return s

    def construct_(task, seed=0, **k):
        out = construct(task, a.construction_seed, **k); E['env'] = out[0]
        return out

    def native_return_(r):
        env = E['env']; E['ret'] = r; m = env._hs005_metrics()
        L.append(dict(brush=np.asarray(env._current_body_pose('hs005_brush'), float)[:3].tolist(), bottle=np.asarray(env._current_body_pose('hs005_bottle'), float)[:3].tolist(), progress=int(m['hs005_order_progress']),
                      path=float(m['hs005_path_length']), safe=bool(m['hs005_right_safe_grasp_seen']), safe_now=bool(m['hs005_right_safe_grasp_now']), violation=bool(m['hs005_order_violation'])))
        return native_return(r)

    class Replay:
        def __init__(self, cfg, folder): self.n = int(cfg.get('action_horizon', 30))
        def start(self): return dict(replay=True)
        def predict(self, state, images, index, seed): return A[np.minimum(np.arange(index * self.n, (index + 1) * self.n), len(A) - 1)].astype(np.float32)
        def close(self): pass
    class Skill(Replay):
        """scripted/t37_aspire.py main() in its own thread on the evaluator's environment (already built, reset and settled); every action goes through the evaluator's rollout"""
        def start(self):
            import queue, threading
            sys.path[:0] = [str(judge.HERE.parent / 'scripted'), str(judge.HERE.parent / 'retarget_skill')]
            import handson.eef52 as eef
            import t37_aspire as S
            from handson.evaluation.task_contracts import load
            self.a, self.r, me = queue.Queue(1), queue.Queue(1), self
            real, ctl = os._exit, eef.EEF52Control

            class Hand(ctl):
                def __init__(self, env): super().__init__(env)
                def step(self, action): me.a.put(np.array(action)); return me.r.get()
            S.build_env = lambda *x, **k: (E['env'], None, load('t37_scrub_bottle', None)); S.reset_episode = lambda *x, **k: None
            self.t = threading.Thread(target=lambda: (setattr(eef, 'EEF52Control', Hand), S.main()), daemon=True)
            os._exit = lambda c: (me.a.put(None), sys.exit()) if threading.current_thread() is me.t else real(c)
            ws = os.environ.get('WORKSPACE', '/workspace')
            sys.argv = ['t37_aspire.py', '--hand', a.hand, '--out', str(a.out / 'skill'), '--seeds', str(a.reset_seed), '--episodes', a.episode, '--rtref', ws + '/datasets/handson/rt_ref/t37/{hand}', '--stats', a.data + '/aspire/author_attempts.json',
                        '--predicate-tips', a.data + '/t37_retarget_{hand}.json', '--variants', a.skill]
            self.t.start(); self.last, self.end = None, False
            return dict(skill=a.skill)

        def predict(self, state, images, index, seed):
            for _ in range(self.n):                     # one at a time: the program sees the result of the step before
                if self.last is not None and not self.end:
                    self.r.put(E['ret'])
                x = None if self.end else self.a.get(timeout=900)
                self.end = self.end or x is None
                self.last = self.last if x is None else x
                yield self.last

    def report(r):
        o = dict(hand=a.hand, plain=a.plain, closed_loop=bool(a.skill), actions=len(A), steps=r['steps'], success=r['success'], orig_success=r.get('orig_success'), judge=(r.get('judge') or {}).get('name'), judge_sha256=(r.get('judge') or {}).get('tips_sha256'),
                 stop=r['stop_reason'], end=L[-1], max_progress=max(x['progress'] for x in L))
        if z is not None:
            n = min(len(L), len(z['brush'])); d = np.maximum(*(np.linalg.norm(np.array([x[k] for x in L[:n]]) - z[k][:n, :3], axis=1) for k in ('brush', 'bottle'))); s = int(np.argmax(d > .005)) if (d > .005).any() else n
            first = lambda t: int(np.argmax(d > t)) if (d > t).any() else None  # noqa: E731
            q = {k: [i for i, (x, v) in enumerate(zip(L[:s], z[k][:s])) if x[k] != type(x[k])(v)] for k in ('progress', 'safe', 'safe_now', 'violation')}
            o.update(recorded_end=dict(progress=int(z['progress'][-1]), path=float(z['path'][-1]), safe=bool(z['safe'][-1]), violation=bool(z['violation'][-1])), compared=n, first_step_over_mm={str(t): first(1e-3 * t) for t in (.1, 1, 5, 20)},
                     judge_values_that_differ_while_within_5mm={k: [len(v), v[:3]] for k, v in q.items()}, brush_steps_with_safe_grasp=[sum(x['safe_now'] for x in L[:s]), int(np.asarray(z['safe_now'][:s]).sum())])
        (a.out / 'STEPS.json').write_text(json.dumps(L)); (a.out / 'CHECK.json').write_text(json.dumps(o, indent=1)); print('CHECK DONE', json.dumps(o), flush=True)
    settings.select_setting, native.construct, rollout.native_return, rollout.PolicyClient = select_, construct_, native_return_, Skill if a.skill else Replay
    run = rollout.run

    def run_(*x, **k):                                  # written here: closing the simulator ends the process
        r = run(*x, **k); report(r)
        return r
    rollout.run = run_
    native.run_episode('t37_scrub_bottle', a.out, seed=0, policy=dict(transport='replay'), render_stride=a.render_stride, isolated_worker=True)


if __name__ == '__main__':
    main()
