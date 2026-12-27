"""t45 collection in PhysX: takes the layouts in the order of t45_layouts.json, runs the tuned parameters written by `t45_paired.py tune`
as they arrive and keeps a ledger. A layout is done after one official success; at most 5 tries, 2 if its tuning passed fewer than 5 of the
8 MuJoCo hypotheses. First tries go before second ones. Every try is written to <out>/ledger.jsonl, successes also as raw.npz / raw.json.
  run.sh t45_collect.py --hand wuji2 --out <dir> --tune <dir> --order <json>:<key> --params <json> --author .. --retarget .. --target 100"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
import t45_aspire as A  # noqa: E402


def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def counted(L, out):
    """ledger rows with a success only kept if the hands passed the naturalness limits; <out>/natural.json: {try folder: true / false}, written by a
    separate check (not checked yet counts as passed)"""
    f = out / 'natural.json'
    N = json.loads(f.read_text()) if f.exists() else {}
    return [dict(x, success=bool(x['success'] and N.get(Path(x['dir']).name, True))) for x in L]


def repeat(L, ep, rd):
    """what the next try of a layout has to do differently: number of earlier tries with these parameters, handle grasps they used"""
    B = [x for x in L if x['ep'] == ep and x['round'] == rd and not x.get('kept')]
    return dict(pd_again=len(B), pd_avoid=sorted({e for x in B if not x['success'] for e in x.get('stages', {}).get('regrasp', {}).get('all', [])}))


def pick_job(order, led, tune, rounds, low=2, stir=0, first=(), most=5):
    """next (episode, try number, round, variant): the layout with the fewest tries, earliest in the list; None if nothing is ready"""
    best = None
    for i, ep in enumerate(order):
        L = [x for x in led if x['ep'] == ep]
        if any(x['success'] for x in L):
            continue
        for rd in rounds:
            f = tune / f'{ep}_r{rd}.json'
            if not f.exists():
                continue
            d = json.loads(f.read_text())
            n, k = len(L), sum(x['round'] == rd for x in L)
            if d['good'][1] < stir:         # stirring not good enough in the planning simulator: needs more tuning, not a try
                continue
            cap = 5 if min(d['good']) >= 5 else low
            if n >= most or k >= cap or not (tune / f'{ep}_left.pkl').exists():
                continue
            c = (ep not in first, d['good'][1] == 0, n, -min(d['good'][1], 3), i)         # the planning simulator's stirring score only sets the order, 0 of 8 last;
            #                                                                                first: layouts the other hand already has
            if best is None or c < best[0]:
                best = (c, (ep, n, rd, 'low' if k == 0 and d.get('low') else 'std', d['good']))
            break
    return best and best[1]


def need_gpu(log, limit=90):
    """ends this process (code 5, the shell loop tries again) when CUDA refuses new clients at the start: PhysX then falls back to the CPU and hangs in
    native code where the watchdog cannot run. Checked once before Isaac starts, then in Isaac's own messages during the start-up"""
    import subprocess
    import threading
    try:
        ok = subprocess.run([sys.executable, '-c', 'import torch; torch.zeros(1).cuda()'], timeout=60, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    except subprocess.TimeoutExpired:
        ok = False
    if not ok:
        print('T45C no CUDA, exiting', flush=True)
        os._exit(5)
    n, t = log.stat().st_size if log.exists() else 0, time.monotonic()

    def loop():
        while time.monotonic() - t < limit and log.exists():
            with open(log, 'rb') as h:
                h.seek(n)
                x = h.read()
            if b'MPS server is not ready' in x or b'no suitable CUDA GPU was found' in x:
                print('T45C Isaac got no GPU, exiting', flush=True)
                os._exit(5)
            time.sleep(.5)
    threading.Thread(target=loop, daemon=True).start()


def main():
    ap = argparse.ArgumentParser()
    for k in ('--hand', '--order', '--author', '--retarget', '--params'):
        ap.add_argument(k, required=True)
    for k in ('--out', '--tune', '--seeds'):
        ap.add_argument(k, required=True, type=Path)
    ap.add_argument('--target', type=int, default=100)
    ap.add_argument('--rounds', default='0,1')
    ap.add_argument('--per-process', type=int, default=40, help='tries before the process ends (the shell loop starts a fresh one)')
    ap.add_argument('--steps', type=int, default=628, help='step limit of a try; 628 = longest author demo (goal), longer successes are marked over_goal')
    ap.add_argument('--idle-only', type=int, default=0, help='1: end after --idle-min without work, but do not call the collection done')
    ap.add_argument('--fresh', type=int, default=1, help='1: a new process after every failed try')
    ap.add_argument('--min-stir', type=int, default=0, help='smallest number of passed stirring hypotheses for a try')
    ap.add_argument('--most', type=int, default=3, help='tries of one layout')
    ap.add_argument('--low-cap', type=int, default=2, help='tries of a layout whose tuning passed fewer than 5 hypotheses')
    ap.add_argument('--idle-min', type=float, default=40)
    a = ap.parse_args()
    f, k = a.order.split(':')
    F = json.loads(Path(f).read_text())
    order, seeds, first = F[k], json.loads(a.seeds.read_text()), set(F.get('first_' + a.hand, []))
    p0 = A.load_hints(json.loads(json.dumps(A.DEFAULT)), a.author, a.retarget.format(hand=a.hand))
    over = json.loads(Path(a.params).read_text())
    p0.update(over.get('common', {})); p0.update(over.get(a.hand, {}))
    p0.update(record_raw=1, pd_hand=a.hand, pd_dir=str(a.tune))
    a.out.mkdir(parents=True, exist_ok=True)
    A.jdump(a.out / 'params.json', p0)
    led = a.out / 'ledger.jsonl'
    need_gpu(a.out / 'run.log')
    A.HEARTBEAT[0] = time.monotonic()
    A.watchdog(420)                     # also ends a start-up that hangs
    env, wrapped, contract = A.build_env(a.hand, a.out, cameras=False)
    rounds, done, idle, code = [int(x) for x in a.rounds.split(',')], 0, time.monotonic(), 0
    try:
        while done < a.per_process:
            L = counted(lines(led), a.out)
            if len({x['ep'] for x in L if x['success']}) >= a.target:
                (a.out / 'DONE').write_text('target reached\n')
                break
            if (a.out / 'DONE').exists():
                break
            j = pick_job(order, L, a.tune, rounds, a.low_cap, a.min_stir, first, a.most)
            if j is None:
                A.HEARTBEAT[0] = time.monotonic()
                if time.monotonic() - idle > 60 * a.idle_min:
                    if not a.idle_only:
                        (a.out / 'DONE').write_text('no work left\n')
                    break
                time.sleep(15)
                continue
            ep, n, rd, var, good = j
            name, seed, t = f'e{ep:06d}', seeds[f'e{ep:06d}'], time.time()
            p = dict(p0, _episode=name, pd_round=rd, pd_variant=var, _cs=0, pd_limit=a.steps, **repeat(L, ep, rd))
            d = a.out / 'ep' / f'{name}_try{n}'
            try:
                r = A.run_episode(env, wrapped, contract, seed, p, d, a.steps + 12)
            except Exception as exc:
                r = dict(success=False, failure=f'error:{exc!r}'[:300], steps=0)
                print(traceback.format_exc(), flush=True)
            tj = json.loads((a.tune / f'{ep}_r{rd}.json').read_text())
            gf = [int(c.split('=')[1]) for _a, _b, c in r.get('log', []) if c.startswith('paired grip_from')]
            t1, t2 = (tj['low'] if var == 'low' and tj.get('low') else tj['ths'])
            stages = dict(pick=dict(demo=tj.get('pick_from'), base=tj.get('lib_pick'), share_to_own=tj.get('pick_share'), diff_to_own=tj.get('pick_diff')), drop=dict(tj.get('way') or {}, tuned={k: round(t1[k], 4) for k in ('via0', 'via1', 'via2', 'drop0', 'drop1', 'drop2', 'yaw')}),
                          regrasp=dict(demo=gf[-1] if gf else None, all=gf), stir=dict(demo=tj.get('stir_from'), rho=round(t2['rho'], 4), dz=round(t2['dz'], 4)))
            row = dict(ep=ep, again=p['pd_again'], avoid=p['pd_avoid'], nth_in_process=done, server=os.uname().nodename, rule='own-first', stages=stages, code=HERE.parents[2].name, donors=tj.get('donors'), pick_from=tj.get('pick_from'), lib_way=tj.get('lib_way'), seed=seed, attempt=n, round=rd, variant=var, mujoco_good=good, success=bool(r['success']), steps=r.get('steps'), over_goal=bool(r['success'] and r['steps'] > 628), failure=r.get('failure'),
                       stage=r.get('stage_right'), stir_deg=r.get('stir_deg_max'), lift=r.get('spoon_lift_max_m'), left_lost=r.get('left_contact_lost'),
                       retries=[c for _a, _b, c in r.get('log', []) if c.startswith('paired retries')], dir=str(d), wall_s=round(time.time() - t, 1))
            with open(led, 'a') as fh:
                fh.write(json.dumps(row, default=str) + '\n')
            L.append(row)
            print('T45C', ep, 'try', n, var, 'OK' if row['success'] else 'FAIL ' + str(row['failure']), row['steps'], 'total', len({x['ep'] for x in L if x['success']}), flush=True)
            done, idle = done + 1, time.monotonic()
            if a.fresh and not row['success']:      # nothing of a failed try (fallen spoon, moved pot) may reach the next one
                break
    except Exception:
        print(traceback.format_exc(), flush=True)
        code = 4
    os._exit(code)


if __name__ == '__main__':
    main()
