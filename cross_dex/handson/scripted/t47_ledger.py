"""t47 per-layout ledger: every attempt of every run (any version) for one hand -> best success per layout (paired-demo
hybrid first, then a63), tries, drill pose difference to the same-layout author demo at wood touch / press, failure stage,
in-hand slip. A layout with one success is done.  12-25: a success is confirmed (and its layout done) only if t47_check.py passes it (natural.py limits, overlap <= 5 mm,
raw recording, thumb not across a finger).  usage: t47_ledger.py <runs dir> <paired P dir> <hand> [out.json]"""
import glob
import json
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
os.environ.setdefault('HANDSON_MJCF', '/workspace/datasets/handson/paired/t47/mjcf')
from cross_dex.handson.scripted.t47_check import SHARE, check  # noqa: E402


def _check(a):
    try:
        return check(a)
    except Exception as exc:  # noqa: BLE001
        return a[1], dict(ok=False, fix=['check error ' + repr(exc)[:100]])


def P7(x):
    x = np.asarray(x, float)
    return x[:3], R.from_quat(x[[4, 5, 6, 3]])


def inwood(d, w):
    (pd, rd), (pw, rw) = P7(d), P7(w)
    return rw.inv().apply(pd - pw), rw.inv() * rd


def diff(a, b):
    return round(1e3 * float(np.linalg.norm(a[0] - b[0])), 1), round(float(np.degrees((a[1].inv() * b[1]).magnitude())), 1)


def attempt(d, Pdir):
    S = json.loads((d / 'summary.json').read_text()); z = np.load(d / 'rollout.npz')
    ep = d.name.split('_')[0]; log = S.get('log') or []
    tk = [e[0] for e in log if len(e) > 1 and e[1] in ('takeover', 'takeover_grasp')]; k0 = tk[0] if tk else None
    ag = any(len(e) > 1 and e[1] == 'takeover_grasp' for e in log)
    ks = ([e[0] for e in log if len(e) > 1 and e[1] == 'lift' and k0 is not None and e[0] >= k0] or [k0])[0] if ag else k0
    ok = bool(S.get('success')); k1 = S.get('first_success_step')
    # the env re-draws a layout that is too close to the hand at reset: a try whose first frame is not the author's layout does not count
    lay = None
    if AUTH and ep in AUTH and len(z['drill']):
        lay = round(1e3 * max(float(np.linalg.norm(z['drill'][0][:3] - np.asarray(AUTH[ep]['drill'][:3]))),
                              float(np.linalg.norm(z['wood'][0][:3] - np.asarray(AUTH[ep]['wood'][:3])))), 1)
    raw_ok = ok; ok = ok and (lay is None or lay < 4.)
    a = dict(ep=ep, run=d.parent.parent.name, dir=str(d), success=ok, steps=k1 if ok else None, failure=S.get('failure'),
             takeover=k0, ag=ag, method='hybrid' if k0 is not None else 'a63', layout_mm=lay, success_other_layout=bool(raw_ok and not ok))
    if raw_ok and not ok:
        a['failure'] = 'layout_mismatch'
    wc, tr = np.asarray(z['wood_contact']), np.asarray(z['trigger'])
    if k0 is not None:
        a['jam'] = bool(tr[min(k0, len(tr) - 1)] >= .9)
        (p0, r0), (d0, q0) = P7(z['palm'][ks]), P7(z['drill'][ks]); rel0 = r0.inv() * q0; sl = 0.
        for k in range(ks, len(z['drill'])):
            (p, r), (dp, dr) = P7(z['palm'][k]), P7(z['drill'][k])
            if wc[k]:
                break
            sl = max(sl, float(np.degrees((rel0.inv() * (r.inv() * dr)).magnitude())))
        a['slip_deg'] = round(sl, 1)
    f = Path(Pdir) / f'{int(ep[1:])}.pkl'
    if f.exists():
        P = pickle.load(open(f, 'rb'))
        ref = lambda g: g if isinstance(g, tuple) else P7(g)  # noqa: E731
        if wc.any():
            k = int(np.argmax(wc)); a['touch'] = [k] + list(diff(inwood(z['drill'][k], z['wood'][k]), ref(P['touch'])))
        pr = np.where((tr >= .8) & wc)[0]
        if len(pr):
            k = int(pr[0]); a['press'] = [k] + list(diff(inwood(z['drill'][k], z['wood'][k]), ref(P['goal'])))
        a['author'] = dict(touch=int(P['t']['touch']), press=int(P['t']['press']))
    # a success counts as paired-demo hybrid only if it pressed close to the author's press pose (succeeding right after
    # the takeover with the drill where a63 left it is an a63 success)
    if a['method'] == 'hybrid' and ok and not (a.get('press') and a['press'][1] < HYB_MM):
        a['method'] = 'a63'
    return a


HYB_MM = 40.0
AUTH = None


def stage_of(v, f):
    """failure class of the latest hybrid attempt: jam | pre (failed before the takeover) | carry | press"""
    H = [a for a in v['attempts'] if a.get('method') == 'hybrid' and not a.get('success')] or v['attempts']
    a = H[-1]
    fl = str(a.get('failure') or '')
    if 'layout_mismatch' in fl:
        return 'layout'
    if a.get('jam') or fl.startswith('jam@'):
        return 'jam'
    if 'press_cycles' in fl:
        return 'press'
    if a.get('method') != 'hybrid' and ('@turn' in fl or '@grasp' in fl or '@app' in fl or '@replay' in fl):
        return 'pre'
    if 'carry' in fl or not a.get('touch') or (a.get('slip_deg') or 0) > 10:
        return 'carry'
    return 'press'


def main():
    runs, Pdir, hand = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    out = Path(sys.argv[4]) if len(sys.argv) > 4 else runs.parent / f'ledger_{hand}.json'; only = sys.argv[5].split(',') if len(sys.argv) > 5 else None     # runs counted (tags)
    global AUTH
    af = runs.parent.parent / 'author_layouts.json'
    AUTH = {x['episode']: x for x in json.loads(af.read_text())} if af.exists() else None
    L = {}
    for d in sorted(glob.glob(str(runs / f'*_{hand}_*/p*/e0*'))):
        d = Path(d)
        if only and d.parent.parent.name.split('_')[0] not in only:
            continue
        if not (d / 'summary.json').exists() or not (d / 'rollout.npz').exists():
            continue
        try:
            a = attempt(d, Pdir)
        except Exception as exc:  # noqa: BLE001
            a = dict(ep=d.name.split('_')[0], dir=str(d), error=repr(exc)[:200])
        if 'arm IK failed' in str(a.get('failure')) or 'arm IK failed' in str(a.get('error')):
            continue          # GPU memory ran out (12-26): not a try of the program
        L.setdefault(a['ep'], []).append(a)
    todo = [(hand, a['dir']) for A in L.values() for a in A if a.get('success')]
    with mp.get_context('spawn').Pool(4) as pool:
        C = dict(pool.map(_check, todo, chunksize=1)) if todo else {}
    for A in L.values():
        for a in A:
            a['official'] = bool(a.get('success'))
            if a['official']:
                a['check'] = C[a['dir']]; a['success'] = bool(a['check'].get('ok')); a['steps_official'] = a['steps']
                if not a['success']:
                    a['steps'], a['failure'] = None, 'check:' + ','.join(a['check'].get('fix', []) + (['thumb_across'] if a['check'].get('thumb_across', 0) > SHARE else []) + ([] if a['check'].get('raw') else ['no_raw']) + (['lens'] if a['check'].get('lens_mm', 9) < 1 else []))
    led = {}
    for ep, A in sorted(L.items()):
        ok = [a for a in A if a.get('success')]
        best = min(ok, key=lambda a: (a['method'] != 'hybrid', a['steps'])) if ok else None
        last = [a for a in A if not a.get('success')][-1] if not ok else A[-1]
        led[ep] = dict(done=best is not None, best=best, n_attempts=len(A), n_hybrid_ok=sum(a['method'] == 'hybrid' for a in ok),
                       last_fail=None if best else dict((k, last.get(k)) for k in ('run', 'failure', 'slip_deg', 'jam', 'touch')),
                       attempts=[dict((k, a.get(k)) for k in ('run', 'dir', 'success', 'official', 'check', 'steps', 'method', 'ag', 'failure', 'slip_deg', 'jam', 'touch', 'press', 'layout_mm', 'success_other_layout')) for a in A])
    out.write_text(json.dumps(led, indent=1, default=str))
    for v in led.values():
        f = v['last_fail'] or {}
        v['stage'] = None if v['done'] and v['best']['method'] == 'hybrid' else stage_of(v, f)
    out.write_text(json.dumps(led, indent=1, default=str))
    nd = sum(v['done'] for v in led.values()); nh = sum(bool(v['best'] and v['best']['method'] == 'hybrid') for v in led.values())
    na = [a for v in led.values() for a in v['attempts']]; print(f"attempts {len(na)} official {sum(bool(a.get('official')) for a in na)} confirmed {sum(bool(a.get('success')) for a in na)}")
    print(f'LEDGER {hand}: layouts {len(led)} done {nd} (hybrid {nh}) -> {out}')
    for ep, v in led.items():
        b = v['best']
        print(' ', ep, ('OK %s %s steps %s touch %s press %s' % (b['method'], b['run'], b['steps'], b.get('touch'), b.get('press'))) if b else
              ('FAIL %s' % json.dumps(v['last_fail'], default=str)), 'attempts', v['n_attempts'])


if __name__ == '__main__':
    main()
