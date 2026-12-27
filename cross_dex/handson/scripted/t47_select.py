"""select.py [n] : best confirmed try per layout and hand (<= 437 steps first, then the shortest) -> select_<hand>.json ('replace_wanted' over 437);
with n: raws of the first n common layouts are gathered on black1 and raws_<hand>_<n>.json is written there"""
import json, os, subprocess, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
G = '/workspace/datasets/handson/paired/t47/final_raw'; sh = lambda c: subprocess.run(['bash', '-c', 'set -o pipefail; export SSH_AUTH_SOCK=~/.ssh/agent.sock; ' + c], check=True, capture_output=True, text=True).stdout  # noqa: E731
S = {}
for h in ('wuji2', 'sharpa'):
    L = {s: json.load(open(f'.led_{s}_{h}.json')) for s in ('p1', 'black1')}; b = {}
    for x in json.load(open(f'confirmed_all_{h}.json')):
        if x['ep'] not in b or x['steps'] < b[x['ep']]['steps']:
            b[x['ep']] = x
    for e, x in b.items():
        A = [dict(server=s, run=a['run'], dir=a['dir'].split('/')[-1], official=a.get('official'), confirmed=a['success'], steps=a['steps'], failure=a['failure']) for s in L for a in L[s].get(e, {}).get('attempts', [])]
        me = next(a for s in L for a in L[s].get(e, {}).get('attempts', []) if a['dir'] == x['dir'])
        x.update(replace_wanted=x['steps'] > 437, attempts=A, similarity=dict(wood_touch_step_mm_deg=me.get('touch'), press_step_mm_deg=me.get('press')), method=me.get('method'), slip_deg=me.get('slip_deg'))
    S[h] = b; json.dump(b, open(f'select_{h}.json', 'w'), indent=1); print(h, len(b), 'replace wanted', sorted(e for e, x in b.items() if x['replace_wanted']))
com = sorted(set(S['wuji2']) & set(S['sharpa'])); print('common', len(com), 'of these both hands <= 437 steps', sum(not (S['wuji2'][e]['replace_wanted'] or S['sharpa'][e]['replace_wanted']) for e in com))
if len(sys.argv) > 1:
    N = int(sys.argv[1]); com = com[:N]
    for h in S:
        R = []
        for e in com:
            x = S[h][e]; d = f'{G}/{h}/{e}'; n = x['dir'].split('/')[-1]; t = int(n.split('_t')[1]) if '_t' in n else 0
            sh(f"ssh black1 'docker exec hscho_isaac bash -c \"rm -rf {d}; mkdir -p {d}\"'; ssh {x['server']} docker exec hscho_isaac tar -C {x['dir']} -cf - . | ssh black1 docker exec -i hscho_isaac tar -C {d} -xf -")
            par = json.loads(sh(f"ssh {x['server']} 'docker exec hscho_isaac bash -c \"cat {os.path.dirname(x['dir'])}/params_*.json\"'")); T = par.get('paired_tries') or [{}]
            R.append(dict(raw=d, ref_ep=int(e[1:]), generated_by='t47 author-path grasp + paired-demo carry and press (t47_aspire)', attempts=x['attempts'], similarity=x['similarity'],
                          skill_parameters=dict(run=x['run'], try_index=t, paired=T[t] if t < len(T) else None, method=x['method'], check=x['check'], steps=x['steps'], replace_wanted=x['replace_wanted'])))
        f = f'raws_{h}_{N}.json'; json.dump(R, open(f, 'w')); sh(f"rsync -t -e 'ssh black1 docker exec -i' {f} hscho_isaac:{G}/{f}"); print(h, 'raws gathered', len(R))
