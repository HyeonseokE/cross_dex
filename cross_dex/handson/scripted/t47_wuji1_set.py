"""Wuji1 trial of t47 (12-26): which tries are used, the trial data set and the numbers. Runs on the central PC beside the ledgers.
Natural.py's finger-against-palm depth is left out for Wuji1: its palm is a plain box in the model and all 100 author demos are over the 5 mm as well."""
import json
import os
import subprocess

os.chdir(os.path.expanduser('~/.cache/hscho_share/t47work/aspire')); DS = '/workspace/datasets/handson'; AB = '/workspace/experiments/black1/RSS2027/handson/scripted_collect/t47/aspire'


def sh(c, inp=None):
    r = subprocess.run(['bash', '-c', 'set -o pipefail; export SSH_AUTH_SOCK=~/.ssh/agent.sock; ' + c], capture_output=True, text=True, input=inp)
    if r.returncode:
        raise RuntimeError(c[:200] + r.stderr[-1500:])
    return r.stdout


L = json.loads(sh(f'ssh black1 docker exec hscho_isaac cat {AB}/ledger_wuji1.json')); W = json.load(open('w1_layouts.json')); P = {k: json.load(open(f'p_{k}.json'))['common']['paired_tries'] for k in ('w1A', 'w1B', 'w3B')}
sel, none, off, count = [], [], {}, dict(A=[0, 0, 0], B=[0, 0, 0])
for way in 'AB':
    for e in sorted(W[way]):
        c = []
        for a in L[e]['attempts']:
            count[way][0] += 1
            if a.get('official'):
                k = a['check']; ok = k['raw'] and not [f for f in k['fix'] if f != 'palm'] and k['thumb_across'] <= .05; count[way][1] += 1; count[way][2] += ok
                n = a['dir'].split('/')[-1]; t = int(n.split('_t')[1]) if '_t' in n else 0; pr = P['w3B' if a['run'].startswith('w3B') else 'w1' + way][t]
                off.setdefault(e, a['dir'])
                if ok:
                    c.append(dict(ep=e, way=way, dir=a['dir'], steps=a.get('steps') or a.get('steps_official') or 10 ** 4, fingers_placed='hold_place' in pr, check=k, setting=pr))
        c and sel.append(min(c, key=lambda x: x['steps'])); c or none.append(e)
print('tries / official / confirmed', count, 'layouts', {w: sum(s['way'] == w for s in sel) for w in 'AB'}, 'with the fingers placed on the held drill', [s['ep'] for s in sel if s['fingers_placed']], 'without success', none)
R = [dict(raw=s['dir'], ref_ep=int(s['ep'][1:]), generated_by='t47 Wuji1 trial, way ' + s['way'] + (': approach along an author demo of another layout (as Wuji2)' if s['way'] == 'A' else ': approach and grasp moved over from our Wuji2 recording of this layout'),
          skill_parameters=dict(way=s['way'], fingers_placed=s['fingers_placed'], paired=s['setting'], check=s['check'])) for s in sel]
T = f'{DS}/physx_wuji1skill_t47_20_trial'; sh(f"ssh black1 \"docker exec -i hscho_isaac bash -c 'cat > {AB}/raws_w1.json'\"", json.dumps(R))
print(sh(f"ssh -n black1 \"docker exec hscho_isaac bash -c 'cd /workspace/codes/cross_dex/cross_dex/handson/scripted; rm -rf {T}; /workspace/envs/dexverse/lerobot/bin/python t47_to_lerobot.py --out {T} --ref {DS}/physx_wuji2_t50_100_final --raws {AB}/raws_w1.json 2>&1 | tail -2; /workspace/envs/dexverse/lerobot/bin/python /workspace/.tmp/t47n/rd.py {T} 2>&1 | tail -1 | cut -c1-90'\""))
K = dict(purpose='is the gap to the author due to the hand or to our skill: the author\'s hand (Wuji1) driven by the Wuji2 program; NOT training data', ways=dict(A='as Wuji2 and Sharpa: the approach follows the palm path of an author demo of another layout (for Wuji1 these are its own hand\'s joints)', B='palm path and finger points of our confirmed Wuji2 recording of the same layout, solved for Wuji1'),
         fingers_placed='tries that solve the fingers again on the drill as it is held start from the author\'s mean finger bend (t47_wrap.REF): not to be used for the comparison of finger bends', palm_depth='not judged (plain box palm, all author demos over 5 mm)',
         tries_official_confirmed=count, layouts=[dict(episode_index=i, author_episode=int(s['ep'][1:]), way=s['way'], fingers_placed=s['fingers_placed'], steps=s['steps']) for i, s in enumerate(sel)], no_success_within_5_tries=[int(e[1:]) for e in none])
sh(f"ssh black1 \"docker exec -i hscho_isaac bash -c 'cat > {T}/known_differences.json'\"", json.dumps(K, indent=1)); json.dump(sel, open('w1_selected.json', 'w'), indent=1)
G = '/workspace/.tmp/t47n/gapw1'; J = {w: {s['ep']: s['dir'] for s in sel if (w == 'all' or s['way'] == w[0]) and not (w.endswith('own') and s['fingers_placed'])} for w in ('all', 'A', 'B', 'Aown', 'Bown')}
for w, j in J.items():
    if j:
        sh(f"ssh black1 \"docker exec -i hscho_isaac bash -c 'mkdir -p {G}; cat > {G}/{w}.json'\"", json.dumps(j))
        print('=====', w, len(j)); print(sh(f"ssh -n black1 \"docker exec -e OMP_NUM_THREADS=2 hscho_isaac bash -c 'cd /workspace/.tmp/t50w/gap; PY=/workspace/envs/dexverse/opfa/bin/python; \\$PY -W ignore ext.py {G}/{w}.pkl t47 author:16800:16899 set:wuji2:{DS}/physx_wuji2_t47_100_natural set:sharpa:{DS}/physx_sharpa_t47_100_natural raws:w1s:{G}/{w}.json; \\$PY -W ignore {G}/g2.py t47 {w}.pkl 2>&1 | grep -v Warn'\""))
