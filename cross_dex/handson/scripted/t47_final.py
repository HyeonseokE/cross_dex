"""Final t47 sets (12-26): 100 episodes per hand, the same layouts in the same order for Wuji2 and Sharpa. First every layout confirmed for both hands (the shorter try),
then second demos of such layouts (both hands, following another reference demo, palm path of the approach >= MIN_CM from the first one's) up to 100.
Runs on the central PC beside the ledgers (count.sh, select.py there):   t47_final.py choose            -> final_choice.json
                                                                         t47_final.py gather            raws to black1, raws_<hand>_final.json
                                                                         t47_final.py meta              layouts.json, known_differences.json, confirmed_indices.json"""
import collections
import json
import os
import subprocess
import sys

W = os.path.expanduser('~/.cache/hscho_share/t47work/aspire'); os.chdir(W)
RAW, DS = '/workspace/datasets/handson/paired/t47/final_raw', '/workspace/datasets/handson'; HANDS = ('wuji2', 'sharpa'); MIN_CM, N = 3., 100
AB = '/workspace/experiments/%s/RSS2027/handson/scripted_collect/t47/aspire'


def sh(c, inp=None):
    r = subprocess.run(['bash', '-c', 'set -o pipefail; export SSH_AUTH_SOCK=~/.ssh/agent.sock; ' + c], capture_output=True, text=True, input=inp)
    if r.returncode:
        raise RuntimeError(c[:200] + '\n' + r.stderr[-1500:])
    return r.stdout


def py(server, code, *a):
    return sh(f"ssh {server} docker exec -i hscho_isaac /workspace/envs/dexverse/opfa/bin/python - {' '.join(a)}", code)


DIST = r'''
import sys, json, numpy as np
sys.path.insert(0, '/workspace/.tmp/t47n'); from pdist import load, dist
for g in json.load(open('/workspace/.tmp/t47n/pd.json')):
    try: g['d'] = dist(load(g['a']), load(g['b']))
    except Exception as e: g['d'] = None; g['err'] = repr(e)
    print(json.dumps(g))
'''


def choose():
    C = {x['episode']: x for k in ('dev', 'confirm', 'heldout') for x in json.load(open('campaign.json'))[k]}
    sel = {h: json.load(open(f'select_{h}.json')) for h in HANDS}; com = sorted(set(sel['wuji2']) & set(sel['sharpa'])); cand = collections.defaultdict(dict); ask = []
    for h in HANDS:
        for x in json.load(open(f'confirmed_all_{h}.json')):
            f = sel[h].get(x['ep'])
            if x['ep'] in com and x['dir'] != f['dir'] and not (x['ep'] in ('e016840', 'e016857') and not x['run'].startswith('au2604')):
                ask.append(dict(hand=h, ep=x['ep'], a=f['dir'], b=x['dir'], sa=f['server'], sb=x['server'], x=x))
    for srv in ('p1', 'black1'):            # both recordings of a pair on black1: copy the p1 ones first
        need = {q[k] for q in ask for k, s in (('a', 'sa'), ('b', 'sb')) if q[s] == 'p1'}
        if srv == 'p1' and need:
            for d in need:
                t = f"/workspace/.tmp/t47n/fromp1/{d.split('/runs/')[1].replace('/', '__')}"
                sh(f"ssh black1 'docker exec hscho_isaac mkdir -p {t}'; ssh p1 docker exec hscho_isaac tar -C {d} -cf - rollout.npz summary.json | ssh black1 docker exec -i hscho_isaac tar -C {t} -xf -")
    loc = lambda d, s: d if s == 'black1' else f"/workspace/.tmp/t47n/fromp1/{d.split('/runs/')[1].replace('/', '__')}"  # noqa: E731
    P = [dict(i=i, a=loc(q['a'], q['sa']), b=loc(q['b'], q['sb'])) for i, q in enumerate(ask)]; sh("ssh black1 \"docker exec -i hscho_isaac bash -c 'cat > /workspace/.tmp/t47n/pd.json'\"", json.dumps(P))
    for ln in py('black1', DIST).splitlines():
        g = json.loads(ln); q = ask[g['i']]
        if g['d'] and g['d'][0] >= MIN_CM:
            y = dict(q['x'], path_from_first_cm=dict(approach_mean=round(g['d'][0], 1), approach_max=round(g['d'][1], 1), carry_press_mean=round(g['d'][3], 1)))
            o = cand[q['ep']].get(q['hand'])
            if o is None or (y['steps'] > 437, y['steps']) < (o['steps'] > 437, o['steps']):
                cand[q['ep']][q['hand']] = y
    both = [e for e in cand if len(cand[e]) == 2]; need = N - len(com); print('common', len(com), 'second demos possible', len(both), 'needed', need)
    # second demos: <= 437 steps first; spread over the start yaw as the author's 100, least filled bin first
    b = lambda e: int((C[e]['yaw0'] - 60) // 12); al = collections.Counter(b(e) for e in C); have = collections.Counter(b(e) for e in com); pick = []  # noqa: E731
    rest = sorted(both, key=lambda e: (max(cand[e][h]['steps'] for h in HANDS) > 437, e))
    while rest and len(pick) < need:
        short = [e for e in rest if max(cand[e][h]['steps'] for h in HANDS) <= 437] or rest
        e = min(short, key=lambda e: (have[b(e)] / al[b(e)], e)); pick.append(e); rest.remove(e); have[b(e)] += 1
    L = [dict(ep=e, demo=1, **{h: sel[h][e] for h in HANDS}) for e in com] + [dict(ep=e, demo=2, **{h: cand[e][h] for h in HANDS}) for e in pick]
    json.dump(dict(distinct=len(com), episodes=L, author_only=[e for e in C if e not in com], spare_second=[e for e in rest]), open('final_choice.json', 'w'), indent=1)
    print('chosen', len(L), 'distinct', len(com), 'second', len(pick), pick, 'over 437', {h: sum(x[h]['steps'] > 437 for x in L) for h in HANDS}, 'yaw bins (author, chosen)', sorted((k, al[k], have[k]) for k in al))


def swap():
    """episodes longer than 437 steps (or pressed on the other block face) are exchanged for a better confirmed try of the same layout and hand; order and the rest stay"""
    F = json.load(open('final_choice.json')); sel = {h: json.load(open(f'select_{h}.json')) for h in HANDS}; ch = {h: [] for h in HANDS}
    for i, q in enumerate(F['episodes']):
        for h in HANDS:
            old = q[h]; face = q['ep'] in ('e016840', 'e016857') and not old['run'].startswith('au2604') and not old['run'].startswith('au2606'); new = sel[h].get(q['ep'])
            if (old['steps'] > 437 or face) and q['demo'] == 1 and new and new['dir'] != old['dir'] and not new['replace_wanted']:
                q[h] = new; ch[h].append(i)
    json.dump(F, open('final_choice.json', 'w'), indent=1); json.dump(ch, open('final_swapped.json', 'w')); print('swapped', {h: [(i, F['episodes'][i]['ep'], F['episodes'][i][h]['steps']) for i in v] for h, v in ch.items()})
    print('still over 437', {h: [(i, q['ep'], q[h]['steps']) for i, q in enumerate(F['episodes']) if q[h]['steps'] > 437] for h in HANDS})


def gather():
    F = json.load(open('final_choice.json')); assert len(F['episodes']) == N
    LED = {h: {s: json.load(open(f'.led_{s}_{h}.json')) for s in ('p1', 'black1')} for h in HANDS}; PAR = {}
    for h in HANDS:
        R = []
        for i, q in enumerate(F['episodes']):
            x = q[h]; e = q['ep']; d = f"{RAW}/{h}/{e}_{q['demo']}"; run = os.path.dirname(x['dir']); n = x['dir'].split('/')[-1]; t = int(n.split('_t')[1]) if '_t' in n else 0
            sh(f"ssh -n black1 'docker exec hscho_isaac bash -c \"rm -rf {d}; mkdir -p {d}\"'; ssh -n {x['server']} docker exec hscho_isaac tar -C {x['dir']} -cf - . | ssh black1 docker exec -i hscho_isaac tar -C {d} -xf -")
            if (x['server'], run) not in PAR:
                PAR[x['server'], run] = json.loads(sh(f"ssh -n {x['server']} 'docker exec hscho_isaac bash -c \"cat {run}/params_*.json\"'"))
            p = PAR[x['server'], run]; T = (p.get('paired_tries_by_ep') or {}).get(e) or p.get('paired_tries') or [{}]
            A = [dict(server=s, run=a['run'], official=a.get('official'), confirmed=a['success'], steps=a.get('steps') or a.get('steps_official'), failure=a['failure']) for s in LED[h] for a in LED[h][s].get(e, {}).get('attempts', [])]
            me = next(a for s in LED[h] for a in LED[h][s].get(e, {}).get('attempts', []) if a['dir'] == x['dir'])
            S = json.loads(sh(f"ssh -n black1 docker exec hscho_isaac cat {d}/summary.json"))
            R.append(dict(raw=d, ref_ep=int(e[1:]), generated_by='t47 approach along an author demo of another layout + closing + paired carry and press (t47_aspire.py, t47_paired.py)', attempts=A,
                          similarity=dict(wood_touch_step_mm_deg=me.get('touch'), press_step_mm_deg=me.get('press')),
                          skill_parameters=dict(run=x['run'], try_index=t, paired=T[t] if t < len(T) else None, reference_demo=S.get('src') or SRC.get(x['dir']), check=x['check'], steps=x['steps'], layout_restored=S.get('layout_restored')),
                          demo_of_layout=q['demo'], path_from_first_cm=x.get('path_from_first_cm')))
            if i % 20 == 19:
                print(h, i + 1, flush=True)
        f = f'raws_{h}_final.json'; json.dump(R, open(f, 'w')); sh(f"rsync -t -e 'ssh black1 docker exec -i' {f} hscho_isaac:{RAW}/{f}")


def meta():
    import statistics as st
    F = json.load(open('final_choice.json')); C = {x['episode']: x for k in ('dev', 'confirm', 'heldout') for x in json.load(open('campaign.json'))[k]}
    AL = json.loads(sh("ssh -n black1 docker exec hscho_isaac cat " + AB % 'black1' + "/../author_layouts.json")); AL = {x['episode']: x for x in AL}
    first = {q['ep']: i for i, q in enumerate(F['episodes']) if q['demo'] == 1}
    lay = dict(rule='every layout confirmed for both hands once (shortest confirmed try), then second demos of such layouts up to 100: both hands, following another reference demo, palm path of the approach at least 3 cm from the first one on average, <= 437 steps first, least filled start-yaw bin first',
               author_demos_of_this_task=100, distinct_layouts=F['distinct'], second_demos=len(F['episodes']) - F['distinct'],
               episodes=[dict(episode_index=i, author_episode=int(q['ep'][1:]), demo_of_layout=q['demo'], first_demo_index=first[q['ep']], reset_seed=AL[q['ep']]['reset_seed'], construction_seed=AL[q['ep']]['construction_seed'],
                              start_yaw_deg=C[q['ep']]['yaw0'], author_frames=AL[q['ep']]['frames'], path_from_first_cm={h: q[h].get('path_from_first_cm') for h in HANDS} if q['demo'] == 2 else None) for i, q in enumerate(F['episodes'])],
               author_layouts_without_both_hands=[int(e[1:]) for e in F['author_only']])
    for h in HANDS:
        ln = [q[h]['steps'] for q in F['episodes']]; ov = [q[h]['check']['values']['overlap'] for q in F['episodes']]; af = [AL[q['ep']]['frames'] for q in F['episodes']]
        k = dict(limits='official PhysX success (trigger held on the wood for 0.5 s); executed finger overlap <= 5 mm; hyperextension <= 10 deg, idle finger <= 60 deg, spread <= 12 mm, pierce <= 5 mm beyond the author; jump <= 50 deg/step; thumb not across a finger: centre lines nearer than 8 mm seen along the palm normal in at most 5 % of the hold (t47_check.py; author 0 in 10 of 10 demos checked)',
                 layouts=f"{F['distinct']} different author layouts and {len(ln) - F['distinct']} second demos of such layouts (demo_of_layout in layouts.json and source_manifest.jsonl); the author has 100 demos of this task",
                 frames=dict(this_set=dict(median=st.median(ln), min=min(ln), max=max(ln)), author_same_layouts=dict(median=st.median(af), min=min(af), max=max(af)), over_437_the_longest_author_demo=[i for i, x in enumerate(ln) if x > 437]),
                 finger_overlap_mm=dict(median=st.median(ov), max=max(ov), over_3mm=sum(x > 3 for x in ov)),
                 grasp='the approach follows the palm path of an author demo of ANOTHER layout (reference_demo) moved to the start pose of the drill; carry and press follow the author demo of the same layout as far as the arm can with this grasp, turned about the drill tip otherwise',
                 little_finger='Sharpa: placed off the battery foot (author pose), it carries less than the author\'s' if h == 'sharpa' else None,
                 programs='collected over 12-25/26 while the program was improved: settings differ between episodes, each episode names its own in skill_parameters',
                 block_face='layouts 16840 and 16857: ' + ('pressed on the author\'s face' if all(q[h]['run'].startswith(('au2604', 'au2606')) for q in F['episodes'] if q['ep'] in ('e016840', 'e016857')) else 'recorded with the neighbouring block face as target (runs older than au2604)'),
                 wrist_camera='the wrist cameras have no collision shape; clearance of the right wrist lens from table and objects >= 1 mm (author: 0.8 mm at least), checked with skills/paired/camera_room.py' + (
                     '; two episodes kept below that, 8 (layout 16809, -0.2 mm) and 73 (layout 16878, -0.1 mm): the table edge darkens at most 30 % of the right wrist picture for 2 and 6 frames' if h == 'sharpa' else ''),
                 last_step_contact_flag='source_manifest contact_flag_off_on_last_step: the contact flag of the final step may be off although the task declared success on it', videos=None)
        T = f'{DS}/physx_{h}_t47_100_natural'
        for n, o in (('layouts.json', lay), ('known_differences.json', k), ('confirmed_indices.json', list(range(len(ln))))):
            sh(f"ssh black1 \"docker exec -i hscho_isaac bash -c 'cat > {T}/{n}'\"", json.dumps(o, indent=1))
        print(h, k['frames'], k['finger_overlap_mm'], k['block_face'])


SRC = {}
for _s in ('p1', 'black1'):
    if os.path.exists(f'.src_{_s}.json'):
        SRC.update(json.load(open(f'.src_{_s}.json')))
if __name__ == '__main__':
    dict(choose=choose, swap=swap, gather=gather, meta=meta)[sys.argv[1]]()
