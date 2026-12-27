# select_sharpa.json -> raws_sharpa_final.json (input of t50_to_lerobot.py build)
import json,os,glob
B='/workspace/experiments/black1/RSS2027/handson/scripted_collect/t50/'; S=json.load(open(B+'select_sharpa.json')); SW={9101:9105,9134:9130,9186:9185,9454:9460}; o=[]; miss=[]
ORDER=[json.loads(l)['reference_wuji1_episode'] for l in open('/workspace/datasets/handson/physx_wuji2_t50_100_final/source_manifest.jsonl')]   # same episode index = same layout for both hands
for e in [f'e{x:06d}' for x in ORDER]:
    s=S[e]; ep=int(e[1:]); run=os.path.basename(os.path.dirname(s['dir'])); tag=run.split('_')[0]
    if not s['final']: miss.append(ep); continue
    P=json.load(open(B+run+'/params.json')); q={'aw':'sharpa_aw','nq':'sharpa_n'}.get(tag[:2],'sharpa_p')
    q='sharpa_fix' if tag=='fixq' else q; sk={}
    if s['round'] is not None:
        j=json.load(open(B+f"paired/{q}/{ep}_r{s['round']}.json")); sk=dict(ths=j['ths'],round=s['round'],parts=j['parts'])
        if s['turn']:
            t=(P.get('then_list') or [{}])[s['then'] or 0]; sk['then']=dict(t,file=os.path.basename(t.get('file','v116_sharpa.json')))
            gen=f"t50 paired turn r{s['round']} + v74 grasp + paired carry ({sk['then']['file'].split('_')[0]})"
        else: gen=f"t50 paired contact IK r{s['round']}"
    else:
        v=[r for r in map(json.loads,open(B+run+'/results.jsonl')) if r.get('author_episode')==e and r['success']]; gen=f"t50 v74 grasp + paired carry ({tag})"; sk=dict(params=tag,variant=v[0].get('variant') if v else None)
    o.append(dict(raw=s['final'],ref_ep=ep,skill_parameters=sk,generated_by=gen,attempts=s['attempts'],turn=s['turn'],spin_deg=s['spin'],
        extra=dict(chosen_because=s['why'],turned_more_than_author_deg=round(s['extra'],1),replaces_wuji1_episode=SW.get(ep),replace_reason='28-33 failed attempts on the original layout; same layout for every hand' if ep in SW else None,recorded_by='replay of the selected run\'s actions' if s['final']!=s['dir'] else 'selected run')))
json.dump(o,open(B+'raws_sharpa_final.json','w'),indent=1); import collections; print(len(o),'missing',miss); print(collections.Counter(x['generated_by'] for x in o).most_common())
