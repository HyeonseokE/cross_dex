"""pick one successful run per layout from every run; prints the plan and writes select_sharpa.json
priority: 1) no more table turning than the author (extra <= 5 deg), 2) pour-pose spin 0, 3) a run replaces the first one only if it is
shorter and its pull pose / hand path are not worse than the first by > 5 mm / 3 deg / 5 mm. recorded (raw.npz) runs win ties"""
import json,os,glob,collections,sys; import numpy as np
exec(open('/workspace/.tmp/t50w/sim.py').read().split('for run in sys.argv')[0])
B='/workspace/experiments/black1/RSS2027/handson/scripted_collect/t50/'
RUN=[r for r in sorted(glob.glob(B+'*_sharpa')) if any(os.path.basename(r).startswith(p) for p in('v110_','v111_','v112_','v113','v114','v115','pp1_','ppq','nq_s','fast','fix','aw'))]
P=json.load(open(B+'author/layouts_final100.json')); want={r['episode'] for r in P}; tries=collections.Counter(); S=collections.defaultdict(list)
for r in RUN:
    if not os.path.exists(r+'/results.jsonl'): continue
    E=sorted(glob.glob(r+'/ep*'))
    for i,l in enumerate(open(r+'/results.jsonl')):
        d=json.loads(l); e=d.get('author_episode')
        if e not in want: continue
        tries[e]+=1
        if not(d['success'] and d['first_success_step']<=417): continue
        p=[x for x in E if os.path.basename(x).startswith(f'ep{i:03d}')][0]; c=(d.get('canon') or [{}])[0]; t=c.get('turn')
        z=np.load(p+'/rollout.npz',allow_pickle=True); k=ix[e]; q=slice(C['off'][k],C['off'][k+1]); a=feat(C['spray'][q],C['tcp'][q],C['trig'][q],C['plant0'][k]); f=feat(z['spray'],z['palm'],z['trigger'],z['plant0'])
        S[e].append(dict(ep=e,dir=p,raw=os.path.exists(p+'/raw.npz'),n=f['n'],na=a['n'],extra=abs(t['ours']-t['author']) if t else 0.,turn=t,spin=c.get('spin_deg') or 0.,bottle_mm=1e3*np.linalg.norm(f['B'][0]-a['B'][0]),bottle_deg=float(ang(f['B'][1],a['B'][1])),path_mm=1e3*np.linalg.norm(rs(f['pm'])-rs(a['pm']),axis=1).mean(),order=os.path.getmtime(p+'/summary.json'),params=json.loads(str(z['params'])).get('version'),round=c.get('round'),then=d.get('then')))
sel={}
for e,L in S.items():
    L.sort(key=lambda x:x['order']); g=min((round(x['extra']/5),abs(x['spin'])) for x in L); L=[x for x in L if (round(x['extra']/5),abs(x['spin']))==g]; b=L[0]; why='only success' if len(L)==1 else 'first success'
    for x in L[1:]:
        if x['n']<b['n'] and x['bottle_mm']<=b['bottle_mm']+5 and x['bottle_deg']<=b['bottle_deg']+3 and x['path_mm']<=b['path_mm']+5: b=x; why='shorter, pull pose and path not worse'
    sel[e]=dict(b,why=why,attempts=tries[e],alt=[x for x in L if x['raw']])
REDO={}
for r in sorted(glob.glob(B+'redo*_sharpa')):
    src={q['episode']:os.path.dirname(q['actions']) for q in json.load(open(B+'author/'+os.path.basename(r).split('_')[0]+'.json'))}
    for p in sorted(glob.glob(r+'/ep*')):
        if os.path.exists(p+'/raw.npz') and os.path.exists(p+'/summary.json'): e=json.load(open(p+'/summary.json'))['author_episode']; REDO[src[e]]=p
for e,s in list(sel.items()):
    s['final']=s['dir'] if s['raw'] else REDO.get(s['dir']); alt=s.pop('alt')
    if not s['final'] and alt: x=min(alt,key=lambda x:x['n']); sel[e]=dict(x,why='same skill run again with recording on (replay of the first success did not succeed)',attempts=s['attempts'],final=x['dir'])
json.dump(sel,open(B+'select_sharpa.json','w'),indent=1,default=float)
M=lambda k:round(float(np.median([s[k] for s in sel.values()])),1); print('selected',len(sel),'recorded',sum(bool(s['final']) for s in sel.values()),'replaced by shorter',sum('shorter' in s['why'] for s in sel.values()),'median n',M('n'),'author',M('na'),'bottle',M('bottle_mm'),M('bottle_deg'),'path',M('path_mm'),'attempts',M('attempts'),max(s['attempts'] for s in sel.values()))
print('extra turn',{e:round(s['extra']) for e,s in sel.items() if s['extra']>5}); print('missing',{e:tries[e] for e in sorted(want-set(sel))})
