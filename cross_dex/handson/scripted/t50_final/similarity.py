"""similarity of successful rollouts to the author demo of the same layout. usage: sim.py run..."""
import sys,json,glob,numpy as np
from scipy.spatial.transform import Rotation as R
A='/workspace/experiments/black1/RSS2027/handson/scripted_collect/t50/author/'
z=np.load(A+'demos_wuji1.npz'); ix={str(e):i for i,e in enumerate(z['ep'])}; C={k:z[k] for k in('spray','tcp','trig','off','plant0')}
T=lambda p:(np.asarray(p[:3],float),R.from_quat(np.asarray(p)[[4,5,6,3]])); inv=lambda a:(a[1].inv().apply(-a[0]),a[1].inv()); mul=lambda a,b:(a[0]+a[1].apply(b[0]),a[1]*b[1]); ang=lambda a,b:np.degrees((a*b.inv()).magnitude())
rs=lambda p,n=60:np.stack([np.interp(np.linspace(0,1,n),np.linspace(0,1,len(p)),p[:,k]) for k in range(3)],1)
def feat(sp,pm,tr,pl):
    n=len(sp); pr=int(np.argmax(tr>=.3)) if (tr>=.3).any() else n-1; dn=np.where(sp[:pr+1,2]<=sp[0,2]+.01)[0]; up=int(dn[-1])+1 if len(dn) else 0; up=min(up,n-1)
    return dict(n=n,up=up,pr=pr,G=mul(inv(T(sp[pr])),T(pm[pr])),B=(sp[pr][:3]-pl[:3],T(sp[pr])[1]),lift=100*(sp[:,2].max()-sp[0,2]),pm=pm)
def rows(run):
    for ep in sorted(glob.glob(run+'/ep*')):
        try: s=json.load(open(ep+'/summary.json')); d=np.load(ep+'/rollout.npz',allow_pickle=True)
        except Exception: continue
        if not s['success']: continue
        e=s['author_episode']; e=e if e in ix else None
        if e is None: continue
        i=ix[e]; q=slice(C['off'][i],C['off'][i+1]); a=feat(C['spray'][q],C['tcp'][q],C['trig'][q],C['plant0'][i]); f=feat(d['spray'],d['palm'],d['trigger'],d['plant0'])
        yield dict(n=f['n'],na=a['n'],before_lift=f['up'],before_lift_a=a['up'],lift_to_pull=f['pr']-f['up'],lift_to_pull_a=a['pr']-a['up'],after=f['n']-f['pr'],after_a=a['n']-a['pr'],bottle_cm=100*np.linalg.norm(f['B'][0]-a['B'][0]),bottle_deg=ang(f['B'][1],a['B'][1]),grasp_cm=100*np.linalg.norm(f['G'][0]-a['G'][0]),grasp_deg=ang(f['G'][1],a['G'][1]),path_cm=100*np.linalg.norm(rs(f['pm'])-rs(a['pm']),axis=1).mean(),lift_cm=f['lift'],lift_a=a['lift'])
for run in sys.argv[1:]:
    L=list(rows(run)); print(run.split('/')[-1],len(L),{k:round(float(np.median([r[k] for r in L])),1) for k in L[0]} if L else '')
