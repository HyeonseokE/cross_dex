import sys,json,glob,numpy as np
A='/workspace/experiments/black1/RSS2027/handson/scripted_collect/t50/author/'
L={r['reset_seed']:r for r in json.load(open(A+'layouts_w2chk.json'))}
from scipy.spatial.transform import Rotation as R
W=lambda q:R.from_quat(q[...,[4,5,6,3]])
rows=[]
for run in sys.argv[1:]:
    for ep in sorted(glob.glob(run+'/ep*')):
        try: z=np.load(ep+'/rollout.npz',allow_pickle=True)
        except Exception: continue
        sm=json.load(open(ep+'/summary.json')); r=L[int(z['seed'])]; a=np.load(r['actions']); s=z['spray']; t=a['spray'][1:]; n=min(len(s),len(t)); d=1e2*np.linalg.norm(s[:n,:3]-t[:n,:3],axis=1); g=np.degrees((W(s[:n])*W(t[:n]).inv()).magnitude())
        dv=np.argmax(d>.5) if (d>.5).any() else -1
        print(r['episode'],r['ref'],round(r['yaw']),sm['success'],'len',len(s),'rec',len(a['action']),'pos cm mean %.2f max %.2f'%(d.mean(),d.max()),'rot max %.1f'%g.max(),'first >5mm',dv,'joint0 diff',round(float(np.abs(z['q'][0][0]-a['q'][1][0]).max()),4)); rows.append((sm['success'],d.mean(),d.max(),g.max(),len(s)-len(a['action'])))
R_=np.array(rows,float); print('n',len(R_),'ok',R_[:,0].sum(),'median pos mean/max cm, rot max, len diff',np.median(R_[:,1:],0).round(2))
