import numpy as np, sys, json
H=sys.argv[1]
exec(open(__import__('os').path.join(__import__('os').path.dirname(__file__) or '.','lpush2.py')).read().split("eps=sorted")[0].replace("H=sys.argv[1]; sys.argv=['x','sharpa']","sys.argv=['x','sharpa']"))
from scipy.optimize import least_squares
rng=np.random.default_rng(0)
def solve(c,dirw,qprev):
    best=None
    for i in range(5):
        q0=qprev if i==0 else rng.uniform(La.lo*0.9,La.hi*0.9)
        def res(q):
            T=La.fk(q); r=La.d.site_xpos[La.tip]-c; f=T[:3,:3]@tipP; f/=np.linalg.norm(f)
            mid=(La.lo+La.hi)/2; span=(La.hi-La.lo)/2
            return np.r_[r*10, 0.3*(f-dirw), 0.02*((q-mid)/span)**3]
        q=least_squares(res,np.clip(q0,La.lo+1e-4,La.hi-1e-4),bounds=(La.lo,La.hi)).x; T=La.fk(q)
        e=np.linalg.norm(La.d.site_xpos[La.tip]-c); f=T[:3,:3]@tipP; f/=np.linalg.norm(f); d=np.degrees(np.arccos(np.clip(f@dirw,-1,1)))
        mg=float(np.min(np.minimum(q-La.lo,La.hi-q))); jump=0 if i==0 else 1
        key=(e<0.01 and d<30, mg - 0.02*jump)
        if best is None or key>best[0]: best=(key,q,e,d,mg)
    return best[1:]
eps=sorted({k.split('/')[1] for k in L.files if k.startswith(H+'/')})
rows=[]
for ep in eps:
    S0=M(L[f'{H}/{ep}/spoon'][0]); pot=L[f'{H}/{ep}/pot'][0]; piv=S0[:3,3]; psi0=np.degrees(np.arctan2(S0[1,2],S0[0,2]))
    qL0=L[f'{H}/{ep}/q'][0,1,:7].astype(float); qR0=L[f'{H}/{ep}/q'][0,0,:7].astype(float)
    TR=Ra_.fk(qR0); TR[:3,3]+=[0,-0.15,0.10]; qRr,_,_=Ra_.ik(TR,qR0); RC=cKDTree(Ra_.cloud(qRr)); RC0=cKDTree(Ra_.cloud(qR0))
    down=np.array([0,0,-1.0])
    def seg(points):
        q=qL0.copy(); res=[]
        for c,push in points:
            dw=down*np.cos(np.radians(20))+push*np.sin(np.radians(20)); dw/=np.linalg.norm(dw)
            q,e,d,mg=solve(c,dw,q); P=La.cloud(q)
            ok=bool(e<0.01 and d<30 and mg>0.05 and pot_clear(P,pot)>0.01 and RC.query(P)[0].min()>0.02 and La.cloud(q,hand_only=True)[:,2].min()>0.875)
            res.append(dict(ok=ok,mg=mg,pot=pot_clear(P,pot),rr=float(RC.query(P)[0].min()),rh=float(RC0.query(P)[0].min())))
        return res
    rot=[]
    for k in range(9):
        a=np.radians(psi0+(PSI_F-psi0)*k/8); hz=-np.array([np.cos(a),np.sin(a),0]); vel=np.sign(PSI_F-psi0)*np.array([-hz[1],hz[0],0])
        rot.append((piv+0.10*hz-0.035*vel+[0,0,0.005],vel))
    a=np.radians(PSI_F); hz=-np.array([np.cos(a),np.sin(a),0]); hdir=-hz; end0=piv+0.10*hdir; sl=max(0,(end0[0]-END_X)/(-hdir[0]))
    sld=[(piv+0.145*hz+hdir*sl*k/8+[0,0,0.005],hdir) for k in range(9)]
    # guard: fingertip beside the bowl (both sides), following the head along the right-hand slide
    lat=np.array([-hz[1],hz[0],0])
    grd={s:[(piv+0.10*hz+s*0.045*lat+hdir*sl*k/8+[0,0,0.005],-s*lat) for k in range(9)] for s in (1,-1)}
    R1=seg(rot); R2=seg(sld); G={s:seg(grd[s]) for s in (1,-1)}
    def frac(r):
        n=0
        for x in r:
            if not x['ok']: break
            n+=1
        return n/len(r)
    gbest=max(G, key=lambda s: frac(G[s]))
    row=dict(ep=ep,psi0=round(psi0),rot_ok=all(x['ok'] for x in R1),rot_minmargin=round(min(x['mg'] for x in R1),3),rot_pot_cm=round(min(x['pot'] for x in R1)*100,1),
             slide_frac=round(frac(R2),2),slide_m=round(sl,3),slide_minmargin=round(min(x['mg'] for x in R2),3),
             rarm_home_cm=round(min(x['rh'] for x in R1+R2)*100,1),rarm_retreat_cm=round(min(x['rr'] for x in R1+R2)*100,1),
             guard_side=gbest,guard_frac=round(frac(G[gbest]),2),guard_minmargin=round(min(x['mg'] for x in G[gbest]),3),guard_start_ok=G[gbest][0]['ok'],
             guard_pot_cm=round(min(x['pot'] for x in G[gbest])*100,1))
    rot_len=sum(np.linalg.norm(rot[i+1][0]-rot[i][0]) for i in range(8)); grasp=pot[:3]+np.array([-0.12,0.15,0.14]); pl0=L[f'{H}/{ep}/palm_l'][0][:3]
    row['steps_full_push']=int(np.linalg.norm(rot[0][0]+[0,0,0.08]-pl0)/FREE+0.08/FREE+rot_len/PUSH+sl/PUSH+0.08/FREE+np.linalg.norm(grasp-(sld[-1][0]+[0,0,0.08]))/FREE+20)
    rows.append(row); print(json.dumps(row),flush=True)
json.dump(rows,open(f'final_{H}.json','w'))
