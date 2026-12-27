import numpy as np, sys, json
H=sys.argv[1]; sys.argv=['x','sharpa']
exec(open(__import__('os').path.join(__import__('os').path.dirname(__file__) or '.','lpush_ik.py')).read().split("def run(hand):")[0])
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
def pot_clear(P,pot):
    T=M(pot); rel=P-pot[:3]; r=np.linalg.norm(rel[:,:2],axis=1); top=pot[2]+0.105
    d=np.where(P[:,2]<=top, r-0.072, np.hypot(np.maximum(r-0.072,0),P[:,2]-top))
    ax=T[:3,0]; ax=ax-ax[2]*np.array([0,0,1.0]); ax/=max(np.linalg.norm(ax),1e-6)
    for sgn in (1,-1):
        h=pot[:3]+sgn*0.09*ax; h[2]=pot[2]+0.09; d=np.minimum(d,np.linalg.norm(P-h,axis=1)-0.022)
    return float(d.min())
La=Arm(H,'left'); Ra_=Arm(H,'right'); tipP=La.tip_in_palm()
def tip_ik(c,q0,dirw,w=0.05):
    def res(q):
        T=La.fk(q); r=La.d.site_xpos[La.tip]-c; f=T[:3,:3]@tipP; f/=np.linalg.norm(f); return np.r_[r,w*(f-dirw)]
    rr=least_squares(res,np.clip(q0,La.lo+1e-4,La.hi-1e-4),bounds=(La.lo,La.hi)); T=La.fk(rr.x)
    f=T[:3,:3]@tipP; f/=np.linalg.norm(f)
    return rr.x,np.linalg.norm(La.d.site_xpos[La.tip]-c),np.degrees(np.arccos(np.clip(f@dirw,-1,1)))
eps=sorted({k.split('/')[1] for k in L.files if k.startswith(H+'/')})
rows=[]
for ep in eps:
    S0=M(L[f'{H}/{ep}/spoon'][0]); pot=L[f'{H}/{ep}/pot'][0]; piv=S0[:3,3]; psi0=np.degrees(np.arctan2(S0[1,2],S0[0,2]))
    qL0=L[f'{H}/{ep}/q'][0,1,:7].astype(float); qR0=L[f'{H}/{ep}/q'][0,0,:7].astype(float)
    RC=cKDTree(Ra_.cloud(qR0))
    wps=[]
    for k in range(9):
        a=np.radians(psi0+(PSI_F-psi0)*k/8); hz=-np.array([np.cos(a),np.sin(a),0]); vel=np.sign(PSI_F-psi0)*np.array([-hz[1],hz[0],0])
        wps.append((piv+0.10*hz-0.035*vel+[0,0,0.005],vel))
    a=np.radians(PSI_F); hz=-np.array([np.cos(a),np.sin(a),0]); hdir=-hz; end0=piv+0.10*hdir; sl=max(0,(end0[0]-END_X)/(-hdir[0]))
    for k in range(9): wps.append((piv+0.145*hz+hdir*sl*k/8+[0,0,0.005],hdir))
    best=None
    for alpha in (0,25,45):
        q=qL0.copy(); pe=de=0; marg=9; clp=clr=tbl=9
        # approach from above the first contact
        c0,v0=wps[0]; q,_,_=tip_ik(c0+[0,0,0.08],q,np.array([0,0,-1.0]))
        for c,push in wps:
            dw=np.cos(np.radians(alpha))*np.array([0,0,-1.0])+np.sin(np.radians(alpha))*push; dw/=np.linalg.norm(dw)
            q,e,d=tip_ik(c,q,dw); pe=max(pe,e); de=max(de,d); marg=min(marg,float(np.min(np.minimum(q-La.lo,La.hi-q))))
            P=La.cloud(q); clp=min(clp,pot_clear(P,pot)); clr=min(clr,float(RC.query(P)[0].min()))
            Hc=La.cloud(q,hand_only=True); tbl=min(tbl,float(Hc[:,2].min()))
        ok=bool(pe<0.01 and de<15 and marg>0.05 and clp>0.01 and clr>0.02 and tbl>0.875)
        r=dict(ep=ep,alpha=alpha,ok=ok,pos_err_cm=round(pe*100,2),dir_err_deg=round(de,1),margin_rad=round(marg,3),pot_clear_cm=round(clp*100,1),rarm_clear_cm=round(clr*100,1),hand_min_z=round(tbl,3),slide_m=round(sl,3),psi0=round(psi0))
        key=(ok, min(clp,0.05)+min(clr,0.05)+0.02*marg)
        if best is None or key>best[0]: best=(key,r)
    r=best[1]
    rot_len=sum(np.linalg.norm(wps[i+1][0]-wps[i][0]) for i in range(8))
    grasp=pot[:3]+np.array([-0.12,0.15,0.14]); pl0=L[f'{H}/{ep}/palm_l'][0][:3]
    tip0=wps[0][0]; tipe=wps[-1][0]
    r['steps_est']=int(np.linalg.norm(tip0+[0,0,0.08]-pl0)/FREE+0.08/FREE+rot_len/PUSH+sl/PUSH+0.08/FREE+np.linalg.norm(grasp-(tipe+[0,0,0.08]))/FREE+20)
    rows.append(r); print(json.dumps(r),flush=True)
json.dump(rows,open(f'lpush2_{H}.json','w'))
