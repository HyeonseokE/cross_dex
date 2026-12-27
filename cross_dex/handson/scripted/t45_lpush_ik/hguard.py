import numpy as np, sys, json
H=sys.argv[1]
exec(open(__import__('os').path.join(__import__('os').path.dirname(__file__) or '.','final.py')).read().split("\neps=sorted")[0].replace("H=sys.argv[1]; sys.argv=['x','sharpa']","sys.argv=['x','sharpa']"))
eps=sorted({k.split('/')[1] for k in L.files if k.startswith(H+'/')})
res={}
for ep in eps:
    S0=M(L[f'{H}/{ep}/spoon'][0]); pot=L[f'{H}/{ep}/pot'][0]; piv=S0[:3,3]; qL0=L[f'{H}/{ep}/q'][0,1,:7].astype(float)
    qR0=L[f'{H}/{ep}/q'][0,0,:7].astype(float); TR=Ra_.fk(qR0); TR[:3,3]+=[0,-0.15,0.10]; qRr,_,_=Ra_.ik(TR,qR0); RC=cKDTree(Ra_.cloud(qRr))
    a=np.radians(PSI_F); hz=-np.array([np.cos(a),np.sin(a),0]); hdir=-hz; lat=np.array([-hz[1],hz[0],0]); end0=piv+0.10*hdir; sl=max(0,(end0[0]-END_X)/(-hdir[0]))
    row={}
    for zl in (-0.03,0.03,0.08):
        q=qL0.copy(); n=0
        for k in range(9):
            c=piv+zl*hdir+0.03*lat+hdir*sl*k/8+[0,0,0.005]
            dw=np.array([0,0,-1.0])*np.cos(np.radians(20))-lat*np.sin(np.radians(20)); dw/=np.linalg.norm(dw)
            q,e,d,mg=solve(c,dw,q); P=La.cloud(q)
            ok=e<0.01 and d<30 and mg>0.05 and pot_clear(P,pot)>0.01 and RC.query(P)[0].min()>0.02
            if not ok: break
            n+=1
        row[zl]=n/9
    res[ep]=row; print(H,ep,row,flush=True)
