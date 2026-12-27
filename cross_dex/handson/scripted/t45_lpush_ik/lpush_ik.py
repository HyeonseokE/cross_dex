"""Left-hand pre-push reachability (IK + collision only). World frame = arm xml frame (verified: base offset 0)."""
import numpy as np, mujoco, json, sys
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from scipy.spatial import cKDTree
X=str(__import__('pathlib').Path(__file__).resolve().parents[5] / 'handson' / 'handson' / 'handson' / 'sim' / 'envs' / 'xmls')
L=np.load(__import__('os').environ.get('T45_LPUSH_NPZ','t45_lpush.npz'))
def M(q): m=np.eye(4); m[:3,:3]=R.from_quat(np.asarray(q)[[4,5,6,3]]).as_matrix(); m[:3,3]=q[:3]; return m
PSI_F=float(sys.argv[2]) if len(sys.argv)>2 else -150.0   # target handle yaw (successful right pushes: -137..177)
END_X=-0.64                                                # handle end x after the slide (success: -0.60..-0.67)
POT_R, POT_ZTOP = 0.14, 1.05
FREE, PUSH = 0.01, 0.003                                    # m/step free move, push

class Arm:
    def __init__(s, hand, side):
        s.m=mujoco.MjModel.from_xml_path(f'{X}/rokae_{hand}_{side}.xml'); s.d=mujoco.MjData(s.m)
        s.adr=[s.m.joint(f'joint{i}_{side}').qposadr[0] for i in range(1,8)]
        s.lo=np.array([s.m.joint(f'joint{i}_{side}').range[0] for i in range(1,8)]); s.hi=np.array([s.m.joint(f'joint{i}_{side}').range[1] for i in range(1,8)])
        s.pb=s.m.body(f'{side}_palm_link').id; s.tip=s.m.site(f'{side}_finger2_tip').id
        s.side=side
        # mesh vertex clouds per geom (arm links + hand), subsampled
        s.g=[]; 
        for gi in range(s.m.ngeom):
            if s.m.geom_type[gi]==mujoco.mjtGeom.mjGEOM_MESH and s.m.geom_contype[gi]+s.m.geom_conaffinity[gi]>0:
                mid=s.m.geom_dataid[gi]; a=s.m.mesh_vertadr[mid]; n=s.m.mesh_vertnum[mid]
                v=s.m.mesh_vert[a:a+n]; s.g.append((gi, v[::max(1,n//150)].copy()))
        s.hand_bodies=set(b for b in range(s.m.nbody) if 'finger' in s.m.body(b).name or 'palm' in s.m.body(b).name or 'wrist' in s.m.body(b).name or 'hand' in s.m.body(b).name)
    def fk(s,q):
        s.d.qpos[:]=0; s.d.qpos[s.adr]=q; mujoco.mj_kinematics(s.m,s.d)
        T=np.eye(4); T[:3,:3]=s.d.xmat[s.pb].reshape(3,3); T[:3,3]=s.d.xpos[s.pb]; return T
    def tip_in_palm(s):
        T=s.fk(np.zeros(7)); return (np.linalg.inv(T)@np.r_[s.d.site_xpos[s.tip],1])[:3]
    def cloud(s,q,hand_only=None):
        s.fk(q); P=[]
        for gi,v in s.g:
            b=s.m.geom_bodyid[gi]
            if hand_only is True and b not in s.hand_bodies: continue
            if hand_only is False and b in s.hand_bodies: continue
            P.append(v@s.d.geom_xmat[gi].reshape(3,3).T+s.d.geom_xpos[gi])
        return np.vstack(P)
    def ik(s,Tt,q0,rw=0.3):
        def res(q):
            T=s.fk(q); return np.r_[T[:3,3]-Tt[:3,3], rw*R.from_matrix(Tt[:3,:3].T@T[:3,:3]).as_rotvec()]
        r=least_squares(res,np.clip(q0,s.lo+1e-4,s.hi-1e-4),bounds=(s.lo,s.hi))
        T=s.fk(r.x); pe=np.linalg.norm(T[:3,3]-Tt[:3,3]); re=np.degrees(np.linalg.norm(R.from_matrix(Tt[:3,:3].T@T[:3,:3]).as_rotvec()))
        return r.x,pe,re

def palm_rot(fdir_p, push, alpha, phi):
    """palm rotation whose palm->tip direction points down, tilted alpha toward `push`, rolled phi about that axis"""
    push=push/np.linalg.norm(push); down=np.array([0,0,-1.0])
    f=np.cos(np.radians(alpha))*down+np.sin(np.radians(alpha))*push; f/=np.linalg.norm(f)
    # align palm-frame fdir_p to world f, then roll about f
    Ra,_=R.align_vectors([f],[fdir_p/np.linalg.norm(fdir_p)])
    return (R.from_rotvec(np.radians(phi)*f)*Ra).as_matrix()

def pot_clear(P,pot):
    rel=P-pot[:3]; r=np.linalg.norm(rel[:,:2],axis=1)
    inside_z=(P[:,2]<=POT_ZTOP)
    dside=np.where(inside_z, r-POT_R, np.hypot(np.maximum(r-POT_R,0), P[:,2]-POT_ZTOP))
    return float(dside.min())

def run(hand):
    La=Arm(hand,'left'); Ra_=Arm(hand,'right'); tipP=La.tip_in_palm()
    eps=sorted({k.split('/')[1] for k in L.files if k.startswith(hand+'/')})
    rows=[]
    for ep in eps:
        s0=L[f'{hand}/{ep}/spoon'][0]; pot=L[f'{hand}/{ep}/pot'][0]; S0=M(s0)
        qL0=L[f'{hand}/{ep}/q'][0,1,:7].astype(float); qR0=L[f'{hand}/{ep}/q'][0,0,:7].astype(float)
        Rcloud=cKDTree(Ra_.cloud(qR0))
        # vertical local axis of the spoon
        up=int(np.argmax(np.abs(S0[2,:3]))); 
        psi0=np.degrees(np.arctan2(S0[1,2],S0[0,2]))
        piv=(S0@[0,0,0.0,1])[:3]
        wps=[]   # (contact point, push dir, label)
        nr=8
        for k in range(nr+1):
            psi=psi0+(PSI_F-psi0)*k/nr; a=np.radians(psi)
            hz=-np.array([np.cos(a),np.sin(a),0.0])            # head direction (opposite handle)
            head=piv+0.10*hz
            dpsi=np.sign(PSI_F-psi0)
            vel=dpsi*np.array([-hz[1],hz[0],0.0])              # head velocity direction for the rotation
            c=head-0.035*vel; c[2]=0.895; wps.append((c,vel,'rot'))
        a=np.radians(PSI_F); hz=-np.array([np.cos(a),np.sin(a),0.0]); hdir=-hz
        end0=piv+0.10*hdir; sl=max(0.0,(end0[0]-END_X)/max(1e-3,-hdir[0]))
        ns=8
        for k in range(ns+1):
            off=hdir*sl*k/ns; tipc=piv+0.135*hz+off; c=tipc-0.01*hdir; c[2]=0.895; wps.append((c,hdir,'slide'))
        best=None
        for alpha in (15,35,55):
            for phi in range(0,360,30):
                q=qL0.copy(); pe_max=re_max=0; marg=9; clp=9; clr=9; tbl=9; qs=[]
                ok=True
                for c,push,lab in wps:
                    Rp=palm_rot(tipP,push,alpha,phi); Tt=np.eye(4); Tt[:3,:3]=Rp; Tt[:3,3]=c-Rp@tipP
                    q,pe,re=La.ik(Tt,q); qs.append(q)
                    pe_max=max(pe_max,pe); re_max=max(re_max,re); marg=min(marg,float(np.min(np.minimum(q-La.lo,La.hi-q))))
                    if pe>0.03: ok=False; break
                if not ok: 
                    if best is None or (not best['ok'] and pe_max<best['pe']): best=dict(ok=False,pe=pe_max,re=re_max,alpha=alpha,phi=phi)
                    continue
                for q in qs:
                    P=La.cloud(q); clp=min(clp,pot_clear(P,pot)); clr=min(clr,float(Rcloud.query(P)[0].min()))
                    H=La.cloud(q,hand_only=True); tbl=min(tbl,float(H[:,2].min()))
                score=(pe_max<0.01 and re_max<10)*1.0 + 0.2*min(clp,0.05)+0.2*min(clr,0.05)+0.05*marg
                cand=dict(ok=True,pe=pe_max,re=re_max,marg=marg,clp=clp,clr=clr,tbl=tbl,alpha=alpha,phi=phi,score=score,q_end=qs[-1].tolist(),wp0=wps[0][0].tolist(),wpe=wps[-1][0].tolist(),slide=sl)
                if best is None or not best.get('ok') or score>best['score']: best=cand
        # steps: home palm -> first contact (free), push path, retreat 0.05 up, -> pot handle grasp pose (free), + grasp 20
        pl0=L[f'{hand}/{ep}/palm_l'][0][:3]
        if best['ok']:
            P0=np.array(best['wp0']); Pe=np.array(best['wpe'])
            rot_len=sum(np.linalg.norm(wps[i+1][0]-wps[i][0]) for i in range(nr)); 
            grasp=pot[:3]+np.array([-0.12,0.15,0.14])
            steps=np.linalg.norm(P0-pl0)/FREE + rot_len/PUSH + best['slide']/PUSH + 0.05/FREE + np.linalg.norm(grasp-(Pe+[0,0,0.05]))/FREE + 20
            best['steps']=int(steps); best['rot_len']=rot_len
        best['ep']=ep; best['psi0']=psi0; rows.append(best)
        print(hand,ep,json.dumps({k:(round(v,3) if isinstance(v,float) else v) for k,v in best.items() if k not in ('q_end','wp0','wpe')}),flush=True)
    json.dump(rows,open(f'lpush_{hand}_{int(PSI_F)}.json','w'))
run(sys.argv[1])
