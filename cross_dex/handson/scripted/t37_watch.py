"""recorded states drawn close (MuJoCo, no physics): right hand from the palm side and the thumb side, brush with a RED stripe on one side of the handle and a BLUE one on the other, the author (Wuji1) at the
same bristle height of the stroke below. usage: watch.py <hand> <run> <out.jpg> <f1,f2,..>      thumb red, index green, middle blue, ring yellow, little violet"""
import sys,glob,json; sys.path[:0]=['/workspace/codes/cross_dex/cross_dex/handson/scripted','/workspace/codes/handson']
import numpy as np, mujoco
from PIL import Image,ImageDraw
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from cross_dex.handson.skills.paired import natural as N, natural_view as V
from t37_hold import rollout,IH
V.W=V.H=300; Q=lambda q:R.from_quat(np.asarray(q,float)[[1,2,3,0]])
hand,run,out=sys.argv[1:4]; F=[int(x) for x in sys.argv[4].split(',')]; z=rollout(run); l=json.loads(open(glob.glob(run+'/*/results.jsonl')[0]).readlines()[-1]); ep=int(l['episode'][1:]); ts=next((e[0] for e in l['log'] if e[1]=='right' and e[2]=='scrub'),next((e[0] for e in l['log'] if e[2].startswith('lift rise')),0)); F=[min(f,len(z['brush'])-1) for f in F]
import tempfile; T=Path(tempfile.mkdtemp())/'x'; T.mkdir(); np.savez(T/'rollout.npz',q=z['sub_q'][:,-1],brush=z['brush'],bottle=z['bottle'],action=z['action'])
e,a=N.load('t37',hand,T,'right'),N.load_author('t37',ep,'right')
BR=np.array([-.088,0,0])
def h(bo,br): return float((Q(bo[3:7]).inv().apply(np.asarray(br[:3])+Q(br[3:7]).apply(BR)-bo[:3]))[2]),float(np.hypot(*(Q(bo[3:7]).inv().apply(np.asarray(br[:3])+Q(br[3:7]).apply(BR)-bo[:3]))[:2]))
kb=next(iter(a['others'])); ha=np.array([h(a['others'][kb][k],a['obj'][k]) for k in range(len(a['obj']))]); ok=np.where((ha[:,1]<.075)&(np.linalg.norm(np.asarray(a['obj'])[:,:3]-np.asarray(a['obj'])[0,:3],axis=1)>.05))[0]
zo=[h(z['bottle'][k],z['brush'][k])[0] for k in range(len(z['brush']))]
def stripe(r,br):
    s=r.scene
    for y,c in ((.0115,(1,0,0,1)),(-.0115,(0,.2,1,1))):
        A,B=(np.asarray(br[:3])+Q(br[3:7]).apply([x,y,0]) for x in (-.02,.185)); g=s.geoms[s.ngeom]; mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array(c,np.float32)); mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,.0028,A,B); s.ngeom+=1
def shot(hm,r,view,br,dist=.30,look=(.035,0,.075)):
    D,P=hm.im.D,hm.im.PALM; Rp,p0=D.xmat[P].reshape(3,3),D.xpos[P]; d=np.array(view,float); d=Rp@(d/np.linalg.norm(d)); at=p0+Rp@np.array(look); up=Rp[:,2]-d*(Rp[:,2]@d); r.update_scene(D,mujoco.MjvCamera()); stripe(r,br)
    for c in r.scene.camera: c.pos[:],c.forward[:],c.up[:]=at+dist*d,-d,up/np.linalg.norm(up)
    return Image.fromarray(r.render())
VW=dict(palm=(1,-.35,.1),thumb=(.35,1,.1)); W=300; G=Image.new('RGB',(W*len(F),W*4)); rel=lambda i:Q(z['palm_r'][i][3:]).inv()*Q(z['brush'][i][3:]); r0=rel(ts)
for hx in (('wuji1',a),(hand,e)): V.renderer('t37',hx[0],'right')
for c,i in enumerate(F):
    d=(r0.inv()*rel(i)).as_rotvec(degrees=True); j=int(ok[np.abs(ha[ok,0]-np.clip(zo[i],ha[ok,0].min(),ha[ok,0].max())).argmin()])
    for q,(E,k,hh,br) in enumerate(((e,i,hand,z['brush'][i]),(a,j,'wuji1',a['obj'][j]))):
        hm,r=V.renderer('t37',hh,'right'); hm.pose(E,k)
        for v,(n,vw) in enumerate(VW.items()):
            t=(f"{hand} f{i} z {1e3*zo[i]:.0f} mm  touch {z['f_scrub'][i]:.1f} N\nturn about handle {d[0]:+.0f} other {np.hypot(d[1],d[2]):.0f} deg\nT I M R L {np.round(z['ff'][i][1:],0).astype(int).tolist()} N" if q==0 else f"AUTHOR {ep} f{k} z {1e3*ha[k,0]:.0f} mm")+('' if v==0 else '  '+n)
            im=shot(hm,r,vw,br); ImageDraw.Draw(im).multiline_text((4,3),t,fill=(255,255,0) if q==0 else (120,255,255)); G.paste(im,(c*W,(2*q+v)*W))
G.save(out,quality=86); print(run,'scrub from',ts,'frames',F,G.size)
