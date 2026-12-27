"""does the brush stay in the hand until it is let go, and on the counter afterwards: largest change of the brush in the palm within 5 steps from the start of rubbing to the start of opening
(author: frame of release; ours: 16 steps before the brush lies (easing), or 20 before 'away' if it was not laid down) as turn (deg) and way (mm) of the grip point, and height of its last place above the counter level it was picked up from.
A demo that never laid the brush down and had no finger force left before the hand opened lost it: way = 999. usage (py.sh): fling.py author | fling.py ours <runs>"""
import sys; sys.path[:0]=['/workspace/codes/cross_dex/cross_dex/handson/scripted','/workspace/codes/handson']
from t37_hold import *
import glob,json
def m(pr,br,a,b):
    A=[(Q(p[3:7]).inv().apply(w[:3]+Q(w[3:7]).apply([.045,0,0])-p[:3]),Q(p[3:7]).inv()*Q(w[3:7])) for p,w in zip(pr[a:b+1],br[a:b+1])]; o=(0,0,None)
    x=[(float(np.degrees((A[t-5][1].inv()*A[t][1]).magnitude())),1e3*float(np.linalg.norm(A[t][0]-A[t-5][0])),a+t) for t in range(5,len(A))]
    if not x: return dict(turn=0,way=0,at=None)
    return dict(turn=round(max(v[0] for v in x),1),way=round(max(v[1] for v in x),1),at=max(x)[2],atw=max(x,key=lambda v:v[1])[2])
if sys.argv[1]=='author':
    for e in range(5900,6000):
        h=TP.load(e); s=TP.stages(h); pr,br=np.asarray(h['palm'],float),np.asarray(h['obj'],float); print(json.dumps(dict(ep=e,s0=int(s['s0']),rel=int(s['release']),drop=round(1e3*float(br[-1,2]-br[0,2])),**m(pr,br,int(s['s0']),int(s['release'])))))
else:
    for r in sys.argv[2:]:
        try:
            z=rollout(glob.glob(r)[0]); g=json.loads(open(glob.glob(r+'/*/results.jsonl')[0]).readlines()[-1])['log']; ts=next(e[0] for e in g if e[1]=='right' and e[2]=='scrub'); ta=next(e[0] for e in g if e[1]=='right' and e[2]=='away'); ly=[e for e in g if e[1]=='right' and e[2].startswith('lay yaw')]; tr=ly[-1][0]-16 if ly and 'held=True' in ly[-1][2] else ta-20; br=z['brush'].astype(float); f_=z['ff'][:,1:].max(1); r0=next(e[0] for e in g if e[1]=='right' and e[2]=='release'); lo=next((t for t in range(r0,len(br)) if f_[t]<.3),len(br)-1); lost=not ly and lo<ta-20; print(json.dumps(dict(let_go=lo,lost=lost,run=r,s0=ts,rel=tr,drop=round(1e3*float(br[-1,2]-br[0,2])),**(lambda d: dict(d,way=999.0) if lost else d)(m(z['palm_r'].astype(float),br,ts,min(tr,len(br)-1))))))
        except Exception as x: print('no',r,repr(x)[:80])
