"""Count how often exact-gain greedy takes its dual fallback (no capacity-binding arc gives an immediate gain)."""
import json, numpy as np, pandas as pd
from exp2 import *
from datasets_lib import load_instance
out=[]
for s in range(20):
    (arcs,e,b,c,u,w),costs,meta = load_instance(f'base_n70_s{s:02d}'); n=70; k=4; m=len(arcs); inc,eq,cap=matrices(n,arcs,k); bb=b.ravel()
    Bm=int(np.ceil(0.10*m)); uu=u.copy(); chosen=np.zeros(m,bool); fb=0; steps=0
    for step in range(Bm):
        r,_=lp(np.tile(c,k),eq,bb,cap,uu); lam=duals(r); util=r.x.reshape(k,m).sum(0)/uu
        cand=[a for a in np.flatnonzero((util>=1-1e-7)&~chosen)]; best=None; bo=r.fun-1e-9
        for a in cand:
            uu[a]+=5.0; r2,_=lp(np.tile(c,k),eq,bb,cap,uu); uu[a]-=5.0
            if r2.success and r2.fun<bo-1e-9: best,bo=a,r2.fun
        if best is None:
            fb+=1; best=[a for a in np.argsort(-lam,kind='stable') if not chosen[a]][0]
        chosen[best]=True; uu[best]+=5.0; steps+=1
    rr,_=lp(np.tile(c,k),eq,bb,cap,uu); out.append(dict(seed=s,steps=steps,fallback_steps=fb,final_obj=rr.fun))
    print(out[-1],flush=True); pd.DataFrame(out).to_csv('results/greedy_fallback_n70.csv',index=False)
