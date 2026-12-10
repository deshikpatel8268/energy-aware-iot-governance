import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_lib import *
import json
rows=[]
for n,seeds in ((70,range(20)),(150,range(10))):
    for sd in seeds:
        k=4; arcs,e,b,c,u,w=gen2(n,sd,k); m=len(arcs); inc,eq,cap=matrices(n,arcs,k); bb=b.ravel()
        r0,_=lp(np.tile(c,k),eq,bb,cap,u); lam0=duals(r0); UB=float(np.tile(c,k)@w.ravel())
        lam=np.zeros(m); best=-np.inf; theta=2.0; stall=0
        for it in range(1,51):
            if it==50: lam50=lam.copy()
            xs=np.array([route(n,arcs,c+lam,b[s],n-1) for s in range(k)])
            phi=float(sum((c+lam)@x for x in xs)-lam@u); g=xs.sum(0)-u
            if phi>best+1e-9: best=phi; stall=0
            else:
                stall+=1
                if stall>=5: theta/=2; stall=0
            nn=float(g@g)
            if nn<=0: break
            lam=np.maximum(0,lam+theta*(UB-phi)/nn*g)
        for f in (0.05,0.10):
            B=int(np.ceil(f*m)); ix=np.lexsort((np.arange(m),-lam50))[:B]
            rows.append(dict(n=n,seed=sd,frac=f,B=B,pos_poly=int((lam50>1e-9).sum()),pos_exact=int((lam0>1e-9).sum()),zero_exact_among_sel=int((lam0[ix]<=1e-9).sum())))
import pandas as pd; d=pd.DataFrame(rows); d.to_csv('results/polyak_support.csv',index=False)
print(d.groupby(['n','frac']).mean(numeric_only=True))
