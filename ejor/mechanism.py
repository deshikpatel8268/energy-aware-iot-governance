"""Decompose the gap between the first-order (dual) prediction and realised benefit of a static dual-ranked portfolio:
 range effect       = delta*sum(lambda) - sum_single f({a})     (each upgrade alone exceeds the linear range of z*)
 interaction effect = sum_single f({a}) - f(R)                  (upgrades substitute for one another)"""
import sys
from exp_lib import *
rows=[]
for n,seeds in ((70,range(20)),(150,range(10))):
    for s in seeds:
        arcs,e,b,c,u,w=gen2(n,s); m=len(arcs); k=4; inc,eq,cap=matrices(n,arcs,k); bb=b.ravel(); delta=5.0
        r0,_=lp(np.tile(c,k),eq,bb,cap,u); z0=r0.fun; lam=duals(r0)
        for frac in (0.05,0.10):
            B=int(np.ceil(frac*m)); R=np.argsort(-lam,kind='stable')[:B]
            single=np.array([z0-evaluate(c,eq,bb,cap,u,k,np.array([a]),delta) for a in R])
            joint=z0-evaluate(c,eq,bb,cap,u,k,R,delta)
            pred=delta*lam[R].sum()
            rows.append(dict(n=n,seed=s,frac=frac,B=B,z0=z0,predicted=pred,sum_single=single.sum(),joint=joint,
                             n_zero_single=int((single<1e-6).sum()),
                             lin_ratio_median=float(np.median(single/np.maximum(delta*lam[R],1e-12)))))
    print(n,'done',flush=True)
save('results/mechanism.csv',rows)
