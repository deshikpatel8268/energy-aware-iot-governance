import numpy as np, ssa
from scipy.optimize import linprog
from scipy import sparse
from scipy.stats import spearmanr
import engine
def phase1_m(I,b,u,method):
    c=np.r_[np.zeros(I.nvars),1.0]; Aub=sparse.hstack([I.cap,sparse.csr_matrix(-u.reshape(-1,1))],format='csr'); Aeq=sparse.hstack([I.Aeq,sparse.csr_matrix((I.Aeq.shape[0],1))],format='csr')
    r=linprog(c,A_ub=Aub,b_ub=np.zeros(I.m),A_eq=Aeq,b_eq=b.ravel(),bounds=(0,None),method=method)
    return r.x[-1],np.maximum(-r.ineqlin.marginals,0)*u
for spec in [('A',70,0,0),('A',150,0,0),('B',70,0,0)]:
    c=ssa.Case(*spec); I=c.I; rng=np.random.default_rng(5); idx=rng.choice(c.P,25,replace=False)
    P1=[];P2=[];P3=[];kd=[]
    for p in idx:
        b,Ec,u=I.scen(c.g[p],c.d[p],c.phi[p]); k1,p1=phase1_m(I,b,u,'highs-ds'); k2,p2=phase1_m(I,b,u,'highs-ipm')
        u3=u*(1+1e-7*rng.standard_normal(I.m)); k3,p3=phase1_m(I,b,u3,'highs-ds')
        P1.append(p1);P2.append(p2);P3.append(p3); kd.append(abs(k1-k2))
    P1,P2,P3=map(np.array,(P1,P2,P3))
    top=lambda x:set(np.argsort(-x)[:10])
    ov=lambda A,B_: np.mean([len(top(a)&top(b))/10 for a,b in zip(A,B_)])
    print(c.name,'kappa diff',max(kd),'| per-scenario top10 overlap ds-ipm',round(ov(P1,P2),2),'ds-perturbed',round(ov(P1,P3),2),
      '| per-scenario L1/2 distance ds-ipm',round(np.mean(np.abs(P1-P2).sum(1)/2),3),'ds-pert',round(np.mean(np.abs(P1-P3).sum(1)/2),3),
      '| mean-map spearman ds-ipm',round(spearmanr(P1.mean(0),P2.mean(0))[0],3),'ds-pert',round(spearmanr(P1.mean(0),P3.mean(0))[0],3),'| mean-map top10 overlap ds-ipm',len(top(P1.mean(0))&top(P2.mean(0)))/10,'ds-pert',len(top(P1.mean(0))&top(P3.mean(0)))/10,flush=True)
