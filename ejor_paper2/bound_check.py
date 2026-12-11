"""Numerical check of Proposition 2 (upgrade bound): kappa*(u with arcs J scaled by c) >= kappa*(u)/(1+(c-1)*pi(J))."""
import sys,numpy as np
from engine import Instance
kind,n,sd=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); NS=int(sys.argv[4])
z=np.load(f'truth/{kind}{n}_s{sd}_p0_P2000.npz')
I=Instance(n,kind,sd); I.provision()
rng=np.random.default_rng(1); worst=1e9; rows=[]; viol=0; cnt=0; tight=[]
for p in rng.choice(2000,NS,replace=False):
    b,Ec,u=I.scen(z['g'][p],z['d'][p],z['phi'][p]); k,pi=I.phase1(b,u)
    pi=pi/pi.sum() if pi.sum()>0 else pi
    m=len(u); kk=max(3,int(.06*m))
    for c in (1.5,2.0):
        for J in (np.argsort(-pi)[:kk], rng.choice(m,kk,replace=False), np.argsort(-pi)[:2]):
            u2=u.copy(); u2[J]*=c; k2,_=I.phase1(b,u2)
            lb=k/(1+(c-1)*pi[J].sum()); cnt+=1
            if k2<lb-1e-7*max(1,k): viol+=1
            rows.append((k2/lb)); tight.append(abs(k2/lb-1)<1e-6)
print(kind,n,sd,'checks',cnt,'violations',viol,'min ratio k2/lb',min(rows),'median',np.median(rows),'max',max(rows),'share tight',np.mean(tight))
