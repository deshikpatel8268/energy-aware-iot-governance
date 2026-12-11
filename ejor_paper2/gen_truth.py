import sys, numpy as np, time, os
from engine import Instance
def run(kind,n,seed,pop,P=2000):
    out=f'truth/{kind}{n}_s{seed}_p{pop}_P{P}.npz'
    if os.path.exists(out): return out
    I=Instance(n,kind,seed); I.provision(); rng=np.random.default_rng(100000*(kind=='A')+1000*n+10*seed+pop)
    g,d,phi=I.draw(rng,P)
    kap=np.zeros(P); Z=np.full(P,np.nan); lam=np.full((P,I.m),np.nan,np.float32); pi=np.zeros((P,I.m),np.float32); t1=np.zeros(P); t2=np.zeros(P)
    for p in range(P):
        k,pp,z,l,a,b=I.evaluate(g[p],d[p],phi[p]); kap[p]=k; pi[p]=pp; t1[p]=a; t2[p]=b
        if l is not None: Z[p]=z; lam[p]=l
    np.savez_compressed(out,g=g,d=d,phi=phi,kappa=kap,Z=Z,lam=lam,pi=pi,t1=t1,t2=t2,kappa_min=I.kappa_min)
    return out
if __name__=='__main__':
    kind=sys.argv[1]; n,seed,pop,P=map(int,sys.argv[2:6]); t=time.time(); print(run(kind,n,seed,pop,P),round(time.time()-t,1),'s',flush=True)
