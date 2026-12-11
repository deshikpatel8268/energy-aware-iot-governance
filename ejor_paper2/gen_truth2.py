"""resumable truth generation in chunks (for the large family C)"""
import sys, numpy as np, time, os, glob
from engine import Instance
def run(kind,n,seed,pop,P,chunk=25,part=0,nparts=1):
    td='familyC/truth' if kind=='C' else 'truth'
    out=f'{td}/{kind}{n}_s{seed}_p{pop}_P{P}.npz'
    if os.path.exists(out): return out
    I=Instance(n,kind,seed); I.provision(); rng=np.random.default_rng(100000*(kind=='A')+1000*n+10*seed+pop)
    g,d,phi=I.draw(rng,P); os.makedirs(f'{td}/parts',exist_ok=True)
    for ci,s0 in enumerate(range(0,P,chunk)):
        if ci%nparts!=part: continue
        fn=f'{td}/parts/{kind}{n}_s{seed}_p{pop}_P{P}_{s0:05d}.npz'
        if os.path.exists(fn): continue
        idx=range(s0,min(P,s0+chunk)); kap=[];Z=[];lam=[];pi=[];t1=[];t2=[]
        for p in idx:
            k,pp,z,l,a,b=I.evaluate(g[p],d[p],phi[p]); kap.append(k); pi.append(pp if pp is not None else np.full(I.m,np.nan)); t1.append(a); t2.append(b); Z.append(z if l is not None else np.nan); lam.append(l if l is not None else np.full(I.m,np.nan))
        np.savez(fn,kap=kap,Z=Z,lam=np.array(lam,np.float32),pi=np.array(pi,np.float32),t1=t1,t2=t2); print('chunk',s0,flush=True)
    return None
def merge(kind,n,seed,pop,P):
    I=Instance(n,kind,seed); I.provision(); rng=np.random.default_rng(100000*(kind=='A')+1000*n+10*seed+pop); g,d,phi=I.draw(rng,P)
    td='familyC/truth' if kind=='C' else 'truth'
    fs=sorted(glob.glob(f'{td}/parts/{kind}{n}_s{seed}_p{pop}_P{P}_*.npz')); Z=[np.load(f) for f in fs]
    if sum(len(z['kap']) for z in Z)<P: return False
    cat=lambda k: np.concatenate([z[k] for z in Z])
    np.savez_compressed(f'{td}/{kind}{n}_s{seed}_p{pop}_P{P}.npz',g=g,d=d,phi=phi,kappa=cat('kap'),Z=cat('Z'),lam=cat('lam'),pi=cat('pi'),t1=cat('t1'),t2=cat('t2'),kappa_min=I.kappa_min); return True
if __name__=='__main__':
    kind=sys.argv[1]; n,seed,pop,P,part,nparts=map(int,sys.argv[2:8]); run(kind,n,seed,pop,P,part=part,nparts=nparts)
    if merge(kind,n,seed,pop,P): print('merged')
