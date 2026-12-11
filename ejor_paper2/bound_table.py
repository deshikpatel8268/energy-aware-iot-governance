"""Boundary-condition diagnostics from the exact criticality maps: n_eff, criticality mass C_k of the links chosen by each rule, and the rescue bound of Proposition 6
(share of scenarios that are collapse scenarios whose own criticality mass on the chosen set is at least (kappa*-1)/(c-1), c=2) -- computed on the same 200 holdout scenarios,
with maps from the same planning half, as the decision experiment (decision2.py)."""
import numpy as np, pandas as pd
rows=[]
for nm,f in [('A-70','A70_s0'),('A-150','A150_s0'),('B-70','B70_s0'),('B-150','B150_s0'),('A-70b','A70_s2'),('A-150b','A150_s1'),('A-300','A300_s0'),('B-300','B300_s0')]:
    z=np.load(f'truth/{f}_p0_P2000.npz'); k=z['kappa']; pi=z['pi']; lam=np.nan_to_num(z['lam']); v=k<=1+1e-9; P=len(k)
    pi=pi/np.maximum(pi.sum(1,keepdims=True),1e-12); m=pi.shape[1]
    rng0=np.random.default_rng(2024); perm=rng0.permutation(P); plan=np.sort(perm[:P//2]); hold=np.sort(perm[P//2:]); ev=rng0.choice(hold,200,replace=False)
    pb=pi[plan].mean(0); lb=lam[plan][v[plan]].mean(0)
    out=dict(net=nm,arcs=m,neff=1/np.sum(pi.mean(0)**2),collapse=100*np.mean(k[ev]>1+1e-9))
    for q in (0.03,0.06):
        kk=max(1,int(round(q*m)))
        for tag,mp in (('pi',pb),('lam',lb)):
            J=np.argsort(-mp,kind='stable')[:kk]; out[f'C{tag}{int(q*100)}']=pb[J].sum()
            out[f'ub_{tag}{int(q*100)}']=100*np.mean((k[ev]>1+1e-9)&(pi[ev][:,J].sum(1)>=(k[ev]-1)))
    rows.append(out)
d=pd.DataFrame(rows).rename(columns=lambda c:c.replace('Cpi','Cpi').replace('Clam','Clam')); pd.set_option('display.width',250); print(d.round(3).to_string()); d.to_pickle('results/bound_table.pkl')
