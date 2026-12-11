"""Per-scenario version of the oracle-map upgrade comparison (same planning/holdout split, evaluation scenarios, upgrade sets and random seeds as decision2.py).
Stores the post-upgrade kappa* of every evaluation scenario so that paired bootstrap intervals, rescued/lost counts and added capacity can be reported."""
import sys, numpy as np, pandas as pd, ssa
from decision2 import subcase
def run(spec,R=6,Ufracs=(0.03,0.06),delta=1.0,n_eval=200,seed=0):
    c=ssa.Case(*spec); I=c.I; P=c.P; rng0=np.random.default_rng(2024); perm=rng0.permutation(P); plan=np.sort(perm[:P//2]); hold=np.sort(perm[P//2:])
    cp=subcase(c,plan); ev=rng0.choice(hold,n_eval,replace=False); base=c.kappa[ev]; cache={}
    u0=np.asarray(I.u0,float)
    def kap_after(arcs):
        key=tuple(sorted(int(a) for a in arcs))
        if key not in cache:
            mult=np.ones(I.m); mult[list(key)]=1+delta; k=np.zeros(len(ev))
            for q,p in enumerate(ev):
                b,Ec,u=I.scen(c.g[p],c.d[p],c.phi[p]); k[q]=I.phase1(b,u*mult)[0]
            cache[key]=k
        return cache[key]
    rows=[]
    for uf in Ufracs:
        U=max(1,int(round(uf*I.m))); top=lambda x:np.argsort(-x,kind='stable')[:U]
        def add(rule,rep,arcs):
            k=kap_after(arcs); rows.append(dict(case=c.name,U=U,rule=rule,rep=rep,kap=k,capshare=100*delta*u0[list(arcs)].sum()/u0.sum()))
        add('oracle_pi',-1,top(cp.truth['pi'])); add('oracle_lam',-1,top(cp.truth['lam'])); add('nominal_util',-1,top(cp.util.mean(0)))
        for rep in range(R):
            r=np.random.default_rng([seed,rep,U]); add('random',rep,r.choice(I.m,U,replace=False))
        print(c.name,U,'done',flush=True)
    df=pd.DataFrame(rows); df.attrs['base']=base
    pd.to_pickle(dict(df=df,base=base,ev=ev),f'results/decboot_{c.name}.pkl')
if __name__=='__main__':
    run((sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])))
