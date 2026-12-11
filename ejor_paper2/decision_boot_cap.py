"""Capacity-matched variant of decision_boot.py: the cost-dual and utilisation rules add arcs (in rank order) until the capacity they add (delta*sum u0) first reaches the capacity added by the criticality rule's set of U arcs."""
import sys, numpy as np, pandas as pd, ssa
from decision2 import subcase
def run(spec,Ufracs=(0.03,0.06),delta=1.0,n_eval=200):
    c=ssa.Case(*spec); I=c.I; P=c.P; rng0=np.random.default_rng(2024); perm=rng0.permutation(P); plan=np.sort(perm[:P//2]); hold=np.sort(perm[P//2:])
    cp=subcase(c,plan); ev=rng0.choice(hold,n_eval,replace=False); base=c.kappa[ev]; u0=np.asarray(I.u0,float); rows=[]
    def kap_after(arcs):
        mult=np.ones(I.m); mult[list(arcs)]=1+delta; k=np.zeros(len(ev))
        for q,p in enumerate(ev):
            b,Ec,u=I.scen(c.g[p],c.d[p],c.phi[p]); k[q]=I.phase1(b,u*mult)[0]
        return k
    for uf in Ufracs:
        U=max(1,int(round(uf*I.m))); Jc=np.argsort(-cp.truth['pi'],kind='stable')[:U]; budget=u0[Jc].sum()
        for rule,score in (('oracle_pi',cp.truth['pi']),('oracle_lam',cp.truth['lam']),('nominal_util',cp.util.mean(0))):
            order=np.argsort(-np.nan_to_num(score),kind='stable')
            if rule=='oracle_pi': arcs=list(Jc)
            else:
                cs=np.cumsum(u0[order]); n=int(np.searchsorted(cs,budget-1e-12)+1); arcs=list(order[:n])
            rows.append(dict(case=c.name,U=U,rule=rule,narcs=len(arcs),capshare=100*delta*u0[arcs].sum()/u0.sum(),kap=kap_after(arcs)))
        print(c.name,U,'done',flush=True)
    pd.to_pickle(dict(df=pd.DataFrame(rows),base=base,ev=ev),f'results/decbootcap_{c.name}.pkl')
if __name__=='__main__':
    run((sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])))
