"""Decision experiment v2: maps are estimated on a PLANNING half of the population; upgrades are evaluated by exact re-solves on scenarios of the disjoint HOLDOUT half."""
import sys, os, copy, numpy as np, pandas as pd, ssa
NOMAPS=os.environ.get('NOMAPS','0')=='1'   # oracle-map rules only (no estimated maps): used for the extra networks of the boundary-condition analysis
PAT=['g','d','phi','kappa','Z','lam','pi','t1','t2','v','tl','Ec','carc','uarc','load','util','sp','nomcost','X_base','X_nom','X','dest_cut']
def subcase(c,idx):
    s=copy.copy(c)
    for a in PAT: setattr(s,a,getattr(c,a)[idx])
    s.P=len(idx); s.truth=s.compute_truth(); s.name=c.name+'_plan'; return s
def run(spec,R,Ufracs=(0.03,0.06),delta=1.0,B=90,n_eval=200,sm='auto',seed=0):
    c=ssa.Case(*spec); I=c.I; P=c.P; rng0=np.random.default_rng(2024); perm=rng0.permutation(P); plan=np.sort(perm[:P//2]); hold=np.sort(perm[P//2:])
    cp=subcase(c,plan); ev=rng0.choice(hold,n_eval,replace=False)
    base=c.kappa[ev]; cache={}
    def kap_after(arcs):
        key=tuple(sorted(arcs))
        if key not in cache:
            mult=np.ones(I.m); mult[list(key)]=1+delta; k=np.zeros(len(ev))
            for q,p in enumerate(ev):
                b,Ec,u=I.scen(c.g[p],c.d[p],c.phi[p]); k[q]=I.phase1(b,u*mult)[0]
            cache[key]=k
        return cache[key]
    def score(arcs):
        k=kap_after(arcs); return dict(viab_gain=100*((k<=ssa.VT).mean()-(base<=ssa.VT).mean()),kappa_drop=base.mean()-k.mean(),q90_drop=np.quantile(base,.9)-np.quantile(k,.9))
    rows=[]
    def add(U,rule,rep,arcs): rows.append(dict(case=c.name,U=U,rule=rule,rep=rep,**score(arcs)))
    for uf in Ufracs:
        U=max(1,int(round(uf*I.m))); top=lambda x:np.argsort(-x,kind='stable')[:U]
        add(U,'oracle_pi',-1,top(cp.truth['pi'])); add(U,'oracle_lam',-1,top(cp.truth['lam'])); add(U,'nominal_util',-1,top(cp.util.mean(0)))
        for rep in range(R):
            r=np.random.default_rng([seed,rep,U]); add(U,'random',rep,r.choice(I.m,U,replace=False))
            if uf==Ufracs[0] and not NOMAPS:
                m=int(round(0.3*B)); out=ssa.ssa_estimate(cp,B,max(m,30),np.random.default_rng([seed,B,rep,1]),vec=True,sm=sm); store=dict(ssa_pi=out['pi'][0],ssa_lam=out['lam'][0])
                idx=np.random.default_rng([seed,B,rep,2]).choice(cp.P,B,replace=False); w=ssa.weighted_targets(cp,idx,np.ones(B)); store.update(mc_pi=w['pi'][0],mc_lam=w['lam'][0])
                w=ssa.kmeans_estimate(cp,B,np.random.default_rng([seed,B,rep,3])); store.update(km_pi=w['pi'][0],km_lam=w['lam'][0])
                cache.setdefault('maps',{})[rep]=store
            if not NOMAPS:
                for tag,mp in cache['maps'][rep].items(): add(U,tag,rep,top(mp))
        print(c.name,'U',U,'done',len(cache)-1,flush=True)
    df=pd.DataFrame(rows); df.to_pickle(f'results/{"dec3" if NOMAPS else "dec2"}_{c.name}.pkl'); return df
if __name__=='__main__':
    kind,n,sd,pop=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); R=int(sys.argv[5])
    df=run((kind,n,sd,pop),R); print(df.groupby(['U','rule'])[['viab_gain','kappa_drop','q90_drop']].mean().round(3).to_string())
