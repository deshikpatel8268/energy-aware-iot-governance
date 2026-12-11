import numpy as np, pandas as pd, ssa, sys
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
def pifeat(c,T,K=8):
    pb=c.pi[T].mean(0); top=np.argsort(-pb)[:K]; w=pb/ max(pb.sum(),1e-12)
    ut=c.util; 
    f=[ut[:,top], (ut*w[None,:]).sum(1)[:,None], (np.log(np.maximum(ut,1e-6))*w[None,:]).sum(1)[:,None]]
    # critical-set capacity ratio: load on top arcs / capacity of top arcs
    ld=c.load[:,top].sum(1); cp=c.uarc[:,top].sum(1); f.append((ld/cp)[:,None])
    return np.hstack(f)
class LinGB:
    def __init__(s,seed): s.seed=seed
    def fit(s,X,y):
        s.sc=StandardScaler().fit(X); Z=s.sc.transform(X); s.r=RidgeCV(alphas=np.logspace(-2,3,12)).fit(Z,y)
        s.g=GradientBoostingRegressor(random_state=s.seed,**ssa.GB).fit(X,y-s.r.predict(Z)); return s
    def predict(s,X): return s.r.predict(s.sc.transform(X))+s.g.predict(X)
rows=[]
for spec in [('A',70,0,0),('A',150,0,0),('B',70,0,0),('B',150,0,0)]:
    c=ssa.Case(*spec)
    for m in (30,54,90):
        for rep in range(10):
            rng=np.random.default_rng([11,m,rep]); T=rng.choice(c.P,m,replace=False); rest=np.setdiff1d(np.arange(c.P),T)
            vi=T[c.v[T]]; rv=rest[c.v[rest]]
            Xp=np.hstack([c.X,pifeat(c,T)])
            for name,X,mk in (('base',c.X,lambda: GradientBoostingRegressor(random_state=rep,**ssa.GB)),('pi',Xp,lambda: GradientBoostingRegressor(random_state=rep,**ssa.GB)),('lin',c.X,lambda: LinGB(rep)),('pi+lin',Xp,lambda: LinGB(rep))):
                mk_=mk().fit(X[T],c.kappa[T]); rk=r2_score(c.kappa[rest],mk_.predict(X[rest]))
                # tail-focused: R2 on top 20% of kappa
                top=rest[c.kappa[rest]>=np.quantile(c.kappa,0.8)]; rt=np.sqrt(np.mean((c.kappa[top]-mk_.predict(X[top]))**2))
                if len(vi)>=8:
                    mz=mk().fit(X[vi],c.Z[vi]); rz=r2_score(c.Z[rv],mz.predict(X[rv]))
                else: rz=np.nan
                rows.append(dict(case=c.name,m=m,rep=rep,var=name,r2k=rk,r2z=rz,tailrmse=rt))
    print(c.name,flush=True)
df=pd.DataFrame(rows); df.to_pickle('results/surr_test.pkl')
print(df.groupby(['case','m','var'])[['r2k','r2z','tailrmse']].mean().round(3).unstack('var').to_string())
