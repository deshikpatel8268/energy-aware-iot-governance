import sys, pickle, numpy as np, pandas as pd, time
import ssa
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import KFold
def conf_thr(scores_inf,alpha):
    n=len(scores_inf); k=int(np.floor(alpha*(n+1)))
    if k<1: return -np.inf
    return np.sort(scores_inf)[k-1]
def run(spec,ms,R,alpha=0.05,seed=0):
    c=ssa.Case(*spec); rows=[]
    for m in ms:
        for rep in range(R):
            rng=np.random.default_rng([seed,m,rep]); T1=rng.choice(c.P,m,replace=False); rest=np.setdiff1d(np.arange(c.P),T1)
            inf=~c.v
            res={}
            S_=c.I.S; Xd=np.delete(c.X_base,[S_+2,S_+3],axis=1)
            for fname,X in (('draft_desc',Xd),('full_desc',c.X),('crit_desc',np.hstack([c.X,ssa.crit_feats(c,T1)]))):
                # (a) draft-style: gradient-boosting classifier at the default 0.5 threshold
                if c.v[T1].all() or (~c.v[T1]).all(): continue
                clf=GradientBoostingClassifier(random_state=rep,**ssa.GB).fit(X[T1],(~c.v[T1]).astype(int)); p=clf.predict_proba(X[rest])[:,1]
                flag=p>=0.5; res[(fname,'clf@0.5')]=flag
                # (b) class-conditional cross-conformal on classifier probability
                oof=np.zeros(len(T1)); 
                for tr,te in KFold(5,shuffle=True,random_state=rep).split(T1):
                    if c.v[T1[tr]].all() or (~c.v[T1[tr]]).all(): oof[te]=0.5; continue
                    mm=GradientBoostingClassifier(random_state=rep,**ssa.GB).fit(X[T1[tr]],(~c.v[T1[tr]]).astype(int)); oof[te]=mm.predict_proba(X[T1[te]])[:,1]
                tau=conf_thr(oof[~c.v[T1]],alpha); res[(fname,'clf+conformal')]=p>=tau
                # (c) conformal on kappa-regression score
                kr=ssa.GradientBoostingRegressor(random_state=rep,**ssa.GB).fit(X[T1],c.kappa[T1]); kh=kr.predict(X[rest])
                oofk=np.zeros(len(T1))
                for tr,te in KFold(5,shuffle=True,random_state=rep).split(T1):
                    mm=ssa.GradientBoostingRegressor(random_state=rep,**ssa.GB).fit(X[T1[tr]],c.kappa[T1[tr]]); oofk[te]=mm.predict(X[T1[te]])
                tau=conf_thr(oofk[~c.v[T1]],alpha); res[(fname,'kappa+conformal')]=kh>=tau
                res[(fname,'kappa@1')]=kh>1.0
            for (fname,meth),flag in res.items():
                truth=inf[rest]; rec=(flag&truth).sum()/max(truth.sum(),1); fpr=(flag&~truth).sum()/max((~truth).sum(),1)
                prec=(flag&truth).sum()/max(flag.sum(),1); acc=(flag==truth).mean()
                rows.append(dict(case=c.name,m=m,rep=rep,feat=fname,method=meth,recall=rec,fpr=fpr,precision=prec,accuracy=acc,flag_rate=flag.mean(),inf_rate=truth.mean()))
        print(c.name,m,'done',flush=True)
    return pd.DataFrame(rows)
if __name__=='__main__':
    kind,n,sd,pop=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); R=int(sys.argv[5]); ms=[int(x) for x in sys.argv[6].split(',')]
    df=run((kind,n,sd,pop),ms,R); df.to_pickle(f'results/screen2_{kind}{n}s{sd}p{pop}.pkl')
    print(df.groupby(['m','feat','method'])[['recall','fpr','precision','accuracy','flag_rate']].mean().round(3))
