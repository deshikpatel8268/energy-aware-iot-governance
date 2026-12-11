import numpy as np,pandas as pd,json,agg
pd.set_option('display.width',250)
T=['viab','kap_mean','kap_q95','Z_mean','Z_q90','Z_cvar90']; TN={'viab':'Viability (pp)','kap_mean':'$\\kappa^*$ mean','kap_q95':'$q_{0.95}(\\kappa^*)$','Z_mean':'Cost mean','Z_q90':'Cost $q_{0.9}$','Z_cvar90':'Cost CVaR$_{0.9}$'}
MAP={'SSA:sm=auto,vf=1':'SSE','SSA:sm=auto,vf=1,ms=0.5,v=0':'SSE, $m=0.5B$','SSA':'SSE-0','SO+':'Surrogate only+','SO':'Surrogate only','D1+':'First version+$^\\dagger$','D1':'First version$^\\dagger$','MC':'Monte Carlo','KM':'$k$-means','FFS':'Forward selection','SSA:srs=1,v=0':'SSE-0, SRS in phase 2','SSA:model=0,v=0':'SSE-0, strata only'}
MAP['SSA:xf=1,sm=auto,vf=1,v=0']='SSE-X'
def data():
    e1=agg.load('e1'); e1b=agg.load('e1b'); e1d=agg.load('e1d'); e1y=agg.load('e1y')
    e1b=e1b[~(e1b.method=='SSA:sm=auto,vf=1')]   # superseded by e1d (adaptive safeguard)
    d=pd.concat([e1,e1b,e1d,e1y]); d=d[d.method.isin(MAP)]; d['M']=d.method.map(MAP); d['fam']=d.case.str[0]
    d=d[d.case.isin(e1d.case.unique())]; return d
def rmse(g,t): return np.sqrt((g[t+'_err']**2).mean())
def ratios(d,methods=None):
    rows=[]
    for cs,g in d.groupby('case'):
        mc=g[g.M==MAP['MC']]
        for m,s in g.groupby('M'):
            for t in T:
                if t+'_err' not in s or s[t+'_err'].isna().all() or mc[t+'_err'].isna().all(): continue
                rows.append(dict(case=cs,fam=cs[0],M=m,t=t,ratio=rmse(s,t)/rmse(mc,t)))
    return pd.DataFrame(rows)
def gm_ci(x):
    x=np.log(np.asarray(x)); bs=[np.random.default_rng(i).choice(x,len(x)).mean() for i in range(2000)]
    return np.exp(x.mean()),np.exp(np.percentile(bs,2.5)),np.exp(np.percentile(bs,97.5))
if __name__=='__main__':
    d=data(); print(d.groupby('case').rep.nunique().to_dict())
    print(d.groupby(['M'])[[t+'_rel' for t in T]].mean().round(2))
    r=ratios(d)
    for fam in ['A','B']:
        print(fam); print(r[r.fam==fam].groupby(['M','t']).ratio.apply(lambda x: round(gm_ci(x)[0],2)).unstack('t').round(2))
