import numpy as np,pandas as pd,agg,json,sys
from analyze2 import *
P='paper/'
d=data(); r=ratios(d)
order=['Monte Carlo','$k$-means','Forward selection','Surrogate only','Surrogate only+','First version$^\\dagger$','First version+$^\\dagger$','SSE-0, SRS in phase 2','SSE-0, strata only','SSE-0','SSE, $m=0.5B$','SSE','SSE-X']
def fmt_err(g):
    m=g.groupby('M')[[t+'_rel' for t in T]].mean()
    L=['| Method | '+' | '.join(TN[t] for t in T)+' |','|:----------------------|'+'------:|'*len(T)]
    for o in order:
        if o not in m.index: continue
        vals=[]
        for t in T:
            v=m.loc[o,t+'_rel']; vals.append('–' if np.isnan(v) else f'{v:.2f}')
        name=f'**{o}**' if o in ('SSE','SSE-X') else o
        L.append(f'| {name} | '+' | '.join(vals)+' |')
    return '\n'.join(L)
def fmt_ratio(rr):
    L=['| Method | '+' | '.join(TN[t] for t in T)+' |','|:----------------------|'+'----------:|'*len(T)]
    for o in order:
        if o=='Monte Carlo' : continue
        s=rr[rr.M==o]
        if not len(s): continue
        vals=[]
        for t in T:
            x=s[s.t==t].ratio.values
            if len(x)==0: vals.append('–')
            elif len(x)<3: vals.append(f'{np.exp(np.log(x).mean()):.2f}')
            else:
                a,b,c=gm_ci(x); vals.append(f'{a:.2f} [{b:.2f}, {c:.2f}]')
        name=f'**{o}**' if o in ('SSE','SSE-X') else o
        L.append(f'| {name} | '+' | '.join(vals)+' |')
    return '\n'.join(L)
out={}
for fam in ['A','B']:
    out['err_'+fam]=fmt_err(d[d.fam==fam]); out['ratio_'+fam]=fmt_ratio(r[r.fam==fam])
out['err_all']=fmt_err(d); out['ratio_all']=fmt_ratio(r)
# coverage
cv=d[d.M.isin(['Monte Carlo','SSE-0','SSE','SSE-X'])]
L=['| Family | Method | '+' | '.join(TN[t] for t in T)+' |','|:--|:---------|'+'-----:|'*len(T)]
for fam in ['A','B']:
    for m in ['Monte Carlo','SSE-0','SSE','SSE-X']:
        g=cv[(cv.fam==fam)&(cv.M==m)]; vals=[]
        for t in T:
            v=g[t+'_cov'].mean() if t+'_cov' in g else np.nan; vals.append('–' if np.isnan(v) else f'{v:.2f}')
        L.append(f'| {fam} | {m} | '+' | '.join(vals)+' |')
out['cov']='\n'.join(L)
# width ratios
w=d[d.M.isin(['Monte Carlo','SSE-0','SSE'])].groupby(['case','M'])[['viab_wid','kap_mean_wid','Z_mean_wid']].mean()
wr=(w.xs('SSE',level=1)/w.xs('Monte Carlo',level=1)); wr0=(w.xs('SSE-0',level=1)/w.xs('Monte Carlo',level=1))
out['wid']=pd.concat([wr.add_suffix(' SSE'),wr0.add_suffix(' SSE-0')],axis=1).round(2).to_string()
for k,v in out.items(): open(P+f'x_{k}.md','w').write(v)
if __name__=='__main__':
    for k in ['err_A','ratio_A','err_B','ratio_B','cov','wid']: print(k); print(out[k]); print()
