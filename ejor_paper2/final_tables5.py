"""Draft-3 tables: (1) attribution / ablation incl. GREG, (2) raw vs stabilised intervals, (3) boundary-condition diagnostics."""
import numpy as np,pandas as pd,agg,glob,sys
from analyze2 import data,T,MAP
P='paper/'
d=data(); mc=d[(d.M=='Monte Carlo')&(d.B==180)]
NM={'A70s0':'A-70','A150s0':'A-150','A300s0':'A-300','A70s2':'A-70b','A150s1':'A-150b','B70':'B-70','B150':'B-150','B300':'B-300'}
TT={'viab':'Viability','kap_mean':'$\\kappa^*$ mean','kap_q95':'$q_{0.95}(\\kappa^*)$','Z_mean':'Cost mean','Z_q90':'Cost $q_{0.9}$','Z_cvar90':'Cost CVaR'}
def rm(g,t): return np.sqrt(np.nanmean(g[t+'_err']**2))
# ------------------------------------------------------------------ 1. attribution
ab=pd.concat([agg.load('e3ab'),agg.load('e3al')]); ab=ab[ab.B==180]
def lab(m):
    if m in('GREG','GREGc'): return {'GREG':'GREG','GREGc':'GREG + criticality features'}[m]
    f={'gb':'GB','gb+lin':'GB+ridge','pilin':'ridge+criticality','auto':'selected'}
    sm=m.split('sm=')[1].split(',')[0]; fe=f[sm.split(':')[1]] if ':' in sm else f['auto']
    if 'srs=1' in m: des='unstratified difference'
    elif 'xf=1' in m: des='cross-fitted (exploratory)'
    elif 'alloc=multi2' in m: des='stratified, multi-functional Neyman (SSE-N)'
    elif 'alloc=neyman2' in m: des='stratified, Neyman on $\\kappa^*$ only'
    elif 'alloc=neyman' in m or 'alloc=prop' in m: des='DROP'
    else: des='stratified, equal allocation (SSE)'
    return fe+' | '+des
ab['L']=ab.method.map(lab)
nets=sorted(ab.case.unique()); print('ablation networks',nets, ab.groupby('case').rep.nunique().to_dict())
base={c:mc[mc.case==c] for c in nets}
def ratio_tab(df,keys,cols=T):
    rows=[]
    for k in keys:
        r={}
        for t in cols:
            v=[]
            for c in nets:
                g=df[(df.case==c)&(df.L==k)]
                if len(g) and t+'_err' in g and g[t+'_err'].notna().any(): v.append(np.log(rm(g,t)/rm(base[c],t)))
            r[t]=np.exp(np.mean(v)) if len(v)==len(nets) else np.nan
        rows.append((k,r))
    return rows
order=['GB | unstratified difference','GB | stratified, equal allocation (SSE)','GB | cross-fitted (exploratory)',
 'GB+ridge | unstratified difference','GB+ridge | stratified, equal allocation (SSE)','GB+ridge | cross-fitted (exploratory)',
 'ridge+criticality | unstratified difference','ridge+criticality | stratified, equal allocation (SSE)','ridge+criticality | cross-fitted (exploratory)',
 'selected | unstratified difference','selected | stratified, equal allocation (SSE)','selected | cross-fitted (exploratory)',
 'selected | stratified, multi-functional Neyman (SSE-N)','selected | stratified, Neyman on $\\kappa^*$ only','GREG','GREG + criticality features']
rows=ratio_tab(ab,order)
L=['| Estimator (features \\| design) | '+' | '.join(TT[t] for t in T)+' |','|:----------------------------|'+'-----:|'*len(T)]
for k,r in rows: L.append(f"| {k.replace('|','\\|')} | "+' | '.join('n/a' if np.isnan(r[t]) else f'{r[t]:.2f}' for t in T)+' |')
open(P+'x_abl.md','w').write('\n'.join(L)); print('\n'.join(L))
# paired bootstrap contrasts (common random numbers)
def paired(a,b,t,nb=1000):
    rng=np.random.default_rng(0); per={}
    for c in nets:
        ga=ab[(ab.case==c)&(ab.L==a)].sort_values('rep'); gb=ab[(ab.case==c)&(ab.L==b)].sort_values('rep')
        if t+'_err' not in ga or ga[t+'_err'].isna().all() or gb[t+'_err'].isna().all(): return None
        per[c]=(ga[t+'_err'].values,gb[t+'_err'].values)
    est=np.mean([np.log(np.sqrt(np.mean(x**2))/np.sqrt(np.mean(y**2))) for x,y in per.values()]); bs=[]
    for _ in range(nb):
        v=[]
        for x,y in per.values():
            i=rng.integers(0,len(x),len(x)); v.append(np.log(np.sqrt(np.mean(x[i]**2))/np.sqrt(np.mean(y[i]**2))))
        bs.append(np.mean(v))
    return np.exp(est),np.exp(np.percentile(bs,2.5)),np.exp(np.percentile(bs,97.5))
S='selected | stratified, equal allocation (SSE)'
con=[('Stratification (SSE vs unstratified difference, selected features)',S,'selected | unstratified difference'),
 ('Cross-fitting (cross-fitted vs SSE, selected features)','selected | cross-fitted (exploratory)',S),
 ('Features: selected vs GB (SSE design)',S,'GB | stratified, equal allocation (SSE)'),
 ('Features: ridge+criticality vs GB+ridge (SSE design)','ridge+criticality | stratified, equal allocation (SSE)','GB+ridge | stratified, equal allocation (SSE)'),
 ('Allocation: SSE-N (multi-functional Neyman) vs equal','selected | stratified, multi-functional Neyman (SSE-N)',S),
 ('Allocation: Neyman on $\\kappa^*$ only vs equal','selected | stratified, Neyman on $\\kappa^*$ only',S),
 ('Stratification with exact Neyman allocation (SSE-N vs unstratified difference)','selected | stratified, multi-functional Neyman (SSE-N)','selected | unstratified difference'),
 ('SSE vs GREG',S,'GREG'),('SSE vs GREG + criticality features',S,'GREG + criticality features'),
 ('GREG + criticality features vs GREG','GREG + criticality features','GREG')]
cols=['viab','kap_mean','Z_mean','Z_q90','Z_cvar90']
L=['| Contrast (RMSE ratio, first over second) | '+' | '.join(TT[t] for t in cols)+' |','|:-------------------------------|'+'-----:|'*len(cols)]
for nm,a,b in con:
    cells=[]
    for t in cols:
        r=paired(a,b,t)
        cells.append('n/a' if r is None else f'{r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]')
    L.append(f'| {nm} | '+' | '.join(cells)+' |')
open(P+'x_abl_pair.md','w').write('\n'.join(L)); print('\n'.join(L))
# coverage of attribution estimators (raw)
L=['| Estimator | '+' | '.join(TT[t] for t in ['viab','kap_mean','Z_mean'])+' |','|:--------------------|-----:|-----:|-----:|']
for k in ['selected | unstratified difference',S,'selected | cross-fitted (exploratory)','GREG','GREG + criticality features']:
    g=ab[ab.L==k]; L.append(f"| {k.replace('|','\\|')} | "+' | '.join(f"{g[t+'_cov'].mean():.2f}" for t in ['viab','kap_mean','Z_mean'])+' |')
g=mc[mc.case.isin(nets)]; L.append('| Monte Carlo | '+' | '.join(f"{g[t+'_cov'].mean():.2f}" for t in ['viab','kap_mean','Z_mean'])+' |')
open(P+'x_abl_cov.md','w').write('\n'.join(L)); print('\n'.join(L)); print('n reps per cell',ab.groupby(['case','L']).size().min())
# ------------------------------------------------------------------ 2. raw versus stabilised intervals (paired samples)
import os
raw=agg.load('e3raw') if glob.glob('results/*_e3raw*.pkl') else None
if raw is not None:
    hs=d[d.M.isin(['SSE','SSE-X'])&(d.B==180)].copy()
    c1=agg.load('e1c2'); c1=c1[c1.method.isin(['SSA:sm=auto,vf=1','SSA:xf=1,sm=auto,vf=1,v=0'])].copy(); c1['M']=c1.method.map({'SSA:sm=auto,vf=1':'SSE','SSA:xf=1,sm=auto,vf=1,v=0':'SSE-X'})
    hs=pd.concat([hs,c1]); hs['fam']=hs.case.str[0]
    raw=raw.copy(); raw['M']=raw.method.map({'SSA:sm=auto,vf=0,sa=H1,v=0':'SSE','SSA:xf=1,sm=auto,vf=0,sa=H2,v=0':'SSE-X'}); raw['fam']=raw.case.str[0]
    keys=['case','B','rep','M']; mg=hs.merge(raw,on=keys,suffixes=('_s','_r')); mg['fam']=mg.case.str[0]
    print('paired rows',len(mg),'; max |viab_est diff|',np.nanmax(np.abs(mg.viab_est_s-mg.viab_est_r)),'; max |Z_mean_est diff| (rel)',np.nanmax(np.abs(mg.Z_mean_est_s-mg.Z_mean_est_r)/mg.Z_mean_est_s.abs()))
    TC=['viab','kap_mean','kap_q95','Z_mean','Z_q90','Z_cvar90']
    def covtab(sub,name):
        L=['| Functional | SSE: raw | SSE: stabilised | SSE-X: raw | SSE-X: stabilised |','|:----|----:|----:|----:|----:|']
        for t in TC:
            cells=[]
            for M in ['SSE','SSE-X']:
                g=sub[sub.M==M]
                cells+= [f"{g[t+'_cov_r'].mean():.2f}",f"{g[t+'_cov_s'].mean():.2f}"]
            L.append(f'| {TT[t]} | '+' | '.join(cells)+' |')
        n=sub.groupby('M').size().to_dict(); L.append(f"| *replications (SSE; SSE-X)* | {n.get('SSE',0)} | {n.get('SSE',0)} | {n.get('SSE-X',0)} | {n.get('SSE-X',0)} |")
        open(P+name,'w').write('\n'.join(L)); print(name); print('\n'.join(L))
    covtab(mg[mg.fam=='A'],'x_raw_A.md'); covtab(mg[mg.fam=='B'],'x_raw_B.md'); covtab(mg[mg.fam=='C'],'x_raw_C.md')
    # width ratio and per-network coverage of the mean-type functionals
    L=['| Network | SSE viab.: raw / safeg. coverage | width ratio (raw/safeg.) | SSE $\\kappa^*$ mean: raw / safeg. | width ratio | SSE cost mean: raw / safeg. | width ratio | SSE-X $\\kappa^*$ mean: raw / safeg. | width ratio |','|:---|:--:|--:|:--:|--:|:--:|--:|:--:|--:|']
    for c in ORD if 'ORD' in dir() else []: pass
    ORD2=['A70s0','A150s0','A300s0','A70s2','A150s1','B70','B150','B300','C500','C1000']
    NM.update({'C500':'C-500','C1000':'C-1000'})
    for c in ORD2:
        g=mg[mg.case==c]
        if len(g)==0: continue
        cells=[]
        for M,t in (('SSE','viab'),('SSE','kap_mean'),('SSE','Z_mean'),('SSE-X','kap_mean')):
            x=g[g.M==M]
            cells+=[f"{x[t+'_cov_r'].mean():.2f} / {x[t+'_cov_s'].mean():.2f}",f"{(x[t+'_wid_r']/x[t+'_wid_s']).replace([np.inf,-np.inf],np.nan).median():.2f}"]
        L.append(f'| {NM[c]} | '+' | '.join(cells)+' |')
    open(P+'x_raw_net.md','w').write('\n'.join(L)); print('\n'.join(L))
# ------------------------------------------------------------------ 3. SSE-N (exact multi-functional Neyman allocation) against the headline SSE on all networks
nn=agg.load('e3n') if glob.glob('results/*_e3n*.pkl') else None
if nn is not None:
    nn=nn[nn.B==180].copy(); nn['M']='SSE-N'
    allm=pd.concat([d[(d.B==180)&d.M.isin(['Monte Carlo','SSE','SSE-X'])],nn])
    cs=[c for c in ['A70s0','A150s0','A300s0','A70s2','A150s1','B70','B150','B300'] if (nn.case==c).any() and nn[nn.case==c].rep.nunique()>=min(6,d[(d.case==c)&(d.M=='SSE')].rep.nunique())]
    print('SSE-N networks complete:',cs)
    def gm(M,t,sel=cs):
        v=[np.log(rm(allm[(allm.case==c)&(allm.M==M)],t)/rm(allm[(allm.case==c)&(allm.M=='Monte Carlo')],t)) for c in sel]; return np.exp(np.mean(v)),len(v)
    L=['| Estimator (stabilised intervals) | '+' | '.join(TT[t] for t in T)+' |','|:-----|'+'-----:|'*len(T)]
    for M,lbl in (('SSE','SSE, equal allocation (headline)'),('SSE-N','SSE-N, exact multi-functional Neyman allocation'),('SSE-X','SSE-X (exploratory)')):
        L.append(f'| {lbl} | '+' | '.join(f'{gm(M,t)[0]:.2f}' for t in T)+' |')
    L.append(f'| *networks* | {len(cs)} | | | | | |')
    open(P+'x_sseN.md','w').write('\n'.join(L)); print('\n'.join(L))
    L=['| Network | '+' | '.join(f'{TT[t]}: SSE / SSE-N' for t in ['viab','Z_mean','Z_q90','Z_cvar90'])+' |','|:---|'+':--:|'*4]
    for c in cs:
        L.append(f'| {NM[c]} | '+' | '.join(f"{rm(allm[(allm.case==c)&(allm.M=='SSE')],t)/rm(allm[(allm.case==c)&(allm.M=='Monte Carlo')],t):.2f} / {rm(allm[(allm.case==c)&(allm.M=='SSE-N')],t)/rm(allm[(allm.case==c)&(allm.M=='Monte Carlo')],t):.2f}" for t in ['viab','Z_mean','Z_q90','Z_cvar90'])+' |')
    open(P+'x_sseN_net.md','w').write('\n'.join(L)); print('\n'.join(L))
    # coverage of SSE-N (stabilised) pooled
    for fam in 'AB':
        g=nn[nn.case.str[0]==fam]; h=allm[(allm.M=='SSE')&(allm.case.str[0]==fam)&allm.case.isin(g.case.unique())]
        print(fam,'coverage SSE-N / SSE:',{t:(round(g[t+'_cov'].mean(),2),round(h[t+'_cov'].mean(),2)) for t in T})
