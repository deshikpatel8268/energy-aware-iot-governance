import numpy as np,pandas as pd,agg,glob,os
P='paper/'
T=['viab','kap_mean','kap_q95','Z_mean','Z_q90','Z_cvar90']
TN=['Viability','$\\kappa^*$ mean','$q_{0.95}(\\kappa^*)$','Cost mean','Cost $q_{0.9}$','CVaR$_{0.9}$']
ft=pd.read_pickle('results/feat_time.pkl').set_index('case').feat_s
full={}
for case,f in (('C500','familyC/truth/C500_s0_p0_P1000.npz'),('C1000','familyC/truth/C1000_s0_p0_P600.npz')):
    z=np.load(f,allow_pickle=True); full[case]=float(np.nansum(z['t1'])+np.nansum(z['t2']))
a=agg.load('e1c'); b=agg.load('e1c2')
rm=lambda s,t: np.sqrt((s[t+'_err']**2).mean())
NAMES={'MC':'Monte Carlo','KM':'$k$-means','SO+':'Surrogate only+','D1+':'First version+$^\\dagger$'}
L=['| Network, budget | Method | '+' | '.join(TN)+' |','|:------|:-----|'+'-----:|'*6]; S=['| Network | Budget $B$ | Full enumeration (s) | Exact solves (s) | Fitting (s) | Descriptors (s) | SSE total (s) | Speed-up | Ideal $P/B$ |','|:--|--:|--:|--:|--:|--:|--:|--:|--:|']
cov=['| Network, budget | Method | Viability | $\\kappa^*$ mean | Cost mean | Cost $q_{0.9}$ | CVaR$_{0.9}$ | Viability width / MC |','|:--|:--|--:|--:|--:|--:|--:|--:|']
Pn={'C500':1000,'C1000':600}
for case,Bs in (('C500',[90,180]),('C1000',[60,90])):
    for B in Bs:
        g1=a[(a.case==case)&(a.B==B)]; g2=b[(b.case==case)&(b.B==B)]
        if len(g2)==0: continue
        mc=g1[g1.method=='MC']; rows=[]
        sets=[(NAMES[k],g1[g1.method==k]) for k in ['MC','KM','SO+','D1+'] if (g1.method==k).any()]+[('**SSE**',g2[g2.method=='SSA:sm=auto,vf=1']),('**SSE-X**',g2[g2.method=='SSA:xf=1,sm=auto,vf=1,v=0'])]
        for nm,s in sets:
            if len(s)==0: continue
            cells=[]
            for t in T:
                if t+'_err' not in s or s[t+'_err'].isna().all(): cells.append('–')
                else: cells.append(f"{rm(s,t)/rm(mc,t):.2f}")
            L.append(f"| {case}, $B={B}$ | {nm} | "+' | '.join(cells)+' |')
        for nm,k in (('SSE','SSA:sm=auto,vf=1'),('SSE-X','SSA:xf=1,sm=auto,vf=1,v=0')):
            s=g2[g2.method==k]
            if nm=='SSE':
                lp=s.lp_s.mean(); w=s.wall.mean(); tot=lp+w+ft[case]; S.append(f"| {case} | {B} | {full[case]:,.0f} | {lp:.0f} | {w:.0f} | {ft[case]:.1f} | {tot:.0f} | {full[case]/tot:.1f}$\\times$ | {Pn[case]/B:.1f}$\\times$ |")
        for nm,k in (('Monte Carlo',None),('SSE','SSA:sm=auto,vf=1'),('SSE-X','SSA:xf=1,sm=auto,vf=1,v=0')):
            s=mc if k is None else g2[g2.method==k]
            cv=[s[c].mean() for c in ['viab_cov','kap_mean_cov','Z_mean_cov','Z_q90_cov','Z_cvar90_cov']]
            wr=s.viab_wid.mean()/mc.viab_wid.mean()
            cov.append(f"| {case}, $B={B}$ | {nm} | "+' | '.join('–' if np.isnan(x) else f"{x:.2f}" for x in cv)+f" | {wr:.2f} |")
open(P+'x_scale.md','w').write('\n'.join(L)); open(P+'x_scale_time.md','w').write('\n'.join(S)); open(P+'x_scale_cov.md','w').write('\n'.join(cov))
print('\n'.join(L));print('\n'.join(S));print('\n'.join(cov))
