import numpy as np,pandas as pd,agg,glob,pickle
from analyze2 import *
P='paper/'
d=data(); r=ratios(d)
NM={'A70s0':'A-70','A150s0':'A-150','A300s0':'A-300','A70s2':'A-70b','A150s1':'A-150b','B70':'B-70','B150':'B-150','B300':'B-300'}
ORD=['A70s0','A150s0','A300s0','A70s2','A150s1','B70','B150','B300']
# widths
w=d[d.M.isin(['Monte Carlo','SSE','SSE-X'])].groupby(['case','M'])[['viab_wid','kap_mean_wid','Z_mean_wid']].mean()
L=['| Network | Viability: SSE | Viability: SSE-X | $\\kappa^*$ mean: SSE | $\\kappa^*$ mean: SSE-X | Cost mean: SSE | Cost mean: SSE-X |','|:-----|-----:|-----:|-----:|-----:|-----:|-----:|']
for c in ORD:
    a=w.loc[c]; L.append(f"| {NM[c]} | "+' | '.join(f"{a.loc[m,t]/a.loc['Monte Carlo',t]:.2f}" for t in ['viab_wid','kap_mean_wid','Z_mean_wid'] for m in ['SSE','SSE-X'])+' |')
open(P+'x_wid.md','w').write('\n'.join(L))
# speed
ft=pd.read_pickle('results/feat_time.pkl').set_index('case'); t1=pd.read_pickle('results/table1.pkl').set_index('case')
L=['| Network | Full enumeration (s) | Exact solves, 180 (s) | Fitting, SSE (s) | Fitting, SSE-X (s) | Descriptors (s) | Total SSE (s) | Speed-up SSE | Speed-up SSE-X |','|:-----|-----:|-----:|-----:|-----:|-----:|-----:|-----:|-----:|']
sp={}
for c in ORD:
    s1=d[(d.case==c)&(d.M=='SSE')]; s2=d[(d.case==c)&(d.M=='SSE-X')]
    lp=s1.lp_s.mean(); w1=s1.wall.mean(); lp2=s2.lp_s.mean(); w2=s2.wall.mean(); f=ft.loc[c,'feat_s']; full=t1.loc[c,'full_s']
    L.append(f"| {NM[c]} | {full:,.0f} | {lp:.1f} | {w1:.1f} | {w2:.1f} | {f:.1f} | {lp+w1+f:.1f} | {full/(lp+w1+f):.1f}$\\times$ | {full/(lp2+w2+f):.1f}$\\times$ |"); sp[c]=(full/(lp+w1+f),full/(lp2+w2+f))
open(P+'x_speed.md','w').write('\n'.join(L)); print('\n'.join(L))
# efficiency law check
sr=pd.read_pickle('results/surr_test.pkl'); sr=sr[(sr.m==54)&(sr['var']=='pi+lin')].groupby('case')[['r2z','r2k']].mean()
L=['| Network | Held-out $R^2$ of $\\hat Z$ | Predicted RMSE ratio, cost mean | Observed, SSE | Observed, SSE-X |','|:----|-----:|-----:|-----:|-----:|']
for c,nm in (('A70s0','A-70'),('A150s0','A-150'),('B70','B-70'),('B150','B-150')):
    R2=sr.loc[c,'r2z']; pred=np.sqrt((1-54/2000)*(1-R2)/(1-0.3))
    ob=r[(r.case==c)&(r.t=='Z_mean')].set_index('M').ratio
    L.append(f"| {nm} | {R2:.3f} | {pred:.2f} | {ob['SSE']:.2f} | {ob['SSE-X']:.2f} |")
open(P+'x_law.md','w').write('\n'.join(L)); print('\n'.join(L))
