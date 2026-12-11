import numpy as np,pandas as pd,agg,analyze2 as a,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'font.family':'serif'})
e=agg.load('e2b'); a.MAP['SSA:sm=auto,vf=1,v=0']='SSE'; e['M']=e.method.map(a.MAP); h=a.data(); h=h[(h.B==180)&h.case.isin(e.case.unique())&h.M.isin(['Monte Carlo','$k$-means','Surrogate only+','SSE','SSE-X'])]
d=pd.concat([e,h]); d=d[d.M.notna()]
CASES=[('B70s0','B-70'),('A70s0','A-70'),('A150s0','A-150')]
d['case']=d.case.str.replace('^B70$','B70s0',regex=True)
print(d.groupby(['case','B','M']).rep.nunique().unstack('M'))
rm=lambda s,t: np.sqrt((s[t+'_err']**2).mean())
rr=lambda s,t: np.sqrt((s[t+'_rel']**2).mean())
rows=[]
for (cs,B,M),g in d.groupby(['case','B','M']):
    rows.append(dict(case=cs,B=B,M=M,**{t:rm(g,t) for t in ['viab','kap_mean','Z_mean','Z_q90']},**{t+'_r':rr(g,t) for t in ['viab','Z_mean']},n=g.rep.nunique()))
R=pd.DataFrame(rows)
mc=R[R.M=='Monte Carlo'].set_index(['case','B'])
COL={'Monte Carlo':'#888888','$k$-means':'#d9822b','Surrogate only+':'#7b3294','SSE':'#1b6ca8','SSE-X':'#2a9d8f'}
fig,ax=plt.subplots(2,3,figsize=(9,5.2),sharex=True)
for j,(cs,nm) in enumerate(CASES):
    for i,(t,lab) in enumerate([('viab','viability rate: RMSE (points)'),('Z_mean','mean cost: RMSE (% of truth)')]):
        for M in COL:
            s=R[(R.case==cs)&(R.M==M)].sort_values('B')
            if len(s)==0: continue
            y=s[t+'_r'].values
            if t=='Z_mean': 
                tr={'A70s0':None}
            ax[i,j].plot(s.B,y,'-o',ms=3,color=COL[M],lw=1.6 if M.startswith('SSE') else 1,label=M)
        ax[i,j].set_xscale('log'); ax[i,j].set_yscale('log'); ax[i,j].set_xticks([60,120,180,300]); ax[i,j].set_xticklabels([60,120,180,300]); ax[i,j].minorticks_off(); ax[i,j].set_title(f'{nm}: '+lab,fontsize=8)
        if i==1: ax[i,j].set_xlabel('exact evaluations $B$')
ax[0,0].legend(fontsize=7,frameon=False); fig.tight_layout(); fig.savefig('figs/budget2.png'); plt.close()
# table: ratio to MC
L=['| Network | $B$ | Reps | Viability: SSE | SSE-X | SO+ | $\\kappa^*$ mean: SSE | SSE-X | SO+ | Cost mean: SSE | SSE-X | SO+ |','|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|']
for cs,nm in CASES:
    for B in sorted(R[R.case==cs].B.unique()):
        r=R[(R.case==cs)&(R.B==B)].set_index('M')
        if 'Monte Carlo' not in r.index: continue
        c=[]
        for t in ['viab','kap_mean','Z_mean']:
            for M in ['SSE','SSE-X','Surrogate only+']:
                c.append(f"{r.loc[M,t]/r.loc['Monte Carlo',t]:.2f}" if M in r.index else '–')
        L.append(f"| {nm} | {B} | {int(r.loc['SSE','n']) if 'SSE' in r.index else ''} | "+' | '.join(c)+' |')
open('paper/x_sweep.md','w').write('\n'.join(L)); print('\n'.join(L))
