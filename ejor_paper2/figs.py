import pickle,glob,numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from agg import load
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'font.family':'serif'})
COL={'SSA':'#1b6ca8','MC':'#888888','KM':'#d9822b','SO':'#7b3294','D1':'#2a9d8f','FFS':'#b5434b'}
NAME={'SSA':'SSE (proposed)','MC':'Monte Carlo','KM':'k-means','SO':'Surrogate only','D1':'First version','FFS':'Forward selection'}
def fig_budget():
    e2=load('e2'); so=load('e2so'); e1=load('e1')
    e1b=e1[e1.method.isin(['SSA','MC','KM','D1','SO'])]
    so=so[so.case.isin(e2.case.unique())]; e1b=e1b[e1b.case.isin(e2.case.unique())]; d=pd.concat([e2,so,e1b]); d['method']=d.method.replace({'SSA:v=0':'SSA'}); d=d[d.method.isin(NAME)]
    d['fam']=d.case.str[0]
    tg=[('Z_mean_rel','Mean cost (viable), %'),('viab_rel','Viability rate, pp'),('Z_cvar90_rel','CVaR$_{0.9}$ cost, %')]
    fig,ax=plt.subplots(2,3,figsize=(9,5.2),sharex=True)
    for r,fam in enumerate('AB'):
        for j,(t,lab) in enumerate(tg):
            for m in ['MC','KM','SO','D1','SSA']:
                s=d[(d.fam==fam)&(d.method==m)]
                if t not in s or s[t].isna().all(): continue
                g=s.groupby('B')[t].mean(); ax[r,j].plot(g.index,g.values,'-o',ms=3,color=COL[m],label=NAME[m],lw=1.6 if m=='SSA' else 1)
            ax[r,j].set_xscale('log'); ax[r,j].set_yscale('log'); ax[r,j].set_xticks([60,120,180,300,480]); ax[r,j].set_xticklabels([60,120,180,300,480]); ax[r,j].minorticks_off(); ax[r,j].set_title(('Family A networks' if fam=='A' else 'Family B networks')+': '+lab,fontsize=8.5)
            if r==1: ax[r,j].set_xlabel('exact evaluations $B$')
    ax[0,0].legend(fontsize=7,frameon=False); fig.tight_layout(); fig.savefig('figs/budget.png'); plt.close()
def fig_split():
    e3=load('e3'); e3['ms']=e3.method.str.extract(r'ms=([0-9.]+)').astype(float)
    fig,ax=plt.subplots(1,3,figsize=(9,2.8))
    for j,(t,lab) in enumerate([('Z_mean_rel','Mean cost error, %'),('viab_rel','Viability error, pp'),('kap_q95_rel','$q_{0.95}(\\kappa^*)$ error, %')]):
        for cs,g in e3.groupby('case'):
            h=g.groupby('ms')[t].mean(); ax[j].plot(h.index,h.values/h.values.mean(),'-o',ms=3,label=cs)
        ax[j].set_xlabel('training share $\\varphi=m/B$'); ax[j].set_title(lab+' (relative to case mean)',fontsize=8)
    ax[0].legend(fontsize=7,frameon=False); fig.tight_layout(); fig.savefig('figs/split.png'); plt.close()
def fig_curves():
    df=pd.read_pickle('results/learning_curves.pkl'); fig,ax=plt.subplots(1,2,figsize=(7,2.8))
    for j,(c,l) in enumerate([('r2_kappa','held-out $R^2$ of $\\hat\\kappa$'),('r2_cost','held-out $R^2$ of $\\hat Z$')]):
        for cs,g in df.groupby('case'): h=g.groupby('m')[c].mean(); ax[j].plot(h.index,h.values,'-o',ms=3,label=cs)
        ax[j].set_xscale('log'); ax[j].set_xticks([20,45,90,150,240]); ax[j].set_xticklabels([20,45,90,150,240]); ax[j].minorticks_off(); ax[j].set_xlabel('training evaluations $m$'); ax[j].set_title(l,fontsize=9)
    ax[0].legend(fontsize=7,frameon=False); fig.tight_layout(); fig.savefig('figs/curves.png'); plt.close()
if __name__=='__main__':
    import sys
    for f in sys.argv[1:]: globals()[f]()
