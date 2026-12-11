"""Uncertainty of the oracle-map upgrade comparison: paired bootstrap over the 200 holdout scenarios (decision_boot.py output)."""
import numpy as np, pandas as pd, ssa, os
VT=ssa.VT; rng=np.random.default_rng(7); NB=4000
NET=[('A-70','A70s0'),('A-150','A150s0'),('A-70b','A70s2'),('A-150b','A150s1'),('B-70','B70'),('B-150','B150'),('B-300','B300')]
RULES=[('Criticality','oracle_pi'),('Cost dual','oracle_lam'),('Utilisation','nominal_util'),('Random','random')]
def ci(a): lo,hi=np.percentile(a,[2.5,97.5]); return lo,hi
rows=[]; per={}
for nm,cs in NET:
    fn=f'results/decboot_{cs}.pkl'
    if not os.path.exists(fn): continue
    x=pd.read_pickle(fn); d=x['df']; base=x['base']; b0=base<=VT; n=len(base)
    for U in sorted(d.U.unique()):
        v={}; cap={}
        for lab,r in RULES:
            g=d[(d.U==U)&(d.rule==r)]
            v[lab]=np.mean([(k<=VT) for k in g.kap],axis=0)  # per-scenario viable indicator (mean over random sets)
            cap[lab]=g.capshare.mean()
        coll=int((~b0).sum()); 
        resc={l:float(((~b0)*v[l]).sum()) for l in v}; lost={l:float((b0*(1-v[l])).sum()) for l in v}
        gain={l:100*(v[l].mean()-b0.mean()) for l in v}
        bi=rng.integers(0,n,(NB,n))
        dif={}
        for l in ('Cost dual','Utilisation','Random'):
            dd=v['Criticality']-v[l]; bs=100*dd[bi].mean(1); dif[l]=(100*dd.mean(),)+ci(bs)
        gci=ci(100*v['Criticality'][bi].mean(1)-100*b0[bi].mean(1))
        rows.append(dict(net=nm,U=int(U),pct=3 if U==sorted(d.U.unique())[0] else 6,coll=coll,resc=resc,lost=lost,gain=gain,gci=gci,dif=dif,cap=cap,v=v,b0=b0))
# per-network table
f=lambda t:f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"
L=['| Network | Upgrade (% of arcs) | Collapse scenarios | Criticality: rescued (gain, pp [95% CI]) | Cost dual: rescued | Utilisation: rescued | Random: rescued (mean) | Criticality minus cost dual (pp) | Criticality minus utilisation (pp) | Criticality minus random (pp) | Capacity added (% of nominal): criticality / cost dual / utilisation |','|:--|--:|--:|:--|--:|--:|--:|:--|:--|:--|:--|']
for r in rows:
    L.append(f"| {r['net']} | {r['pct']} | {r['coll']} | {r['resc']['Criticality']:.0f} ({r['gain']['Criticality']:.1f} [{r['gci'][0]:.1f}, {r['gci'][1]:.1f}]) | {r['resc']['Cost dual']:.0f} | {r['resc']['Utilisation']:.0f} | {r['resc']['Random']:.1f} | {f(r['dif']['Cost dual'])} | {f(r['dif']['Utilisation'])} | {f(r['dif']['Random'])} | {r['cap']['Criticality']:.1f} / {r['cap']['Cost dual']:.1f} / {r['cap']['Utilisation']:.1f} |")
open('paper/x_dec_unc_net.md','w').write('\n'.join(L))
# pooled paired comparison across all rows: hierarchical bootstrap (scenarios within network x budget), plus counts
def pooled(rows,lab,sel=lambda r:True):
    rr=[r for r in rows if sel(r)]
    obs=np.mean([100*(r['v']['Criticality']-r['v'][lab]).mean() for r in rr])
    bs=[]
    for _ in range(NB):
        ix={}
        bs.append(np.mean([100*(r['v']['Criticality']-r['v'][lab])[ix.setdefault(r['net'],rng.integers(0,len(r['b0']),len(r['b0'])))].mean() for r in rr]))
    better=sum(r['dif'][lab][1]>0 for r in rr); worse=sum(r['dif'][lab][2]<0 for r in rr); tie=len(rr)-better-worse
    return obs,ci(bs),better,tie,worse,len(rr)
L=['| Comparison (criticality minus rule) | Network-budget cases | Mean difference in viability gain (pp) [95% CI] | Criticality better / indistinguishable / worse (case-level 95% CIs) |','|:--|--:|:--|:--|']
for grp,sel in (('all seven networks',lambda r:True),('four networks with several bottlenecks (family A)',lambda r:r['net'].startswith('A')),('three funnel networks (family B)',lambda r:r['net'].startswith('B')),('all, 3% upgrade only',lambda r:r['pct']==3)):
    for lab in ('Cost dual','Utilisation','Random'):
        o,c,b,t,w,n=pooled(rows,lab,sel); L.append(f"| {lab}, {grp} | {n} | {o:+.1f} [{c[0]:+.1f}, {c[1]:+.1f}] | {b} / {t} / {w} |")
open('paper/x_dec_unc.md','w').write('\n'.join(L)); print('\n'.join(L)); print(open('paper/x_dec_unc_net.md').read())
print('lost max',max(max(r['lost'].values()) for r in rows))

# ---- capacity-matched comparison ----
crow=[]
for nm,cs in NET:
    fn=f'results/decbootcap_{cs}.pkl'
    if not os.path.exists(fn): continue
    x=pd.read_pickle(fn); d=x['df']; base=x['base']; b0=base<=VT; n=len(base); Us=sorted(d.U.unique())
    for qi,U in enumerate(Us):
        g=d[d.U==U].set_index('rule'); v={r:(g.loc[r,'kap']<=VT).astype(float) for r in g.index}
        bi=rng.integers(0,n,(NB,n)); out=dict(net=nm,pct=(3,6)[qi],b0=b0,v=v)
        for r in ('oracle_lam','nominal_util'):
            dd=v['oracle_pi']-v[r]; bs=100*dd[bi].mean(1); out[r]=(100*dd.mean(),)+ci(bs)
        out['cap']={r:g.loc[r,'capshare'] for r in g.index}; out['narcs']={r:int(g.loc[r,'narcs']) for r in g.index}
        out['gain']={r:100*(v[r].mean()-b0.mean()) for r in v}
        crow.append(out)
if crow:
    L=['| Network | Upgrade (% of arcs, criticality rule) | Capacity added (% of nominal) | Arcs upgraded: criticality / cost dual / utilisation | Viability gain (pp): criticality / cost dual / utilisation | Criticality minus cost dual (pp) | Criticality minus utilisation (pp) |','|:--|--:|--:|:--|:--|:--|:--|']
    for r in crow:
        L.append(f"| {r['net']} | {r['pct']} | {r['cap']['oracle_pi']:.1f} / {r['cap']['oracle_lam']:.1f} / {r['cap']['nominal_util']:.1f} | {r['narcs']['oracle_pi']} / {r['narcs']['oracle_lam']} / {r['narcs']['nominal_util']} | {r['gain']['oracle_pi']:.1f} / {r['gain']['oracle_lam']:.1f} / {r['gain']['nominal_util']:.1f} | {f(r['oracle_lam'])} | {f(r['nominal_util'])} |")
    open('paper/x_dec_cap_net.md','w').write('\n'.join(L))
    def pooled2(lab,sel):
        rr=[r for r in crow if sel(r)]; obs=np.mean([100*(r['v']['oracle_pi']-r['v'][lab]).mean() for r in rr])
        bs=[]
        for _ in range(NB):
            ix={}; bs.append(np.mean([100*(r['v']['oracle_pi']-r['v'][lab])[ix.setdefault(r['net'],rng.integers(0,len(r['b0']),len(r['b0'])))].mean() for r in rr]))
        b=sum(r[lab][1]>0 for r in rr); w=sum(r[lab][2]<0 for r in rr); return obs,ci(bs),b,len(rr)-b-w,w,len(rr)
    L=['| Comparison at equal added capacity (criticality minus rule) | Network-budget cases | Mean difference in viability gain (pp) [95% CI] | Criticality better / indistinguishable / worse |','|:--|--:|:--|:--|']
    for grp,sel in (('all seven networks',lambda r:True),('family A',lambda r:r['net'].startswith('A')),('family B',lambda r:r['net'].startswith('B'))):
        for lab,nm2 in (('oracle_lam','Cost dual'),('nominal_util','Utilisation')):
            o,c,b,t,w,n=pooled2(lab,sel); L.append(f"| {nm2}, {grp} | {n} | {o:+.1f} [{c[0]:+.1f}, {c[1]:+.1f}] | {b} / {t} / {w} |")
    open('paper/x_dec_cap.md','w').write('\n'.join(L)); print('\n'.join(L)); print(open('paper/x_dec_cap_net.md').read())
