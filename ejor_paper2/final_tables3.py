import pandas as pd,numpy as np,glob
P='paper/'
NM={'A70s0':'A-70','A150s0':'A-150','B70':'B-70','B150':'B-150'}
RN=[('oracle_pi','Planning-half criticality $\\pi$ (all 1,000 scenarios)'),('oracle_lam','Planning-half cost dual $\\lambda$ (all 1,000)'),('nominal_util','Mean nominal utilisation'),('random','Random links'),('ssa_pi','SSE $\\pi$'),('ssa_lam','SSE $\\lambda$'),('mc_pi','Monte Carlo $\\pi$'),('mc_lam','Monte Carlo $\\lambda$'),('km_pi','$k$-means $\\pi$'),('km_lam','$k$-means $\\lambda$')]
L=['| Network | Links upgraded (small / large) | Rule | Viability gain, small (pts) | Viability gain, large (pts) | $\\kappa^*$ reduction, small | $\\kappa^*$ reduction, large |','|:--|:--|:----------------|--:|--:|--:|--:|']
for c in ['A70s0','A150s0','B70','B150']:
    d=pd.read_pickle(f'results/dec2_{c}.pkl'); Us=sorted(d.U.unique()); R=d[d.rep>=0].rep.nunique()
    g=d.groupby(['rule','U'])[['viab_gain','kappa_drop']].mean()
    for k,(r,n) in enumerate(RN):
        v=[g.loc[(r,u),'viab_gain'] for u in Us]; kk=[g.loc[(r,u),'kappa_drop'] for u in Us]
        L.append(f"| {NM[c]+f' ({R} rep.)' if k==0 else ''} | {f'{Us[0]} / {Us[1]}' if k==0 else ''} | {n} | {v[0]:.1f} | {v[1]:.1f} | {kk[0]:.3f} | {kk[1]:.3f} |")
open(P+'x_dec.md','w').write('\n'.join(L)); print('\n'.join(L))
