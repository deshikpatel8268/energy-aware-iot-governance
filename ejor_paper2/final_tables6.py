"""Boundary-condition table: criticality diagnostics (n_eff, criticality mass of the links chosen by each rule, rescue bound) against realised upgrade gains of the oracle maps."""
import numpy as np,pandas as pd,glob,os
P='paper/'
bt=pd.read_pickle('results/bound_table.pkl').set_index('net')
NET=[('A-70','A70s0','dec2_A70s0'),('A-150','A150s0','dec2_A150s0'),('A-70b','A70s2','dec3_A70s2'),('A-150b','A150s1','dec3_A150s1'),('B-70','B70','dec2_B70'),('B-150','B150','dec2_B150'),('B-300','B300','dec3_B300')]
L=['| Network | $n_{\\mathrm{eff}}$ | Upgrade (% of arcs) | $C_k$, criticality | $C_k$, cost dual | Criticality: bound / gain | Cost dual: bound / gain | Utilisation: gain | Random: gain |','|:----|----:|----:|----:|----:|:----:|:----:|----:|----:|']
for nm,cs,f in NET:
    fn=f'results/{f}.pkl'
    if not os.path.exists(fn): continue
    d=pd.read_pickle(fn); Us=sorted(d.U.unique()); b=bt.loc[nm]
    for q,U in zip((3,6),Us):
        g=d[(d.U==U)]; gm=lambda r: g[g.rule==r].viab_gain.mean()
        L.append(f"| {nm} | {b.neff:.1f} | {q} | {b[f'Cpi{q}']:.2f} | {b[f'Clam{q}']:.2f} | {b[f'ub_pi{q}']:.1f} / {gm('oracle_pi'):.1f} | {b[f'ub_lam{q}']:.1f} / {gm('oracle_lam'):.1f} | {gm('nominal_util'):.1f} | {gm('random'):.1f} |")
open(P+'x_bound.md','w').write('\n'.join(L)); print('\n'.join(L))
