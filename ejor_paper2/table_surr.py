"""Table 4: held-out R^2 of the surrogates at m=54 (mean over replications) from results/surr_test.pkl."""
import pandas as pd
d=pd.read_pickle('results/surr_test.pkl'); d=d[d.m==54]
NM={'A70s0':'A-70','A150s0':'A-150','B70':'B-70','B150':'B-150'}
LAB={'base':'Boosting, base descriptors','lin':'Linear base + boosting','pi':'Boosting + criticality descriptors','pi+lin':'Linear base + boosting + criticality descriptors'}
L=['| Network | Surrogate | Held-out $R^2$ of $\\hat\\kappa$ | Held-out $R^2$ of $\\hat Z$ | RMSE of $\\hat\\kappa$ on the top-20% scenarios |','|:----|:-----------------------------|------:|------:|------:|']
for c in NM:
    for v in LAB:
        g=d[(d.case==c)&(d['var']==v)][['r2k','r2z','tailrmse']].mean()
        L.append(f"| {NM[c]} | {LAB[v]} | {g.r2k:.3f} | {g.r2z:.3f} | {g.tailrmse:.3f} |")
open('paper/x_surr.md','w').write('\n'.join(L)); print('\n'.join(L))
