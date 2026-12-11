import pandas as pd,numpy as np,glob
fs=sorted(glob.glob('results/screen2_*.pkl')); d=pd.concat([pd.read_pickle(f) for f in fs]); d['fam']=d.case.str[0]
FN={'draft_desc':'aggregate','full_desc':'full','crit_desc':'full + criticality'}; MN={'clf@0.5':'classifier at 0.5','clf+conformal':'classifier + conformal ($\\alpha=0.05$)','kappa+conformal':'$\\hat\\kappa$ + conformal ($\\alpha=0.05$)','kappa@1':'$\\hat\\kappa>1$'}
g=d.groupby(['fam','case','m','feat','method'])[['recall','fpr']].mean().reset_index().groupby(['fam','m','feat','method'])[['recall','fpr']].mean()
L=['| $m$ | Descriptors | Rule | Recall A | False alarms A | Recall B | False alarms B |','|--:|:----|:----------------|--:|--:|--:|--:|']
for m in (60,150):
    for f in ['draft_desc','full_desc','crit_desc']:
        for me in ['clf@0.5','clf+conformal','kappa+conformal','kappa@1']:
            try: v=[g.loc[(fam,m,f,me),k] for fam in 'AB' for k in ('recall','fpr')]
            except KeyError: continue
            L.append(f"| {m} | {FN[f]} | {MN[me]} | "+' | '.join(f"{x:.2f}" for x in v)+' |')
open('paper/x_screen.md','w').write('\n'.join(L)); print('\n'.join(L)); print(d.groupby('case').rep.nunique().to_dict())
