"""Draft-5 addition: 300-node results for ALL 20 instances at the 5% budget, with intervals that use the MILP incumbent and the
solver bound, so that excluding the unresolved instances cannot hide anything. Run after analyze2.py / analyze3.py."""
import json, numpy as np, pandas as pd
NUM = json.load(open('results/numbers.json'))
d = pd.concat([pd.read_csv('results/scale_n300.csv'), pd.read_csv('results/scale_n300b.csv')])
rules = [('dual','Static dual'),('util','Static util.'),('sdr4','SDR T=4'),('sdr8','SDR T=8'),('relax_round','Relax. rounding')]
out = {}
for fr in (0.05, 0.10):
    g = d[np.isclose(d.frac, fr)].sort_values('seed').copy()
    g['ben_inc'] = g.z0-g.milp_obj; g['ben_ub'] = g.z0-g.milp_bound
    for r,_ in rules:
        f = g.z0-g[r]; g[r+'_lo'] = 100*f/g.ben_ub; g[r+'_hi'] = 100*f/g.ben_inc
    out[fr] = g
    k = f'sc_all_{int(round(fr*100))}'
    NUM[k+'_n'] = len(g); NUM[k+'_unproven'] = int((g.milp_status!=0).sum()); NUM[k+'_maxgap'] = float(100*g.milp_gap.max())
    NUM[k+'_maxwidth'] = float(max((g[r+'_hi']-g[r+'_lo']).max() for r,_ in rules))
    for r,_ in rules:
        NUM[f'{k}_{r}_lo'] = float(g[r+'_lo'].mean()); NUM[f'{k}_{r}_hi'] = float(g[r+'_hi'].mean())
        NUM[f'{k}_{r}_unp_lo'] = float(g[g.milp_status!=0][r+'_lo'].mean()) if (g.milp_status!=0).any() else float('nan')
        NUM[f'{k}_{r}_unp_hi'] = float(g[g.milp_status!=0][r+'_hi'].mean()) if (g.milp_status!=0).any() else float('nan')
    # does the ordering of the rules change in any instance under the extreme intervals?
    NUM[k+'_sdr4_beats_dual_all'] = int(((g.sdr4_lo > g.dual_hi)).sum())
    NUM[k+'_sdr4_beats_util_all'] = int(((g.sdr4_lo > g.util_hi)).sum())
g = out[0.05]
f1 = lambda x: f'{x:.1f}'
hdr = ['Seed','MILP status','MILP gap (%)','Static dual','Static util.','SDR T=4','SDR T=8','Relax. rounding']
rows = []
for _,r in g.iterrows():
    cell = lambda k: (f1(r[k+'_lo']) if abs(r[k+'_hi']-r[k+'_lo'])<0.05 else f'{r[k+"_lo"]:.1f}–{r[k+"_hi"]:.1f}')
    rows.append([str(int(r.seed)), 'proven' if r.milp_status==0 else 'time limit', f'{100*r.milp_gap:.2f}'] + [cell(k) for k,_ in rules])
md = '| ' + ' | '.join(hdr) + ' |\n|' + '|'.join(['---']*len(hdr)) + '|\n' + '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows) + '\n'
open('tables/t_scale_all.md','w').write(md)
json.dump(NUM, open('results/numbers.json','w'), indent=1)
print(md); print({k:v for k,v in NUM.items() if k.startswith('sc_all_5') and 'unp' not in k})
print({k:v for k,v in NUM.items() if 'unp' in k and 'sc_all_5' in k})
