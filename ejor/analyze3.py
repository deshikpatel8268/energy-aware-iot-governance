"""Draft-4 additions to the analysis: budget-to-support diagnostic and greedy-fallback frequency. Run after analyze2.py."""
import json, numpy as np, pandas as pd
NUM = json.load(open('results/numbers.json'))
d = pd.concat([pd.read_csv('results/budget_n70.csv'), pd.read_csv('results/budget_n150.csv')]); d = d[d.milp_status==0].copy()
d['opt'] = d.z0-d.milp_obj
for c in ['dual','sdr4','relax_round','util']: d[c+'_s'] = 100*(d.z0-d[c])/d.opt
d['ratio'] = d.B/d.n_pos_dual
bins = [('B/k < 0.8', d.ratio<0.8), ('0.8 ≤ B/k < 1.5', (d.ratio>=0.8)&(d.ratio<1.5)), ('B/k ≥ 1.5', d.ratio>=1.5)]
rows = []
f1 = lambda x: f'{x:.1f}'
for i,(lab,mask) in enumerate(bins):
    g = d[mask]
    rows.append([lab, str(len(g)), f1(g.dual_s.mean()), f1(g.util_s.mean()), f1(g.sdr4_s.mean()), f1(g.sdr4_s.min()), f1(g.relax_round_s.mean())])
    NUM[f'rat{i}_n'] = len(g); NUM[f'rat{i}_dual'] = g.dual_s.mean(); NUM[f'rat{i}_sdr4'] = g.sdr4_s.mean(); NUM[f'rat{i}_sdr4min'] = g.sdr4_s.min(); NUM[f'rat{i}_rr'] = g.relax_round_s.mean()
    NUM[f'rat{i}_short4'] = 100-g.sdr4_s.mean(); NUM[f'rat{i}_shortmax4'] = 100-g.sdr4_s.min()
NUM['rat_total'] = len(d)
hdr = ['Budget-to-support ratio','Instance-budget pairs','Static dual','Static util.','SDR T=4','SDR T=4, worst case','Relax. rounding']
md = '| ' + ' | '.join(hdr) + ' |\n|' + '|'.join(['---']*len(hdr)) + '|\n' + '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows) + '\n'
open('tables/t_ratio.md','w').write(md)
gf = pd.read_csv('results/greedy_fallback_n70.csv')
NUM['gf_n'] = len(gf); NUM['gf_steps'] = int(gf.steps.sum()); NUM['gf_fb'] = int(gf.fallback_steps.sum()); NUM['gf_fb_share'] = 100*gf.fallback_steps.sum()/gf.steps.sum(); NUM['gf_inst_any'] = int((gf.fallback_steps>0).sum())
# does the replay equal the stored greedy results (10% budget)?
g0 = pd.read_csv('results/greedy_n70.csv'); g0 = g0[np.isclose(g0.frac,0.10)].set_index('seed')
NUM['gf_maxdiff'] = float(max(abs(g0.loc[r.seed,'greedy']-r.final_obj)/abs(r.final_obj) for _,r in gf.iterrows()))
json.dump(NUM, open('results/numbers.json','w'), indent=1); print(md); print({k:v for k,v in NUM.items() if k.startswith('gf_')})
