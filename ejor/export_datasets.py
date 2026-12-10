"""Export every instance used in the paper to files (frozen synthetic datasets), with a manifest and checksums.
All instances are synthetic (simulation-generated). Run once; the files then define the data for all later runs."""
import os; os.environ["EJOR_SOURCE"]="generate"
import json, hashlib, os, sys
import numpy as np, pandas as pd
from exp2 import *
OUT = 'datasets'
# family id -> (generator call, n, seeds, result files that use it)
FAM = {
 'base':        dict(gen='gen2', topo='base', slack=(1,4), sizes={70:range(20),150:range(20),300:range(20)},
                     used='base_*, regress_*, budget_*, diag_n70/n150, greedy_*, delta2/delta10, hetero, costenergy, costdegree, scale_n300(b), ext_*, mechanism'),
 'slack38':     dict(gen='gen2', topo='base', slack=(3,8), sizes={70:range(20),150:range(8)}, used='slack38_*'),
 'slack612':    dict(gen='gen2', topo='base', slack=(6,12), sizes={70:range(20)}, used='slack612_n70, diag_slack612_n70'),
 'ba':          dict(gen='gen2', topo='ba', slack=(1,4), sizes={150:range(10)}, used='topo_ba_n150'),
 'rgg':         dict(gen='gen2', topo='rgg', slack=(1,4), sizes={150:range(10)}, used='topo_rgg_n150'),
 'md':          dict(gen='gen3', ndest=2, demand='uniform', slack=(1,4), sizes={70:range(20)}, used='md_n70'),
 'hd':          dict(gen='gen3', ndest=1, demand='hetero',  slack=(1,4), sizes={70:range(20)}, used='hd_n70, diag_hd_n70'),
 'mdhd':        dict(gen='gen3', ndest=2, demand='hetero',  slack=(1,4), sizes={70:range(20),150:range(8)}, used='mdhd_n70, mdhd_n150'),
}
def build(fam, n, seed, k=4):
    F = FAM[fam]
    if F['gen'] == 'gen2': return gen2_generate(n, seed, k, F['slack'], F['topo'])
    return gen3_generate(n, seed, k, F['slack'], F['ndest'], F['demand'])
def to_record(fam, n, seed, k=4):
    arcs,e,b,c,u,w = build(fam,n,seed,k); m = len(arcs)
    costs = {name: cost_vector(name,arcs,e,n,seed).tolist() for name in ('unit','random','energy','degree')}
    ns = int((np.abs(b).sum(0)>0).sum())
    role = ['relay']*n
    F = FAM[fam]; ndest = F.get('ndest',1); ns_src = max(5,n//10)
    for i in range(ns_src): role[i]='source'
    for d in range(ndest): role[n-1-d]='destination'
    return dict(
        meta=dict(family=fam, nodes=n, seed=seed, services=k, arcs=m, synthetic=True,
                  generator=F['gen'], topology=F.get('topo','base'), slack=list(F['slack']),
                  destinations=ndest, demand=F.get('demand','uniform'),
                  note='Synthetic, simulation-generated instance. Arc cost = score[tail]*score[head]; capacity = witness load + slack.'),
        nodes=[dict(id=i, role=role[i], score=float(e[i])) for i in range(n)],
        arcs=dict(tail=[int(a[0]) for a in arcs], head=[int(a[1]) for a in arcs], cost=c.tolist(), capacity=u.tolist(),
                  witness_flow=w.tolist()),
        demand_injection_by_service=b.tolist(),
        upgrade_cost_models=costs)
if __name__ == '__main__':
    rows = []
    for fam,F in FAM.items():
        for n,seeds in F['sizes'].items():
            for s in seeds:
                iid = f'{fam}_n{n}_s{s:02d}'
                rec = to_record(fam,n,s)
                txt = json.dumps(rec, separators=(',',':'))
                path = f'{OUT}/instances/{iid}.json'; open(path,'w').write(txt)
                rows.append(dict(instance=iid, family=fam, nodes=n, seed=s, arcs=rec['meta']['arcs'],
                                 sha256=hashlib.sha256(txt.encode()).hexdigest(), used_by_results=F['used']))
    pd.DataFrame(rows).to_csv(f'{OUT}/manifest.csv', index=False); print(len(rows), 'instances')
