"""Check the frozen files: (1) loaded arrays equal the generator output exactly; (2) the LP optimum recomputed from the
file equals z0 recorded in the original result files; (3) checksums match the manifest."""
import os; os.environ["EJOR_SOURCE"]="generate"
import hashlib, json, numpy as np, pandas as pd, sys
from exp2 import *
from export_datasets import FAM, build
from datasets_lib import load_instance
man = pd.read_csv('datasets/manifest.csv'); bad = []
# result files per family for the z0 comparison
RES = {'base':['base_n70','base_n150','scale_n300','scale_n300b'], 'slack38':['slack38_n70','slack38_n150'], 'slack612':['slack612_n70'],
       'ba':['topo_ba_n150'], 'rgg':['topo_rgg_n150'], 'md':['md_n70'], 'hd':['hd_n70'], 'mdhd':['mdhd_n70','mdhd_n150']}
z0rec = {}
for fam,fs in RES.items():
    for f in fs:
        d = pd.read_csv(f'results/{f}.csv').drop_duplicates(['n','seed'])
        for _,r in d.iterrows(): z0rec[(fam,int(r.n),int(r.seed))] = r.z0
nchk = 0; maxrel = 0.0; nz = 0
for _,r in man.iterrows():
    txt = open(f'datasets/instances/{r.instance}.json').read()
    if hashlib.sha256(txt.encode()).hexdigest() != r.sha256: bad.append(('sha',r.instance))
    (arcs,e,b,c,u,w),costs,meta = load_instance(r.instance)
    ga,ge,gb,gc,gu,gw = build(r.family, int(r.nodes), int(r.seed))
    ok = arcs==list(ga) and np.array_equal(e,ge) and np.array_equal(b,gb) and np.array_equal(c,gc) and np.array_equal(u,gu) and np.array_equal(w,gw)
    if not ok: bad.append(('arrays',r.instance))
    nchk += 1
    key = (r.family,int(r.nodes),int(r.seed))
    if key in z0rec:
        m = len(arcs); inc,eq,cap = matrices(int(r.nodes),arcs,4)
        rr,_ = lp(np.tile(c,4),eq,b.ravel(),cap,u); rel = abs(rr.fun-z0rec[key])/abs(z0rec[key]); maxrel = max(maxrel,rel); nz += 1
        if rel > 1e-9: bad.append(('z0',r.instance,rel))
res = dict(instances_checked=nchk, z0_compared=nz, max_rel_diff_z0=maxrel, problems=bad)
json.dump(res, open('datasets/verification_datasets.json','w'), indent=1); print(res)
