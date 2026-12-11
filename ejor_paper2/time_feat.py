import time, numpy as np, pandas as pd, ssa
rows=[]
for spec in [('A',70,0,0),('A',150,0,0),('A',300,0,0),('A',70,2,0),('A',150,1,0),('B',70,0,0),('B',150,0,0),('B',300,0,0),('C',500,0,0)]:
    c=ssa.Case(*spec); t=time.perf_counter(); c.build_features(); dt=time.perf_counter()-t
    rows.append(dict(case=c.name,P=c.P,feat_s=dt)); print(rows[-1],flush=True)
pd.DataFrame(rows).to_pickle('results/feat_time.pkl')
