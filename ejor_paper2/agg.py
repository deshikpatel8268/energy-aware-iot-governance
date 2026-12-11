import pickle,glob,pandas as pd,numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
def load(tag):
    out=[]
    for f in sorted(glob.glob(f'results/*_{tag}.pkl')+glob.glob(f'results/*_{tag}.r*.pkl')): out+=pickle.load(open(f,'rb'))
    return pd.DataFrame(out)
if __name__=='__main__':
    e1=load('e1')
    cols=['viab_rel','kap_mean_rel','kap_q95_rel','Z_mean_rel','Z_q90_rel','Z_cvar90_rel']
    for cs,g in e1.groupby('case'):
        print('=====',cs, g.rep.max()+1,'reps'); print(g.groupby('method')[cols].mean().round(2))
        print(g.groupby('method')[[c.replace('_rel','_cov') for c in cols]].mean().round(2).dropna(how='all'))
