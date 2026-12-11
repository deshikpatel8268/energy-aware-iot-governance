import sys, time, pickle, numpy as np, os, json, zlib
from scipy.stats import pearsonr, spearmanr
import ssa
REP0=int(os.environ.get('REP0','0'))
ALIAS={'H1':'SSA:sm=auto,vf=1','H2':'SSA:xf=1,sm=auto,vf=1,v=0','AB':'AB'}
sa=lambda m: dict(kv.split('=') for kv in m.split(':',1)[1].split(',') if '=' in kv).get('sa') if m.startswith('SSA:') else None
SC=['viab','kap_mean','kap_q90','kap_q95','Z_mean','Z_q90','Z_cvar90']
def vec_metrics(est,tr,tag):
    o={}
    if est is None: return o
    e=np.asarray(est); t=np.asarray(tr)
    o[tag+'_pear']=pearsonr(e,t)[0] if e.std()>0 and t.std()>0 else np.nan
    o[tag+'_spear']=spearmanr(e,t)[0] if e.std()>0 else np.nan
    top=lambda x:set(np.argsort(-x,kind='stable')[:10]); o[tag+'_top10']=len(top(e)&top(t))/10
    o[tag+'_nl1']=np.abs(e-t).sum()/max(t.sum(),1e-12)
    o[tag+'_mass10']=t[np.argsort(-e,kind='stable')[:10]].sum()/max(np.sort(t)[-10:].sum(),1e-12)
    sup=t>1e-9*max(t.max(),1e-12); o[tag+'_spear_sup']=spearmanr(e[sup],t[sup])[0] if sup.sum()>3 and e[sup].std()>0 else np.nan
    return o
def record(c,res,B,method,rep,extra=None,evaluated=None,wall=None):
    r=dict(case=c.name,B=B,method=method,rep=rep)
    if extra: r.update(extra)
    tr=c.truth
    for k in SC:
        if k not in res: continue
        v=res[k]; est,lo,hi=(v if isinstance(v,tuple) else (v,np.nan,np.nan))
        r[k+'_est']=est; r[k+'_err']=(est-tr[k])
        r[k+'_rel']=100*abs(est-tr[k])/abs(tr[k]) if k!='viab' else 100*abs(est-tr[k])
        r[k+'_cov']=float(lo<=tr[k]<=hi) if not np.isnan(lo) else np.nan; r[k+'_wid']=(hi-lo) if not np.isnan(lo) else np.nan
    for key in ('lam','pi'):
        if key in res and res[key] is not None:
            e,se=res[key]; r.update(vec_metrics(e,tr[key],key))
            if se is not None:
                tt=tr[key]; z=1.96; ok=tt>1e-9*max(tt.max(),1); lo=e-z*se; hi=e+z*se
                r[key+'_cov']=float(np.mean((lo<=tt)[ok]&(tt<=hi)[ok])) if ok.any() else np.nan
    if evaluated is not None: r['lp_s']=c.tl[evaluated].sum()
    if wall is not None: r['wall']=wall
    return r

def run_case(spec,Bs,R,methods,msplit=0.5,seed=0,vec=True,out=None,index='kappa'):
    kind,n,sd,pop=spec; c=ssa.Case(kind,n,sd,pop); rows=[]
    print(c.name,'viable',c.v.mean(),'full LP time',round(c.full_time(),1),flush=True)
    for B in Bs:
        for rep in range(REP0,REP0+R):
            rng=lambda tag: np.random.default_rng([seed,B,rep,zlib.crc32(tag.encode())%(1<<20)])
            for meth in methods:
                t0=time.perf_counter(); rg=rng(ALIAS.get(sa(meth),meth) if sa(meth) else meth)
                if meth=='SSA' or meth.startswith('SSA:'):
                    opt=dict(index=index); ms=msplit; vv=vec
                    if meth.startswith('SSA:'):
                        for kv in meth[4:].split(','):
                            a,b=kv.split('='); 
                            if a=='ms': ms=float(b)
                            elif a=='H': opt['H']=int(b)
                            elif a=='index': opt['index']=b
                            elif a=='alloc': opt['alloc']=b
                            elif a=='X': opt['Xcols']=b
                            elif a=='srs': opt['srs']=bool(int(b))
                            elif a=='model': opt['use_model']=bool(int(b))
                            elif a=='v': vv=bool(int(b))
                            elif a=='sm': opt['sm']=b
                            elif a=='vs': opt['vs']=float(b)
                            elif a=='vf': opt['vf']=float(b)
                            elif a=='xf': opt['xfit']=bool(int(b))
                            elif a=='sa': pass
                    m=int(round(ms*B)); m=max(m,30) if ms>=0.25 else m; res=ssa.ssa_estimate(c,B,m,rg,vec=vv,**opt); ev=np.r_[res['_T1'],res['_D']['S']]
                    extra=dict(m=m); res.pop('_sur'); res.pop('_T1'); res.pop('_D')
                elif meth in ('GREG','GREGc'): res=ssa.greg_estimate(c,B,rg,crit=(meth=='GREGc')); ev=res.pop('_S'); extra=None
                elif meth=='MC': res=ssa.mc_estimate(c,B,rg); ev=None; extra=None
                elif meth=='KM': res=ssa.kmeans_estimate(c,B,rg); ev=None; extra=None
                elif meth.startswith('D1'): res=ssa.draft1_estimate(c,B,int(round(msplit*B)) if B>60 else B//2,rg,sm='auto' if meth=='D1+' else 'gb'); ev=None; extra=None
                elif meth.startswith('SO'): res=ssa.surrogate_only(c,B,rg,sm='auto' if meth=='SO+' else 'gb'); ev=None; extra=None
                elif meth=='FFS':
                    if rep>0: continue
                    sel,w=ssa.forward_selection(c,B); res=ssa.weighted_targets(c,sel,w); ev=sel; extra=None
                wall=time.perf_counter()-t0
                rows.append(record(c,res,B,meth,rep,extra,ev,wall))
        print(' done B',B,round(time.time()%1000),flush=True)
        if out: pickle.dump(rows,open(out,'wb'))
    return rows
if __name__=='__main__':
    kind,n,sd,pop=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); Bs=[int(x) for x in sys.argv[5].split(',')]; R=int(sys.argv[6]); methods=sys.argv[7].split(';')
    tag=sys.argv[8]; ms=float(sys.argv[9]) if len(sys.argv)>9 else 0.5; vec=(sys.argv[10]!='0') if len(sys.argv)>10 else True
    os.makedirs('results',exist_ok=True)
    run_case((kind,n,sd,pop),Bs,R,methods,msplit=ms,out=f'results/{kind}{n}s{sd}p{pop}_{tag}'+(f'.r{REP0}' if REP0 else '')+'.pkl',vec=vec)
