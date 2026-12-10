"""Experiment library for the EJOR revision (budgeted capacity expansion in multi-service networks).
Re-uses the instance generator and LP conventions of the authors' repository
(extended_analysis/ext_common.py) and extends them with: slack / topology / cost options,
an LP-relaxation bound, relaxation rounding, a dual-sum bound, knapsack budgets and
time-limited MILP records."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[v]='1'
import sys, time, csv, warnings
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, milp, LinearConstraint, Bounds, OptimizeWarning
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
import networkx as nx
warnings.filterwarnings('ignore', category=OptimizeWarning)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'authors_code'))
from ext_common import matrices, route, generate   # authors' code, unchanged

def opts(tl=600):
    return {'presolve':True,'threads':1,'time_limit':tl,'primal_feasibility_tolerance':1e-7,
            'dual_feasibility_tolerance':1e-7,'ipm_optimality_tolerance':1e-8}

def lp(c, eq, b, cap, u, method='highs-ds', tl=600):
    t = time.perf_counter()
    r = linprog(c, A_ub=cap, b_ub=u, A_eq=eq, b_eq=b, bounds=(0,None), method=method, options=opts(tl))
    return r, time.perf_counter()-t

def gen2_generate(n, seed, k=4, slack=(1,4), topo='base'):
    """topo='base', slack=(1,4) reproduces authors' generate() exactly (same RNG stream)."""
    rng = np.random.default_rng(seed+10000*n)
    ns = max(5, n//10); O = set(range(ns)); dest = n-1; rel = list(range(ns, n-1)); edges = set()
    def add(i,j): edges.add(tuple(sorted((int(i),int(j)))))
    nr = len(rel)
    if topo == 'base':
        for i,j in zip(rel, rel[1:]+rel[:1]): add(i,j)
        for i in range(ns):
            for j in rng.choice(rel,3,replace=False): add(i,j)
        for j in rng.choice(rel,4,replace=False): add(dest,j)
        while len(edges) < 3*n:
            i,j = rng.choice(rel,2,replace=False); add(i,j)
    elif topo == 'ba':      # scale-free backbone
        g = nx.barabasi_albert_graph(nr, 3, seed=int(rng.integers(1<<31)))
        for a,b_ in g.edges(): add(rel[a], rel[b_])
        for i in range(ns):
            for j in rng.choice(rel,3,replace=False): add(i,j)
        for j in rng.choice(rel,4,replace=False): add(dest,j)
    elif topo == 'rgg':     # random geometric backbone (spatial, high diameter), MST added for connectivity
        pts = rng.random((nr,2)); d = np.sqrt(((pts[:,None,:]-pts[None,:,:])**2).sum(-1))
        rad = np.sqrt(6.0/(np.pi*nr))
        for a in range(nr):
            for b_ in range(a+1,nr):
                if d[a,b_] <= rad: add(rel[a], rel[b_])
        mst = minimum_spanning_tree(sparse.csr_matrix(d)).tocoo()
        for a,b_ in zip(mst.row, mst.col): add(rel[a], rel[b_])
        for i in range(ns):
            for j in rng.choice(rel,3,replace=False): add(i,j)
        for j in rng.choice(rel,4,replace=False): add(dest,j)
    else: raise ValueError(topo)
    arcs = sorted((i,j) for a,b_ in edges for i,j in [(a,b_),(b_,a)] if j not in O and i!=dest)
    e = rng.integers(1,100,n).astype(float); e[dest]=1; b = np.zeros((k,n))
    for s in range(k): b[s,:ns] = rng.integers(1,6,ns); b[s,dest] = -sum(b[s,:ns])
    c = np.array([e[i]*e[j] for i,j in arcs])
    witness = np.array([route(n,arcs,rng.uniform(1,3,len(arcs)),b[s],dest) for s in range(k)])
    u = witness.sum(0) + rng.uniform(slack[0], slack[1], len(arcs))
    return arcs, e, b, c, u, witness

# ---------------------------------------------------------------- frozen datasets (default input)
# EJOR_SOURCE=frozen (default): instances are read from datasets/instances/*.json (the fixed synthetic datasets).
# EJOR_SOURCE=generate: instances are rebuilt from seeds by the generators (used only to build or validate the datasets).
def data_source(): return os.environ.get('EJOR_SOURCE', 'frozen')
def _frozen_family(topo, slack, ndest=1, demand='uniform', gen3=False):
    s = tuple(float(x) for x in slack)
    if gen3:
        if s != (1.0, 4.0): return None
        return {(2,'uniform'):'md', (1,'hetero'):'hd', (2,'hetero'):'mdhd'}.get((ndest, demand))
    if topo in ('ba','rgg'): return topo if s == (1.0, 4.0) else None
    if topo == 'base': return {(1.0,4.0):'base', (3.0,8.0):'slack38', (6.0,12.0):'slack612'}.get(s)
    return None
def _frozen(fam, n, seed, k):
    if fam is None or k != 4: raise FileNotFoundError('configuration is not part of the frozen datasets; set EJOR_SOURCE=generate')
    from datasets_lib import load_instance
    iid = f'{fam}_n{n}_s{seed:02d}'
    try: inst, _, _ = load_instance(iid)
    except FileNotFoundError: raise FileNotFoundError(f'{iid} is not in the frozen datasets; set EJOR_SOURCE=generate to build it from the seed')
    return inst
def gen2(n, seed, k=4, slack=(1,4), topo='base'):
    if data_source() == 'frozen': return _frozen(_frozen_family(topo, slack), n, seed, k)
    return gen2_generate(n, seed, k, slack, topo)

def duals(r): return np.maximum(0, -r.ineqlin.marginals)

def milp_portfolio(arcs,b,c,u,k,n,cost,budget,delta,tl,integral=True):
    """min routing cost s.t. capacity u+delta*y, sum(cost*y)<=budget. integral=False gives the LP relaxation."""
    m=len(arcs); inc,eq,cap=matrices(n,arcs,k); nx_=k*m
    cvec=np.r_[np.tile(c,k),np.zeros(m)]
    A_eq=sparse.hstack([eq,sparse.csr_matrix((eq.shape[0],m))]).tocsr()
    A_cap=sparse.hstack([cap,-delta*sparse.eye(m)]).tocsr()
    A_bud=sparse.csr_matrix(np.r_[np.zeros(nx_),cost][None,:])
    cons=[LinearConstraint(A_eq,b.ravel(),b.ravel()),LinearConstraint(A_cap,-np.inf,u),LinearConstraint(A_bud,-np.inf,budget)]
    integ=np.r_[np.zeros(nx_),np.ones(m) if integral else np.zeros(m)]
    t=time.perf_counter()
    r=milp(cvec,constraints=cons,integrality=integ,bounds=Bounds(np.zeros(nx_+m),np.r_[np.full(nx_,np.inf),np.ones(m)]),
           options={'time_limit':tl,'mip_rel_gap':1e-6,'presolve':True,'disp':False})
    return r,time.perf_counter()-t

def pick(score, cost, budget, chosen):
    """Greedy fill in decreasing score/cost order (ties by index); skips arcs that do not fit. Unit costs -> top-B."""
    ratio = np.where(chosen, -np.inf, score/cost)
    order = np.lexsort((np.arange(len(score)), -ratio)); rem = budget; out = []
    for a in order:
        if chosen[a] or ratio[a] == -np.inf: continue
        if cost[a] <= rem + 1e-9: out.append(a); rem -= cost[a]
        if rem < cost.min()-1e-9: break
    return np.array(out, int), rem

def evaluate(c,eq,bb,cap,u,k,ix,delta):
    uu=u.copy(); uu[ix]+=delta; r,_=lp(np.tile(c,k),eq,bb,cap,uu); assert r.success
    return r.fun

def sequential(c,eq,bb,cap,u,k,m,cost,budget,T,score='dual',delta=5.0):
    """Sequential re-pricing with T tranches. Returns (objective, #LP, seconds, chosen mask)."""
    uu=u.copy(); chosen=np.zeros(m,bool); t0=time.perf_counter(); nlp=0; carry=0.0
    for t in range(T):
        r,_=lp(np.tile(c,k),eq,bb,cap,uu); nlp+=1; assert r.success
        sc = duals(r) if score=='dual' else np.round(r.x.reshape(k,m).sum(0)/uu,12)
        # tiny index-based tie-breaker keeps ties deterministic
        ix,rem = pick(sc,cost,budget/T+carry,chosen); carry = rem if t<T-1 else 0.0
        chosen[ix]=True; uu[ix]+=delta
    r,_=lp(np.tile(c,k),eq,bb,cap,uu); nlp+=1; assert r.success
    return r.fun,nlp,time.perf_counter()-t0,chosen

def run_instance(n, seed, frac=(0.05,0.10), slack=(1,4), topo='base', delta=5.0, hetero=False,
                 Ts=(2,4), Tall_max=90, do_milp=True, tl=300, k=4, tag=''):
    arcs,e,b,c,u,w = gen2(n,seed,k,slack,topo); m=len(arcs); inc,eq,cap=matrices(n,arcs,k); bb=b.ravel()
    rng = np.random.default_rng(seed+777)
    cost = rng.uniform(1,3,m) if hetero else np.ones(m)
    r0,t0 = lp(np.tile(c,k),eq,bb,cap,u); assert r0.success
    z0=r0.fun; lam=duals(r0); util=np.round(r0.x.reshape(k,m).sum(0)/u,12)
    unc=sum(c@route(n,arcs,c,b[s],n-1) for s in range(k))
    rows=[]
    for f in frac:
        B=int(np.ceil(f*m)); budget = B*cost.mean() if hetero else float(B)
        row=dict(n=n,seed=seed,topo=topo,slack_lo=slack[0],slack_hi=slack[1],delta=delta,hetero=int(hetero),frac=f,B=B,m=m,
                 z0=z0,unc=unc,lp_seconds=t0,n_sat=int((util>=1-1e-7).sum()),n_pos_dual=int((lam>1e-9).sum()))
        # static rules
        for name,sc in (('dual',lam),('util',util)):
            ix,_=pick(sc,cost,budget,np.zeros(m,bool)); row[name]=evaluate(c,eq,bb,cap,u,k,ix,delta)
            row[name+'_dualsum']=float(delta*lam[ix].sum())      # first-order (dual-sum) predicted benefit of the set
        # dual-sum upper bound on the optimal benefit: greedy fractional knapsack on lam (valid because f(R)<=delta*sum lam)
        order=np.argsort(-lam/cost,kind='stable'); rem=budget; ds=0.0
        for a in order:
            if rem<=0: break
            take=min(1.0,rem/cost[a]); ds+=take*lam[a]; rem-=take*cost[a]
        row['dualsum_bound_benefit']=float(delta*ds)
        # sequential re-pricing
        for T in Ts:
            row[f'sdr{T}'],row[f'sdr{T}_lps'],row[f'sdr{T}_sec'],ch=sequential(c,eq,bb,cap,u,k,m,cost,budget,T,'dual',delta)
            row[f'sdr{T}_dualsum']=float(delta*lam[ch].sum())
        if B<=Tall_max and not hetero:
            row['sdrB'],row['sdrB_lps'],row['sdrB_sec'],_=sequential(c,eq,bb,cap,u,k,m,cost,budget,B,'dual',delta)
        row['sutil4'],_,_,_=sequential(c,eq,bb,cap,u,k,m,cost,budget,4,'util',delta)
        # LP relaxation (bound) and rounding heuristic
        rr,tr=milp_portfolio(arcs,b,c,u,k,n,cost,budget,delta,tl,integral=False)
        if rr.x is not None:
            y=rr.x[k*m:]; row['relax_bound']=rr.fun; row['relax_sec']=tr
            ix,_=pick(y+1e-9*lam/max(lam.max(),1e-12),cost,budget,np.zeros(m,bool))   # rank by y, ties by dual
            row['relax_round']=evaluate(c,eq,bb,cap,u,k,ix,delta)
        if do_milp:
            rm,tm=milp_portfolio(arcs,b,c,u,k,n,cost,budget,delta,tl,integral=True)
            row['milp_status']=rm.status; row['milp_sec']=tm
            row['milp_obj']=rm.fun if rm.x is not None else np.nan
            row['milp_bound']=getattr(rm,'mip_dual_bound',np.nan); row['milp_gap']=getattr(rm,'mip_gap',np.nan)
        rows.append(row)
    return rows

def save(path, rows):
    import pandas as pd
    pd.DataFrame(rows).to_csv(path, index=False)
