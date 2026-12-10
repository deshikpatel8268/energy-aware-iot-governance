"""Second-round experiment library (EJOR revision 2).
Adds to exp_lib: multi-destination / heterogeneous-demand generator, structured upgrade-cost models,
true marginal-gain greedy, dual-face (optimal dual set) diagnostics, interior-point duals, and a general runner.
exp_lib.run_instance is untouched, so round-1 results remain reproducible."""
from exp_lib import *
from exp_lib import _frozen, _frozen_family, data_source
from scipy.optimize import linprog as _linprog

# ------------------------------------------------------------------ generators
def gen3_generate(n, seed, k=4, slack=(1,4), ndest=2, demand='uniform'):
    """Base-family generator with `ndest` destinations (nodes n-1, n-2, ...) and optional heterogeneous demands.
    demand='uniform' : integer U{1..5} per source and service (as in the base family)
    demand='hetero'  : service multipliers (1,1,2,3); each source is inactive for a service w.p. 0.3."""
    rng = np.random.default_rng(seed + 10000*n + 5)
    ns = max(5, n//10); O = set(range(ns)); dests = [n-1-d for d in range(ndest)]; rel = list(range(ns, n-ndest)); edges = set()
    def add(i,j): edges.add(tuple(sorted((int(i),int(j)))))
    for i,j in zip(rel, rel[1:]+rel[:1]): add(i,j)
    for i in range(ns):
        for j in rng.choice(rel,3,replace=False): add(i,j)
    for d in dests:
        for j in rng.choice(rel,4,replace=False): add(d,j)
    while len(edges) < 3*n:
        i,j = rng.choice(rel,2,replace=False); add(i,j)
    D = set(dests)
    arcs = sorted((i,j) for a,b_ in edges for i,j in [(a,b_),(b_,a)] if j not in O and i not in D)
    e = rng.integers(1,100,n).astype(float)
    for d in dests: e[d] = 1
    b = np.zeros((k,n)); mult = (1,1,2,3)
    part = []   # per service: list of (b_partial, dest)
    for s in range(k):
        dem = rng.integers(1,6,ns).astype(float)
        if demand == 'hetero':
            dem = dem*mult[s%4]*(rng.random(ns) > 0.3)
            if dem.sum() == 0: dem[0] = mult[s%4]
        asg = rng.choice(dests, ns) if ndest > 1 else np.full(ns, dests[0])
        for d in dests:
            bp = np.zeros(n); bp[:ns] = np.where(asg == d, dem, 0.0); bp[d] = -bp[:ns].sum()
            b[s] += bp; part.append((s,bp,d))
    c = np.array([e[i]*e[j] for i,j in arcs])
    witness = np.zeros((k,len(arcs)))
    for s,bp,d in part:
        if bp[:ns].sum() > 0: witness[s] += route(n,arcs,rng.uniform(1,3,len(arcs)),bp,d)
    u = witness.sum(0) + rng.uniform(slack[0], slack[1], len(arcs))
    return arcs, e, b, c, u, witness

def gen3(n, seed, k=4, slack=(1,4), ndest=2, demand='uniform'):
    if data_source() == 'frozen': return _frozen(_frozen_family('base', slack, ndest, demand, gen3=True), n, seed, k)
    return gen3_generate(n, seed, k, slack, ndest, demand)

def cost_vector(model, arcs, e, n, seed):
    m = len(arcs); a = np.asarray(arcs)
    if model == 'unit': return np.ones(m)
    if model == 'random': return np.random.default_rng(seed+777).uniform(1,3,m)
    if model == 'energy':     # arcs touching poorly conditioned nodes cost more (1..3)
        s = e[a[:,0]] + e[a[:,1]]; return 1 + 2*(s - s.min())/(s.max()-s.min())
    if model == 'degree':     # arcs between high-degree (hub) nodes cost more (1..3)
        deg = np.bincount(a[:,0], minlength=n) + np.bincount(a[:,1], minlength=n)
        s = deg[a[:,0]] + deg[a[:,1]]; return 1 + 2*(s - s.min())/(s.max()-s.min())
    raise ValueError(model)

# ------------------------------------------------------------------ dual-face diagnostics
def dual_face_intervals(c,eq,bb,cap,u,k,m,z0,cand):
    """For each candidate arc a, min and max of the capacity dual lambda_a over the optimal dual face D(u)."""
    nrow = eq.shape[0]
    A_ub = sparse.vstack([sparse.hstack([eq.T, -cap.T]),
                          sparse.csr_matrix(np.r_[-bb, u][None,:])]).tocsr()
    tol = 1e-11*max(1.0, abs(z0))
    b_ub = np.r_[np.tile(c,k), -(z0 - tol)]
    bounds = [(None,None)]*nrow + [(0,None)]*m
    lo = np.zeros(m); hi = np.zeros(m)
    for a in cand:
        obj = np.zeros(nrow+m); obj[nrow+a] = 1
        r1 = _linprog(obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
        r2 = _linprog(-obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
        lo[a] = max(0.0, r1.fun) if r1.status == 0 else np.nan
        hi[a] = -r2.fun if r2.status == 0 else np.nan
    return lo, hi

def ipm_duals(c,eq,bb,cap,u,k):
    r = _linprog(np.tile(c,k), A_ub=cap, b_ub=u, A_eq=eq, b_eq=bb, bounds=(0,None), method='highs-ipm', options=opts(600))
    assert r.success; return duals(r), r.fun

# ------------------------------------------------------------------ true marginal-gain greedy
def greedy_true(c,eq,bb,cap,u,k,m,Bmax,checkpoints,delta):
    """At each step, evaluate every capacity-binding arc by re-solving the LP; take the best.
    (Arcs with slack capacity have zero first-step gain, so restricting candidates is exact up to ties.)
    Returns {B: objective} for B in checkpoints, #LPs, seconds."""
    uu = u.copy(); chosen = np.zeros(m,bool); t0 = time.perf_counter(); nlp = 0; out = {}
    for step in range(1, Bmax+1):
        r,_ = lp(np.tile(c,k),eq,bb,cap,uu); nlp += 1
        lam = duals(r); util = r.x.reshape(k,m).sum(0)/uu
        cand = [a for a in np.flatnonzero((util >= 1-1e-7) & ~chosen)]
        best = None; bestobj = r.fun - 1e-9
        for a in cand:
            uu[a] += delta; r2,_ = lp(np.tile(c,k),eq,bb,cap,uu); uu[a] -= delta; nlp += 1
            if r2.success and r2.fun < bestobj - 1e-9: best, bestobj = a, r2.fun
        if best is None:      # no single arc helps: fall back to the largest dual (possible complement)
            order = [a for a in np.argsort(-lam, kind='stable') if not chosen[a]]
            best = order[0]
        chosen[best] = True; uu[best] += delta
        if step in checkpoints:
            rr,_ = lp(np.tile(c,k),eq,bb,cap,uu); nlp += 1; out[step] = rr.fun
    return out, nlp, time.perf_counter()-t0

# ------------------------------------------------------------------ general runner
def run2(n, seed, fracs=(0.05,0.10), slack=(1,4), delta=5.0, costmodel='unit', gen='base', ndest=1, demand='uniform',
         Ts=(1,2,4,8,16,32), tall_max=0, do_milp=True, tl=300, k=4, diag=False, greedy=False, greedy_max=0.10):
    if gen == 'base': arcs,e,b,c,u,w = gen2(n,seed,k,slack,'base')
    elif gen in ('ba','rgg'): arcs,e,b,c,u,w = gen2(n,seed,k,slack,gen)
    else: arcs,e,b,c,u,w = gen3(n,seed,k,slack,ndest,demand)
    m = len(arcs); inc,eq,cap = matrices(n,arcs,k); bb = b.ravel()
    cost = cost_vector(costmodel, arcs, e, n, seed)
    r0,t0 = lp(np.tile(c,k),eq,bb,cap,u); assert r0.success
    z0 = r0.fun; lam = duals(r0); util = np.round(r0.x.reshape(k,m).sum(0)/u,12)
    extra = {}
    if diag:
        td = time.perf_counter(); cand = np.flatnonzero(util >= 1-1e-7)
        lo,hi = dual_face_intervals(c,eq,bb,cap,u,k,m,z0,cand); extra['diag_sec'] = time.perf_counter()-td
        lam_ip,zip_ = ipm_duals(c,eq,bb,cap,u,k)
        amb = (hi-lo) > 1e-4*max(1.0,lam.max())
        extra.update(n_cand=len(cand), n_ambig=int(amb[cand].sum()), max_width=float(np.nanmax((hi-lo)[cand])) if len(cand) else 0.0)
    rows = []; gres = {}
    if greedy:
        Bm = int(np.ceil(greedy_max*m)); cps = {int(np.ceil(f*m)) for f in fracs if f <= greedy_max+1e-12}
        gres, g_lps, g_sec = greedy_true(c,eq,bb,cap,u,k,m,Bm,cps,delta)
    for f in fracs:
        B = int(np.ceil(f*m)); budget = float(B)*(cost.mean() if costmodel != 'unit' else 1.0)
        row = dict(n=n,seed=seed,gen=gen,ndest=ndest,demand=demand,costmodel=costmodel,slack_lo=slack[0],slack_hi=slack[1],delta=delta,
                   frac=f,B=B,m=m,z0=z0,lp_seconds=t0,n_sat=int((util>=1-1e-7).sum()),n_pos_dual=int((lam>1e-9).sum()),**extra)
        for name,sc in (('dual',lam),('util',util),('dualutil',lam+1e-9*max(lam.max(),1.0)*util)):
            ix,_ = pick(sc,cost,budget,np.zeros(m,bool)); row[name] = evaluate(c,eq,bb,cap,u,k,ix,delta)
            row[name+'_dualsum'] = float(delta*lam[ix].sum())
            if name == 'dual': row['dual_n_zero'] = int((lam[ix] <= 1e-9).sum())   # selected arcs outside the positive-dual support
        order = np.argsort(-lam/cost,kind='stable'); rem = budget; ds = 0.0
        for a in order:
            if rem <= 0: break
            take = min(1.0,rem/cost[a]); ds += take*lam[a]; rem -= take*cost[a]
        row['dualsum_bound_benefit'] = float(delta*ds)
        if diag:
            for nm,sc in (('dual_ipm',lam_ip),('dual_lo',lo),('dual_hi',hi),('dual_mid',(lo+hi)/2)):
                sc = np.nan_to_num(sc); ix,_ = pick(sc,cost,budget,np.zeros(m,bool)); row[nm] = evaluate(c,eq,bb,cap,u,k,ix,delta)
            ixs = {}
            for nm,sc in (('s',lam),('i',lam_ip),('l',lo),('h',hi)):
                ix,_ = pick(np.nan_to_num(sc),cost,budget,np.zeros(m,bool)); ixs[nm] = set(int(i) for i in ix)
            jac = lambda A,Bs: len(A&Bs)/max(1,len(A|Bs))
            row['jac_simplex_ipm'] = jac(ixs['s'],ixs['i']); row['jac_lo_hi'] = jac(ixs['l'],ixs['h']); row['jac_simplex_lo'] = jac(ixs['s'],ixs['l'])
        for T in Ts:
            if T > B: continue
            row[f'sdr{T}'],row[f'sdr{T}_lps'],row[f'sdr{T}_sec'],_ = sequential(c,eq,bb,cap,u,k,m,cost,budget,T,'dual',delta)
        if B <= tall_max and costmodel == 'unit':
            row['sdrB'],row['sdrB_lps'],row['sdrB_sec'],_ = sequential(c,eq,bb,cap,u,k,m,cost,budget,B,'dual',delta)
        row['sutil4'],_,_,_ = sequential(c,eq,bb,cap,u,k,m,cost,budget,min(4,B),'util',delta)
        if B in gres: row['greedy'] = gres[B]; row['greedy_lps'] = g_lps; row['greedy_sec'] = g_sec
        rr,tr = milp_portfolio(arcs,b,c,u,k,n,cost,budget,delta,tl,integral=False)
        if rr.x is not None:
            y = rr.x[k*m:]; row['relax_bound'] = rr.fun; row['relax_sec'] = tr
            row['relax_n_frac'] = int(((y>1e-6)&(y<1-1e-6)).sum()); row['relax_n_pos'] = int((y>1e-6).sum())
            ix,_ = pick(y+1e-9*lam/max(lam.max(),1e-12),cost,budget,np.zeros(m,bool)); row['relax_round'] = evaluate(c,eq,bb,cap,u,k,ix,delta)
        if do_milp:
            rm,tm = milp_portfolio(arcs,b,c,u,k,n,cost,budget,delta,tl,integral=True)
            row['milp_status'] = rm.status; row['milp_sec'] = tm; row['milp_obj'] = rm.fun if rm.x is not None else np.nan
            row['milp_bound'] = getattr(rm,'mip_dual_bound',np.nan); row['milp_gap'] = getattr(rm,'mip_gap',np.nan)
        rows.append(row)
    return rows
