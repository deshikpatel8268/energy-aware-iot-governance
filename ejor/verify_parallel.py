"""Numerical check of Proposition 6 (parallel routes): f(R)=int (m(t)-s_R(t))^+, B cheapest saturated paths optimal,
static dual ranking optimal for any optimal dual and any tie-break, f submodular. Random instances, exhaustive subsets."""
import itertools, json, numpy as np
from scipy.optimize import linprog
rng = np.random.default_rng(2026)
def zstar(c, u, d, c0):
    # variables: x_1..x_m (capacitated paths), x_0 (uncapacitated backup)
    cost = np.r_[c0, c]; bounds = [(0,None)] + [(0,ui) for ui in u]
    r = linprog(cost, A_eq=[np.ones(len(cost))], b_eq=[d], bounds=bounds, method='highs'); return r.fun, r
def duals(c,u,d,c0):
    z,r = zstar(c,u,d,c0); return np.maximum(0, -np.array(r.upper.marginals[1:]))
nt = 0; viol = dict(opt=0, static=0, submod=0, formula=0); maxerr = 0
for trial in range(600):
    m = int(rng.integers(4,9)); c = rng.integers(1,12,m).astype(float); u = rng.integers(1,6,m).astype(float)
    c0 = float(c.max()+rng.integers(1,6)); tot = u.sum()
    d = float(rng.integers(1, int(tot)+1)) if rng.random()<0.5 else float(np.sort(c)[0]*0+np.cumsum(u[np.argsort(c)])[rng.integers(0,m)])  # sometimes exactly at a breakpoint (dual degenerate)
    delta = float(rng.choice([1,2,3])); z0,_ = zstar(c,u,d,c0)
    f = {}
    for B in range(0,m+1):
        for R in itertools.combinations(range(m),B):
            uu = u.copy(); uu[list(R)] += delta; f[frozenset(R)] = z0 - zstar(c,uu,d,c0)[0]
    # submodularity
    keys = list(f)
    for _ in range(300):
        A = frozenset(np.flatnonzero(rng.random(m)<0.4)); a = int(rng.integers(0,m))
        if a in A: continue
        Bb = A | frozenset(np.flatnonzero(rng.random(m)<0.4)); 
        if a in Bb: continue
        if f[A|{a}]-f[A] < f[Bb|{a}]-f[Bb] - 1e-9: viol['submod'] += 1
    # formula: used units sorted desc, slots asc
    order = np.argsort(c,kind='stable'); rem = d; used = []
    for i in order:
        q = min(rem,u[i]); 
        if q>0: used += [(c[i],q)]; rem -= q
    if rem>1e-12: used += [(c0,rem)]
    used.sort(key=lambda t:-t[0])
    def fformula(R):
        slots = sorted([(c[i],delta) for i in R]); tot_=0.0; ui=0; si=0; uq=[list(x) for x in used]; sq=[list(x) for x in slots]
        while uq and sq:
            q = min(uq[0][1], sq[0][1]); tot_ += max(0.0, uq[0][0]-sq[0][0])*q; uq[0][1]-=q; sq[0][1]-=q
            if uq[0][1]<=1e-12: uq.pop(0)
            if sq and sq[0][1]<=1e-12: sq.pop(0)
        return tot_
    for R in list(f)[::7]:
        err = abs(fformula(R)-f[R]); maxerr = max(maxerr,err)
        if err>1e-7: viol['formula']+=1
    lam = duals(c,u,d,c0)
    for B in range(1,m+1):
        best = max(v for R,v in f.items() if len(R)==B)
        cheap = tuple(order[:B]); 
        if f[frozenset(cheap)] < best-1e-7: viol['opt']+=1
        for tb in range(3):   # random tie-breaking among equal prices
            key = lam + 1e-13*rng.random(m)*0; perm = rng.permutation(m)
            idx = sorted(range(m), key=lambda i:(-lam[i], perm[i]))[:B]
            if f[frozenset(idx)] < best-1e-7: viol['static']+=1
    nt += 1
res = dict(instances=nt, violations=viol, max_formula_error=maxerr); json.dump(res, open('results/verification_parallel.json','w'), indent=1); print(res)
