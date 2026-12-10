import os; os.environ.setdefault("EJOR_SOURCE","generate")
"""Independent verification checks for the authors' (AI-written) code and for the theory in the revised paper."""
import itertools, json
from exp_lib import *
out={}
# ---------- V1: independent dense LP re-implementation vs authors' sparse kron implementation ----------
def dense_lp(arcs,n,k,c,b,u,delta_idx=None,delta=0.0):
    m=len(arcs); nv=k*m; Aeq=np.zeros((k*n,nv)); beq=b.ravel().copy()
    for s in range(k):
        for a,(i,j) in enumerate(arcs):
            Aeq[s*n+i, s*m+a]+=1; Aeq[s*n+j, s*m+a]-=1
    Aub=np.zeros((m,nv))
    for a in range(m):
        for s in range(k): Aub[a,s*m+a]=1
    uu=u.copy()
    if delta_idx is not None: uu[delta_idx]+=delta
    r=linprog(np.tile(c,k),A_ub=Aub,b_ub=uu,A_eq=Aeq,b_eq=beq,bounds=(0,None),method='highs-ipm')
    return r
maxdiff=0
for n in (70,150):
    for s in range(3):
        arcs,e,b,c,u,w=gen2(n,s); m=len(arcs); inc,eq,cap=matrices(n,arcs,4)
        r1,_=lp(np.tile(c,4),eq,b.ravel(),cap,u); r2=dense_lp(arcs,n,4,c,b,u)
        maxdiff=max(maxdiff,abs(r1.fun-r2.fun)/r1.fun)
        # witness feasibility and objective check with explicit loops
        assert np.all(np.abs(eq@w.ravel()-b.ravel())<1e-8) and np.all(cap@w.ravel()<=u)
out['V1_max_rel_obj_diff_dense_vs_sparse']=maxdiff
# ---------- V2: brute force on tiny instances: MILP / SDR / dual-sum bound / (non)submodularity ----------
res=[]; subm=0; supm=0; pairs=0; viol=0; tot=0
for n,seed in [(14,0),(14,1),(16,2),(16,3)]:
    arcs,e,b,c,u,w=gen2(n,seed); m=len(arcs); k=4; inc,eq,cap=matrices(n,arcs,k); bb=b.ravel(); delta=5.0
    r0,_=lp(np.tile(c,k),eq,bb,cap,u); z0=r0.fun; lam=duals(r0)
    f=lambda R: z0-evaluate(c,eq,bb,cap,u,k,np.array(R,int),delta) if len(R) else 0.0
    # single & pair benefits
    f1=np.array([f([a]) for a in range(m)])
    best=(-1,None); allpairs={}
    for a,b_ in itertools.combinations(range(m),2):
        v=f([a,b_]); allpairs[(a,b_)]=v
        if v>best[0]: best=(v,(a,b_))
        tot+=1
        if v>delta*(lam[a]+lam[b_])+1e-6: viol+=1          # dual-sum inequality f(R)<=delta*sum lambda
        pairs+=1
        if v>f1[a]+f1[b_]+1e-6: supm+=1                    # complementarity (supermodular direction)
        if v<f1[a]+f1[b_]-1e-6: subm+=1                    # substitutability (submodular direction)
    cost=np.ones(m); B=2
    rm,_=milp_portfolio(arcs,b,c,u,k,n,cost,float(B),delta,60,True)
    sd,_,_,ch=sequential(c,eq,bb,cap,u,k,m,cost,float(B),2,'dual',delta)   # T=B=2
    st=evaluate(c,eq,bb,cap,u,k,np.argsort(-lam,kind='stable')[:B],delta)
    res.append(dict(n=n,seed=seed,m=m,brute_best=z0-best[0],milp=rm.fun,sdrB=sd,static_dual=st,
                    err_milp=abs(z0-best[0]-rm.fun)/z0))
out['V2_tiny_instances']=res
out['V2_pairs_tested']=pairs; out['V2_dualsum_violations']=viol
out['V2_pairs_complementary(supermodular)']=supm; out['V2_pairs_substitutes(submodular)']=subm
# ---------- V3: dual non-uniqueness: one-sided finite differences vs reported duals ----------
mis=0; cnt=0; eps=1e-3; rel=[]
for s in range(5):
    arcs,e,b,c,u,w=gen2(70,s); m=len(arcs); k=4; inc,eq,cap=matrices(70,arcs,k); bb=b.ravel()
    r0,_=lp(np.tile(c,k),eq,bb,cap,u); lam=duals(r0); sat=np.where((cap@r0.x)>=u-1e-7)[0]
    for a in sat:
        uu=u.copy(); uu[a]+=eps; r1,_=lp(np.tile(c,k),eq,bb,cap,uu); right=(r0.fun-r1.fun)/eps
        cnt+=1
        if abs(right-lam[a])>1e-4*max(1,lam[a]): mis+=1; rel.append((float(lam[a]),float(right)))
out['V3_saturated_arcs_tested']=cnt; out['V3_arcs_where_right_derivative_differs_from_reported_dual']=mis
out['V3_examples(reported_dual,right_derivative)']=rel[:8]
json.dump(out,open('results/verification.json','w'),indent=1,default=float)
print(json.dumps(out,indent=1,default=float))
