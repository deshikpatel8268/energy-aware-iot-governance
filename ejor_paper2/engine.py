"""Exact LP engine for the energy-state-weighted multicommodity routing model
(Montoya et al. 2025; Paternina-Arboleda et al. 2026) on the published benchmark instances.
Per scenario: Phase-I capacity-adequacy factor kappa*(xi) and (if viable) routing cost Z*(xi) and capacity duals."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[v]='1'
import time, warnings, numpy as np, pandas as pd
from scipy import sparse
from scipy.optimize import linprog, OptimizeWarning
warnings.filterwarnings('ignore', category=OptimizeWarning)
ROOT=os.path.dirname(os.path.abspath(__file__))
# external benchmark (families A and B, NOT redistributed here): clone with fetch_external.sh or point IOT_BENCH_DIR at an existing clone
EXT=os.environ.get('IOT_BENCH_DIR',os.path.join(ROOT,'external','energy-aware-iot-governance'))
DATA=EXT+'/reproducibility/original_data/scenario_1_high_capacity'
GEN=EXT+'/reproducibility/data'
# family C (large networks, shipped with this archive, separate from the benchmark data)
GENL=os.environ.get('FAMC_DIR',os.path.join(ROOT,'familyC','data_large'))
OPTS={'presolve':True,'time_limit':600}

class Instance:
    """kind 'B': DataPort high-capacity benchmark (2 services, funnel); kind 'A': Study-1 generator networks (4 services, witness capacities)."""
    def __init__(self, n, kind='B', seed=0, headroom=1.25):
        self.kind=kind; self.n=n; self.seed=seed; self.headroom=headroom
        if kind=='B':
            d=f'{DATA}/n{n}/'
            nodes=pd.read_csv(d+'nodes.csv'); arcs=pd.read_csv(d+'arcs.csv'); dem=pd.read_csv(d+'demands.csv'); svc=pd.read_csv(d+'services.csv')
            self.N=len(nodes); idx={v:i for i,v in enumerate(nodes.node)}
            self.Ec=nodes.Ec_i.values.astype(float)
            self.src=np.flatnonzero(nodes.is_source.values==1); self.dst=np.flatnonzero(nodes.is_destination.values==1)
            self.S=len(svc); self.prio=svc.is_priority.values
            self.b=np.zeros((self.S,self.N))
            for r in dem.itertuples(): self.b[int(r.service)-1, idx[r.node]]=r.b_i_s
            a_all=np.c_[[idx[i] for i in arcs.i],[idx[j] for j in arcs.j]]
            u_all=arcs.u_ij.values.astype(float)
            issrc=np.zeros(self.N,bool); issrc[self.src]=True; isdst=np.zeros(self.N,bool); isdst[self.dst]=True
            keep=~(issrc[a_all[:,1]]|isdst[a_all[:,0]])
            self.A=a_all[keep]; self.uref=u_all[keep]; a_full=a_all
        else:
            z=np.load(f'{GENL if kind=="C" else GEN}/n{n}_s{seed}.npz')
            self.A=z['arcs'].astype(int); self.Ec=z['energy'].astype(float); self.b=z['b'].astype(float); self.uref=z['u'].astype(float)
            self.N=len(self.Ec); self.S=self.b.shape[0]
            self.src=np.flatnonzero((self.b>0).any(0)); self.dst=np.flatnonzero((self.b<0).any(0)); self.prio=np.r_[1,np.zeros(self.S-1,int)]
            a_full=self.A
        self.m=len(self.A)
        und_full={}
        for i,j in a_full: und_full.setdefault((min(i,j),max(i,j)),len(und_full))
        self.n_edges=len(und_full); self.eid=np.array([und_full[(min(i,j),max(i,j))] for i,j in self.A])
        m=self.m
        inc=sparse.coo_matrix((np.r_[np.ones(m),-np.ones(m)],(np.r_[self.A[:,0],self.A[:,1]],np.r_[np.arange(m),np.arange(m)])),shape=(self.N,m)).tocsr()
        self.inc=inc
        self.Aeq=sparse.kron(sparse.eye(self.S),inc,format='csr')
        self.cap=sparse.hstack([sparse.eye(m)]*self.S,format='csr')
        self.into_dst=np.isin(self.A[:,1],self.dst); self.out_src=np.isin(self.A[:,0],self.src)
        self.nvars=self.S*m
        self.kappa_min=None; self.u0=None
    def costs(self,Ec): return Ec[self.A[:,0]]*Ec[self.A[:,1]]
    def phase1(self,b,u):
        """min kappa s.t. flow conservation, sum_s X <= kappa*u"""
        m=self.m; c=np.r_[np.zeros(self.nvars),1.0]
        Aub=sparse.hstack([self.cap,sparse.csr_matrix(-u.reshape(-1,1))],format='csr')
        Aeq=sparse.hstack([self.Aeq,sparse.csr_matrix((self.Aeq.shape[0],1))],format='csr')
        r=linprog(c,A_ub=Aub,b_ub=np.zeros(m),A_eq=Aeq,b_eq=b.ravel(),bounds=(0,None),method='highs-ds',options=OPTS)
        if r.status!=0: return np.nan,None
        return r.x[-1],np.maximum(-r.ineqlin.marginals,0.0)*u
    def route(self,b,Ec,u):
        c=np.tile(self.costs(Ec),self.S)
        r=linprog(c,A_ub=self.cap,b_ub=u,A_eq=self.Aeq,b_eq=b.ravel(),bounds=(0,None),method='highs-ds',options=OPTS)
        if r.status==0:
            return r.fun,-r.ineqlin.marginals,r.x
        return None,None,None
    def provision(self):
        u=self.uref.copy(); k=self.phase1(self.b,u)[0]
        self.kappa_min=k; self.u0=self.headroom*k*u; return k
    def draw(self,rng,P):
        """population of P scenarios: gamma (P,S), delta (P,N), phi (P,n_edges)"""
        g=rng.uniform(0.6,1.5,(P,self.S)); d=rng.uniform(0.7,1.3,(P,self.N))
        deg=rng.random((P,self.n_edges))<0.2; f=rng.uniform(0.4,0.9,(P,self.n_edges)); phi=np.where(deg,f,1.0)
        return g,d,phi
    def scen(self,g,d,phi):
        b=self.b*g[:,None]
        Ec=np.clip(d*self.Ec,1,99); Ec[self.dst]=1.0
        u=self.u0*phi[self.eid]
        return b,Ec,u
    def evaluate(self,g,d,phi):
        b,Ec,u=self.scen(g,d,phi)
        t0=time.perf_counter(); k,pi=self.phase1(b,u); t1=time.perf_counter()
        if k<=1.0+1e-9:
            Z,lam,x=self.route(b,Ec,u); t2=time.perf_counter()
            return k,pi,Z,lam,(t1-t0),(t2-t1)
        return k,pi,np.nan,None,(t1-t0),0.0

if __name__=='__main__':
    for n in (70,150,300):
        I=Instance(n); k=I.provision(); print(n,'arcs full',I.n_arcs_full,'admissible',I.m,'vars',I.nvars,'edges',I.n_edges,'kappa_min',round(k,3),'nominal',I.uref*1.25*k)
