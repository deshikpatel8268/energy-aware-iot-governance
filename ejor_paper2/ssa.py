"""Certified surrogate-stratified scenario aggregation (SSA): estimators, baselines, screening."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[v]='1'
import numpy as np, warnings, time
from scipy.stats import norm, t as tdist, pearsonr, spearmanr
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from engine import Instance
warnings.filterwarnings('ignore')
GB=dict(n_estimators=300,learning_rate=0.05,max_depth=3,subsample=0.9)
VT=1.0+1e-9

from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
class LinGB:
    """ridge regression on standardised descriptors + gradient boosting on its residuals (the linear base lets the surrogate extrapolate into the tails)"""
    def __init__(s,seed=0): s.seed=seed
    def fit(s,X,y):
        s.sc=StandardScaler().fit(X); Z=s.sc.transform(X); s.r=RidgeCV(alphas=np.logspace(-2,3,12)).fit(Z,y)
        s.g=GradientBoostingRegressor(random_state=s.seed,**GB).fit(X,y-s.r.predict(Z)); return s
    def predict(s,X): return s.r.predict(s.sc.transform(X))+s.g.predict(X)
def crit_feats(c,T,K=8):
    """criticality-guided descriptors: nominal-flow utilisation on the K arcs with the largest Phase-I criticality among the phase-1 units, and criticality-weighted utilisation"""
    pb=c.pi[T].mean(0); K=int(min(K,max((pb>1e-12).sum(),1))); top=np.argsort(-pb)[:K]; w=pb/max(pb.sum(),1e-12); ut=c.util
    return np.hstack([ut[:,top],(ut*w[None,:]).sum(1)[:,None],(np.log(np.maximum(ut,1e-6))*w[None,:]).sum(1)[:,None],(c.load[:,top].sum(1)/c.uarc[:,top].sum(1))[:,None]])
def fit_select(cands,idx,y,seed,folds=4):
    """cands: list of (name,X,factory). Choose by out-of-fold RMSE on units idx; return (predictions on all units, oof predictions, name)"""
    best=None
    kf=KFold(folds,shuffle=True,random_state=seed)
    for name,X,mk in cands:
        oof=np.zeros(len(idx))
        for tr,te in kf.split(idx): oof[te]=mk().fit(X[idx[tr]],y[tr]).predict(X[idx[te]])
        r=np.sqrt(np.mean((y-oof)**2))
        if best is None or r<best[0]: best=(r,name,X,mk,oof)
    r,name,X,mk,oof=best; mdl=mk().fit(X[idx],y); return mdl.predict(X),oof,name

# ----------------------------------------------------------------------------- case
class Case:
    def __init__(self,kind,n,seed,pop,P=2000):
        self.name=f'{kind}{n}' + (f's{seed}' if kind=='A' else '') + (f'p{pop}' if pop else '')
        import glob as _g
        td='familyC/truth' if kind=='C' else 'truth'   # family-C ground truth is kept apart from the benchmark families
        fn=f'{td}/{kind}{n}_s{seed}_p{pop}_P{P}.npz'
        if not os.path.exists(fn): fn=sorted(_g.glob(f'{td}/{kind}{n}_s{seed}_p{pop}_P*.npz'))[0]
        z=np.load(fn)
        self.I=I=Instance(n,kind,seed); I.provision()
        self.g,self.d,self.phi=z['g'],z['d'],z['phi']; self.kappa=z['kappa']; self.Z=z['Z']
        self.lam=np.nan_to_num(z['lam']); self.pi=z['pi']; self.t1=z['t1']; self.t2=z['t2']
        self.v=self.kappa<=VT; self.P=len(self.kappa)
        self.tl=self.t1+self.t2          # exact LP seconds per scenario evaluation
        # nominal routing (for solve-free load features)
        b,Ec,u=I.scen(np.ones(I.S),np.ones(I.N),np.ones(I.n_edges)); Z0,l0,x0=I.route(b,Ec,u)
        self.f0=x0.reshape(I.S,I.m); self.lam0=l0
        k0,pi0=I.phase1(b,u); self.pi0=pi0; self.kappa0=k0
        self.build_features()
        # ground truth
        self.truth=self.compute_truth()
    def build_features(self):
        I=self.I; P=self.P; g,d,phi=self.g,self.d,self.phi
        Ec=np.clip(d*I.Ec,1,99); Ec[:,I.dst]=1.0
        self.Ec=Ec; self.carc=Ec[:,I.A[:,0]]*Ec[:,I.A[:,1]]
        self.uarc=I.u0[None,:]*phi[:,I.eid]
        b=I.b[None]*g[:,:,None]                     # P,S,N
        Dtot=b.clip(min=0).sum((1,2))
        incap=np.stack([self.uarc[:,I.A[:,1]==dd].sum(1) for dd in I.dst],1)
        dem_d=np.stack([(-b[:,:,dd]).sum(1) for dd in I.dst],1)
        dest_cut=(dem_d/incap).max(1)
        outcap=np.stack([self.uarc[:,I.A[:,0]==ss].sum(1) for ss in I.src],1)
        dem_s=np.stack([b[:,:,ss].sum(1) for ss in I.src],1)
        src_cut=(dem_s/np.maximum(outcap,1e-9)).max(1)
        nd=np.setdiff1d(np.arange(I.N),I.dst); En=Ec[:,nd]
        wE=(b.clip(min=0).sum(1)[:,I.src]*Ec[:,I.src]).sum(1)/Dtot
        c10,c25,c50,c75=[np.percentile(self.carc,q,axis=1) for q in (10,25,50,75)]
        load=np.einsum('ps,sa->pa',g,self.f0); self.load=load
        util=load/self.uarc; self.util=util
        top5=np.sort(util,1)[:,-5:].mean(1)
        fwdeg=(load*(1-phi[:,I.eid])).sum(1)/load.sum(1)
        feats=[g,Dtot[:,None],(Dtot/incap.sum(1))[:,None],dest_cut[:,None],src_cut[:,None],
               En.mean(1)[:,None],En.std(1)[:,None],np.percentile(En,10,axis=1)[:,None],np.percentile(En,50,axis=1)[:,None],np.percentile(En,90,axis=1)[:,None],wE[:,None],
               self.uarc.sum(1)[:,None],self.uarc.mean(1)[:,None],self.uarc.min(1)[:,None],(phi<1).mean(1)[:,None],phi.mean(1)[:,None],
               c10[:,None],c25[:,None],c50[:,None],c75[:,None],(Dtot*c25)[:,None],(Dtot*c50)[:,None]]
        # relaxation-based descriptors: uncapacitated shortest-path lower bound on Z*, and cost of the nominal flow pattern under the scenario's prices
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
        sp=np.zeros(P); bsrc=(I.b.clip(min=0)[:,I.src])  # S x |src|
        for p in range(P):
            gmat=csr_matrix((self.carc[p],(I.A[:,1],I.A[:,0])),shape=(I.N,I.N))   # reversed graph: distance to nearest destination
            dist=dijkstra(gmat,directed=True,indices=I.dst,min_only=True)
            sp[p]=(g[p][:,None]*bsrc*dist[I.src][None,:]).sum()
        nomcost=(load*self.carc).sum(1)
        self.sp=sp; self.nomcost=nomcost
        self.X_base=np.hstack(feats)                                    # solve-free descriptors (no nominal-routing information)
        self.X_nom=np.hstack(feats+[util.max(1)[:,None],top5[:,None],util.mean(1)[:,None],fwdeg[:,None]])
        self.X=np.hstack(feats+[util.max(1)[:,None],top5[:,None],util.mean(1)[:,None],fwdeg[:,None],sp[:,None],nomcost[:,None],(nomcost/np.maximum(sp,1))[:,None]])   # + nominal-routing load descriptors
        self.dest_cut=dest_cut
    def compute_truth(self):
        v=self.v; Z=self.Z; t={}
        t['viab']=v.mean(); k=self.kappa
        t['kap_mean']=k.mean(); t['kap_q90']=np.quantile(k,.9); t['kap_q95']=np.quantile(k,.95)
        zz=Z[v]; t['Z_mean']=zz.mean(); q=np.quantile(zz,.9); t['Z_q90']=q; t['Z_cvar90']=q+np.maximum(zz-q,0).mean()/0.1
        t['lam']=self.lam[v].mean(0); t['pi']=self.pi.mean(0)
        return t
    def full_time(self): return self.tl.sum()

# ----------------------------------------------------------------------------- surrogates
def gbr(): return GradientBoostingRegressor(**GB)
class Surr:
    """Fitted on phase-1 labelled units T1: kappa-model, cost-model, viability model, residual samples (cross-fitted)."""
    def __init__(self,case,T1,rng,Xcols='full',oof=True,vmode='reg',folds=4,sm='gb'):
        X=case.X if Xcols=='full' else case.X_base; self.X=X; c=case; v=c.v[T1]
        seed=int(rng.integers(1<<30))
        vi=T1[v]; self.sm=sm; self.choice=('gb','gb')
        auto=sm.startswith('auto'); allow=set(sm.split(':')[1].split('+')) if ':' in sm else {'gb','lin','pilin'}
        if auto:
            Xp=np.hstack([X,crit_feats(c,T1)])
            cands=lambda: [t for t in [('gb',X,lambda: GradientBoostingRegressor(random_state=seed,**GB)),('lin',X,lambda: LinGB(seed)),('pilin',Xp,lambda: LinGB(seed))] if t[0] in allow]
            self.kh,self.oof_k,ck=fit_select(cands(),T1,c.kappa[T1],seed,folds)
            if len(vi)>=8:
                self.zh,oz,cz=fit_select(cands(),vi,c.Z[vi],seed+1,folds); self.zm=True; self._oz=oz
            else: self.zm=None; cz='mean'; self.zh=np.full(c.P,np.nanmean(c.Z[vi]) if len(vi) else 0.)
            self.choice=(ck,cz)
        else:
            self.km=GradientBoostingRegressor(random_state=seed,**GB).fit(X[T1],c.kappa[T1]); self.kh=self.km.predict(X)
            self.zm=GradientBoostingRegressor(random_state=seed,**GB).fit(X[vi],c.Z[vi]) if len(vi)>=8 else None
            self.zh=self.zm.predict(X) if self.zm is not None else np.full(c.P,np.nanmean(c.Z[vi]) if len(vi) else 0.)
        # OOF residuals
        self.rk=np.zeros(len(T1)); self.rz=np.zeros(len(vi))
        if not auto: self.oof_k=np.zeros(len(T1))
        if oof and auto:
            self.rk=c.kappa[T1]-self.oof_k
            if self.zm is not None: self.rz=c.Z[vi]-self._oz; self.oof_z=self._oz; self._oofz_vals=self._oz
        elif oof:
                kf=KFold(folds,shuffle=True,random_state=seed)
                for tr,te in kf.split(T1):
                    mk=GradientBoostingRegressor(random_state=seed,**GB).fit(X[T1[tr]],c.kappa[T1[tr]]); self.oof_k[te]=mk.predict(X[T1[te]])
                self.rk=c.kappa[T1]-self.oof_k
                if self.zm is not None:
                    kf2=KFold(folds,shuffle=True,random_state=seed+1); oz=np.zeros(len(vi))
                    for tr,te in kf2.split(vi):
                        mz=GradientBoostingRegressor(random_state=seed,**GB).fit(X[vi[tr]],c.Z[vi[tr]]); oz[te]=mz.predict(X[vi[te]])
                    self.rz=c.Z[vi]-oz; self.oof_z=oz

        # viability probability: derived from kappa-model with cross-fitted residual distribution (smoothed)
        h=max(0.9*np.std(self.rk)*len(self.rk)**-0.2,1e-3) if oof else 0.05
        self.hk=h
        if oof and len(self.rk)>5:
            self.pv=None   # set after scale model exists
        else: self.pv=(self.kh<=1).astype(float)
        # location-scale residual model: scale linear in the (out-of-fold) prediction; standardised residuals
        def scl(pred,res):
            if len(res)>6:
                co=np.polyfit(pred,np.abs(res),1); f=lambda x: np.maximum(np.polyval(co,x),0.15*np.abs(res).mean()+1e-12)
            else: f=lambda x: np.full(np.shape(x),max(np.abs(res).mean(),1e-9))
            return f
        self.sk=scl(self.oof_k,self.rk) if oof else (lambda x: np.full(np.shape(x),0.05)); self.ek=self.rk/self.sk(self.oof_k) if oof else np.zeros(1)
        if oof and self.zm is not None and len(self.rz)>0: self.sz=scl(self.oof_z,self.rz); self.ez=self.rz/self.sz(self.oof_z)
        else: self.sz=None; self.ez=np.zeros(1)
        self.T1=T1
        if oof and len(self.rk)>5: 
            hs=max(0.9*np.std(self.ek)*len(self.ek)**-0.2,0.05); self.hs=hs
            self.pv=norm.cdf((1.0-self.kh[:,None]-self.sk(self.kh)[:,None]*self.ek[None,:])/(self.sk(self.kh)[:,None]*hs)).mean(1)
    # distribution surrogates
    def Gz(self,t):  # P(Z<=t | x, viable), location-scale model
        s=self.sz(self.zh) if self.sz is not None else np.full(len(self.zh),max(np.std(self.rz),1.0)); h=max(0.9*np.std(self.ez)*max(len(self.ez),2)**-0.2,0.05)
        return np.stack([norm.cdf((tt-self.zh[:,None]-s[:,None]*self.ez[None,:])/(s[:,None]*h)).mean(1) for tt in t],1)
    def Hk(self,t):
        s=self.sk(self.kh); h=max(0.9*np.std(self.ek)*max(len(self.ek),2)**-0.2,0.05)
        return np.stack([norm.cdf((tt-self.kh[:,None]-s[:,None]*self.ek[None,:])/(s[:,None]*h)).mean(1) for tt in t],1)
    def zres(self):  # residual draws for each unit (location-scale)  -> P x R
        s=self.sz(self.zh) if self.sz is not None else np.full(len(self.zh),1.0)
        return s[:,None]*self.ez[None,:]

# ----------------------------------------------------------------------------- stratified design + difference estimator
def make_design(index,U2,H,k,rng,sdhat=None,min_n=2,greedy=False):
    """equal-count strata of `index` over U2; Neyman-type allocation of k samples with floor min_n; simple random sampling within strata"""
    lab=np.empty(len(U2),int)
    if isinstance(index,tuple):            # 2-D grid: first by index[0] into Hk bins, then by index[1] within each bin
        Hk=max(2,int(round(np.sqrt(H)))); Hz=max(1,H//Hk); H=Hk*Hz
        o1=np.argsort(index[0][U2],kind='stable'); e1=np.linspace(0,len(U2),Hk+1).astype(int); cc=0
        for a in range(Hk):
            grp=o1[e1[a]:e1[a+1]]; o2=grp[np.argsort(index[1][U2][grp],kind='stable')]; e2=np.linspace(0,len(grp),Hz+1).astype(int)
            for b_ in range(Hz): lab[o2[e2[b_]:e2[b_+1]]]=cc; cc+=1
    else:
        order=np.argsort(index[U2],kind='stable'); edges=np.linspace(0,len(U2),H+1).astype(int)
        for c in range(H): lab[order[edges[c]:edges[c+1]]]=c
    Nc=np.bincount(lab,minlength=H).astype(float)
    if sdhat is None: wts=Nc
    else:
        sc=np.array([sdhat[U2][lab==c].mean() for c in range(H)]); wts=Nc*np.maximum(sc,1e-12)
    nc=np.full(H,min_n); rem=k-nc.sum()
    if rem<0: raise ValueError('k<min_n*H')
    if greedy:
        # exact integer Neyman allocation beyond the floor: add one unit at a time to the stratum with the largest marginal variance reduction wts^2/(n(n+1))
        nc=nc.astype(float)
        for _ in range(int(rem)):
            gain=np.where(nc<Nc,wts**2/(nc*(nc+1)),-1.0); nc[np.argmax(gain)]+=1
        rem=0; nc=nc.astype(int)
    # largest-remainder allocation of remaining samples proportionally to wts, capped at Nc
    while rem>0:
        cap=nc<Nc
        share=np.where(cap,wts,0.); 
        if share.sum()==0: break
        tgt=share/share.sum()*(nc.sum()+rem); add=np.floor(np.maximum(tgt-nc,0)).astype(int); add=np.where(cap,np.minimum(add,(Nc-nc).astype(int)),0)
        if add.sum()==0:
            j=np.argmax(np.where(cap,tgt-nc,-1e18)); add[j]=1
        if add.sum()>rem:
            idx=np.argsort(-(tgt-nc)*cap)[:rem]; add=np.zeros(H,int); add[idx]=1
        nc=nc+add; rem=k-nc.sum()
    S=np.concatenate([U2[lab==c][rng.choice(int(Nc[c]),int(nc[c]),replace=False)] for c in range(H)])
    slab=np.concatenate([np.full(int(nc[c]),c) for c in range(H)])
    return dict(U2=U2,lab=lab,Nc=Nc,nc=nc.astype(int),S=S,slab=slab,H=H)

VSHR=0.0
R2FLOOR=0.95   # variance safeguards are applied only when the out-of-fold R^2 of the adequacy surrogate is at least this
def jeff_p(mis):
    """Jeffreys-smoothed misclassification rate: stays positive when no error has been seen among the labelled units"""
    return (np.sum(mis)+0.5)/(len(mis)+1.0)
def diff_est(D,known_sum,w_S,wh_S,wh_U2):
    """model-assisted (difference) estimator of a population TOTAL (vector-valued: columns) and its variance.
    known_sum: exact total over phase-1 units; w_S: exact values on sample; wh_S/wh_U2: surrogate on sample / on U2.
    The variance estimator is the stratified design-based one; if VSHR>0 the stratum variances are shrunk towards the pooled residual variance
    (weights (n_c-1) : VSHR), which stabilises the estimate when strata hold few units."""
    w_S=np.atleast_2d(w_S.T).T if w_S.ndim==1 else w_S; wh_S=wh_S.reshape(w_S.shape); wh_U2=wh_U2.reshape(len(D['U2']),-1)
    r=w_S-wh_S; T=np.asarray(known_sum,float).reshape(-1)+wh_U2.sum(0); V=np.zeros(w_S.shape[1])
    ss=np.zeros(w_S.shape[1]); dfp=0; per=[]
    for c in range(D['H']):
        m=D['slab']==c; n=m.sum(); N=D['Nc'][c]
        rc=r[m]; T=T+N*rc.mean(0)
        if n>1:
            s2=rc.var(0,ddof=1); per.append((N,n,s2)); ss+=(n-1)*s2; dfp+=n-1
    pooled=ss/max(dfp,1)
    for N,n,s2 in per:
        s2e=((n-1)*s2+VSHR*pooled)/((n-1)+VSHR) if VSHR>0 else s2
        V=V+N**2*(1-n/N)*s2e/n
    return T,V
def srs_design(U2,k,rng):
    S=rng.choice(U2,k,replace=False); return dict(U2=U2,lab=np.zeros(len(U2),int),Nc=np.array([float(len(U2))]),nc=np.array([k]),S=S,slab=np.zeros(k,int),H=1)

# ----------------------------------------------------------------------------- the proposed estimator
def zcrit(df): return tdist.ppf(0.975,max(df,1))
def interp_q(tg,F,a):
    F=np.maximum.accumulate(np.clip(F,0,1)); 
    if a<=F[0]: return tg[0]
    if a>=F[-1]: return tg[-1]
    j=np.searchsorted(F,a); 
    if F[j]==F[j-1]: return tg[j]
    return tg[j-1]+(a-F[j-1])/(F[j]-F[j-1])*(tg[j]-tg[j-1])

def multi_scores(sur):
    """per-unit design score: multi-functional Neyman weight  sigma_p^2 = sum_t s_{p,t}^2/theta_t^2  over the governance targets
    (viability, kappa-q95, mean cost, cost-q90, cost-CVaR90), using the surrogate's cross-fitted residual distribution."""
    pv=sur.pv; kh=sur.kh; zh=sur.zh; P=len(pv); rz=sur.rz if len(sur.rz) else np.zeros(1)
    # scalar scale of cost residuals as a function of predicted cost (smooth)
    if len(rz)>4: coef=np.polyfit(sur.oof_z,np.abs(rz),1); sz=np.maximum(np.polyval(coef,zh),0.05*np.abs(rz).mean()+1e-9)
    else: sz=np.full(P,0.05*np.nanmean(zh))
    Ps=pv.sum()+1e-9; terms=[]
    terms.append((pv*(1-pv),Ps))                                       # viability
    qk=np.quantile(kh,0.95); Hq=sur.Hk(np.array([qk]))[:,0]; terms.append((Hq*(1-Hq),0.05*P))      # kappa q95 (tail probability)
    mean_s2=pv*sz**2+pv*(1-pv)*zh**2; terms.append((mean_s2,(pv*zh).sum()))                        # mean cost
    qz=np.quantile(zh[pv>0.5],0.9) if (pv>0.5).any() else np.quantile(zh,0.9); G=sur.Gz(np.array([qz]))[:,0]; ps=pv*G
    terms.append((ps*(1-ps),0.1*Ps))                                                              # cost q90 (CDF at q90)
    ex=np.maximum(zh[:,None]+sur.zres()-qz,0); m1=ex.mean(1); v1=ex.var(1)
    terms.append((pv*v1+pv*(1-pv)*m1**2,(pv*m1).sum()+1e-9))                                      # CVaR90 numerator
    sig2=sum(s2/th**2 for s2,th in terms)
    return np.sqrt(sig2)

def ssa_estimate(case,B,m,rng,index='kappa',H=None,alloc='multi',Xcols='full',surr_only_strata=False,use_model=True,srs=False,vec=True,fit_arcs=True,cfg=None,sm='gb',vs=0.0,vf=0.0,xfit=False):
    global VSHR; VSHR=vs
    """Proposed: phase-1 SRS of m units -> surrogates; phase-2 stratified random sample of k=B-m units from the rest; difference estimator.
       Returns dict of estimates, CIs and (optionally) vector estimates."""
    c=case; P=c.P; k=B-m
    T1=rng.choice(P,B if xfit else m,replace=False); U2=np.setdiff1d(np.arange(P),T1)
    sur=Surr(c,T1,rng,Xcols=Xcols,sm=sm); T1g=T1
    if vf>0 and sm.startswith('auto'):
        r2=1-np.var(sur.rk)/max(np.var(c.kappa[T1]),1e-12)
        sur.floor_on=bool(r2>=R2FLOOR)
    else: sur.floor_on=False
    if xfit:
        # cross-fitted design: all B labelled units form one simple random sample of the population and each is predicted by a model that did not see it
        sur.kh=sur.kh.copy(); sur.kh[T1]=sur.oof_k; vi_=T1[c.v[T1]]
        if sur.zm is not None: sur.zh=sur.zh.copy(); sur.zh[vi_]=sur._oofz_vals
        sk=sur.sk(sur.kh)[:,None]; sur.pv=norm.cdf((1.0-sur.kh[:,None]-sk*sur.ek[None,:])/(sk*sur.hs)).mean(1)
        U2=np.arange(P); k=B; T1=np.array([],int)
    if H is None: H=max(2,k//3)
    idx={'kappa':sur.kh,'cost':sur.zh,'pv':-sur.pv}.get(index,sur.kh) if index not in ('mix','grid') else ((sur.kh/sur.kh.std()+sur.zh/np.nanstd(sur.zh)) if index=='mix' else (sur.kh,sur.zh))
    sd=None
    if alloc in ('neyman','neyman2') and not srs:
        a=np.abs(sur.rk); coef=np.polyfit(sur.oof_k,a,1) if len(a)>4 else [0,1]; sd=np.maximum(np.polyval(coef,sur.kh),0.05*a.mean()+1e-9)
    elif alloc in ('multi','multi2') and not srs:
        sd=multi_scores(sur)
    D=dict(U2=U2,lab=np.zeros(P,int),Nc=np.array([float(P)]),nc=np.array([B]),S=T1g,slab=np.zeros(B,int),H=1) if xfit else (srs_design(U2,k,rng) if srs else make_design(idx,U2,H,k,rng,sdhat=sd,greedy=alloc in ('multi2','neyman2')))
    S=D['S']; vS=c.v[S].astype(float); kapS=c.kappa[S]; ZS=np.where(c.v[S],c.Z[S],0.0)
    T1v=c.v[T1].astype(float); T1Z=np.where(c.v[T1],c.Z[T1],0.0)
    oofk_known=np.array([]) if xfit else sur.oof_k; ozv_known=np.array([]) if xfit else getattr(sur,'_oofz_vals',np.array([]))
    pv=sur.pv if use_model else np.zeros(P); kh=sur.kh if use_model else np.zeros(P); zh=sur.zh
    out={}
    # ---- viability rate
    T,V=diff_est(D,T1v.sum(),vS,pv[S],pv[U2]); Nv=T[0]; Vv=V[0]
    kS_=len(S); N2_=len(U2); fpc_=max(1-kS_/N2_,0.0)
    if vf>0 and sur.floor_on:
        p_=jeff_p(np.r_[(T1v>0)!=(oofk_known<=1.0),(vS>0)!=(sur.kh[S]<=1.0)]); Vv=max(Vv,vf**2*N2_**2*fpc_*p_*(1-p_)/kS_)
    out['viab']=(Nv/P,Nv/P-zcrit(len(S)-D['H'])*np.sqrt(Vv)/P,Nv/P+zcrit(len(S)-D['H'])*np.sqrt(Vv)/P)
    df=len(S)-D['H']; zc=zcrit(df)
    # ---- kappa mean & quantiles (all units)
    T,V=diff_est(D,c.kappa[T1].sum(),kapS,kh[S],kh[U2])
    if vf>0 and sur.floor_on: V=np.maximum(V,(3*vf)**2*N2_**2*fpc_*np.var(np.r_[sur.rk,kapS-sur.kh[S]])/kS_)
    out['kap_mean']=(T[0]/P,(T[0]-zc*np.sqrt(V[0]))/P,(T[0]+zc*np.sqrt(V[0]))/P)
    lo,hi=sur.kh.min()-4*np.std(sur.rk)-0.05,sur.kh.max()+4*np.std(sur.rk)+0.05; tg=np.linspace(lo,hi,70)
    Hu=sur.Hk(tg) if use_model else np.zeros((P,len(tg)))
    wS=(kapS[:,None]<=tg[None,:]).astype(float); wK=(c.kappa[T1][:,None]<=tg[None,:]).sum(0)
    T,V=diff_est(D,wK,wS,Hu[S],Hu[U2]); F=T/P; se=np.sqrt(V)/P
    for q,key in ((0.9,'kap_q90'),(0.95,'kap_q95')):
        est=interp_q(tg,F,q); jj=np.searchsorted(tg,est).clip(0,len(tg)-1); sej=se[jj]
        if vf>0 and sur.floor_on:
            p_=jeff_p(np.r_[(c.kappa[T1]<=est)!=(oofk_known<=est),(kapS<=est)!=(kh[S]<=est)]); sej=max(sej,vf*N2_*np.sqrt(fpc_*p_*(1-p_)/kS_)/P)
        lo_=interp_q(tg,F,q+zc*sej); hi_=interp_q(tg,F,q-zc*sej)
        out[key]=(est,min(lo_,hi_),max(lo_,hi_))
    # ---- conditional cost mean (ratio), CDF, quantile, CVaR
    T,V=diff_est(D,T1v.sum(),vS,pv[S],pv[U2]); Nv=T[0]
    wz=ZS; zhat_w=pv*zh if use_model else np.zeros(P)
    Tz,_=diff_est(D,T1Z.sum(),wz,zhat_w[S],zhat_w[U2]); mu=Tz[0]/Nv
    e=wz-mu*vS; eh=zhat_w[S]-mu*pv[S]; ehU=zhat_w[U2]-mu*pv[U2]
    _,Ve=diff_est(D,0.0,e,eh,ehU); se_mu=np.sqrt(Ve[0])/Nv
    if vf>0 and sur.floor_on and len(sur.rz)>2: se_mu=max(se_mu,3*vf*np.sqrt(fpc_*np.var(np.r_[sur.rz,(ZS-sur.zh[S])[vS>0]])/max(vS.sum(),1)))
    out['Z_mean']=(mu,mu-zc*se_mu,mu+zc*se_mu)
    # CDF of Z among viable on grid
    zs=ZS[vS>0]; 
    zlo=min(sur.zh.min(),np.nanmin(c.Z[T1g])) - 3*np.std(sur.rz) if len(sur.rz) else sur.zh.min()
    zhi=max(sur.zh.max(),np.nanmax(c.Z[T1g[c.v[T1g]]])) + 3*np.std(sur.rz) if len(sur.rz) else sur.zh.max()
    tz=np.linspace(zlo,zhi,90)
    Gu=(pv[:,None]*sur.Gz(tz)) if use_model else np.zeros((P,len(tz)))
    wSz=(vS[:,None]*(ZS[:,None]<=tz[None,:])); wKz=((c.v[T1][:,None])*(np.where(c.v[T1],c.Z[T1],np.inf)[:,None]<=tz[None,:])).sum(0)
    Tn,_=diff_est(D,wKz,wSz,Gu[S],Gu[U2]); Fz=Tn/Nv
    # variance of F at each t (linearised)
    Fz_se=np.zeros(len(tz))
    Vall=[]
    E=wSz-Fz[None,:]*vS[:,None]; Eh=Gu[S]-Fz[None,:]*pv[S][:,None]; EhU=Gu[U2]-Fz[None,:]*pv[U2][:,None]
    _,Vf=diff_est(D,np.zeros(len(tz)),E,Eh,EhU); Fz_se=np.sqrt(Vf)/Nv
    qz=interp_q(tz,Fz,0.9); j=np.clip(np.searchsorted(tz,qz),0,len(tz)-1)
    sej=Fz_se[j]
    if vf>0 and sur.floor_on and len(sur.rz)>2:
        zv=ZS[vS>0]; mis=np.r_[(c.Z[T1[c.v[T1]]]<=qz)!=(ozv_known<=qz),(zv<=qz)!=(sur.zh[S][vS>0]<=qz)] if hasattr(sur,'_oofz_vals') else np.array([0])
        p_=jeff_p(mis); sej=max(sej,vf*np.sqrt(fpc_*p_*(1-p_)/max(len(mis),1)))
    a1=interp_q(tz,Fz,0.9+zc*sej); a2=interp_q(tz,Fz,0.9-zc*sej); out['Z_q90']=(qz,min(a1,a2),max(a1,a2))
    # CVaR via Rockafellar-Uryasev with plug-in quantile
    res=sur.rz if len(sur.rz) else np.zeros(1)
    wc=vS*np.maximum(ZS-qz,0); wcK=(c.v[T1]*np.maximum(np.where(c.v[T1],c.Z[T1],0)-qz,0)).sum()
    whc=pv*np.maximum(sur.zh[:,None]+sur.zres()-qz,0).mean(1) if use_model else np.zeros(P)
    Tc,_=diff_est(D,wcK,wc,whc[S],whc[U2]); ex=Tc[0]/Nv
    e=wc-ex*vS; eh=whc[S]-ex*pv[S]; ehU=whc[U2]-ex*pv[U2]; _,Vc=diff_est(D,0.0,e,eh,ehU)
    cv=qz+ex/0.1; se_cv=np.sqrt(Vc[0])/Nv/0.1; out['Z_cvar90']=(cv,cv-zc*se_cv,cv+zc*se_cv)
    # ---- price maps
    if vec:
        out['lam'],out['pi']=price_maps(c,sur,D,T1,S,U2,pv,vS,Nv,use_model and fit_arcs,rng)
    out['_sur']=sur; out['_T1']=T1; out['_D']=D
    return out

def arc_feats(c,idx,sur,act):
    """pooled arc-level features for units idx x arcs act"""
    I=c.I; n=len(idx); a=len(act)
    ph=c.phi[idx][:,I.eid[act]]; cc=c.carc[idx][:,act]; ut=c.util[idx][:,act]; ld=c.load[idx][:,act]/ I.u0[act][None,:]
    f0=np.broadcast_to((c.f0.sum(0)[act]/I.u0[act])[None,:],(n,a)); pi0=np.broadcast_to(c.pi0[act][None,:],(n,a)); l0=np.broadcast_to(c.lam0[act][None,:],(n,a))
    dst=np.broadcast_to(np.isin(I.A[act,1],I.dst)[None,:].astype(float),(n,a)); srcf=np.broadcast_to(np.isin(I.A[act,0],I.src)[None,:].astype(float),(n,a))
    glob=np.stack([sur.kh[idx],sur.zh[idx],sur.pv[idx],c.dest_cut[idx],c.util[idx].max(1)],1)
    glob=np.broadcast_to(glob[:,None,:],(n,a,glob.shape[1]))
    rank=np.argsort(np.argsort(-ut,1),1)   # rank of arc by utilisation within scenario
    F=np.concatenate([ph[...,None],cc[...,None],ut[...,None],ld[...,None],f0[...,None],pi0[...,None],l0[...,None],dst[...,None],srcf[...,None],rank[...,None].astype(float),glob],2)
    return F.reshape(n*a,-1)

def price_maps(c,sur,D,T1,S,U2,pv,vS,Nv,use_model,rng):
    """vector estimators of the mean cost-dual map (conditional on viability) and mean Phase-I criticality map."""
    I=c.I; m=I.m; P=c.P; zc=zcrit(len(S)-D['H']); res={}
    # active arc sets from phase-1 labelled units
    lam_T1=c.lam[T1][c.v[T1]]; act_l=np.flatnonzero((lam_T1>1e-9).any(0)) if len(lam_T1) else np.array([],int)
    act_p=np.flatnonzero((c.pi[T1]>1e-9).any(0))
    for key,W,Wk,actset,cond in (('lam',c.lam,lam_T1,act_l,True),('pi',c.pi,c.pi[T1],act_p,False)):
        # exact values on the sample (cost duals only defined for viable units; zero otherwise)
        wS=W[S]*(vS[:,None] if cond else 1.0); known=(W[T1]*(c.v[T1][:,None] if cond else 1.0)).sum(0)
        whS=np.zeros((len(S),m)); whU=np.zeros((len(U2),m))
        if use_model and len(actset)>0:
            fit_idx=T1[c.v[T1]] if cond else T1
            F=arc_feats(c,fit_idx,sur,actset); y=W[fit_idx][:,actset].reshape(-1)
            mdl=HistGradientBoostingRegressor(max_iter=150,learning_rate=0.08,max_depth=4,min_samples_leaf=20,random_state=int(rng.integers(1<<30))).fit(F,y)
            pS=mdl.predict(arc_feats(c,S,sur,actset)).reshape(len(S),-1).clip(0); pU=mdl.predict(arc_feats(c,U2,sur,actset)).reshape(len(U2),-1).clip(0)
            thr=0.02*max(pU.max(),1e-12); pS=np.where(pS<thr,0,pS); pU=np.where(pU<thr,0,pU)
            if cond: pS=pS*pv[S][:,None]; pU=pU*pv[U2][:,None]
            whS[:,actset]=pS; whU[:,actset]=pU
        T,V=diff_est(D,known,wS,whS,whU)
        if cond:
            mu=T/Nv; res[key]=(mu,np.sqrt(V)/Nv)     # approx se (ratio linearisation neglected per-arc)
        else:
            res[key]=(T/P,np.sqrt(V)/P)
    return res['lam'],res['pi']

# ----------------------------------------------------------------------------- baselines
def wquant(x,w,a):
    o=np.argsort(x); x=x[o]; w=w[o]; cw=np.cumsum(w)/w.sum()
    return np.interp(a,cw-w[o]*0 if False else cw,x) if len(x)>1 else x[0]
def weighted_targets(c,idx,w,rng_unused=None,vec=True):
    """estimators from a weighted set of exactly evaluated scenarios (MC: w=1/n; k-means/forward selection: cluster mass)"""
    w=np.asarray(w,float); w=w/w.sum(); v=c.v[idx]; k=c.kappa[idx]; out={}
    out['viab']=(w*v).sum(); out['kap_mean']=(w*k).sum(); out['kap_q90']=wq(k,w,.9); out['kap_q95']=wq(k,w,.95)
    wv=w*v
    if wv.sum()>0:
        z=c.Z[idx][v]; ww=wv[v]/wv.sum(); out['Z_mean']=(ww*z).sum(); q=wq(z,ww,.9); out['Z_q90']=q; out['Z_cvar90']=q+(ww*np.maximum(z-q,0)).sum()/0.1
        out['lam']=((wv[:,None]*c.lam[idx]).sum(0)/wv.sum(),None)
    out['pi']=((w[:,None]*c.pi[idx]).sum(0),None)
    return out
def wq(x,w,a):
    o=np.argsort(x); xs=x[o]; ws=w[o]; cw=np.cumsum(ws)-0.5*ws; cw=cw/ws.sum()
    return float(np.interp(a,cw,xs))

def mc_estimate(c,B,rng):
    idx=rng.choice(c.P,B,replace=False); out=weighted_targets(c,idx,np.ones(B))
    # CIs for scalar means via t-interval on SRS (with fpc)
    n=B; fpc=1-n/c.P; v=c.v[idx]; k=c.kappa[idx]; z=tdist.ppf(.975,n-1)
    se=np.sqrt(fpc*v.var(ddof=1)/n); out['viab']=(out['viab'],out['viab']-z*se,out['viab']+z*se)
    se=np.sqrt(fpc*k.var(ddof=1)/n); out['kap_mean']=(out['kap_mean'],out['kap_mean']-z*se,out['kap_mean']+z*se)
    if v.sum()>2:
        zz=c.Z[idx][v]; se=np.sqrt(fpc*zz.var(ddof=1)/len(zz)); mu=out['Z_mean']; out['Z_mean']=(mu,mu-z*se,mu+z*se)
    return out

def kmeans_estimate(c,B,rng,Xcols='full'):
    X=c.X if Xcols=='full' else c.X_base; Xs=(X-X.mean(0))/(X.std(0)+1e-12)
    km=KMeans(B,n_init=1,random_state=int(rng.integers(1<<30))).fit(Xs)
    reps=[];w=[]
    for j in range(B):
        mem=np.flatnonzero(km.labels_==j); 
        if len(mem)==0: continue
        dd=((Xs[mem]-km.cluster_centers_[j])**2).sum(1); reps.append(mem[np.argmin(dd)]); w.append(len(mem))
    return weighted_targets(c,np.array(reps),np.array(w,float))

def forward_selection(c,B,Xcols='full'):
    """Dupacova-Heitsch-Roemisch fast forward selection (Euclidean distance on standardised descriptors; Kantorovich metric)"""
    X=c.X if Xcols=='full' else c.X_base; Xs=(X-X.mean(0))/(X.std(0)+1e-12); P=len(Xs)
    D=np.sqrt(((Xs[:,None,:]-Xs[None,:,:])**2).sum(2)) if P*P*Xs.shape[1]<4e8 else None
    if D is None:
        sq=(Xs**2).sum(1); D=np.sqrt(np.maximum(sq[:,None]+sq[None,:]-2*Xs@Xs.T,0))
    cur=np.full(P,np.inf); sel=[]
    for _ in range(B):
        cost=np.minimum(cur[:,None],D).sum(0); cost[sel]=np.inf; j=int(np.argmin(cost)); sel.append(j); cur=np.minimum(cur,D[:,j])
    sel=np.array(sel); asg=sel[np.argmin(D[:,sel],1)]; w=np.array([(asg==s).sum() for s in sel],float)
    return sel,w

def draft1_estimate(c,B,m,rng,sm='gb'):
    """first-draft estimator (deterministic representatives from equal-mass strata of predicted cost; oracle viable membership given to it)"""
    P=c.P; vidx=np.flatnonzero(c.v); k=B-m
    T=rng.choice(vidx,min(m,len(vidx)),replace=False)
    sd_=int(rng.integers(1<<30))
    if sm=='auto':
        Xp=np.hstack([c.X,crit_feats(c,T)]); zh,_,_=fit_select([('gb',c.X,lambda: GradientBoostingRegressor(random_state=sd_,**GB)),('lin',c.X,lambda: LinGB(sd_)),('pilin',Xp,lambda: LinGB(sd_))],T,c.Z[T],sd_)
    else: zh=GradientBoostingRegressor(random_state=sd_,**GB).fit(c.X[T],c.Z[T]).predict(c.X)
    ord_=vidx[np.argsort(zh[vidx])]; strata=np.array_split(ord_,k); reps=[];w=[];vc=[]
    for st in strata:
        mu=zh[st].mean(); r=st[np.argmin(np.abs(zh[st]-mu))]; reps.append(r); w.append(len(st)); vc.append(c.Z[r]+mu-zh[r])
    vc=np.array(vc); w=np.array(w,float); w/=w.sum(); out={}
    mu=(w*vc).sum(); q=wq(vc,w,.9); out['Z_mean']=mu; out['Z_q90']=q; out['Z_cvar90']=q+(w*np.maximum(vc-q,0)).sum()/0.1
    out['lam']=((w[:,None]*c.lam[np.array(reps)]).sum(0),None)
    return out

def surrogate_only(c,B,rng,sm='gb'):
    T1=rng.choice(c.P,B,replace=False); sur=Surr(c,T1,rng,oof=False,sm=sm); pv=(sur.kh<=1).astype(float)
    out={'viab':pv.mean(),'kap_mean':sur.kh.mean(),'kap_q90':np.quantile(sur.kh,.9),'kap_q95':np.quantile(sur.kh,.95)}
    if pv.sum()>0:
        z=sur.zh[pv>0]; out['Z_mean']=z.mean(); q=np.quantile(z,.9); out['Z_q90']=q; out['Z_cvar90']=q+np.maximum(z-q,0).mean()/0.1
    return out


def greg_estimate(c,B,rng,crit=False):
    """Classical model-assisted (generalised regression, GREG) estimator under simple random sampling of B units:
    ridge working model on the same descriptors (optionally plus the criticality-guided ones), ridge penalty chosen by leave-one-out,
    estimate of a total = sum of fitted values over the population + (P/B) * sum of in-sample residuals,
    variance from the leave-one-out (jackknife) residuals.  Only totals/means are estimated (no quantiles or CVaR)."""
    P=c.P; S=rng.choice(P,B,replace=False); X=c.X
    if crit: X=np.hstack([X,crit_feats(c,S)])
    mu=X[S].mean(0); sd=X[S].std(0); sd[sd<1e-12]=1.0; Xs=(X-mu)/sd; XS=Xs[S]; XS=XS-XS.mean(0)
    U,sv,Vt=np.linalg.svd(XS,full_matrices=False)
    def fit(y):
        yc=y-y.mean(); uy=U.T@yc; best=None
        for al in np.logspace(-2,4,25):
            d=sv**2/(sv**2+al); fitted=U@(d*uy); h=1.0/B+(U**2)@d; loo=(yc-fitted)/np.maximum(1-h,1e-6); sc=np.mean(loo**2)
            if best is None or sc<best[0]: best=(sc,al,loo)
        _,al,loo=best; beta=Vt.T@((sv/(sv**2+al))*uy); pred=y.mean()+(Xs-Xs[S].mean(0))@beta
        return pred,loo
    f=1-B/P; vS=c.v[S].astype(float); out={}
    def total(y):
        pred,loo=fit(y); r=y-pred[S]; T=pred.sum()+P/B*r.sum(); return T,loo,pred
    zc=zcrit(B-1)
    Tv,lv,_=total(vS); Vv=P**2*f*np.var(lv,ddof=1)/B; out['viab']=(np.clip(Tv/P,0,1),(Tv-zc*np.sqrt(Vv))/P,(Tv+zc*np.sqrt(Vv))/P)
    Tk,lk,_=total(c.kappa[S]); Vk=P**2*f*np.var(lk,ddof=1)/B; out['kap_mean']=(Tk/P,(Tk-zc*np.sqrt(Vk))/P,(Tk+zc*np.sqrt(Vk))/P)
    Zv=np.where(c.v[S],c.Z[S],0.0); Tz,lz,_=total(Zv); mu_=Tz/Tv; e=lz-mu_*lv; se=np.sqrt(P**2*f*np.var(e,ddof=1)/B)/Tv
    out['Z_mean']=(mu_,mu_-zc*se,mu_+zc*se); out['_S']=S
    return out
