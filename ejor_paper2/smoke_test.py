"""End-to-end smoke test of the SSE code archive.  Run from anywhere:  python3 smoke_test.py [--no-external]

Level 1 (always):   every shipped ground-truth table loads, is consistent, and a shipped results table is regenerated from the raw replication files.
Level 2 (needs the external benchmark repository, see fetch_external.sh, or the family-C files which ship with the archive):
                    builds a population, runs Monte Carlo, SSE, SSE-X and GREG for two replications and checks the estimates are finite, inside [0,1] where they must be, and that the exact SSE
                    reproduces the exact population total when the budget equals the population.
Level 3 (needs the external repository):  re-solves three scenarios with the LP engine and compares them with the shipped ground truth.
Exit status 0 = all executed levels passed."""
import os, sys, glob, time, numpy as np
ROOT=os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT); sys.path.insert(0,ROOT)
ok=True
def check(name,cond,extra=''):
    global ok; ok&=bool(cond); print(('PASS ' if cond else 'FAIL ')+name+(' '+str(extra) if extra else ''),flush=True)
# ---------------------------------------------------------------- level 1
tr=sorted(glob.glob('truth/*.npz'))+sorted(glob.glob('familyC/truth/*.npz')); check('ground-truth files found',len(tr)>=12,len(tr))
for f in tr:
    z=np.load(f); k=z['kappa']; v=k<=1+1e-9
    good=np.isfinite(k).all() and (k>0).all() and v.mean()>0.2 and np.isfinite(z['Z'][v]).all()
    check(f'truth {os.path.basename(f)}: P={len(k)}, viable={v.mean():.2f}',good)
import pickle
res=glob.glob('results/*_e1d*.pkl'); check('raw replication files found',len(res)>0,len(res))
import agg
e=agg.load('e1d'); check('headline replications load',len(e)>100,len(e))
try:
    import analyze2; d=analyze2.data(); r=analyze2.ratios(d); x=r[(r.M=='SSE')&(r.t=='viab')].ratio
    check('regenerated RMSE ratios (SSE, viability) in (0,2)',(x>0).all() and (x<2).all(),np.round(x.values,2).tolist())
except Exception as ex: check('analysis modules',False,ex)
# ---------------------------------------------------------------- level 2
no_ext='--no-external' in sys.argv
def have_ext():
    from engine import DATA,GEN
    return os.path.isdir(DATA) and os.path.isdir(GEN)
import ssa
def run_case(spec,B,reps=2):
    t0=time.time(); c=ssa.Case(*spec); T=c.truth
    for rep in range(reps):
        rng=np.random.default_rng([7,rep])
        mc=ssa.mc_estimate(c,B,rng) if hasattr(ssa,'mc_estimate') else None
        o=ssa.ssa_estimate(c,B,max(int(.3*B),30),np.random.default_rng([8,rep]),sm='auto',vec=False)
        ox=ssa.ssa_estimate(c,B,max(int(.3*B),30),np.random.default_rng([9,rep]),sm='auto',vec=False,xfit=True)
        g=ssa.greg_estimate(c,B,np.random.default_rng([10,rep]))
        for nm,res in (('SSE',o),('SSE-X',ox),('GREG',g)):
            e=res['viab'][0]; check(f'{c.name} rep{rep} {nm}: viability estimate {e:.3f} vs truth {T["viab"]:.3f}',np.isfinite(e) and 0<=e<=1 and abs(e-T['viab'])<0.25)
    # exact when budget = population
    P=c.P; o=ssa.ssa_estimate(c,P,int(.3*P),np.random.default_rng(1),sm='auto',vec=False)
    check(f'{c.name}: SSE with B=P recovers the population viability rate',abs(o['viab'][0]-T['viab'])<1e-9,f'{o["viab"][0]:.6f} vs {T["viab"]:.6f}')
    print(f'  ({c.name}: {time.time()-t0:.0f} s)')
    return c
if not no_ext:
    fam_c_ok=os.path.exists('familyC/data_large/n500_s0.npz')
    if fam_c_ok:
        os.environ.setdefault('FAMC_DIR',os.path.join(ROOT,'familyC/data_large'))
    if have_ext():
        c=run_case(('B',70,0,0),60)
        # ---------------------------------------------------------------- level 3
        from engine import Instance
        I=c.I; rng=np.random.default_rng(3)
        for p in rng.choice(c.P,3,replace=False):
            k,pp,z,l,a,b=I.evaluate(c.g[p],c.d[p],c.phi[p])
            check(f're-solve scenario {p}: kappa* {k:.5f} vs shipped {c.kappa[p]:.5f}',abs(k-c.kappa[p])<1e-6*max(1,abs(k)))
            if np.isfinite(z) and np.isfinite(c.Z[p]): check(f're-solve scenario {p}: cost {z:.1f} vs shipped {c.Z[p]:.1f}',abs(z-c.Z[p])<1e-6*abs(z))
    else: print('SKIP level 2/3 for families A and B: external benchmark repository not found (run fetch_external.sh or set IOT_BENCH_DIR)')
    if fam_c_ok and os.path.exists('familyC/truth/C500_s0_p0_P1000.npz'): run_case(('C',500,0,0),90,reps=1)
print('\nALL EXECUTED CHECKS PASSED' if ok else '\nSOME CHECKS FAILED'); sys.exit(0 if ok else 1)
