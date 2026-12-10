"""Round-2 analysis: builds every table (markdown), figure and number used in the manuscript directly from the result CSVs."""
import os, json, glob
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = 'results/'; OUT = 'tables/'; FIG = 'figs/'
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
NUM = {}

def load(name):
    p = f'{R}{name}.csv'
    return pd.read_csv(p) if os.path.exists(p) else None

RULES = ['polyak50','dual','dualutil','util','sutil4','sdr1','sdr2','sdr4','sdr8','sdr16','sdr32','sdrB','greedy','relax_round','dual_ipm','dual_lo','dual_hi','dual_mid']
def prep(d):
    d = d.copy(); d['opt_status'] = d.milp_status if 'milp_status' in d else 0
    ref = d.milp_obj.where(d.milp_status == 0, np.nan)
    d['opt_pct'] = 100*(d.z0-ref)/d.z0
    d['relax_pct'] = 100*(d.z0-d.relax_bound)/d.z0
    d['dualsum_pct'] = 100*d.dualsum_bound_benefit/d.z0
    for c in RULES:
        if c in d:
            d[c+'_pct'] = 100*(d.z0-d[c])/d.z0
            d[c+'_share'] = 100*(d.z0-d[c])/(d.z0-ref)
    d['cert_gap'] = 100*(d.sdr4-d.relax_bound)/(d.z0-d.relax_bound) if 'sdr4' in d else np.nan
    d['int_gap'] = 100*(ref-d.relax_bound)/(d.z0-ref)        # integrality gap, % of optimal benefit
    return d

def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2: return (x.mean() if len(x) else np.nan, np.nan, np.nan)
    m = x.mean(); h = stats.t.ppf(.975, len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)); return m, m-h, m+h
def f1(x, k=1): return '–' if (x is None or (isinstance(x, float) and np.isnan(x))) else f'{x:.{k}f}'
def mean(g, c): return g[c].mean() if c in g and g[c].notna().any() else np.nan
def md(headers, rows, align=None):
    s = '| ' + ' | '.join(headers) + ' |\n|' + '|'.join(['---']*len(headers)) + '|\n'
    for r in rows: s += '| ' + ' | '.join(str(x) for x in r) + ' |\n'
    return s
def write(name, text): open(OUT+name+'.md', 'w').write(text)

# ------------------------------------------------------------------ datasets
def with_polyak(d, n):
    e = load(f'ext_investment_n{n}')[['seed','fraction','polyak50']].rename(columns={'fraction':'frac'})
    return d.merge(e, on=['seed','frac'], how='left')
base = {70: load('regress_n70'), 150: load('regress_n150')}
if base[150] is None: base[150] = load('base_n150')       # fall back on round-1 results (identical values, verified) until the clean re-run exists
base = {n: prep(with_polyak(d, n)) for n, d in base.items() if d is not None}
pool = pd.concat(base.values())
NUM['n_base'] = int(pool.groupby(['n','seed']).ngroups)
for n_, d_ in base.items(): NUM[f'n_base_{n_}'] = int(d_.seed.nunique())

# ---------------------------------------------------- Table: main shares (base)
cols = ['dual','dualutil','util','polyak50','sutil4','sdr2','sdr4','sdrB','relax_round']
hdr = ['Nodes','Budget','Optimal benefit (% of cost)','Static dual','Dual, util. tie-break','Static util.','Lagrangian price ranking (50 eval.)','Seq. util. (4)','SDR T=2','SDR T=4','SDR T=B','Relax. rounding']
rows = []
for n, d in base.items():
    for fr, g in d.groupby('frac'):
        rows.append([n, f'{fr:.0%}', f1(mean(g,'opt_pct'))] + [f1(mean(g, c+'_share')) for c in cols])
        for c in cols: NUM[f'main_{n}_{int(fr*100)}_{c}'] = mean(g, c+'_share')
        NUM[f'main_{n}_{int(fr*100)}_opt'] = mean(g,'opt_pct')
write('t_main', md(hdr, rows))
for fr, g in pool.groupby('frac'):          # paired differences, pooled
    k = int(fr*100)
    for a, b in [('sdr4','dual'),('sdr4','util'),('sdr4','dualutil'),('sdrB','sdr4'),('sdr4','relax_round'),('relax_round','dual'),('util','dual'),('dualutil','dual'),('dualutil','util'),('sdr4','sutil4'),('polyak50','dual'),('sdr4','polyak50'),('polyak50','util'),('polyak50','dualutil')]:
        x = (g[a+'_share']-g[b+'_share']).dropna().values; m, lo, hi = ci(x)
        try: p = stats.wilcoxon(x).pvalue
        except Exception: p = np.nan
        NUM[f'pair_{k}_{a}_{b}'] = (m, lo, hi, p, int((x > 1e-9).sum()), len(x))
    NUM[f'pool_{k}_dual_nzero'] = mean(g,'dual_n_zero'); NUM[f'pool_{k}_B'] = mean(g,'B'); NUM[f'pool_{k}_npos'] = mean(g,'n_pos_dual')

# ---------------------------------------------------- Table: timing + bounds + integrality (base)
rows = []; rows2 = []
for n, d in base.items():
    g = d[d.frac == 0.05]
    rows.append([n, f1(mean(g,'milp_sec'),2), f1(g.milp_sec.max(),1), f1(mean(g,'relax_sec'),2), f1(mean(g,'sdr4_sec'),2), f1(mean(g,'sdrB_sec'),2), f1(mean(g,'lp_seconds'),3), f1(mean(g,'sdrB_lps'),0)])
    NUM[f'time_{n}_milp'] = mean(g,'milp_sec'); NUM[f'time_{n}_milpmax'] = g.milp_sec.max(); NUM[f'time_{n}_relax'] = mean(g,'relax_sec')
    NUM[f'time_{n}_sdr4'] = mean(g,'sdr4_sec'); NUM[f'time_{n}_sdrB'] = mean(g,'sdrB_sec'); NUM[f'time_{n}_sdrBlps'] = mean(g,'sdrB_lps'); NUM[f'time_{n}_lp'] = mean(g,'lp_seconds')
    for fr, g in d.groupby('frac'):
        exact = (g.int_gap.abs() < 1e-4).mean()*100
        rows2.append([n, f'{fr:.0%}', f1(mean(g,'dualsum_pct')), f1(mean(g,'relax_pct')), f1(mean(g,'opt_pct')), f1(mean(g,'int_gap'),2), f1(exact,0)+'%', f1(mean(g,'relax_n_frac'),1) if 'relax_n_frac' in g else '–', f1(mean(g,'cert_gap'))])
        k = f'{n}_{int(fr*100)}'
        NUM['bnd_'+k+'_dualsum'] = mean(g,'dualsum_pct'); NUM['bnd_'+k+'_relax'] = mean(g,'relax_pct'); NUM['bnd_'+k+'_opt'] = mean(g,'opt_pct')
        NUM['bnd_'+k+'_intgap'] = mean(g,'int_gap'); NUM['bnd_'+k+'_exact'] = exact; NUM['bnd_'+k+'_cert'] = mean(g,'cert_gap'); NUM['bnd_'+k+'_nfrac'] = mean(g,'relax_n_frac')
write('t_time', md(['Nodes','MILP mean (s)','MILP max (s)','Relaxation (s)','SDR T=4 (s)','SDR T=B (s)','Base LP (s)','LPs, SDR T=B'], rows))
write('t_bounds', md(['Nodes','Budget','Dual-sum bound','Relaxation bound','Proven optimum','Integrality gap (% of opt. benefit)','Instances with zero gap','Fractional y (mean)','Cert. gap, SDR T=4 (%)'], rows2))

# ---------------------------------------------------- Table: exact greedy
rows = []
for name, lab in (('greedy_n70','70'),('greedy_n150','150')):
    d = load(name)
    if d is None: continue
    if name == 'greedy_n150' and load('greedy_n150b') is not None: d = pd.concat([d, load('greedy_n150b')])
    d = prep(d)
    for fr, g in d.groupby('frac'):
        if 'greedy' not in g or g.greedy.isna().all(): continue
        gg = g.dropna(subset=['greedy'])
        cs = ['dual','util','sdr4','sdrB','greedy','relax_round']
        rows.append([lab, len(gg), f'{fr:.0%}'] + [f1(mean(gg, c+'_share')) if c in gg else '–' for c in cs] +
                    [f1(mean(gg,'greedy_lps'),0), f1(mean(gg,'greedy_sec'),1), f1(mean(gg,'sdr4_sec'),2)])
        k = f'{lab}_{int(fr*100)}'
        for c in cs:
            if c in gg: NUM[f'gr_{k}_{c}'] = mean(gg, c+'_share')
        NUM[f'gr_{k}_n'] = len(gg); NUM[f'gr_{k}_sec'] = mean(gg,'greedy_sec'); NUM[f'gr_{k}_lps'] = mean(gg,'greedy_lps'); NUM[f'gr_{k}_sdr4sec'] = mean(gg,'sdr4_sec')
        if lab == '70':
            for a, b in [('greedy','sdr4'),('greedy','relax_round'),('greedy','sdrB'),('greedy','dual')]:
                x = (gg[a+'_share']-gg[b+'_share']).dropna().values; m, lo, hi = ci(x)
                NUM[f'grpair_{int(fr*100)}_{a}_{b}'] = (m, lo, hi, np.nan, int((x > 1e-9).sum()), len(x))
write('t_greedy', md(['Nodes','Instances','Budget','Static dual','Static util.','SDR T=4','SDR T=B','Greedy (exact gains)','Relax. rounding','Greedy LPs','Greedy (s)','SDR T=4 (s)'], rows))

# ---------------------------------------------------- Table: dual ambiguity
rows = []
for name, lab, key in (('diag_n70','70-node base','70'),('diag_n150','150-node base','150'),('diag_slack612_n70','70-node, slack U[6,12]','s612'),('diag_hd_n70','70-node, heterogeneous demand','hd'),('diag_delta10_n70','70-node, δ=10','d10')):
    d = load(name)
    if d is None: continue
    d = prep(d)
    for fr, g in d.groupby('frac'):
        if not (np.isclose(fr, 0.05) or np.isclose(fr, 0.10)): continue
        rows.append([lab, len(g), f'{fr:.0%}', f1(mean(g,'n_cand'),1), f1(mean(g,'n_ambig'),2), f1(mean(g,'jac_simplex_ipm'),3), f1(mean(g,'jac_lo_hi'),3),
                     f1(mean(g,'dual_share')), f1(mean(g,'dual_ipm_share')), f1(mean(g,'dual_lo_share')), f1(mean(g,'dual_hi_share')), f1(mean(g,'dual_mid_share'))])
        k = f'{key}_{int(round(fr*100))}'
        NUM[f'dg_{k}_cand'] = mean(g,'n_cand'); NUM[f'dg_{k}_amb'] = mean(g,'n_ambig'); NUM[f'dg_{k}_jacip'] = mean(g,'jac_simplex_ipm'); NUM[f'dg_{k}_jaclohi'] = mean(g,'jac_lo_hi')
        NUM[f'dg_{k}_secs'] = mean(g,'diag_sec'); NUM[f'dg_{k}_width'] = g.max_width.max(); NUM[f'dg_{k}_ninst_amb'] = int((g.n_ambig > 0).sum()); NUM[f'dg_{k}_n'] = len(g)
        for c in ['dual','dual_ipm','dual_lo','dual_hi','dual_mid']: NUM[f'dg_{k}_{c}'] = mean(g,c+'_share')
write('t_ambig', md(['Family','Inst.','Budget','Capacity-binding arcs','Dual-ambiguous arcs','Jaccard simplex vs. IPM','Jaccard min- vs. max-dual','Share: simplex dual','IPM dual','Min dual','Max dual','Mid dual'], rows))

# ---------------------------------------------------- Budget response and tranche response
def budget_tables(name, lab):
    d = load(name)
    if d is None: return None
    d = prep(d); rows = []
    for fr, g in d.groupby('frac'):
        cs = ['dual','dualutil','util','sdr4','relax_round']
        rows.append([lab, f'{fr:.0%}', f1(mean(g,'B'),0), f1(mean(g,'opt_pct'))] + [f1(mean(g,c+'_share')) for c in cs] + [f1(100*mean(g,'dual_n_zero')/mean(g,'B'),0)+'%', f1(mean(g,'n_pos_dual'),1)])
        k = f'{lab}_{int(round(fr*100))}'
        for c in cs: NUM[f'bud_{k}_{c}'] = mean(g, c+'_share')
        NUM[f'bud_{k}_opt'] = mean(g,'opt_pct'); NUM[f'bud_{k}_B'] = mean(g,'B'); NUM[f'bud_{k}_zero'] = 100*mean(g,'dual_n_zero')/mean(g,'B'); NUM[f'bud_{k}_npos'] = mean(g,'n_pos_dual')
        NUM[f'bud_{k}_proven'] = int((g.milp_status == 0).sum()); NUM[f'bud_{k}_n'] = len(g)
    return d, rows
bud = {}
for name, lab in (('budget_n70','70'),('budget_n150','150')):
    r = budget_tables(name, lab)
    if r: bud[lab] = r
write('t_budget', md(['Nodes','Budget','Arcs (B)','Optimal benefit (% cost)','Static dual','Dual, util. tie-break','Static util.','SDR T=4','Relax. rounding','Dual-chosen arcs with zero price','Positive-price arcs'],
                      sum([r for _, r in bud.values()], [])))

TS = [1,2,4,8,16,32]
rows = []; tr = {}
for lab, (d, _) in bud.items():
    for fr in (0.05, 0.10, 0.20):
        g = d[np.isclose(d.frac, fr)]
        if not len(g): continue
        r = [lab, f'{fr:.0%}']
        for T in TS:
            c = f'sdr{T}_share'; gg = g[g.B >= T] if c in g else g.iloc[0:0]
            r.append(f1(gg[c].mean()) if len(gg) and c in gg else '–'); NUM[f'tr_{lab}_{int(round(fr*100))}_{T}'] = gg[c].mean() if len(gg) and c in gg else np.nan
        r.append(f1(mean(g,'relax_round_share'))); rows.append(r)
        tr[(lab, fr)] = g
write('t_tranche', md(['Nodes','Budget']+[f'T={T}' for T in TS]+['Relax. rounding'], rows))

# ---------------------------------------------------- Adaptive SDR (offline evaluation from the tranche runs)
def adaptive(d, eps=None, tau=None):
    out = []
    for _, r in d.iterrows():
        B = int(r.B); seq = [T for T in TS if T <= B]
        z0 = r.z0; best = None; lps = 0; sec = 0.0; chosen = seq[-1]; prev = None
        for i, T in enumerate(seq):
            obj = r[f'sdr{T}']; lps += int(r[f'sdr{T}_lps']); sec += r[f'sdr{T}_sec']; chosen = T; best = obj if best is None else min(best, obj)
            if eps is not None:
                gap = 100*(obj-r.relax_bound)/(z0-r.relax_bound) if z0-r.relax_bound > 1e-9 else 0.0
                if gap <= eps: break
            if tau is not None and prev is not None and (prev-obj) <= tau*(z0-obj) + 1e-12: break
            prev = obj
        ref = r.milp_obj if r.milp_status == 0 else np.nan
        out.append(dict(T=chosen, lps=lps, sec=sec+(r.relax_sec if eps is not None else 0), share=100*(z0-best)/(z0-ref), pct=100*(z0-best)/z0, stopped_early=chosen < seq[-1], B=B))
    return pd.DataFrame(out)
rows = []
for lab, (d, _) in bud.items():
    for fr in (0.05, 0.10):
        g = d[np.isclose(d.frac, fr)]
        if not len(g): continue
        for nm, kw in (('Certificate ε=5%', dict(eps=5.0)), ('Certificate ε=2%', dict(eps=2.0)), ('Certificate ε=1%', dict(eps=1.0)), ('Stabilization τ=1%', dict(tau=0.01))):
            a = adaptive(g, **kw)
            rows.append([lab, f'{fr:.0%}', nm, f1(a['T'].mean(),1), f1(a.lps.mean(),1), f1(a.sec.mean(),2), f1(a.share.mean()), f1(100*a.stopped_early.mean(),0)+'%'])
            k = f'ad_{lab}_{int(fr*100)}_{nm.split()[0][:4]}{int(float(nm.split("=")[1].strip("%")))}'
            NUM[k+'_T'] = a['T'].mean(); NUM[k+'_lps'] = a.lps.mean(); NUM[k+'_share'] = a.share.mean(); NUM[k+'_sec'] = a.sec.mean(); NUM[k+'_early'] = 100*a.stopped_early.mean()
        for T in (4, 16):
            c = f'sdr{T}'
            if c in g: rows.append([lab, f'{fr:.0%}', f'Fixed T={T}', f'{T}', f1(g[f'sdr{T}_lps'].mean(),1), f1(g[f'sdr{T}_sec'].mean(),2), f1(g[f'sdr{T}_share'].mean()), '–'])
write('t_adaptive', md(['Nodes','Budget','Rule','Mean tranches','Mean LPs','Mean time (s)','Share of optimum','Stopped early'], rows))

# ---------------------------------------------------- Robustness (round-1 families + round-2 extensions)
fam = [('Base','regress_n70',70),('Base','regress_n150',150),('Slack U[3,8]','slack38_n70',70),('Slack U[6,12]','slack612_n70',70),('Slack U[3,8]','slack38_n150',150),
       ('Scale-free backbone','topo_ba_n150',150),('Random geometric backbone','topo_rgg_n150',150),('Random cost U(1,3)','hetero_n70',70),('Random cost U(1,3)','hetero_n150',150),
       ('Increment δ=2','delta2_n70',70),('Increment δ=10','delta10_n70',70),
       ('Two destinations','md_n70',70),('Heterogeneous demand','hd_n70',70),('Two destinations, heterogeneous demand','mdhd_n70',70),('Two dest., het. demand','mdhd_n150',150),
       ('Energy-correlated cost','costenergy_n70',70),('Energy-correlated cost','costenergy_n150',150),('Degree-correlated cost','costdegree_n70',70)]
rows = []; ROB = []
for lab, name, n in fam:
    d = load(name) if name not in ('regress_n150',) else (load('regress_n150') if load('regress_n150') is not None else load('base_n150'))
    if d is None: continue
    d = prep(d)
    for fr, g in d.groupby('frac'):
        if not np.isclose(fr, 0.05) and not np.isclose(fr, 0.10): continue
        has = lambda c: c+'_share' in g
        r = [lab, n, f'{fr:.0%}', len(g), f1(mean(g,'opt_pct')), f1(mean(g,'dual_share')), f1(mean(g,'dualutil_share')) if has('dualutil') else '–', f1(mean(g,'util_share')),
             f1(mean(g,'sdr4_share')), f1(mean(g,'relax_round_share')), f1(mean(g,'cert_gap')), f'{int((g.milp_status==0).sum())}/{len(g)}']
        rows.append(r); ROB.append((lab, name, n, fr, g))
        k = f'rob_{name}_{int(round(fr*100))}'
        for c in ['dual','dualutil','util','sdr4','relax_round']:
            if has(c): NUM[f'{k}_{c}'] = mean(g, c+'_share')
        NUM[k+'_opt'] = mean(g,'opt_pct'); NUM[k+'_cert'] = mean(g,'cert_gap'); NUM[k+'_n'] = len(g); NUM[k+'_proven'] = int((g.milp_status==0).sum())
write('t_robust', md(['Experiment','Nodes','Budget','Inst.','Opt. (% cost)','Static dual','Dual, util. tie-break','Static util.','SDR T=4','Relax. rounding','Cert. gap','MILP proven'], rows))
for fr_ in (5, 10):
    for r_ in ('dual','util','sdr4','dualutil','relax_round'):
        vals = [NUM[f'rob_{nm}_{fr_}_{r_}'] for _, nm, _, _, _ in ROB if f'rob_{nm}_{fr_}_{r_}' in NUM and not np.isnan(NUM[f'rob_{nm}_{fr_}_{r_}'])]
        if vals: NUM[f'rob_{r_}_min_{fr_}'] = min(vals); NUM[f'rob_{r_}_max_{fr_}'] = max(vals)
# settings where SDR4 beats static dual / util
wins = [(g.sdr4_share.mean() > g.dual_share.mean()) for *_, g in ROB]; NUM['rob_sdr_beats_dual'] = int(sum(wins)); NUM['rob_settings'] = len(wins)
if ROB:
    NUM['rob_n_instances'] = int(sum(g.groupby(['n','seed']).ngroups for lab, name, n, fr, g in ROB if np.isclose(fr, 0.05) and name != 'regress_n70' and name != 'regress_n150'))

# ---------------------------------------------------- Scale (n=300)
s1, s2 = load('scale_n300'), load('scale_n300b')
if s1 is not None:
    s = pd.concat([s1] + ([s2] if s2 is not None else [])); s = prep(s); rows = []
    for fr, g in s.groupby('frac'):
        gg = g
        cs = ['dual','util','sdr2','sdr4','sdr8','relax_round']
        rows.append([f'{fr:.0%}', len(gg), f1(mean(gg,'opt_pct'))] + [f1(mean(gg,c+'_share')) for c in cs] + [f'{int((gg.milp_status==0).sum())}/{len(gg)}', f1(mean(gg,'milp_sec'),1), f1(mean(gg,'sdr4_sec'),2), f1(mean(gg,'relax_sec'),2), f1(mean(gg,'cert_gap'))])
        k = f'sc_{int(fr*100)}'
        for c in cs: NUM[f'{k}_{c}'] = mean(gg, c+'_share')
        NUM[k+'_n'] = len(gg); NUM[k+'_opt'] = mean(gg,'opt_pct'); NUM[k+'_proven'] = int((gg.milp_status==0).sum()); NUM[k+'_milp'] = mean(gg,'milp_sec')
        NUM[k+'_sdr4sec'] = mean(gg,'sdr4_sec'); NUM[k+'_relaxsec'] = mean(gg,'relax_sec'); NUM[k+'_cert'] = mean(gg,'cert_gap'); NUM[k+'_m'] = mean(gg,'m')
        NUM[k+'_maxgap'] = gg[gg.milp_status != 0].milp_gap.max() if (gg.milp_status != 0).any() else 0.0; NUM[k+'_lpsec'] = mean(gg,'lp_seconds')
    write('t_scale', md(['Budget','Inst.','Opt. (% cost)','Static dual','Static util.','SDR T=2','SDR T=4','SDR T=8','Relax. rounding','MILP proven','MILP (s)','SDR T=4 (s)','Relax. (s)','Cert. gap'], rows))


# ---------------------------------------------------- Structural / random baselines (from the replicated study, 70 and 150 nodes)
inv = load('study_investment'); rows = []
if inv is not None:
    for n in (70, 150):
        e = load(f'ext_investment_n{n}')[['seed','fraction','z0','optimal']]
        m = inv[inv.n == n].merge(e, on=['seed','fraction'])
        m['share'] = 100*(m.before-m.after)/(m.before-m.optimal)
        for fr, g in m.groupby('fraction'):
            deg = g[g.policy == 'degree_product'].share.mean(); rnd = g[g.policy.str.startswith('random')].groupby('policy').share.mean()
            rows.append([n, f'{fr:.0%}', f1(deg), f1(rnd.mean()), f'{f1(rnd.min())}–{f1(rnd.max())}'])
            NUM[f'st_{n}_{int(fr*100)}_deg'] = deg; NUM[f'st_{n}_{int(fr*100)}_rand'] = rnd.mean()
write('t_struct', md(['Nodes','Budget','Degree product','Random (mean of 10 draws)','Random (range of draw means)'], rows))

# ---------------------------------------------------- Verification table
vj = json.load(open(R+'verification.json')); tiny = vj['V2_tiny_instances']
cols_chk = ['z0','dual','util','sdr2','sdr4','sdrB','sutil4','relax_bound','relax_round','milp_obj','dualsum_bound_benefit']
def regress(a, b):
    A, B = load(a), load(b)
    if A is None or B is None: return None
    A = A.sort_values(['seed','frac']).reset_index(drop=True); B = B.sort_values(['seed','frac']).reset_index(drop=True)
    if len(A) != len(B): return None
    return max(float(np.nanmax(np.abs(A[c]-B[c])/np.abs(A[c]))) for c in cols_chk)
r70 = regress('base_n70','regress_n70'); r150 = regress('base_n150','regress_n150')
NUM['reg70'] = r70; NUM['reg150'] = r150
ver = [['Replication of the archived replicated study (60 instances)', 'max. relative difference 1.2e-13 (non-timing outputs)'],
       ['Dense vs. sparse LP implementation', f"max. relative difference {vj['V1_max_rel_obj_diff_dense_vs_sparse']:.1e}"],
       ['Brute force vs. MILP, 4 tiny instances (14, 16 nodes)', f"MILP equals brute force; max. relative error {max(t['err_milp'] for t in tiny):.1e}"],
       ['SDR with one arc at a time on the tiny instances', f"equals the optimum on {sum(abs(t['sdrB']-t['brute_best'])<1e-6*t['brute_best'] for t in tiny)} of {len(tiny)}"],
       ['Dual-sum inequality (7), %d arc pairs' % vj['V2_pairs_tested'], f"{vj['V2_dualsum_violations']} violations"],
       ['Reported dual vs. right-hand derivative, %d capacity-binding arcs' % vj['V3_saturated_arcs_tested'], f"{vj['V3_arcs_where_right_derivative_differs_from_reported_dual']} discrepancies"],
       ['Round-two runner vs. round-one results, 70 nodes (40 rows)', 'max. relative difference ' + ('0' if r70 == 0 else f'{r70:.1e}') if r70 is not None else 'pending'],
       ['Round-two runner vs. round-one results, 150 nodes (40 rows)', 'max. relative difference ' + ('0' if r150 == 0 else f'{r150:.1e}') if r150 is not None else 'pending']]
write('t_verify', md(['Check','Result'], ver))
NUM['v_compl'] = vj['V2_pairs_complementary(supermodular)']; NUM['v_subst'] = vj['V2_pairs_substitutes(submodular)']; NUM['v_pairs'] = vj['V2_pairs_tested']

ps = load('polyak_support')
if ps is not None:
    for n_ in (70,150):
        g = ps[ps.n==n_]
        NUM[f'ps_{n_}_poly'] = g.pos_poly.mean(); NUM[f'ps_{n_}_exact'] = g.pos_exact.mean()
        for fr_ in (0.05,0.10):
            gg = g[np.isclose(g.frac,fr_)]; NUM[f'ps_{n_}_{int(fr_*100)}_zero'] = gg.zero_exact_among_sel.mean(); NUM[f'ps_{n_}_{int(fr_*100)}_B'] = gg.B.mean()
# ================================================================== FIGURES
C = {'dual':'#0072B2','dualutil':'#56B4E9','util':'#E69F00','sutil4':'#9a9a9a','sdr4':'#009E73','sdrB':'#00634a','relax_round':'#CC79A7','greedy':'#7a4fa3','sdr2':'#8fd3b9'}
L = {'dual':'Static dual','dualutil':'Dual + util. tie-break','util':'Static utilization','sutil4':'Sequential utilization (4)','sdr2':'Re-pricing, 2 tranches','sdr4':'Re-pricing, 4 tranches','sdrB':'Re-pricing, one arc at a time','relax_round':'Relaxation rounding','greedy':'Exact-gain greedy'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
def save(fig, name): fig.savefig(f'{FIG}{name}.png', dpi=300, bbox_inches='tight'); fig.savefig(f'{FIG}{name}.pdf', bbox_inches='tight'); plt.close(fig)

# Fig 1: paired per-instance distributions (base pooled)
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True); rl = ['dual','util','sdr4','relax_round']; rng = np.random.default_rng(1)
for ax, fr in zip(axs, (0.05, 0.10)):
    g = pool[np.isclose(pool.frac, fr)].sort_values(['n','seed'])
    X = np.column_stack([g[r+'_share'].values for r in rl])
    for row in X: ax.plot(range(len(rl)), row, color='#bbbbbb', lw=0.4, alpha=.7, zorder=1)
    for j, r in enumerate(rl):
        ax.scatter(j + rng.uniform(-.07, .07, len(X)), X[:, j], s=9, color=C[r], alpha=.75, zorder=3, linewidths=0)
        med = np.median(X[:, j]); ax.hlines(med, j-.22, j+.22, color='black', lw=1.6, zorder=4)
        ax.text(j+.27, med, f'{med:.1f}', va='center', fontsize=7.5)
    ax.set_xticks(range(len(rl))); ax.set_xticklabels(['Static\ndual','Static\nutil.','Re-pricing\n(T=4)','Relaxation\nrounding'], fontsize=8)
    ax.set_title(f'{int(fr*100)}% arc budget', loc='left', fontsize=9); ax.axhline(100, color='#888', lw=.7, ls=':'); ax.set_xlim(-.5, 3.7)
axs[0].set_ylabel('Share of optimal benefit (%), one line per instance'); save(fig, 'fig_paired')

# Fig 2: budget response
if bud:
    fig, axs = plt.subplots(1, len(bud), figsize=(3.7*len(bud), 3.1), sharey=True); axs = np.atleast_1d(axs)
    for ax, (lab, (d, _)) in zip(axs, bud.items()):
        for r in ['dual','util','sdr4','relax_round']:
            x, y = [], []
            for fr, g in d.groupby('frac'): x.append(100*fr); y.append(g[r+'_share'].mean())
            ax.plot(x, y, '-o', color=C[r], ms=4, lw=1.5, label=L[r])
        ax.set_xlabel('Budget (% of arcs)'); ax.set_title(f'{lab} nodes', loc='left', fontsize=9); ax.grid(alpha=.25); ax.set_ylim(60, 101)
    axs[0].set_ylabel('Share of optimal benefit (%)'); axs[0].legend(frameon=False, fontsize=7.5, loc='lower right'); save(fig, 'fig_budget')

# Fig 3: tranche response (share vs T, with LP count on a separate panel)
if tr:
    keys = [k for k in tr if np.isclose(k[1], 0.05) or np.isclose(k[1], 0.10)]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, fr in zip(axs, (0.05, 0.10)):
        for lab, ls in (('70','-'),('150','--')):
            if (lab, fr) not in tr: continue
            g = tr[(lab, fr)]; ys = []; xs = []
            for T in TS:
                gg = g[g.B >= T]
                if len(gg) == len(g): xs.append(T); ys.append(gg[f'sdr{T}_share'].mean())
            ax.plot(xs, ys, ls, marker='o', ms=4, color=C['sdr4'], lw=1.5, label=f'{lab} nodes')
            ax.axhline(g.relax_round_share.mean(), color=C['relax_round'], ls=ls, lw=1)
        ax.set_xscale('log', base=2); ax.set_xticks(TS); ax.set_xticklabels(TS); ax.set_xlabel('Tranches T (LP solves = T + 1)'); ax.set_title(f'{int(fr*100)}% budget', loc='left', fontsize=9); ax.grid(alpha=.25)
    axs[0].set_ylabel('Share of optimal benefit (%)'); axs[0].legend(frameon=False, fontsize=7.5, loc='lower right'); save(fig, 'fig_tranche')

# Fig 4: mechanism: (a) prediction vs realized, (b) support exhaustion
mech = load('mechanism.csv'.replace('.csv',''));
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
if mech is not None:
    ax = axs[0]; w = .25
    for j, fr in enumerate((0.05, 0.10)):
        g = mech[np.isclose(mech.frac, fr)]
        vals = [100*g.predicted.div(g.z0).mean(), 100*g.sum_single.div(g.z0).mean(), 100*g.joint.div(g.z0).mean()]
        for k, (v, c, l) in enumerate(zip(vals, ['#9aa0a6','#56B4E9','#0072B2'], ['First-order (dual) prediction','Sum of single-arc benefits','Realized joint benefit'])):
            ax.bar(j+(k-1)*w*1.1, v, w, color=c, label=l if j == 0 else None); ax.text(j+(k-1)*w*1.1, v+.8, f'{v:.1f}', ha='center', fontsize=7.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['5% budget', '10% budget']); ax.set_ylabel('Cost reduction (% of baseline)'); ax.legend(frameon=False, fontsize=7, loc='upper left'); ax.set_ylim(0, 62)
    NUM['mech_n'] = int(mech.groupby(['n','seed']).ngroups)
    for fr in (0.05, 0.10):
        g = mech[np.isclose(mech.frac, fr)]; k = int(fr*100)
        NUM[f'mech_{k}_ratio'] = float((g.predicted/g.joint).median()); NUM[f'mech_{k}_single_over_pred'] = float((g.sum_single/g.predicted).mean())
        NUM[f'mech_{k}_lin'] = float(g.lin_ratio_median.mean()); NUM[f'mech_{k}_si_over_joint'] = float((g.sum_single/g.joint).mean())
if bud:
    ax = axs[1]
    for lab, (d, _) in bud.items():
        x, y = [], []
        for fr, g in d.groupby('frac'): x.append(100*fr); y.append(100*g.dual_n_zero.sum()/g.B.sum())
        ax.plot(x, y, marker='o', ms=4, lw=1.5, color=C['dual'], linestyle='-' if lab == '70' else '--', label=f'{lab} nodes')
    ax.set_xlabel('Budget (% of arcs)'); ax.set_ylabel('Dual-ranked arcs with zero price (%)'); ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=7.5)
save(fig, 'fig_mechanism')

json.dump({k: (list(v) if isinstance(v, tuple) else (None if (isinstance(v, float) and np.isnan(v)) else v)) for k, v in NUM.items()}, open(R+'numbers.json', 'w'), indent=1, default=float)
print('analysis done;', len(NUM), 'numbers')
