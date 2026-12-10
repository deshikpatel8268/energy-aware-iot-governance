# Reproducibility archive: EJOR submission (Draft 6)

Code and data for "Budgeted capacity expansion in energy-state-weighted multicommodity networks: limits of static shadow-price rankings and sequential re-pricing with a relaxation bound" (prepared for submission to the European Journal of Operational Research).

All data in this study are **synthetic and simulation-generated**. No field or measured data are used.

Python 3.13, NumPy, SciPy (HiGHS 1.12), pandas, networkx, matplotlib; single thread. Run everything from this folder.

## Frozen datasets are the default input
- `datasets/instances/*.json`: 196 synthetic instances (fields: `meta`, `nodes`, `arcs`, `demand_injection_by_service`, `upgrade_cost_models`); `datasets/manifest.csv` has SHA-256 checksums; `datasets/verification_datasets.json` records that every file equals the generator output exactly and that the baseline LP optimum recomputed from each file matches `z0` in the original result files (196 of 196; maximum relative difference 2.3e-16).
- The runners (`run_batch.py`, `run_batch2.py`, and every library function through `exp_lib.gen2` and `exp2.gen3`) **read these files by default** (`--use-frozen`, or `EJOR_SOURCE=frozen`). `--generate` (or `EJOR_SOURCE=generate`) rebuilds an instance from its seed; it is used only to build or validate the datasets. A configuration that is not in the datasets raises an error instead of silently generating data.
- The reported results were computed from instances regenerated from seeds before the files were exported. The files are identical to that output, so rerunning from the files reproduces the non-timing results. `results/verification_frozen_runners.json` records a smoke test of both runners on frozen files: maximum difference 0.0 against the stored results. The full experiments were not repeated.
- The files are fixed. New instances (other sizes, new families) are to be added as new files; existing files must not be changed.

## Code
- `authors_code/`: generator and LP helpers of the replicated study, unchanged. `exp_lib.py`: round-one library. `exp2.py`: round-two library (multi-destination and heterogeneous-demand generator, structured costs, exact-gain greedy with dual fallback, dual-face diagnostic, interior-point duals, tranche and budget runs).
- Commands: `chainC.sh` (round one), `queueP.sh`, `queueQ.sh`, `queueR.sh`, `queueS.sh` (round two). Example: `python3 run_batch2.py regress_n70 '{"n":70,"seeds":[0,20],"Ts":[2,4],"tall_max":90,"tl":300}'`.
- Analysis: `analyze2.py` builds tables, figures and `results/numbers.json`; `analyze3.py` adds the budget-to-support table and the greedy-fallback numbers; `analyze4.py` adds the 300-node table for all 20 instances.
- Checks: `verify.py` (uses the generators for small test sizes), `mechanism.py`, `polyak_support.py`, `verify_datasets.py`, `verify_parallel.py` (Proposition 6 by exhaustive enumeration on 600 random instances), `greedy_fallback_count.py`.
- `results/ext_*.csv` and `results/study_investment.csv` are outputs of the earlier extended and replicated studies (also simulation outputs), used only for the Lagrangian-ranking analysis and the structural baselines.

The original code was AI-written and not independently validated by its authors; the checks are in Section 6.3 of the manuscript. The authors should re-run everything on their own machine.

## Setup
```
python3 -m pip install -r requirements.txt
```
The original study used Python 3.13 and SciPy with its bundled HiGHS 1.12, single thread; the exact package versions were not recorded. `requirements.txt` pins versions with which the stored tables and `results/numbers.json` were reproduced exactly (timings aside). Installing a separate HiGHS package does not change the HiGHS bundled with SciPy.

## Quick checks (minutes)
```
python3 verify_datasets.py   # 196 instances: files equal the generator output; z0 matches (max rel. diff 2.3e-16)
python3 verify.py
python3 verify_parallel.py   # Proposition 6, exhaustive enumeration on 600 random instances
```
Rebuilding the tables and figures from the stored results takes minutes: `python3 analyze2.py && python3 analyze3.py && python3 analyze4.py`.

## Full rerun (long; run it in a copy)
`bash run_all.sh` reruns every experiment of this paper and then rebuilds the tables and figures. It **overwrites** `results/`, `tables/` and `figs/`, so run it in a copy of this folder. Order: `queueA.sh` (base experiments, first 11 seeds of the 300-node study, greedy seeds 6-13 at 150 nodes), `chainC.sh` (round one), `queueQ.sh`, `queueR.sh`, `queueS.sh`, `queueP.sh` (round two), `mechanism.py`, `greedy_fallback_count.py`, `polyak_support.py`, the verification scripts, then `analyze2.py`, `analyze3.py`, `analyze4.py`. Every script stops at the first error.

The commands in `queueA.sh` were not in the original archive. They were reconstructed from the parameters stored in the result files and checked by rerunning one seed of each on the frozen instances: all non-timing columns were identical to the stored results.

Stored inputs from the earlier studies are not rerun here: `results/ext_investment_n*.csv` and `results/ext_pricing_polyak_n*.csv` are identical to `../extended_analysis/results_extended/` (produced by `../extended_analysis/run_extended.py`), and `results/study_investment.csv` comes from the earlier replicated study (`authors_code/`).

## Where the tables and figures come from
| Output | Script |
|---|---|
| `tables/t_main, t_tranche, t_bounds, t_adaptive, t_struct, t_budget, t_scale, t_time, t_greedy, t_robust, t_ambig, t_verify` | `analyze2.py` |
| `tables/t_ratio` (budget-to-support ratio) and greedy-fallback numbers | `analyze3.py`, `greedy_fallback_count.py` |
| `tables/t_scale_all` (300-node instances, all 20) | `analyze4.py` |
| `figs/fig_budget, fig_mechanism, fig_paired, fig_tranche` | `analyze2.py` (mechanism data from `mechanism.py`) |
| `figs/fig_share` | stored figure; its plotting script is not included in this archive |
| `results/numbers.json` (every number quoted in the text) | `analyze2.py` |
| `results/polyak_support.csv` | `polyak_support.py` |
