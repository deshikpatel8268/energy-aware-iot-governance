# Code and data archive: surrogate-stratified evaluation (SSE) of capacity-governance metrics

Companion archive of *Criticality-guided budgeted estimation of capacity adequacy in energy-aware multicommodity networks* (D. Hangal Nanaiah, C. D. Paternina-Arboleda), version submitted to the *European Journal of Operational Research* after the page-limit revision.

Everything is run **from the archive root** (the directory that holds this file). All paths are relative to it; nothing refers to a home directory.

## 1. Layout

| Path | Content |
|---|---|
| `engine.py`, `ssa.py`, `run_exp.py` | LP engine (exact Phase-I / routing solves), estimators (MC, SSE, SSE-X, GREG, baselines), experiment driver |
| `agg.py`, `analyze2.py`, `final_tables*.py`, `sweep.py`, `figs.py`, `tables2.py` | table and figure builders (read `results/`, write `paper/x_*.md`, `figs/`) |
| `decision2.py`, `screen2.py`, `surr_test.py`, `time_feat.py`, `bound_check.py`, `bound_table.py`, `dual_check.py` | decision, screening, surrogate, timing, upgrade-bound and dual-degeneracy experiments |
| `gen_truth.py`, `gen_truth2.py`, `gen_large.py` | ground-truth generation (needs LP solves) and the family-C generator |
| `jobq3.py`, `jobq4.py`, `jobq5.py` | the restart-safe job queues of the raw-interval, attribution and SSE-N experiments |
| `truth/` | exact ground truth (kappa\*, cost, duals, per-scenario LP times, scenario draws) of the **benchmark families A and B** (our computed results, not the benchmark inputs) |
| `familyC/` | **family C, kept apart**: `data_large/` (large-network instances, 500/1,000/2,000/3,000 nodes), `truth/` (ground truth for the 500- and 1,000-node populations), generators |
| `results/` | raw replication results (`*.pkl`, one list of dicts per case and tag) and derived tables, from which every table of the paper is computed |
| `paper/x_*.md`, `figs/` | the tables and figures as generated for the paper |
| `smoke_test.py` | end-to-end test (Section 4) |
| `fetch_external.sh`, `requirements.txt`, `environment.yml` | external data fetch and pinned environment |

## 2. External benchmark data (families A and B): not modified, not redistributed

Families A and B are the instances of the public repository `https://github.com/deshikpatel8268/energy-aware-iot-governance` (family B is also the IEEE DataPort benchmark, DOI 10.21227/qn4p-h407). Run `./fetch_external.sh` (a `git clone` into `external/`), or point `IOT_BENCH_DIR` at an existing clone. The archive reads, from the clone, `reproducibility/original_data/scenario_1_high_capacity/n{70,150,300}/*.csv` (family B) and `reproducibility/data/n{70,150,300}_s{seed}.npz` (family A). Family C does not need the clone: its files ship in `familyC/data_large/` (set `FAMC_DIR` to move them).

## 3. What regenerates from what

| You have | You can regenerate |
|---|---|
| the archive only | every table and figure of the paper from `results/` (`./make_tables.sh` runs `final_tables.py` ... `final_tables7.py` in one go; table scripts print and write `paper/x_*.md`); the smoke test, level 1 |
| the archive + the external clone | any experiment, by replaying the shipped ground truth: `python3 run_exp.py KIND N SEED POP B_LIST REPS METHODS TAG MSPLIT VEC` (see `jobq3.py`, `jobq4.py` and `jobq5.py` for the exact calls of the attribution, raw-interval and SSE-N experiments, and `decision_boot.py` / `decision_boot_cap.py` (arguments `KIND N SEED POP`) for the per-scenario decision runs; a chunk of 6 replications of the 16 attribution estimators on a 70-node network takes a few minutes); the decision test (`decision2.py`); smoke test levels 2 and 3 |
| the archive + the clone + hours of CPU | the ground truth itself, by exact LP re-solves (`gen_truth.py`, `gen_truth2.py`, `gen_large.py`); 21 s to 20 min per 2,000-scenario population for families A and B, 31 and 66 min for the family-C populations (one thread, HiGHS dual simplex) |

Experiments use fixed seeds derived from case, budget, replication and a tag, so a rerun reproduces the shipped replication files up to floating-point and library-version differences. The raw-interval runs reproduce the point estimates of the headline runs exactly (they share random numbers); only the interval differs.

Result tags (table numbers refer to the draft-5 manuscript, which is within the 35-page limit; S = online supplement): `e1`, `e1b`, `e1d`, `e1y` headline comparison (Tables 4, 5, S4–S7, S11, S12); `e1c`, `e1c2` family C (Tables 7, S10, S15, S16); `e2`, `e2b`, `e2so` budget sweep and timing (Tables 6, S13, S14, Figure 2); `e3` training-share sweep (Figure S3); `e3raw` raw design-based intervals, paired with the headline runs (Tables 5, S8, S9); `e3ab`, `e3al` attribution: feature sets, designs, GREG and allocation (Tables 8, 9, S21–S23); `e3n` SSE-N (exact multi-functional Neyman allocation) on the headline networks and on family C (Tables 10, S24); `dec2_*` decision test with estimated maps (Tables 11, S18); `dec3_*` decision test of oracle maps on further networks and `bound_table.pkl` boundary-condition diagnostics (Table 12; `bound_check.py` re-solves LPs to check Proposition 2); `decboot_*` per-scenario post-upgrade adequacy factors of the oracle-map rules and `decbootcap_*` the capacity-matched variant (Tables 13, S19, S20; `decision_boot.py`, `decision_boot_cap.py`, `final_tables7.py`); `screen2_*` screening (Table S17); `surr_test.pkl`, `learning_curves.pkl`, `feat_time.pkl`, `table1.pkl` surrogate, timing and population tables (Tables 2, 3, S2, S3, Figure S1). The numbering of draft 4 (17 main tables, 13 supplementary tables) was changed in draft 5 only by moving tables between the paper and the supplement; no table was recomputed. The `x_*.md` files regenerated by `make_tables.sh` carry no table numbers. Other files in `results/` (`e1x`, pilot runs named after a network, e.g. `B70_b70*`) are pilot and tuning runs used to set the hyper-parameters; they are not used in any table, and are shipped for transparency.

## 4. Smoke test

```
pip install -r requirements.txt        # or: conda env create -f environment.yml
./fetch_external.sh                    # optional; enables levels 2 and 3 for families A and B
python3 smoke_test.py                  # about 3 minutes; add --no-external to run level 1 only
```
Level 1 loads every shipped ground-truth table and regenerates a results table from the raw replication files. Level 2 builds the 70-node family-B population and the 500-node family-C population, runs SSE, SSE-X and GREG for two replications and checks that the estimators are finite, plausible and exact when the budget equals the population. Level 3 re-solves three scenarios with the LP engine and compares kappa\* and cost with the shipped ground truth. The exit status is 0 if all executed levels pass.

## 5. Notes that matter when reading the code

* The "multi-functional Neyman allocation" of the earlier drafts was, in the code that produced the headline results (`alloc` option absent), equal allocation (3 units per stratum): a cap in `make_design` replaced the allocation of the units above the stratum floor by one extra unit per stratum. The exact greedy allocation is `alloc=multi2` / `alloc=neyman2`; both were evaluated in the attribution experiment (`e3al`, Tables 8, 9, S21–S22) and, for `multi2`, on all headline networks (`e3n`, Tables 10, S24); every other table uses the equal allocation.
* The variance floor of the earlier drafts is option `vf` (`vf=0` raw design-based intervals, `vf=1` robustification heuristic). Headline results use `vf=1`; `e3raw` repeats them with `vf=0` on the same samples.
* `sa=` in a method string only selects the random-number stream (it is ignored by the estimator); it is how raw and headline runs and the ablation arms share samples.
* Tuning of the surrogate and of the heuristic was done in pilots on populations that also appear in the results (see the paper's limitations).
* `ssa.py` keeps its pre-draft-3 estimators unchanged; draft 3 added `greg_estimate`, the `auto:<set>` forced-feature option and the exact allocation option.

## 6. Versions and the external data

* External benchmark repository (families A and B, not modified, not redistributed here): `https://github.com/deshikpatel8268/energy-aware-iot-governance`, pinned by `fetch_external.sh` to commit `5a3aa516ba87f0d214f9ab1c3e031d26f77a7b31` (14 October 2026). All results of the paper were produced with the data at that commit. Family B is also published as the IEEE DataPort benchmark, DOI 10.21227/qn4p-h407.
* Software: Python 3.13, numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, scikit-learn 1.9.1, matplotlib 3.11.2, joblib 1.6.0 (`requirements.txt`, `environment.yml`). The LPs are solved with the HiGHS solver bundled with scipy (`scipy.optimize.linprog`, method `highs-ds`, dual simplex); the HiGHS version is therefore tied to the scipy version above.
* What is verified in what way: `make_tables.sh` and the smoke test level 1 need only this archive; level 2 and 3 need the pinned external clone and re-solve a handful of LPs; a full re-solve of every ground-truth population (hours of CPU, `gen_truth*.py`, `gen_large.py`) and a full rerun of all experiments were *not* repeated end to end in the preparation of the archive, and the shipped `results/` files are the ones used in the paper.
* `REFERENCE_CHECK.md` records how the reference list was checked.
