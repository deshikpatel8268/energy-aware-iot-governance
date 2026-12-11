# energy-aware-iot-governance

## Current version: EJOR submission

**Paper:** "Budgeted capacity expansion in energy-state-weighted multicommodity networks: limits of static shadow-price rankings and sequential re-pricing with a relaxation bound" (D. Hangal Nanaiah and C. D. Paternina-Arboleda, San Diego State University), prepared for submission to the *European Journal of Operational Research*.

**All code, data and results for this paper are in [`ejor/`](ejor/).** See [`ejor/README.md`](ejor/README.md) for setup, quick checks, the full run order, and which script produces each table and figure.

- 196 frozen synthetic instances with SHA-256 checksums (`ejor/datasets/`). All data are synthetic and simulation-generated.
- Experiment code, stored results, tables and figures.
- Install: `pip install -r ejor/requirements.txt`; quick check: `cd ejor && python3 verify_datasets.py`.

## Second paper: criticality-guided budgeted estimation (EJOR)

**Paper:** "Criticality-guided budgeted estimation of capacity adequacy in energy-aware multicommodity networks" (D. Hangal Nanaiah and C. D. Paternina-Arboleda, San Diego State University), prepared for submission to the *European Journal of Operational Research*.

**Code, ground truth and replication results are in [`ejor_paper2/`](ejor_paper2/).** See [`ejor_paper2/README.md`](ejor_paper2/README.md). Families A and B are read from this repository (pinned commit `5a3aa51`, fetched by `ejor_paper2/fetch_external.sh`); family C (500-3,000 nodes) ships inside `ejor_paper2/familyC/`. Quick check: `cd ejor_paper2 && pip install -r requirements.txt && python3 smoke_test.py`.

## Earlier versions (kept for the record)

The material below documents earlier versions of this study (the original notebook, `reproducibility/` and `extended_analysis/`). It is not needed to reproduce the EJOR paper.

---

## Repository scope and experimental provenance

This repository contains two distinct computational components. The original dataset archive and documentation describe the initial network instances. The notebook `Energy_Aware_Governance_of_Large_Scale_Cyber_Physical_IoT_Networks_Final.ipynb` contains the original Pyomo/HiGHS analyses: it applies capacity preparation to these instances and produces the illustrative figures (multiplier trajectories, normalized flow comparison, and calibrated selected-node energy illustration).

The `reproducibility/` directory contains the separate replicated study used for the revised manuscript. It includes 60 feasible synthetic networks, generation and optimization scripts, Lagrangian pricing diagnostics, capacity-investment comparisons, service-priority experiments, capacity-degradation tests, saved results, and statistical aggregation code.

The original analyses used Pyomo and HiGHS. The replicated study uses SciPy and HiGHS. These two implementations differ in instance construction, endpoint restrictions, and pricing configuration and should not be treated as interchangeable implementations.

The original input capacities do not support the prescribed demands in the audited formulations. Results from the notebook's repaired instances therefore do not establish feasibility of the unchanged original datasets.

Execution instructions and interpretation limits are provided in `reproducibility/README.md`. Saved outputs are included; rerunning the scripts regenerates instances and overwrites computational outputs.

### Where each manuscript result comes from

| Manuscript result | Supporting file |
|---|---|
| Table II: exact-solver performance | `reproducibility/results/benchmark.csv` |
| Table III: capacity investment | `reproducibility/results/investment.csv` and `investment_seed_means.csv` |
| Table IV: service-priority tradeoffs | `reproducibility/results/priority.csv` |
| Capacity-degradation results (Section IV) | `reproducibility/results/stress.csv` |
| Intermediate pricing gaps, violations, and rankings | `reproducibility/results/prices.csv` |
| Minimum-hop comparison and sensitivity checks | `reproducibility/results/validation.csv` |
| Original-data feasibility audit | `reproducibility/results/original_feasibility_audit.csv` |
| Aggregated statistics | `reproducibility/results/summary.json` |
| Software and hardware configuration | `reproducibility/results/environment.json` |
| Structured solver-return records (status, objective, iterations, runtime; not full solver console logs) | `reproducibility/results/solver_records.jsonl` |
| Original notebook illustrations (Figs. A3–A5) | `Energy_Aware_Governance_of_Large_Scale_Cyber_Physical_IoT_Networks_Final.ipynb` |
| Extended analysis: optimal portfolio benchmark, sequential dual re-pricing, Polyak-type pricing | `extended_analysis/` (see `extended_analysis/README.md`) |



### Running the original notebook

The notebook was written for Google Colab and is retained as a record of the original analyses.

- **Packages:** `pyomo`, `highspy`, `pandas`, `numpy`, `matplotlib`, `networkx`, `scipy`, `tabulate`, `openpyxl` (the first code cell installs these with `pip`).
- **Inputs:** extract `iot_scenario_pack.zip` and `iot_synthetic_datasets_bundle.zip` from `Dataset-20260516T171032Z-3-001.zip` and place them at `/content/iot_scenario_pack.zip` and `/content/iot_synthetic_datasets_bundle.zip`. When running outside Colab, change these paths in the notebook.
- **Outputs:** written to `/content/iot_ms_experiments/` (result tables and figure files).

The notebook repairs capacities with an instance-specific multiplier before solving and omits the source/destination endpoint restrictions used in the replicated study. Its embedded summary text predates the revised manuscript; in particular, its description of warm-start speedups is not supported by the revised analysis and is not used as evidence in the paper.

---

Synthetic large-scale smart city IoT network datasets for evaluating energy-aware multi-commodity routing, Lagrangian decomposition, congestion pricing, and scalable optimization under constrained capacity and node energy conditions. Includes network topologies, service demands, energy profiles, and stress-testing scenarios.

Recommended folder structure
datasets/
models/
results/
figures/
README.md
requirements.txt


# Energy-Aware Governance of Large-Scale Cyber-Physical IoT Networks  
## Synthetic Dataset and Scenario Repository

This repository contains the synthetic datasets, scenario packs, and supporting files used in the study:

> **“Energy-Aware Governance of Large-Scale Cyber-Physical IoT Networks: A Decomposition-Based Optimization Framework”**

The datasets were developed to support scalable experimentation for energy-aware multi-commodity routing, Lagrangian decomposition, congestion pricing, and governance-oriented optimization in smart city IoT environments.

---

# Repository Structure

```text
Dataset/
│
├── iot_synthetic_datasets_bundle.zip
│
└── iot_scenario_pack.zip
