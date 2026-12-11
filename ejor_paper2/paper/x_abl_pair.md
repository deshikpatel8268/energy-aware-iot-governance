| Contrast (RMSE ratio, first over second) | Viability | $\kappa^*$ mean | Cost mean | Cost $q_{0.9}$ | Cost CVaR |
|:-------------------------------|-----:|-----:|-----:|-----:|-----:|
| Stratification (SSE vs unstratified difference, selected features) | 1.24 [1.00, 1.62] | 1.47 [0.85, 1.84] | 1.04 [0.83, 1.41] | 1.29 [1.04, 1.72] | 1.41 [1.11, 1.85] |
| Cross-fitting (cross-fitted vs SSE, selected features) | 0.68 [0.40, 0.97] | 0.78 [0.57, 1.53] | 0.69 [0.50, 0.88] | 0.62 [0.50, 0.74] | 0.66 [0.49, 0.89] |
| Features: selected vs GB (SSE design) | 0.55 [0.39, 0.73] | 0.26 [0.13, 0.34] | 0.74 [0.58, 0.94] | 0.94 [0.81, 1.23] | 1.03 [0.81, 1.26] |
| Features: ridge+criticality vs GB+ridge (SSE design) | 0.57 [0.41, 0.75] | 0.22 [0.11, 0.27] | 0.79 [0.62, 0.99] | 0.90 [0.70, 1.12] | 1.00 [0.74, 1.31] |
| Allocation: SSE-N (multi-functional Neyman) vs equal | 0.70 [0.57, 0.90] | 1.03 [0.81, 1.71] | 0.88 [0.71, 1.09] | 0.76 [0.60, 0.88] | 0.51 [0.40, 0.66] |
| Allocation: Neyman on $\kappa^*$ only vs equal | 0.90 [0.65, 1.12] | 0.79 [0.68, 1.10] | 1.16 [0.94, 1.42] | 0.90 [0.69, 1.09] | 0.78 [0.62, 1.03] |
| Stratification with exact Neyman allocation (SSE-N vs unstratified difference) | 0.87 [0.70, 1.22] | 1.51 [1.14, 1.85] | 0.91 [0.71, 1.23] | 0.98 [0.73, 1.31] | 0.72 [0.57, 0.94] |
| SSE vs GREG | 0.48 [0.35, 0.64] | 0.35 [0.17, 0.48] | 0.59 [0.46, 0.77] | n/a | n/a |
| SSE vs GREG + criticality features | 0.42 [0.32, 0.57] | 0.93 [0.45, 2.74] | 0.46 [0.37, 0.62] | n/a | n/a |
| GREG + criticality features vs GREG | 1.13 [0.81, 1.49] | 0.37 [0.12, 0.53] | 1.27 [0.90, 1.71] | n/a | n/a |