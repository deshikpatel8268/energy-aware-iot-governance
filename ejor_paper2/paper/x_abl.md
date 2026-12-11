| Estimator (features \| design) | Viability | $\kappa^*$ mean | $q_{0.95}(\kappa^*)$ | Cost mean | Cost $q_{0.9}$ | Cost CVaR |
|:----------------------------|-----:|-----:|-----:|-----:|-----:|-----:|
| GB \| unstratified difference | 0.60 | 0.54 | 0.87 | 0.56 | 0.82 | 1.16 |
| GB \| stratified, equal allocation (SSE) | 0.54 | 0.49 | 0.85 | 0.57 | 1.00 | 1.16 |
| GB \| cross-fitted (exploratory) | 0.51 | 0.39 | 0.77 | 0.50 | 0.71 | 1.04 |
| GB+ridge \| unstratified difference | 0.67 | 0.51 | 0.82 | 0.63 | 0.90 | 1.23 |
| GB+ridge \| stratified, equal allocation (SSE) | 0.48 | 0.51 | 0.86 | 0.53 | 0.91 | 1.10 |
| GB+ridge \| cross-fitted (exploratory) | 0.54 | 0.44 | 0.66 | 0.52 | 0.76 | 1.17 |
| ridge+criticality \| unstratified difference | 0.23 | 0.09 | 0.34 | 0.40 | 0.74 | 0.76 |
| ridge+criticality \| stratified, equal allocation (SSE) | 0.28 | 0.11 | 0.36 | 0.42 | 0.81 | 1.10 |
| ridge+criticality \| cross-fitted (exploratory) | 0.21 | 0.09 | 0.24 | 0.30 | 0.58 | 0.82 |
| selected \| unstratified difference | 0.24 | 0.09 | 0.40 | 0.41 | 0.73 | 0.85 |
| selected \| stratified, equal allocation (SSE) | 0.29 | 0.13 | 0.41 | 0.42 | 0.94 | 1.20 |
| selected \| cross-fitted (exploratory) | 0.20 | 0.10 | 0.26 | 0.29 | 0.59 | 0.79 |
| selected \| stratified, multi-functional Neyman (SSE-N) | 0.20 | 0.13 | 0.27 | 0.37 | 0.72 | 0.61 |
| selected \| stratified, Neyman on $\kappa^*$ only | 0.26 | 0.10 | 0.30 | 0.49 | 0.85 | 0.93 |
| GREG | 0.61 | 0.36 | n/a | 0.72 | n/a | n/a |
| GREG + criticality features | 0.69 | 0.14 | n/a | 0.92 | n/a | n/a |