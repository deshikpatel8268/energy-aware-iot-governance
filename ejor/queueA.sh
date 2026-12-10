#!/bin/bash
# Base experiments and the parts of the 300-node and greedy studies that had no command script
# in the original archive. Commands reconstructed from the parameters stored in the result files;
# each was checked by rerunning one seed on the frozen instances (all non-timing columns identical).
set -e
cd "$(dirname "$0")"
python3 run_batch.py base_n70 70 0-20 base 1 4 5 0 2,4 90 1 120
python3 run_batch.py base_n150 150 0-20 base 1 4 5 0 2,4 90 1 120
python3 run_batch.py scale_n300 300 0-11 base 1 4 5 0 2,4,8 0 1 300
python3 run_batch2.py greedy_n150b '{"n":150,"seeds":[6,14],"Ts":[4],"greedy":true,"tall_max":0,"tl":120}'
echo ALLDONE_A
