#!/bin/bash
set -e
cd "$(dirname "$0")"
python3 run_batch.py scale_n300b 300 11-20 base 1 4 5 0 2,4,8 0 1 300
python3 run_batch2.py greedy_n150 '{"n":150,"seeds":[0,6],"Ts":[4],"greedy":true,"tall_max":0,"tl":120}'
echo ALLDONE_P
