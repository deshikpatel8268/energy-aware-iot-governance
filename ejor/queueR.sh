#!/bin/bash
set -e
cd "$(dirname "$0")"
python3 run_batch2.py regress_n150 '{"n":150,"seeds":[0,20],"Ts":[2,4],"tall_max":90,"tl":300}'
echo ALLDONE_R
