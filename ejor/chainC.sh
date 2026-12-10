#!/bin/bash
set -e
cd "$(dirname "$0")"
R="python3 run_batch.py"
$R slack38_n70 70 0-20 base 3 8 5 0 2,4 90 1 120
$R slack612_n70 70 0-20 base 6 12 5 0 2,4 90 1 120
$R topo_ba_n150 150 0-10 ba 1 4 5 0 2,4 0 1 120
$R topo_rgg_n150 150 0-10 rgg 1 4 5 0 2,4 0 1 120
$R hetero_n70 70 0-20 base 1 4 5 1 2,4 0 1 120
$R delta2_n70 70 0-20 base 1 4 2 0 2,4 90 1 120
$R delta10_n70 70 0-20 base 1 4 10 0 2,4 90 1 120
$R slack38_n150 150 0-8 base 3 8 5 0 2,4 0 1 120
$R hetero_n150 150 0-8 base 1 4 5 1 2,4 0 1 120
echo ALLDONE
