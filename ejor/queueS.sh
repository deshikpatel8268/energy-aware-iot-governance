#!/bin/bash
set -e
cd "$(dirname "$0")"
R="python3 run_batch2.py"
$R diag_slack612_n70 '{"n":70,"seeds":[0,20],"slack":[6,12],"Ts":[1],"diag":true,"tl":60}'
$R diag_hd_n70 '{"n":70,"seeds":[0,20],"gen":"hd","ndest":1,"demand":"hetero","Ts":[1],"diag":true,"tl":60}'
$R diag_delta10_n70 '{"n":70,"seeds":[0,20],"delta":10.0,"Ts":[1],"diag":true,"tl":60}'
echo ALLDONE_S
