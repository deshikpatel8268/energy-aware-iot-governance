#!/bin/bash
set -e
cd "$(dirname "$0")"
R="python3 run_batch2.py"
$R regress_n70 '{"n":70,"seeds":[0,20],"Ts":[2,4],"tall_max":90,"tl":300}'
$R budget_n70 '{"n":70,"seeds":[0,20],"fracs":[0.02,0.05,0.10,0.15,0.20,0.30],"Ts":[1,2,4,8,16,32],"tall_max":40,"tl":120}'
$R diag_n70 '{"n":70,"seeds":[0,20],"Ts":[1,4],"diag":true,"tl":120}'
$R greedy_n70 '{"n":70,"seeds":[0,20],"Ts":[4],"greedy":true,"tall_max":40,"tl":120}'
$R md_n70 '{"n":70,"seeds":[0,20],"gen":"md","ndest":2,"demand":"uniform","Ts":[4],"tall_max":40,"tl":120}'
$R hd_n70 '{"n":70,"seeds":[0,20],"gen":"hd","ndest":1,"demand":"hetero","Ts":[4],"tall_max":40,"tl":120}'
$R mdhd_n70 '{"n":70,"seeds":[0,20],"gen":"mdhd","ndest":2,"demand":"hetero","Ts":[4],"tall_max":40,"tl":120}'
$R costenergy_n70 '{"n":70,"seeds":[0,20],"costmodel":"energy","Ts":[4],"tl":120}'
$R costdegree_n70 '{"n":70,"seeds":[0,20],"costmodel":"degree","Ts":[4],"tl":120}'
$R diag_n150 '{"n":150,"seeds":[0,10],"Ts":[1,4],"diag":true,"tl":120}'
$R costenergy_n150 '{"n":150,"seeds":[0,8],"costmodel":"energy","Ts":[4],"tl":120}'
$R mdhd_n150 '{"n":150,"seeds":[0,8],"gen":"mdhd","ndest":2,"demand":"hetero","Ts":[4],"tl":120}'
$R budget_n150 '{"n":150,"seeds":[0,10],"fracs":[0.02,0.05,0.10,0.15,0.20,0.30],"Ts":[1,2,4,8,16,32],"tall_max":0,"tl":120}'
echo ALLDONE_Q
