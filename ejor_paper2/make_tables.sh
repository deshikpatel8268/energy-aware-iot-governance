#!/usr/bin/env bash
# One command that regenerates every table of the paper and of the online supplement from the shipped replication files in results/
# (archive only; no LP solves, no external data; about 3-5 minutes). Output: paper/x_*.md plus a printout of each script.
# This is level 1 of README section 3. It does NOT re-run any experiment (levels 2 and 3 in README section 3).
cd "$(dirname "$0")"; mkdir -p paper
fail=0
for f in tables2.py table_surr.py sweep.py final_tables.py final_tables2.py final_tables3.py final_tables4.py final_tables5.py final_tables6.py final_tables7.py; do
  echo "=== $f"; python3 $f > /tmp/_$f.log 2>&1 && echo ok || { echo "FAILED $f (see /tmp/_$f.log)"; fail=1; }
done
echo; ls paper/x_*.md | wc -l; echo "tables written to paper/"; exit $fail
