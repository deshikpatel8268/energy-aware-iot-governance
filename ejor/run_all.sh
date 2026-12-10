#!/bin/bash
# Full experiment run order (long: several hours to days on one thread).
# Results are written to results/; the stored results are already included.
set -e
cd "$(dirname "$0")"
bash chainC.sh   # round one
bash queueQ.sh   # round two
bash queueR.sh
bash queueS.sh
bash queueP.sh
python3 analyze2.py   # tables, figures, results/numbers.json
python3 analyze3.py
python3 analyze4.py
