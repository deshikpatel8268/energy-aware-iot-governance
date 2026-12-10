#!/bin/bash
# Full rerun (long: days on one thread). It OVERWRITES results/, tables/ and figs/,
# so run it in a copy of this folder, never over the only copy of the stored results.
set -e
cd "$(dirname "$0")"
bash queueA.sh    # base experiments, scale_n300, greedy_n150b
bash chainC.sh    # round one
bash queueQ.sh    # round two
bash queueR.sh
bash queueS.sh
bash queueP.sh
python3 mechanism.py
python3 greedy_fallback_count.py
python3 polyak_support.py
python3 verify_datasets.py
python3 verify.py
python3 verify_parallel.py
python3 analyze2.py   # tables, figures, results/numbers.json
python3 analyze3.py
python3 analyze4.py
