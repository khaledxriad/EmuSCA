#!/usr/bin/env bash
# Run from the code/ directory: bash ../run_all.sh
set -euo pipefail
export OMP_NUM_THREADS=1
python3 e6_cost.py
python3 e5_validation.py
python3 e9_theory_checks.py
python3 e4_tvla.py
python3 e4b_tvla_intt.py
python3 e10_firstorder_masked.py
# main sweeps: configuration and number of trials
for s in unprot shuf2 shuf8; do python3 sweep.py $s 100; done
python3 sweep.py mask 100
python3 sweep.py mask16 40
python3 sweep.py maskshuf_shared 60
python3 sweep.py maskshuf_indep 60
python3 summarize.py
python3 summarize2.py
