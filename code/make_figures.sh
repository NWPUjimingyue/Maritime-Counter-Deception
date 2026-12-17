#!/bin/bash
# Redraw the simulation figures and the main table from the stored results (a few minutes).
# Run from the repository root:  bash code/make_figures.sh
set -e
cd "$(dirname "$0")"
export PYTHONPATH="$(pwd)"
export FIG_TW=${FIG_TW:-7.22}
python3 unpack_results.py
for f in fig_scen_m fig_dec_m fig_det_m fig_cmp_m fig_exploit_m fig_rob_m; do python3 $f.py; done
python3 make_tabA.py
