#!/bin/bash
# Full simulation pipeline (Scenario A, kinematic Scenario B, best responses, cross-play, sensitivity).
# Run from the repository root:  bash code/run_all.sh   (about two days on two CPU cores)
set -e
cd "$(dirname "$0")"
export PYTHONPATH="$(pwd)"
L=../results/sim/pipeline.log
date >> $L
python3 validate_m.py >> $L 2>&1
python3 -c "from runner import marl_tables; marl_tables('A', None, 10**6, 1)" >> $L 2>&1
python3 exp_rev2.py mainA >> $L 2>&1
python3 exp_det.py >> $L 2>&1 && python3 analyze_det.py >> $L 2>&1
for p in chk lam abl feint N nosortie marlseeds shift; do python3 exp_rev2.py $p >> $L 2>&1; done
python3 exp_marl.py >> $L 2>&1
python3 exp_kin_m.py >> $L 2>&1
python3 exp_br.py >> $L 2>&1
for p in brA new misc xplay sens robx; do python3 exp_rev3.py $p >> $L 2>&1; done
python3 exp_cost.py >> $L 2>&1
date >> $L
