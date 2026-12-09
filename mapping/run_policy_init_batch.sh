#!/bin/bash
# Policy-driven M2 runs with FAST-LIO2 started after the robot has settled (FASTLIO_START_SIM=1.0), to compare
# with the original policy batch (run_policy_batch.sh), where FAST-LIO2 initialised during the spawn drop.
#   bash mapping/run_policy_init_batch.sh >> experiments/results/m2/policy_init_batch.log 2>&1
# POLICY and SUFFIX override the checkpoint and the run-directory suffix (default: the forest + turn policy,
# s<seed>_d<density>_policy_init1s); PLOTS ("1:800 2:300") picks plots; EXTRA is passed to sensors_ros.py (e.g. clutter flags).
# Resumable: finished plots are skipped.
cd "$(dirname "$0")/.."
POLICY=${POLICY:-$PWD/logs/rsl_rl/hb50_forest_turn/2026-12-01_12-22-50/model_1499.pt}
SUFFIX=${SUFFIX:-policy_init1s}
for run in ${PLOTS:-1:300 2:300 3:300 1:800 2:800 3:800}; do  # PLOTS: seed:density list
  set -- ${run%:*} ${run#*:}; R=experiments/results/m2/s$1_d$2_$SUFFIX
  [ -f $R/inventory_fast_lio.json ] && { echo "=== s$1_d$2 already done"; continue; }
  echo "=== s$1_d$2 $(date)"
  FASTLIO_START_SIM=1.0 RUN_DIR=$PWD/$R bash mapping/run_m2.sh $1 $2 --policy $POLICY $EXTRA >> $R.log 2>&1
  for s in gt fast_lio; do
    [ -f $R/map_$s.npy ] && env -u PYTHONPATH PYTHONPATH=. .venv/bin/python eval/eval_map_inventory.py --map $R/map_$s.npy \
      --forest $R/forest_s$1_d$2 --traj $R/gt_body.tum --out $R/inventory_$s.json > $R/inventory_$s.log 2>&1
  done
  grep -h "ATE" $R.log | head -1
  env -u PYTHONPATH .venv/bin/python eval/tilt_offset.py $R/gt_body.tum $R/fast_lio.tum
  grep -h "all stems" $R/inventory_*.log
done
echo "=== batch done $(date)"
