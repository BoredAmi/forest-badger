#!/bin/bash
# Policy-driven M2 runs (make m2-policy) on the five plots after s1_d300, then inventory scoring on each map.
#   bash mapping/run_policy_batch.sh >> experiments/results/m2/policy_batch.log 2>&1
# Resumable: finished plots are skipped, and run_m2.sh skips stages whose outputs exist.
cd "$(dirname "$0")/.."
POLICY=logs/rsl_rl/hb50_forest_turn/2026-12-01_12-22-50/model_1499.pt
for run in "2 300" "3 300" "1 800" "2 800" "3 800"; do
  set -- $run; R=experiments/results/m2/s$1_d$2_policy
  [ -f $R/inventory_gt.json ] && { echo "=== s$1_d$2 already done"; continue; }
  echo "=== s$1_d$2 $(date)"
  make m2-policy SEED=$1 DENSITY=$2 POLICY=$POLICY >> experiments/results/m2/s$1_d$2_policy.log 2>&1
  python3 -c "import json;r=json.load(open('$R/sim_result.json'));print({k:r.get(k) for k in ['path_planned_m','path_progress_m','path_completed','fell','stuck']})" 2>&1
  for s in gt fast_lio kiss_icp kiss_icp_nodeskew; do
    [ -f $R/map_$s.npy ] && env -u PYTHONPATH .venv/bin/python eval/eval_map_inventory.py --map $R/map_$s.npy \
      --forest $R/forest_s$1_d$2 --traj $R/gt_body.tum --out $R/inventory_$s.json > $R/inventory_$s.log 2>&1
  done
  grep -h "metrics\|ATE" experiments/results/m2/s$1_d$2_policy.log | tail -3
  grep -h "all stems" $R/inventory_*.log
done
echo "=== batch done $(date)"
