#!/bin/bash
# Inventory on the cluttered and clean s1_d800 policy runs, simulation vs real-data settings (M4 follow-up).
cd "$(dirname "$0")/.."
for R in experiments/results/m2/s1_d800_policy_clutter experiments/results/m2/s1_d800_policy; do
  for s in gt fast_lio; do
    for preset in sim real simtuned; do
      out=$R/inventory_${s}$( [ $preset = sim ] || echo _$preset ).json
      [ -f $out ] && continue
      env -u PYTHONPATH PYTHONPATH=. .venv/bin/python eval/eval_map_inventory.py --map $R/map_$s.npy \
        --forest $R/forest_s1_d800 --traj $R/gt_body.tum --preset $preset --out $out > ${out%.json}.log 2>&1
      echo "$R $s $preset: $(grep 'all stems' ${out%.json}.log)"
    done
  done
done
