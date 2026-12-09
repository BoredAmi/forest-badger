#!/bin/bash
# Inventory on the cluttered and clean s1_d800 policy runs, simulation vs real-data settings (M4 follow-up).
cd "$(dirname "$0")/.."
for R in experiments/results/m2/s1_d800_policy_gait_shrub_clutter experiments/results/m2/s1_d800_policy_gait_shrub experiments/results/m2/s1_d800_policy_gait_clutter experiments/results/m2/s1_d800_policy_gait experiments/results/m2/s1_d800_policy_clutter experiments/results/m2/s1_d800_policy experiments/results/m2/s1_d800_policy_clutter_init1s experiments/results/m2/s1_d800_policy_init1s; do
  [ -f $R/map_gt.npy ] || continue
  for s in gt fast_lio; do
    for preset in sim real simtuned real_floor; do
      out=$R/inventory_${s}$( [ $preset = sim ] || echo _$preset ).json
      [ -f $out ] && continue
      extra=""; p=$preset
      [ $preset = real_floor ] && { p=real; extra="--min-radius-noise-k 1.5"; }
      env -u PYTHONPATH PYTHONPATH=. .venv/bin/python eval/eval_map_inventory.py --map $R/map_$s.npy \
        --forest $R/forest_s1_d800 --traj $R/gt_body.tum --preset $p $extra --out $out > ${out%.json}.log 2>&1
      echo "$R $s $preset: $(grep 'all stems' ${out%.json}.log)"
    done
  done
done
