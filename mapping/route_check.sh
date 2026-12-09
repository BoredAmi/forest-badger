#!/bin/bash
# Sim-only route check for a walking policy (no ROS, no mapping): does it complete each M2 plot's route?
#   POLICY=<model.pt> EXTRA="--turn-speed 0.5 ..." bash mapping/route_check.sh OUTDIR
# One line per plot: planned / progressed metres, completed, fell, stuck.
cd "$(dirname "$0")/.."
OUT=${1:?output dir}; mkdir -p "$OUT"
for run in ${PLOTS:-1:300 2:300 3:300 1:800 2:800 3:800 1:800:clutter}; do
  IFS=: read seed dens cl <<< "$run"
  tag=s${seed}_d${dens}${cl:+_$cl}
  [ -f "$OUT/$tag/result.json" ] && { echo "$tag $(cat "$OUT/$tag/result.json")"; continue; }
  clutter=""; [ -n "$cl" ] && clutter="--saplings-per-ha 2000 --branches-per-tree 4"
  bash hb_sim/isaac_exec.sh python hb_sim/scripts/sensors_ros.py --seed $seed --density $dens $clutter --policy "$POLICY" \
    --no-ros --log-gait "$OUT/$tag/gait.npz" --out "$OUT/$tag" $EXTRA > "$OUT/$tag.log" 2>&1
  python3 -c "import json,glob; r=json.load(open(glob.glob('$OUT/$tag/sensors_*_noros.json')[0])); \
print(json.dumps({k: (round(r[k], 1) if isinstance(r[k], float) else r[k]) for k in ['path_planned_m','path_progress_m','path_completed','fell','stuck','duration_s']}))" > "$OUT/$tag/result.json" 2>/dev/null \
    || echo '{"error": "no result"}' > "$OUT/$tag/result.json"
  echo "$tag $(cat "$OUT/$tag/result.json")"
done
