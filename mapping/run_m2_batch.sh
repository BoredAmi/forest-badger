#!/usr/bin/env bash
# M2 batch: 3 seeds x 2 densities, plus a gait ablation (seed 1, 300/ha, no gait oscillation).
# Each run is resumable (see run_m2.sh); failures are logged and the batch continues.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$REPO/experiments/results/m2/batch.log"
mkdir -p "$(dirname "$LOG")"
echo "=== batch start $(date -Is)" >> "$LOG"
for D in 300 800; do
    for S in 1 2 3; do
        start=$(date +%s)
        KEEP=0; [ "$S$D" = "1300" ] && KEEP=1   # keep one bag for the pose-sensitivity sweep (eval/pose_sensitivity.py)
        if KEEP_BAG=$KEEP bash "$REPO/mapping/run_m2.sh" "$S" "$D" >> "$LOG" 2>&1; then st=ok; else st=FAILED; fi
        echo "=== s${S}_d${D} $st in $(( ($(date +%s) - start) / 60 )) min ($(date -Is)); disk free $(df -h ~ | awk 'NR==2{print $4}')" >> "$LOG"
    done
done
start=$(date +%s)
if RUN_DIR="$REPO/experiments/results/m2/s1_d300_gait0" bash "$REPO/mapping/run_m2.sh" 1 300 --gait-scale 0 >> "$LOG" 2>&1; then st=ok; else st=FAILED; fi
echo "=== s1_d300_gait0 $st in $(( ($(date +%s) - start) / 60 )) min ($(date -Is))" >> "$LOG"
echo "=== batch end $(date -Is)" >> "$LOG"
