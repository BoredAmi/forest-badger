#!/usr/bin/env bash
# One M2 experiment: simulate the carrier run and record a bag, then run FAST-LIO2 and KISS-ICP on the
# same bag and score both against ground truth.
#
#   mapping/run_m2.sh SEED DENSITY [EXTRA sensors_ros.py ARGS...]
#
# Output: experiments/results/m2/s<SEED>_d<DENSITY>/
#   bag/ (deleted after scoring unless KEEP_BAG=1), gt_body.tum, gt_lidar.tum, sim.log,
#   fast_lio.tum, kiss_icp{,_nodeskew}.tum, metrics_*.json, map_{gt,fast_lio,kiss_icp,kiss_icp_nodeskew}.npy
# Stages whose outputs already exist are skipped, so a failed run can be resumed.
set -euo pipefail

SEED=$1; DENSITY=$2; shift 2
REPO="$(cd "$(dirname "$0")/.." && pwd)"
RUN="${RUN_DIR:-$REPO/experiments/results/m2/s${SEED}_d${DENSITY}}"
WS="${HB_WS:-$HOME/hb_ws}"
VPY="$REPO/.venv/bin/python"
mkdir -p "$RUN"
log() { echo "[run_m2 s${SEED}_d${DENSITY}] $*"; }
# Isolate each run on its own DDS domain: two runs (or a replay and a live sim) on one domain would mix their
# /points and /imu streams. Derived from the run directory so reruns reuse the same domain; 1..100.
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-$(( $(echo -n "$RUN" | cksum | cut -d' ' -f1) % 100 + 1 ))}"

_ros_setup() { set +u; source /opt/ros/humble/setup.bash; [ -f "$WS/install/setup.bash" ] && source "$WS/install/setup.bash"
    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp; set -u; }
ros_env() { ( _ros_setup; exec "$@" ); }   # foreground: own subshell, the script keeps running
# background: call as `ros_bg CMD... &`. Bash already runs a backgrounded function in a subshell; exec turns that
# subshell into the ROS process, so $! is the ROS process itself and SIGINT reaches it (clean bag close etc.).
ros_bg() { _ros_setup; exec "$@"; }

# 1) simulate + record ------------------------------------------------------------------------
if [ ! -f "$RUN/gt_body.tum" ]; then
    rm -rf "$RUN/bag"
    log "recording on ROS_DOMAIN_ID=$ROS_DOMAIN_ID (sim runs ~1.4x the path duration in wall time)"
    # no compression: float point clouds barely compress, and per-message zstd dropped IMU messages
    ros_bg ros2 bag record -o "$RUN/bag" -s sqlite3 /points /imu /tf_static /ground_truth/odom > "$RUN/record.log" 2>&1 &
    REC=$!
    sleep 3
    "$REPO/hb_sim/isaac_exec.sh" bash -c "cd '$REPO' && source hb_sim/ros_env.sh && PYTHONUNBUFFERED=1 \
        python hb_sim/scripts/sensors_ros.py --carrier --seed $SEED --density $DENSITY --out '$RUN' $*" > "$RUN/sim.log" 2>&1
    sleep 2
    kill -INT $REC; wait $REC || true
    grep '^\[sensors_ros\] RESULT' "$RUN/sim.log" | sed 's/^\[sensors_ros\] RESULT //' > "$RUN/sim_result.json"
    log "recorded: $(ros_env ros2 bag info "$RUN/bag" | grep -E 'Messages|Duration' | tr -s ' ' | paste -sd' ')"
fi

# 2) FAST-LIO2 (replay the bag in real time) --------------------------------------------------
if [ ! -f "$RUN/fast_lio.tum" ]; then
    log "FAST-LIO2"
    sed "s#__MAP_FILE__#$RUN/fast_lio_map.pcd#" "$REPO/mapping/config/fast_lio_hb50_xt32.yaml" > "$RUN/fast_lio.yaml"
    rm -rf "$RUN/fast_lio_odom"
    ros_bg ros2 launch fast_lio mapping.launch.py config_path:="$RUN" config_file:=fast_lio.yaml rviz:=false \
        > "$RUN/fast_lio.log" 2>&1 &
    FL=$!
    ros_bg ros2 bag record -o "$RUN/fast_lio_odom" /Odometry > "$RUN/fast_lio_record.log" 2>&1 &
    FR=$!
    sleep 4
    # replay at ~1x sim time: the bag was recorded at the sim's real-time factor (often < 1 when the GPU is shared)
    RATE=$("$VPY" -c "import json; r=json.load(open('$RUN/sim_result.json'))['realtime_factor']; print(round(min(2.5, max(1.0, 1/r)), 2))" 2>/dev/null || echo 1.0)
    log "replaying at ${RATE}x"
    # FASTLIO_START_SIM (sim s): start the replay at this sim time. FAST-LIO2 takes its gravity direction and gyro
    # bias from the first IMU samples and assumes the robot is still; a walking-policy run spawns the robot slightly
    # above the ground, and it drops and pitches by ~9 deg in the first 0.5 s before standing still until t = 2 s.
    OFFSET=0
    if [ -n "${FASTLIO_START_SIM:-}" ]; then
        STAMP=$("$VPY" -c "import json; print(json.load(open('$RUN/sim_result.json')).get('stamp_offset_s', 1000.0) + $FASTLIO_START_SIM)")
        OFFSET=$("$VPY" "$REPO/mapping/bag_tools.py" play-offset "$RUN/bag" /imu "$STAMP")
        log "starting the replay at sim t = ${FASTLIO_START_SIM} s (bag offset ${OFFSET} s)"
    fi
    ros_env ros2 bag play "$RUN/bag" --rate "$RATE" --topics /points /imu --start-offset "$OFFSET" \
        > "$RUN/fast_lio_play.log" 2>&1
    sleep 3
    kill -INT $FR; wait $FR || true
    kill -INT $FL 2>/dev/null; wait $FL || true
    if grep -q 'process has died' "$RUN/fast_lio.log"; then log "FAST-LIO2 crashed:"; grep -m3 -E 'what\(\)|died' "$RUN/fast_lio.log"; exit 1; fi
    "$VPY" "$REPO/mapping/bag_tools.py" odom-to-tum "$RUN/fast_lio_odom" /Odometry "$RUN/fast_lio.tum"
    rm -rf "$RUN/fast_lio_odom"
fi

# 3) KISS-ICP, two variants (offline, as fast as it runs) ---------------------------------------
for V in kiss_icp:kiss_icp_xt32 kiss_icp_nodeskew:kiss_icp_xt32_nodeskew; do
    NAME=${V%%:*}; CFG=${V##*:}
    if [ ! -f "$RUN/$NAME.tum" ]; then
        log "$NAME"
        "$VPY" "$REPO/mapping/run_kiss_icp.py" --bag "$RUN/bag" --config "$REPO/mapping/config/$CFG.yaml" \
            --out "$RUN/$NAME.tum" > "$RUN/$NAME.log" 2>&1
    fi
done

# 4) score --------------------------------------------------------------------------------------
"$VPY" "$REPO/mapping/eval_odometry.py" --gt "$RUN/gt_body.tum" --est "$RUN/fast_lio.tum" --name fast_lio \
    --out "$RUN/metrics_fast_lio.json"
# KISS-ICP poses are stamped with the scan-start header; the best of start/mid/end is used and reported
for NAME in kiss_icp kiss_icp_nodeskew; do
    "$VPY" "$REPO/mapping/eval_odometry.py" --gt "$RUN/gt_lidar.tum" --est "$RUN/$NAME.tum" --name $NAME \
        --try-offsets 0 0.05 0.1 --out "$RUN/metrics_$NAME.json"
done

# 5) maps for M3: one pass over the bag; same per-point motion compensation, only the poses differ ----------
# Estimates are placed in the world frame with the ground-truth start pose only (see build_map.py).
if [ ! -f "$RUN/map_gt.npy" ] || [ ! -f "$RUN/map_kiss_icp_nodeskew.npy" ]; then
    log "maps"
    "$VPY" - "$RUN" <<'PY'
import json, sys
run = sys.argv[1]
off = lambda n: json.load(open(f"{run}/metrics_{n}.json"))["time_offset_s"]
jobs = [
    dict(out=f"{run}/map_gt.npy", traj=f"{run}/gt_lidar.tum"),
    dict(out=f"{run}/map_fast_lio.npy", traj=f"{run}/fast_lio.tum", sensor_offset=[0, 0, 0.15], align_to=f"{run}/gt_body.tum"),
    dict(out=f"{run}/map_kiss_icp.npy", traj=f"{run}/kiss_icp.tum", time_offset=off("kiss_icp"), align_to=f"{run}/gt_lidar.tum"),
    dict(out=f"{run}/map_kiss_icp_nodeskew.npy", traj=f"{run}/kiss_icp_nodeskew.tum", time_offset=off("kiss_icp_nodeskew"),
         align_to=f"{run}/gt_lidar.tum"),
]
json.dump(jobs, open(f"{run}/map_jobs.json", "w"), indent=2)
PY
    "$VPY" "$REPO/mapping/build_map.py" --bag "$RUN/bag" --jobs "$RUN/map_jobs.json"
fi

if [ "${KEEP_BAG:-0}" != "1" ]; then rm -rf "$RUN/bag"; fi
log "done"
