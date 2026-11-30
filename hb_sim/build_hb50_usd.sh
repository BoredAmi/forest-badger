#!/usr/bin/env bash
# Build hb_sim/assets/hb50/hb50.usd from MAB's HB50 URDF (github.com/mabrobotics/robot_models).
# Run inside the Isaac env (the `isaac` shell function). The USD is generated, not committed.
#
#   HB_ROBOT_MODELS  path to the robot_models clone   (default ~/isaac/robot_models)
#   ISAACLAB_PATH    path to the Isaac Lab clone      (default ~/isaac/IsaacLab)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
RM="${HB_ROBOT_MODELS:-$HOME/isaac/robot_models}"
LAB="${ISAACLAB_PATH:-$HOME/isaac/IsaacLab}"
OUT="$HERE/assets/hb50"
mkdir -p "$OUT"

# The URDF references meshes as package://robot_models/...; the importer needs real paths.
sed "s#package://robot_models/#$RM/#g" "$RM/urdf/hb50/hb50.urdf" > "$OUT/hb50_abs.urdf"

# Fixed foot links are kept (no --merge-joints): the locomotion policy needs foot contact sensors.
# Drive gains here are placeholders; the actuator config in hb50_cfg.py overrides them at spawn.
python "$LAB/scripts/tools/convert_urdf.py" "$OUT/hb50_abs.urdf" "$OUT/hb50.usd" \
    --headless --joint-stiffness 80 --joint-damping 3 --joint-target-type position

echo "robot_models $(git -C "$RM" rev-parse --short HEAD) ($(git -C "$RM" log -1 --format=%cs))" > "$OUT/SOURCE.txt"
echo "Built $OUT/hb50.usd from $(cat "$OUT/SOURCE.txt")"
