#!/usr/bin/env bash
# Build FAST-LIO2 (ROS 2 branch, pinned) in an external colcon workspace. Run in a ROS terminal.
#   HB_WS  workspace path (default ~/hb_ws)
# Changes to upstream, applied here rather than vendored:
#   - pcl_ros is declared in CMakeLists.txt / package.xml but unused by the sources (it only brought in
#     tf2_ros transitively); replaced by tf2_ros so the build needs no extra apt package.
#   - livox_ros_driver2 is required only for its message types; a message-only stand-in from this repo
#     (mapping/livox_ros_driver2) is built instead of the full Livox driver + SDK.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
WS="${HB_WS:-$HOME/hb_ws}"
FAST_LIO_COMMIT=cc3c9e8b1469b33b8072764d6db2348ed6dc597f

mkdir -p "$WS/src"
cd "$WS/src"
if [ ! -d FAST_LIO/.git ]; then
    git clone --recursive -b ROS2 https://github.com/hku-mars/FAST_LIO.git
fi
git -C FAST_LIO fetch --quiet origin "$FAST_LIO_COMMIT" || true
git -C FAST_LIO checkout --quiet "$FAST_LIO_COMMIT"
git -C FAST_LIO submodule update --init --recursive --quiet
git -C FAST_LIO checkout --quiet -- CMakeLists.txt package.xml   # re-apply patches from clean files
# pcl_ros only served to pull in tf2_ros transitively; depend on tf2_ros directly instead
sed -i 's/find_package(pcl_ros REQUIRED)/find_package(tf2_ros REQUIRED)/; s/^\([[:space:]]*\)pcl_ros[[:space:]]*$/\1tf2_ros/' FAST_LIO/CMakeLists.txt
sed -i 's/<depend>pcl_ros<\/depend>/<depend>tf2_ros<\/depend>/' FAST_LIO/package.xml

rm -rf livox_ros_driver2
cp -r "$REPO/mapping/livox_ros_driver2" livox_ros_driver2

set +u
source /opt/ros/humble/setup.bash
set -u
cd "$WS"
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
echo "Built. Use with: source $WS/install/setup.bash"
