# Source in the Isaac terminal (after `isaac`) before running scripts that publish to ROS 2:
#     source hb_sim/ros_env.sh
# Isaac Sim's ROS 2 bridge then uses its bundled Humble libraries (built for Python 3.11), which talk
# to your system ROS 2 Humble over DDS. Do NOT source /opt/ros/humble in this terminal.
_ISAAC_EXTS="$(python -c 'import isaacsim, os; print(os.path.join(os.path.dirname(isaacsim.__file__), "exts"))')"
export ROS_DISTRO=humble
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$_ISAAC_EXTS/isaacsim.ros2.bridge/humble/lib"
unset _ISAAC_EXTS
