#!/usr/bin/env bash
# Run a command inside the Isaac conda env with ROS 2 Humble variables stripped
# (scripted equivalent of the interactive `isaac` shell function).
#   ISAAC_ENV  conda env prefix (default ~/miniconda3/envs/env_isaaclab)
ENV_PREFIX="${ISAAC_ENV:-$HOME/miniconda3/envs/env_isaaclab}"
exec env -u PYTHONPATH -u AMENT_PREFIX_PATH -u CMAKE_PREFIX_PATH -u COLCON_PREFIX_PATH \
    -u ROS_DISTRO -u ROS_VERSION -u ROS_PYTHON_VERSION -u RMW_IMPLEMENTATION \
    CONDA_PREFIX="$ENV_PREFIX" CONDA_DEFAULT_ENV="$(basename "$ENV_PREFIX")" \
    PATH="$ENV_PREFIX/bin:/usr/local/bin:/usr/bin:/bin" LD_LIBRARY_PATH= "$@"
