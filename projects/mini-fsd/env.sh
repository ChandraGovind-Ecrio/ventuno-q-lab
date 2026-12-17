# shellcheck shell=bash
# Source this file: it points every cache INSIDE this project folder so teardown.sh can remove them in one go.
MF_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MF_ROOT
export MF_CACHE="$MF_ROOT/.cache"
export MF_MODELS="$MF_ROOT/models"      # unused: this project has no downloaded models
export MF_IMAGE="fsd-ros-sim:local"     # ROS 2 image built by bricks/ros-sim/build_image.sh (lives in Docker's storage)
export MF_APP_LINK="$HOME/ArduinoApps/mini-fsd"
export PIP_CACHE_DIR="$MF_CACHE/pip"
export XDG_CACHE_HOME="$MF_CACHE/xdg"
export PYTHONDONTWRITEBYTECODE=1
