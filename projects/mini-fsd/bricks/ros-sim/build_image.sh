#!/bin/bash
# Builds the local ROS image used by the ros-sim brick. Re-run after changing anything under ros_ws/.
# Extra arguments go to `docker build`, e.g. ./build_image.sh --no-cache for a true from-scratch rebuild.
set -euo pipefail
cd "$(dirname "$0")"
docker build "$@" -t fsd-ros-sim:local .
docker image ls fsd-ros-sim:local
