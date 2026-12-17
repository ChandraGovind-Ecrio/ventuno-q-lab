#!/usr/bin/env bash
# Remove this project's heavy artifacts: .venv/, models/, .cache/ and the local Docker image fsd-ros-sim:local.
# Never touches source code, results/, data/ or .env. The ~/ArduinoApps symlink is removed too.
#   ./teardown.sh --yes            (add --base to also remove the ros:jazzy-ros-base image)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"

if [[ "${1:-}" != "--yes" ]]; then
  echo "This deletes: $HERE/{.venv,models,.cache}, Docker image $MF_IMAGE, and the link $MF_APP_LINK"
  echo "Re-run with --yes to confirm (add --base to also remove ros:jazzy-ros-base)."
  exit 1
fi
[[ -f "$HERE/setup.sh" && -f "$HERE/models.txt" && -f "$HERE/app.yaml" && -d "$HERE/python" ]] || {
  echo "refusing: $HERE does not look like the mini-fsd project"; exit 1; }
if docker ps --format '{{.Image}}' 2>/dev/null | grep -qx "$MF_IMAGE"; then
  echo "refusing: a container from $MF_IMAGE is running. Stop the app first: ./run.sh stop"; exit 1
fi

before=$(df -Pm "$HERE" | awk 'NR==2 {print $4}')
for d in .venv models .cache; do
  target="$HERE/$d"
  if [[ -e "$target" ]]; then
    echo "[teardown] removing $d ($(du -sh "$target" | cut -f1))"; rm -rf -- "$target"
  fi
done
if docker image inspect "$MF_IMAGE" >/dev/null 2>&1; then
  echo "[teardown] removing image $MF_IMAGE"; docker rmi "$MF_IMAGE" >/dev/null
fi
if [[ "${2:-}" == "--base" ]] && docker image inspect ros:jazzy-ros-base >/dev/null 2>&1; then
  echo "[teardown] removing image ros:jazzy-ros-base"; docker rmi ros:jazzy-ros-base >/dev/null || true
fi
if [[ -L "$MF_APP_LINK" && "$(readlink "$MF_APP_LINK")" == "$HERE" ]]; then rm -- "$MF_APP_LINK"; echo "[teardown] removed link $MF_APP_LINK"; fi
echo "[teardown] note: Docker keeps its build cache, so little disk is freed. For a true from-scratch rebuild run: MF_DOCKER_BUILD_ARGS=--no-cache ./setup.sh"
find "$HERE" -name __pycache__ -type d -not -path '*/.venv/*' -prune -exec rm -rf -- {} + 2>/dev/null || true
after=$(df -Pm "$HERE" | awk 'NR==2 {print $4}')
echo "[teardown] free disk: ${before} MB -> ${after} MB (freed $((after - before)) MB)"
