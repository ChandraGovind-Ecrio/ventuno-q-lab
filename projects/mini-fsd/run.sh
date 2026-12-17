#!/usr/bin/env bash
# Control the mini-fsd App. `start` and `stop` change what runs on the board (only one App runs at a time).
#   ./run.sh start      start the App (stops whatever App is running!)
#   ./run.sh stop       stop it
#   ./run.sh restart    restart it (use after editing python/, sketch/, assets/ or rebuilding the image)
#   ./run.sh logs       follow the Python logs
#   ./run.sh status     app ps + sim container
#   ./run.sh unit       ROS-free unit tests (planner, map, controller) inside the image
#   ./run.sh e2e        ROS end-to-end self-test (teleop, FSD detour, takeover, STOP) on a throwaway container
#   ./run.sh link       host-side test of python/ros_link.py against a throwaway container
#   ./run.sh e2e-learned [rules|learned]   6 real-time ROS trips in a row with that driver; counts rule violations (default learned)
#   ./run.sh drive      offline closed loop: FSD drives 3 routes through the city (no ROS, faster than real time)
#   ./run.sh train [dagger args]      train the learned driver (imitation + DAgger) in the venv; see training/dagger.py --help
#   ./run.sh evaluate [args]          closed-loop comparison of the rules driver and the learned policy (training/evaluate.py)
#   ./run.sh uitest                   headless smoke test of the web UI's JavaScript in a Node container (not a browser)
#   ./run.sh modeltest                the exported numpy network must match the PyTorch one
#   ./run.sh stress [GOALS] [SEEDS]   offline random-goal stress test; every run must arrive with zero violations
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
PKG="$HERE/bricks/ros-sim/ros_ws/src/mini_fsd"
SCRIPTS="$HERE/bricks/ros-sim/scripts"
cmd="${1:-status}"

throwaway() {  # start a throwaway sim container named $1
  docker rm -f "$1" >/dev/null 2>&1 || true
  docker run -d --name "$1" -v "$SCRIPTS":/scripts:ro "$MF_IMAGE" >/dev/null
  for _ in $(seq 30); do docker logs "$1" 2>&1 | grep -q "WebSocket server started" && return 0; sleep 1; done
  echo "sim did not start"; docker logs "$1" | tail -20; return 1
}

case "$cmd" in
  start)  exec arduino-app-cli app start "$MF_APP_LINK" ;;
  stop)   exec arduino-app-cli app stop "$MF_APP_LINK" ;;
  restart) exec arduino-app-cli app restart "$MF_APP_LINK" ;;
  logs)   exec arduino-app-cli app logs "$MF_APP_LINK" --follow ;;
  status) arduino-app-cli app ps --all; docker ps --filter ancestor="$MF_IMAGE" --format 'sim container: {{.Names}} {{.Status}}' ;;
  unit)   exec docker run --rm -v "$PKG":/pkg:ro --entrypoint bash "$MF_IMAGE" -c 'cd /pkg && python3 -B -m unittest discover -s test -v' ;;
  e2e)    throwaway mfsd-e2e; trap 'docker rm -f mfsd-e2e >/dev/null' EXIT
          docker exec mfsd-e2e /entrypoint.sh python3 /scripts/selftest.py ;;
  e2e-learned) throwaway mfsd-e2e; trap 'docker rm -f mfsd-e2e >/dev/null' EXIT
          docker exec mfsd-e2e /entrypoint.sh python3 /scripts/learned_trips.py --driver "${2:-learned}" ;;
  link)   throwaway mfsd-link; trap 'docker rm -f mfsd-link >/dev/null' EXIT
          MFSD_ROS_HOST="$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' mfsd-link)" \
            "$HERE/.venv/bin/python" -m unittest discover -s "$HERE/tests" -v ;;
  drive)  exec docker run --rm -v "$HERE/bricks/ros-sim":/b:ro --entrypoint python3 "$MF_IMAGE" -B /b/scripts/closedloop.py ;;
  stress) exec docker run --rm --cpus 6 -v "$HERE/bricks/ros-sim":/b:ro --entrypoint python3 "$MF_IMAGE" -u -B /b/scripts/stress.py "${2:-10}" "${3:-3}" ;;
  train)  exec "$HERE/.venv/bin/python" "$HERE/training/dagger.py" "${@:2}" ;;
  evaluate) exec "$HERE/.venv/bin/python" "$HERE/training/evaluate.py" "${@:2}" ;;
  uitest) tmp="$(mktemp -d "$MF_CACHE/ui.XXXXXX")"; trap 'rm -rf "$tmp"' EXIT
          docker run --rm -v "$HERE/bricks/ros-sim":/b:ro -v "$HERE/tests":/t:ro -v "$tmp":/out --entrypoint python3 "$MF_IMAGE" -B /t/ui_fixture.py
          docker run --rm -v "$HERE/assets":/a:ro -v "$HERE/tests":/t:ro -v "$tmp":/ui:ro node:22-alpine node /t/ui_smoke.js ;;
  modeltest) exec "$HERE/.venv/bin/python" -m unittest discover -s "$HERE/training" -p test_equivalence.py ;;
  *) sed -n 2,18p "$0"; exit 1 ;;
esac
