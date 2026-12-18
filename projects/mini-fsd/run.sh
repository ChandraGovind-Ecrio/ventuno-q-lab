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
#   ./run.sh layout [NAME]            show or set the map layout used by the app (grid | district); then ./run.sh restart. Offline commands read MINI_FSD_LAYOUT=NAME
#   ./run.sh preview [NAME]           render a layout to docs/layout_NAME.png (default: all layouts)
#   ./run.sh closures [rules|learned] offline: close streets on the car's route mid-trip, many times (MINI_FSD_LAYOUT=NAME to pick the map)
#   ./run.sh e2e-closures [rules|learned]   the same through ROS in real time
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

throwaway() {  # start a throwaway sim container named $1 on ROS domain $2 (so parallel runs cannot hear each other)
  docker rm -f "$1" >/dev/null 2>&1 || true
  docker run -d --name "$1" -e ROS_DOMAIN_ID="$2" -e MINI_FSD_LAYOUT="${MINI_FSD_LAYOUT:-grid}" -v "$SCRIPTS":/scripts:ro "$MF_IMAGE" >/dev/null
  for _ in $(seq 30); do docker logs "$1" 2>&1 | grep -q "WebSocket server started" && return 0; sleep 1; done
  echo "sim did not start"; docker logs "$1" | tail -20; return 1
}

case "$cmd" in
  start)  exec arduino-app-cli app start "$MF_APP_LINK" ;;
  stop)   exec arduino-app-cli app stop "$MF_APP_LINK" ;;
  restart) exec arduino-app-cli app restart "$MF_APP_LINK" ;;
  logs)   exec arduino-app-cli app logs "$MF_APP_LINK" --follow ;;
  status) arduino-app-cli app ps --all; docker ps --filter ancestor="$MF_IMAGE" --format 'sim container: {{.Names}} {{.Status}}' ;;
  unit)   exec docker run --rm -e MINI_FSD_LAYOUT -v "$PKG":/pkg:ro --entrypoint bash "$MF_IMAGE" -c 'cd /pkg && python3 -B -m unittest discover -s test -v' ;;
  e2e)    throwaway mfsd-e2e 11; trap 'docker rm -f mfsd-e2e >/dev/null' EXIT
          docker exec mfsd-e2e /entrypoint.sh python3 /scripts/selftest.py ;;
  e2e-learned) throwaway mfsd-e2e-learned 15; trap 'docker rm -f mfsd-e2e-learned >/dev/null' EXIT
          docker exec mfsd-e2e-learned /entrypoint.sh python3 /scripts/learned_trips.py --driver "${2:-learned}" ;;
  link)   throwaway mfsd-link 14; trap 'docker rm -f mfsd-link >/dev/null' EXIT
          MFSD_ROS_HOST="$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' mfsd-link)" \
            "$HERE/.venv/bin/python" -m unittest discover -s "$HERE/tests" -v ;;
  layout) f="$HERE/bricks/ros-sim/brick_compose.yaml"
          names="$(grep -oE "^    '[a-z_]+': dict" "$PKG/mini_fsd/world.py" | sed -E "s/^ +'([a-z_]+)'.*/\1/" | tr '\n' ' ')"
          if [[ -z "${2:-}" ]]; then echo "app layout: $(grep -oE 'MINI_FSD_LAYOUT: [a-z_]+' "$f" | cut -d' ' -f2)   (available: $names)"
          elif [[ " $names " == *" $2 "* ]]; then sed -i -E "s/(MINI_FSD_LAYOUT: )[a-z_]+/\1$2/" "$f"; echo "app layout set to $2; run ./run.sh restart (the image needs no rebuild)"
          else echo "unknown layout '$2' (available: $names)"; exit 1; fi ;;
  preview) names="$(grep -oE "^    '[a-z_]+': dict" "$PKG/mini_fsd/world.py" | sed -E "s/^ +'([a-z_]+)'.*/\1/")"
          for n in ${2:-$names}; do
            docker run --rm -e MINI_FSD_LAYOUT="$n" -v "$HERE/bricks/ros-sim":/b:ro -v "$HERE/docs":/out --entrypoint python3 "$MF_IMAGE" -B /b/scripts/render_layout.py "/out/layout_$n.png"
          done ;;
  closures) exec docker run --rm --cpus 6 -e MINI_FSD_LAYOUT -v "$HERE/bricks/ros-sim":/b:ro --entrypoint python3 "$MF_IMAGE" -u -B /b/scripts/closure_stress.py --driver "${2:-rules}" "${@:3}" ;;
  e2e-closures) name="mfsd-cl-${2:-rules}-${MINI_FSD_LAYOUT:-grid}"
          dom=$(( 20 + $([[ "${2:-rules}" == learned ]] && echo 1 || echo 0) + $([[ "${MINI_FSD_LAYOUT:-grid}" == grid ]] && echo 0 || echo 2) ))
          throwaway "$name" "$dom"; trap 'docker rm -f "$name" >/dev/null' EXIT
          docker exec "$name" /entrypoint.sh python3 /scripts/closure_e2e.py --driver "${2:-rules}" ;;
  drive)  exec docker run --rm -e MINI_FSD_LAYOUT -v "$HERE/bricks/ros-sim":/b:ro --entrypoint python3 "$MF_IMAGE" -B /b/scripts/closedloop.py ;;
  stress) exec docker run --rm --cpus 6 -e MINI_FSD_LAYOUT -v "$HERE/bricks/ros-sim":/b:ro --entrypoint python3 "$MF_IMAGE" -u -B /b/scripts/stress.py "${2:-10}" "${3:-3}" ;;
  train)  exec "$HERE/.venv/bin/python" "$HERE/training/dagger.py" "${@:2}" ;;
  evaluate) exec "$HERE/.venv/bin/python" "$HERE/training/evaluate.py" "${@:2}" ;;
  uitest) tmp="$(mktemp -d "$MF_CACHE/ui.XXXXXX")"; trap 'rm -rf "$tmp"' EXIT
          docker run --rm -e MINI_FSD_LAYOUT -v "$HERE/bricks/ros-sim":/b:ro -v "$HERE/tests":/t:ro -v "$tmp":/out --entrypoint python3 "$MF_IMAGE" -B /t/ui_fixture.py
          docker run --rm -v "$HERE/assets":/a:ro -v "$HERE/tests":/t:ro -v "$tmp":/ui:ro node:22-alpine node /t/ui_smoke.js ;;
  modeltest) exec "$HERE/.venv/bin/python" -m unittest discover -s "$HERE/training" -p test_equivalence.py ;;
  *) sed -n 2,22p "$0"; exit 1 ;;
esac
