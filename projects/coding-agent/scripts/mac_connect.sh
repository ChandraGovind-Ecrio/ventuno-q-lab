#!/usr/bin/env bash
# Run the coding agent ON YOUR MAC, with the model on the VENTUNO Q.  Files stay on the Mac; only the model
# requests travel (through an SSH tunnel, so the board's server stays bound to 127.0.0.1 and nothing is exposed).
#
#   1. On the board:   cd projects/coding-agent && ./serve.sh          (leave it running; ./serve.sh 4b for the fast model)
#   2. On the Mac:     git clone <this repo> (or copy projects/coding-agent/src/agent), then
#                      scripts/mac_connect.sh arduino@<board-address> ~/code/my-project [extra agent flags, e.g. --auto]
# Needs only python3 on the Mac (the agent uses the standard library).
set -euo pipefail
BOARD="${1:?usage: mac_connect.sh user@board-address [workspace-folder] [agent flags...]}"
WS="${2:-$PWD}"; shift $(( $# >= 2 ? 2 : 1 ))
PORT="${LLAMA_PORT:-8080}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L "$PORT:127.0.0.1:$PORT" "$BOARD" &
TUNNEL=$!
trap 'kill $TUNNEL 2>/dev/null || true' EXIT
for _ in $(seq 1 30); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 1; done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "no model server reachable through the tunnel: is ./serve.sh running on the board?"; exit 1; }
mkdir -p "$WS"
PYTHONPATH="$HERE/src" python3 -m agent --workspace "$WS" --base-url "http://127.0.0.1:$PORT" --logs-dir "$HERE/logs" "$@"
