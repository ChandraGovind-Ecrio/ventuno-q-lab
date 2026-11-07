#!/usr/bin/env bash
# Run the coding agent REPL inside the project venv (needs ./serve.sh running in another terminal).
#   ./run.sh --workspace ./workspace [--auto] [--base-url http://127.0.0.1:8080]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
[[ -f "$HERE/.env" ]] && set -a && source "$HERE/.env" && set +a
PY="$HERE/.venv/bin/python"; [[ -x "$PY" ]] || PY=python3
cd "$HERE"
exec env PYTHONPATH="$HERE/src" "$PY" -m agent "$@"
