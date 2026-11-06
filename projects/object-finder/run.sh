#!/usr/bin/env bash
# Run the object-finder CLI inside the project venv with project-local caches.
#   ./run.sh                      start the web app (same as ./run.sh serve)
#   ./run.sh serve --no-ptz       web app with options
#   ./run.sh snapshot | detect | compare | benchmark | benchmark-stt | lookup-uri | ptz-stop   (see --help)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
# No command, or only options (e.g. ./run.sh --port 8080): treat it as "serve".
if [[ $# -eq 0 || ( "$1" == -* && "$1" != "-h" && "$1" != "--help" && "$1" != "-v" && "$1" != "--verbose" ) ]]; then
  set -- serve "$@"
fi
exec "$HERE/.venv/bin/python" -m object_finder "$@"
