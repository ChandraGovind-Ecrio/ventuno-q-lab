#!/usr/bin/env bash
# Run the object-finder CLI inside the project venv with project-local caches.
#   ./run.sh snapshot | detect | compare | benchmark | lookup-uri  (see --help)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
exec "$HERE/.venv/bin/python" -m object_finder "$@"
