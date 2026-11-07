#!/usr/bin/env bash
# Remove this project's heavy artifacts: .venv/, models/, .cache/ ONLY.
# Never touches source code, results/, data/ or .env.
#   ./teardown.sh --yes
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${1:-}" != "--yes" ]]; then
  echo "This deletes: $HERE/{.venv,models,.cache}"
  echo "Re-run with --yes to confirm."
  exit 1
fi
# Safety: refuse to run anywhere that doesn't look like this project.
[[ -f "$HERE/setup.sh" && -f "$HERE/models.txt" && -d "$HERE/src/agent" ]] || {
  echo "refusing: $HERE does not look like the coding-agent project"; exit 1; }

before=$(df -Pm "$HERE" | awk 'NR==2 {print $4}')
for d in .venv models .cache; do
  target="$HERE/$d"
  if [[ -e "$target" ]]; then
    echo "[teardown] removing $d ($(du -sh "$target" | cut -f1))"
    rm -rf -- "$target"
  fi
done
# Bytecode caches are harmless but tidy them too (inside src/ only).
find "$HERE/src" -name __pycache__ -type d -prune -exec rm -rf -- {} +
after=$(df -Pm "$HERE" | awk 'NR==2 {print $4}')
echo "[teardown] free disk: ${before} MB -> ${after} MB (freed $((after - before)) MB)"
