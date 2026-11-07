#!/usr/bin/env bash
# Idempotent setup for the coding-agent project. No sudo, no Docker.
# Creates .venv/, installs pinned requirements, downloads + verifies models.
# Everything heavy stays inside this folder (.venv/ models/ .cache/).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
cd "$HERE"
# shellcheck source=env.sh
source ./env.sh

MIN_FREE_MB="${MIN_FREE_MB:-12000}"    # venv + llama.cpp build ~1 GB, models 5-18 GB each; keep headroom
PY="${PYTHON:-python3}"
PIP_PYZ_URL="https://bootstrap.pypa.io/pip/zipapp/pip-26.3.pyz"

log() { echo "[setup] $*"; }

# 1. Disk space ---------------------------------------------------------------
free_mb=$(df -Pm "$HERE" | awk 'NR==2 {print $4}')
log "free disk: ${free_mb} MB (need >= ${MIN_FREE_MB} MB)"
if (( free_mb < MIN_FREE_MB )); then
  log "ERROR: not enough free disk space"; exit 1
fi
mkdir -p "$CA_CACHE" "$CA_MODELS"

# 2. Virtualenv (works without the python3-venv/ensurepip apt package) --------
if [[ ! -x .venv/bin/python ]]; then
  log "creating .venv"
  if "$PY" -c 'import ensurepip' 2>/dev/null; then
    "$PY" -m venv .venv
  else
    log "ensurepip missing on this system -> venv --without-pip + pip zipapp"
    "$PY" -m venv --without-pip .venv
  fi
fi
if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
  log "bootstrapping pip from $PIP_PYZ_URL"
  curl -fsSL --retry 3 -o "$CA_CACHE/pip.pyz" "$PIP_PYZ_URL"
  .venv/bin/python "$CA_CACHE/pip.pyz" install --quiet "pip==26.3"
fi

# 3. Pinned requirements (pip skips what is already satisfied) ---------------
log "installing requirements.txt"
.venv/bin/python -m pip install --quiet --disable-pip-version-check -r requirements.txt

# Make repo-level `common` and this project's src/ importable (no build step).
SITE="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
printf "%s\n%s\n" "$REPO_ROOT" "$HERE/src" > "$SITE/ventuno_lab.pth"

# 4. Models: download missing ones, verify every checksum -------------------
sha_ok() { [[ -f "$1" ]] && [[ "$(sha256sum "$1" | cut -d' ' -f1)" == "$2" ]]; }
while read -r name url sha; do
  [[ -z "${name:-}" || "$name" == \#* ]] && continue
  dest="$CA_MODELS/$name"; mkdir -p "$(dirname "$dest")"
  if sha_ok "$dest" "$sha"; then
    log "model ok: $name"; continue
  fi
  log "downloading $name"
  curl -fL --retry 3 --progress-bar -o "$dest.part" "$url"
  if ! sha_ok "$dest.part" "$sha"; then
    log "ERROR: checksum mismatch for $name"; rm -f "$dest.part"; exit 1
  fi
  mv "$dest.part" "$dest"
  log "model ok: $name"
done < models.txt

# 5. llama.cpp (llama-server) built from a pinned tag with pip-installed cmake/ninja/zig ---
./server/build_llama.sh

# 6. Optional settings file, created from the template only if missing ----------
if [[ ! -f .env ]]; then
  cp .env.example .env && chmod 600 .env
  log "created .env from .env.example (all values optional)"
fi
mkdir -p workspace logs

du -sh .venv models .cache 2>/dev/null | sed 's/^/[setup] size: /'
log "done. free disk now: $(df -Pm "$HERE" | awk 'NR==2 {print $4}') MB"
