#!/usr/bin/env bash
# Idempotent setup for mini-fsd. No sudo.
# EXCEPTION to the lab's no-Docker rule (agreed): ROS 2 is not installed on the board and cannot be apt-installed
# without sudo, so the ROS sim runs in a locally built Docker image (fsd-ros-sim:local). See README.
# Creates .venv/ (roslibpy, for host-side tests), builds the ROS image, links the App into ~/ArduinoApps.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
# shellcheck source=env.sh
source ./env.sh

MIN_FREE_MB="${MIN_FREE_MB:-5000}"     # image ~1.4 GB (+ ~0.7 GB base layers) plus headroom
PY="${PYTHON:-python3}"
PIP_PYZ_URL="https://bootstrap.pypa.io/pip/zipapp/pip-26.3.pyz"
log() { echo "[setup] $*"; }

# 1. Disk space ---------------------------------------------------------------
free_mb=$(df -Pm "$HERE" | awk 'NR==2 {print $4}')
log "free disk: ${free_mb} MB (need >= ${MIN_FREE_MB} MB)"
(( free_mb >= MIN_FREE_MB )) || { log "ERROR: not enough free disk space"; exit 1; }
mkdir -p "$MF_CACHE"

# 2. Virtualenv (works without the python3-venv/ensurepip apt package) --------
if [[ ! -x .venv/bin/python ]]; then
  log "creating .venv"
  if "$PY" -c 'import ensurepip' 2>/dev/null; then "$PY" -m venv .venv
  else "$PY" -m venv --without-pip .venv; fi
fi
if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
  log "bootstrapping pip from $PIP_PYZ_URL"
  curl -fsSL --retry 3 -o "$MF_CACHE/pip.pyz" "$PIP_PYZ_URL"
  .venv/bin/python "$MF_CACHE/pip.pyz" install --quiet "pip==26.3"
fi
log "installing requirements.txt"
.venv/bin/python -m pip install --quiet --disable-pip-version-check -r requirements.txt
if [[ "${MF_TRAIN:-0}" == "1" ]]; then                       # optional: PyTorch (CPU) + numpy for training/ (about 0.9 GB)
  log "installing requirements-train.txt (training)"
  .venv/bin/python -m pip install --quiet --disable-pip-version-check -r requirements-train.txt
fi
SITE="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
printf '%s\n' "$HERE/python" > "$SITE/ventuno_lab.pth"     # `import ros_link` in tests

# 3. Models: none (models.txt is empty), loop kept so the lab convention holds ----
while read -r name url sha; do
  [[ -z "${name:-}" || "$name" == \#* ]] && continue
  log "unexpected model entry $name: add download + sha256 verification here"; exit 1
done < models.txt

# 4. ROS 2 image (Docker layer cache makes re-runs fast) ------------------------
command -v docker >/dev/null || { log "ERROR: docker not found"; exit 1; }
log "building $MF_IMAGE"
bricks/ros-sim/build_image.sh ${MF_DOCKER_BUILD_ARGS:-} >"$MF_CACHE/docker-build.log" 2>&1 || { tail -30 "$MF_CACHE/docker-build.log"; exit 1; }
docker image ls "$MF_IMAGE" --format '[setup] image: {{.Repository}}:{{.Tag}} {{.Size}}'

# 5. Let arduino-app-cli / App Lab find the App ------------------------------------
mkdir -p "$(dirname "$MF_APP_LINK")"
if [[ ! -e "$MF_APP_LINK" ]]; then ln -s "$HERE" "$MF_APP_LINK"; log "linked $MF_APP_LINK -> $HERE"; fi

du -sh .venv .cache 2>/dev/null | sed 's/^/[setup] size: /'
log "done. free disk now: $(df -Pm "$HERE" | awk 'NR==2 {print $4}') MB"
