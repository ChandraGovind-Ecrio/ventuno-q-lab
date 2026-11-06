# shellcheck shell=bash
# Source this file: it points every cache/weights/settings dir INSIDE this
# project folder so teardown.sh can remove all heavy artifacts in one go.
OF_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OF_ROOT
export OF_CACHE="$OF_ROOT/.cache"
export OF_MODELS="$OF_ROOT/models"
export PIP_CACHE_DIR="$OF_CACHE/pip"
export HF_HOME="$OF_CACHE/huggingface"
export TORCH_HOME="$OF_CACHE/torch"
export XDG_CACHE_HOME="$OF_CACHE/xdg"
export MPLCONFIGDIR="$OF_CACHE/matplotlib"
export YOLO_CONFIG_DIR="$OF_CACHE/ultralytics"   # Ultralytics settings.json + fonts
export YOLO_OFFLINE=1                            # no runtime downloads/telemetry
export YOLO_AUTOINSTALL=false                    # never pip-install at runtime
export PYTHONDONTWRITEBYTECODE=1
