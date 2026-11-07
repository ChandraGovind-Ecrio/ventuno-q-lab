# shellcheck shell=bash
# Source this file: it points every cache/weights dir INSIDE this project folder
# so teardown.sh can remove all heavy artifacts in one go.
CA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CA_ROOT
export CA_CACHE="$CA_ROOT/.cache"
export CA_MODELS="$CA_ROOT/models"
export PIP_CACHE_DIR="$CA_CACHE/pip"
export HF_HOME="$CA_CACHE/huggingface"
export XDG_CACHE_HOME="$CA_CACHE/xdg"
export ZIG_GLOBAL_CACHE_DIR="$CA_CACHE/zig-global"
export ZIG_LOCAL_CACHE_DIR="$CA_CACHE/zig-local"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTHONDONTWRITEBYTECODE=1
# GenieX (Qualcomm NPU runtime): keep its model cache inside the project; launcher lives in ~/.local/bin
export GENIEX_DATADIR="$CA_CACHE/geniex-data"
export PATH="$HOME/.local/bin:$PATH"
