#!/usr/bin/env bash
# Start llama-server on 127.0.0.1 ONLY. Prompt caching is on (agent turns re-send a growing conversation).
#   ./serve.sh                       uses LLAMA_MODEL / LLAMA_CTX / LLAMA_THREADS / LLAMA_PORT from .env or the environment
#   LLAMA_MODEL=models/x.gguf LLAMA_CTX=16384 ./serve.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/env.sh"
[[ -f "$HERE/.env" ]] && set -a && source "$HERE/.env" && set +a
BIN="$HERE/.cache/llama.cpp/build/bin/llama-server"
[[ -x "$BIN" ]] || { echo "llama-server not built: run ./setup.sh"; exit 1; }
MODEL="${LLAMA_MODEL:-}"
[[ -n "$MODEL" ]] || { echo "set LLAMA_MODEL=models/<file>.gguf (in .env or the environment)"; exit 1; }
[[ "$MODEL" = /* ]] || MODEL="$HERE/$MODEL"
[[ -f "$MODEL" ]] || { echo "model file not found: $MODEL"; exit 1; }
CTX="${LLAMA_CTX:-16384}"; THREADS="${LLAMA_THREADS:-4}"; PORT="${LLAMA_PORT:-8080}"
# -lm none = no mmap: weights live in ordinary memory (no page-cache eviction stalls, ~1.8 GB less RAM; see README).
# Cores 0-3 are the Cortex-A78C "big" cores, 4-7 the A55s. LLAMA_CPUS pins the process (default: big cores).
CPUS="${LLAMA_CPUS:-0-3}"
exec taskset -c "$CPUS" "$BIN" -m "$MODEL" --host 127.0.0.1 --port "$PORT" -c "$CTX" -t "$THREADS" \
  -lm "${LLAMA_LOAD_MODE:-none}" --jinja --cache-reuse 256 --parallel 1 --no-webui "${@}"
