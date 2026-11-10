#!/usr/bin/env bash
# Run the edit-existing-site task on Qwen3.5-4B then Qwen3.5-9B, each from a fresh copy of the same starting files.
set -u
cd "$(dirname "$0")/.."; source ./env.sh
SRC=.cache/tasks/q35-4b
for m in 4B 9B; do
  W=.cache/tasks/edit-$m; rm -rf "$W"; mkdir -p "$W"; cp "$SRC"/index.html "$SRC"/styles.css "$SRC"/script.js "$W"/
  pkill -x llama-server; sleep 3
  LLAMA_MODEL=models/Qwen3.5-$m-Q4_0.gguf LLAMA_CTX=8192 LLAMA_PORT=8095 nohup ./serve.sh > .cache/server-edit-$m.log 2>&1 &
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:8095/health >/dev/null && break; sleep 2; done
  PYTHONPATH=src timeout 2400 .venv/bin/python scripts/run_task.py --base-url http://127.0.0.1:8095 --ctx 8192 --workspace "$W" --prompt-file scripts/task_edit.txt > .cache/task-edit-$m.log 2>&1
  echo "exit=$?" >> .cache/task-edit-$m.log
done
pkill -x llama-server
