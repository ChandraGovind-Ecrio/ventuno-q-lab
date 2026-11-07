"""Run ONE prompt through the agent non-interactively and print the KPIs (tool calls, retries, wall time, tokens).

  PYTHONPATH=src .venv/bin/python scripts/run_task.py --base-url http://127.0.0.1:18181 --model qualcomm/qwen3-4b-2507:Q4_0 \
      --ctx 3072 --workspace .cache/tasks/npu4b --prompt-file scripts/task_site.txt
"""
import argparse
import json
import sys
from pathlib import Path

from agent.llm import LlamaClient
from agent.log import Transcript
from agent.loop import Agent
from agent.sandbox import Workspace

ap = argparse.ArgumentParser()
ap.add_argument("--base-url", required=True)
ap.add_argument("--model", default="")
ap.add_argument("--ctx", type=int, default=4096)
ap.add_argument("--workspace", required=True)
ap.add_argument("--prompt-file", required=True)
ap.add_argument("--max-steps", type=int, default=20)
ap.add_argument("--logs-dir", default="logs")
a = ap.parse_args()

ws = Workspace(a.workspace)
tr = Transcript(a.logs_dir, str(ws.root))
agent = Agent(LlamaClient(a.base_url, model=a.model), ws, tr, confirm=None, ctx_size=a.ctx, max_steps=a.max_steps)
st = agent.run_prompt(Path(a.prompt_file).read_text().strip())
tr.close()
print(json.dumps({k: v for k, v in st.__dict__.items() if k != "answer"}, indent=1))
print("answer:", st.answer[:300])
print("files:", sorted(str(p.relative_to(ws.root)) for p in ws.root.rglob("*") if p.is_file() and ".agent-trash" not in p.parts))
print("transcript:", tr.path)
