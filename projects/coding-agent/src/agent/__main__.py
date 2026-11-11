"""REPL entry point:  python -m agent --workspace ./workspace"""
from __future__ import annotations

import argparse
import os
import select
import sys
from pathlib import Path

from .llm import LLMError, LlamaClient
from .log import Transcript
from .loop import Agent
from .sandbox import Workspace

PROJECT = Path(__file__).resolve().parents[2]


def _stdin_ready(timeout: float = 0.2) -> bool:
    try:
        return bool(select.select([sys.stdin], [], [], timeout)[0])
    except (OSError, ValueError):
        return False


def _read_raw() -> str:
    return os.read(sys.stdin.fileno(), 1 << 20).decode("utf-8", "replace")


def read_prompt(first_line: str, ready=_stdin_ready, read_raw=_read_raw) -> tuple[str, int]:
    """Join a pasted multi-line prompt into one request.

    input() returns one line at a time, so pasting several lines would otherwise start one agent run per line.
    Lines that arrive right behind the first one (a paste) are appended. Returns (text, number_of_lines).
    """
    lines = [first_line]
    while ready():
        chunk = read_raw()
        if not chunk:
            break
        lines += chunk.splitlines()
    text = "\n".join(lines).strip()
    return text, len([l for l in lines if l.strip()])


def ask_yes_no(preview: str) -> bool:
    print("  ┌─ proposed change")
    for line in preview.splitlines():
        print("  │ " + line)
    try:
        return input("  └─ apply? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agent", description="Local coding agent (talks to a llama-server on 127.0.0.1).")
    ap.add_argument("--workspace", default="./workspace", help="folder the agent may read and change (created if missing)")
    ap.add_argument("--auto", action="store_true", help="start in auto mode: do not ask before write/edit/delete")
    ap.add_argument("--plan", action="store_true", help="start in plan mode (read-only)")
    ap.add_argument("--plain", action="store_true", help="plain line-by-line REPL instead of the full-screen-style UI")
    ap.add_argument("--base-url", default=f"http://127.0.0.1:{os.environ.get('LLAMA_PORT', '8080')}")
    ap.add_argument("--model", default="", help="model id to send (needed by the GenieX server, e.g. qualcomm/qwen3-4b-2507:Q4_0)")
    ap.add_argument("--ctx", type=int, default=0, help="context size in tokens (default: ask the server)")
    ap.add_argument("--max-steps", type=int, default=20, help="model calls allowed per prompt")
    ap.add_argument("--logs-dir", default=str(PROJECT / "logs"), help="transcripts go here (keep it outside the workspace)")
    a = ap.parse_args(argv)

    ws = Workspace(a.workspace)
    logs = Path(a.logs_dir).resolve()
    if logs == ws.root or ws.root in logs.parents:
        print("error: --logs-dir must be outside the workspace", file=sys.stderr)
        return 2
    try:
        llm = LlamaClient(a.base_url, model=a.model)
    except LLMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not llm.health():
        print(f"error: no llama-server answering at {a.base_url}. Start it with ./serve.sh first.", file=sys.stderr)
        return 1
    ctx = a.ctx or llm.context_size() or 8192
    tr = Transcript(logs, str(ws.root))
    agent = Agent(llm, ws, tr, confirm=None if a.auto else ask_yes_no, ctx_size=ctx, max_steps=a.max_steps)
    from . import ui
    if not a.plain and ui.usable():
        try:
            return ui.App(agent, llm, str(ws.root), ctx, str(tr.path),
                          mode="plan" if a.plan else "auto" if a.auto else "ask").loop()
        finally:
            tr.close()
    print(f"workspace: {ws.root}\ncontext: {ctx} tokens | confirmation: {'off (--auto)' if a.auto else 'on'} | log: {tr.path}")
    print("type a request; 'exit' or Ctrl-D quits.")
    try:
        while True:
            try:
                text, n_lines = read_prompt(input("\n> "))
                if n_lines > 1:
                    print(f"  (pasted {n_lines} lines: treated as one request)")
            except EOFError:
                print()
                break
            if text.lower() in ("exit", "quit"):
                break
            if not text:
                continue
            st = agent.run_prompt(text)
            if st.answer:
                print("\n" + st.answer)
            print(f"  ({st.tool_calls} tool calls, {st.retries} retries, {st.wall_s}s, {st.stop_reason})")
    except KeyboardInterrupt:
        print()
    finally:
        tr.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
