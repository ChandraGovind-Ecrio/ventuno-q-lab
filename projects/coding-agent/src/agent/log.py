"""Transcript: one JSON object per line (prompts, model replies, tool calls, results, tokens, timings, retries)."""
from __future__ import annotations

import json
import time
from pathlib import Path


class Transcript:
    def __init__(self, logs_dir: str | Path, workspace: str):
        d = Path(logs_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.path = d / f"session-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        self._f = open(self.path, "a", encoding="utf-8", buffering=1)
        self.event("session_start", workspace=workspace)

    def event(self, kind: str, **data) -> None:
        self._f.write(json.dumps({"t": round(time.time(), 3), "kind": kind, **data}, ensure_ascii=False, default=str) + "\n")

    def close(self) -> None:
        self.event("session_end")
        self._f.close()
