import json
import tempfile
import unittest
from pathlib import Path

from agent.llm import Reply, ToolCall
from agent.sandbox import Workspace


class WsCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name).resolve()
        self.ws = Workspace(self.base / "ws")
        self.outside = self.base / "outside"
        self.outside.mkdir()

    def put(self, rel, text):
        p = self.ws.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        return p

    def trashed(self):
        t = self.ws.root / ".agent-trash"
        return sorted(p for p in t.rglob("*") if p.is_file()) if t.exists() else []


class ScriptedLLM:
    """Stands in for LlamaClient: replays a list of Reply objects and records what it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, tools):
        self.seen.append(json.loads(json.dumps(messages)))
        if not self.replies:
            raise AssertionError("ScriptedLLM ran out of replies")
        return self.replies.pop(0)


def call(name, args, id="c1", raw=None):
    return ToolCall(id, name, raw if raw is not None else json.dumps(args))


def reply(*calls, content="", prompt_tokens=100, finish="tool_calls"):
    return Reply(content=content, tool_calls=list(calls), prompt_tokens=prompt_tokens, completion_tokens=10,
                 ttft_s=0.1, total_s=0.5, finish_reason=finish if calls else "stop")
