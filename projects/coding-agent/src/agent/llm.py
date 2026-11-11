"""OpenAI-compatible chat client for llama-server (stdlib only, streaming so time-to-first-token is measurable)."""
from __future__ import annotations

import http.client
import json
import os
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

from .textcalls import extract_text_calls


class LLMError(Exception):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON text as emitted by the model (may be broken)


@dataclass
class Reply:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_s: float = 0.0
    total_s: float = 0.0
    finish_reason: str = ""
    timings: dict = field(default_factory=dict)  # llama-server's own prompt/predicted tokens-per-second
    from_text: bool = False  # tool calls were recovered from plain text (model did not use the tool-call format)


class LlamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout: float = 900.0, temperature: float = 0.2,
                 max_tokens: int = 4096, model: str = "", think: bool = False):
        u = urlparse(base_url)
        if u.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise LLMError("refusing non-local server URL: this agent only talks to a local llama-server")
        self.host, self.port = u.hostname, u.port or 80
        self.timeout, self.temperature, self.max_tokens, self.model, self.think = timeout, temperature, max_tokens, model, think
        self.on_progress = None  # optional callback, see _read_stream

    def _conn(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def health(self) -> bool:
        """llama-server has /health; GenieX's server only has /v1/models."""
        for path in ("/health", "/v1/models"):
            try:
                c = self._conn()
                c.request("GET", path)
                ok = c.getresponse().status == 200
                c.close()
                if ok:
                    return True
            except OSError:
                return False
        return False

    def model_name(self) -> str:
        """File name of the loaded model (from /v1/models), or "" if the server does not say."""
        try:
            c = self._conn()
            c.request("GET", "/v1/models")
            data = json.loads(c.getresponse().read())
            c.close()
            return os.path.basename(data["data"][0]["id"])
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            return ""

    def context_size(self) -> int | None:
        try:
            c = self._conn()
            c.request("GET", "/props")
            data = json.loads(c.getresponse().read())
            c.close()
            return int(data["default_generation_settings"]["n_ctx"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def chat(self, messages: list[dict], tools: list[dict]) -> Reply:
        body = {"messages": messages, "tools": tools, "tool_choice": "auto", "stream": True,
                "stream_options": {"include_usage": True}, "cache_prompt": True,
                "temperature": self.temperature, "max_tokens": self.max_tokens}
        if self.model:
            body["model"] = self.model
        if not self.think:  # Qwen3.5 etc. reason for ~100 tokens before every tool call; templates without the switch ignore it
            body["chat_template_kwargs"] = {"enable_thinking": False}
        t0 = time.monotonic()
        try:
            c = self._conn()
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            resp = c.getresponse()
            if resp.status != 200:
                raise LLMError(f"server returned HTTP {resp.status}: {resp.read()[:300].decode('utf-8', 'replace')}")
            reply = self._read_stream(resp, t0, self.on_progress)
            names = {t["function"]["name"] for t in tools}
            if not reply.tool_calls:
                reply.content, found = extract_text_calls(reply.content, names)
                reply.tool_calls = [ToolCall(f"text_{i}", n, a) for i, (n, a) in enumerate(found)]
                reply.from_text = bool(found)
            return reply
        except OSError as e:
            raise LLMError(f"cannot reach llama-server at {self.host}:{self.port}: {e}")
        finally:
            try:
                c.close()
            except Exception:
                pass

    @staticmethod
    def _read_stream(resp, t0: float, on_progress=None) -> Reply:
        """on_progress(chunks_received, tool_name_so_far) is called for every streamed piece (a UI shows it)."""
        r = Reply()
        n = 0
        calls: dict[int, ToolCall] = {}
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except ValueError:
                continue
            if ev.get("error"):
                raise LLMError(f"server error: {str(ev['error'])[:300]}")
            if ev.get("usage"):
                r.prompt_tokens = ev["usage"].get("prompt_tokens", 0)
                r.completion_tokens = ev["usage"].get("completion_tokens", 0)
            if ev.get("timings"):
                r.timings = ev["timings"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if (d.get("content") or d.get("tool_calls")) and not r.ttft_s:
                    r.ttft_s = time.monotonic() - t0
                r.content += d.get("content") or ""
                for tc in d.get("tool_calls") or []:
                    cur = calls.setdefault(tc.get("index", 0), ToolCall("", "", ""))
                    cur.id = tc.get("id") or cur.id
                    fn = tc.get("function", {})
                    cur.name += fn.get("name") or ""
                    cur.arguments += fn.get("arguments") or ""
                if on_progress and (d.get("content") or d.get("tool_calls")):
                    n += 1
                    on_progress(n, next((c.name for c in calls.values() if c.name), ""))
                if ch.get("finish_reason"):
                    r.finish_reason = ch["finish_reason"]
        r.total_s = time.monotonic() - t0
        r.tool_calls = [calls[i] for i in sorted(calls)]
        for i, tc in enumerate(r.tool_calls):
            tc.id = tc.id or f"call_{i}"
        return r
