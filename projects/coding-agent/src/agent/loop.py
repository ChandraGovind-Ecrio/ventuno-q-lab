"""The agent loop: model call -> validate -> (confirm) -> run tool -> feed back, with hard limits."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable

from .llm import LLMError, LlamaClient, Reply
from .log import Transcript
from .sandbox import ToolError, Workspace
from . import tools as T
from .validate import validate_args

SYSTEM_PROMPT = """You are a coding agent working inside one workspace folder. Use the tools to look at and change files; \
do not guess file contents, read them first. Paths are relative to the workspace root.
Rules: use edit_file for small changes (old_string must match exactly once) and write_file for new files. \
Do the whole task, then reply with a short summary of what you changed. If a tool returns an ERROR, read it and fix your call."""


@dataclass
class PromptStats:
    tool_calls: int = 0
    retries: int = 0
    steps: int = 0
    wall_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_s: list = field(default_factory=list)
    stop_reason: str = "done"
    answer: str = ""


class Agent:
    def __init__(self, llm: LlamaClient, ws: Workspace, transcript: Transcript | None = None,
                 confirm: Callable[[str], bool] | None = None, out: Callable[[str], None] = print,
                 max_steps: int = 20, max_retries: int = 3, repeat_limit: int = 3, ctx_size: int = 8192,
                 max_tool_chars: int = 8000, on_status: Callable[..., None] | None = None,
                 on_tool: Callable[[str, str, str, bool], None] | None = None):
        # confirm(preview) -> True to apply; False, or a string of feedback for the model, to decline.
        # on_status(kind, name, args) and on_tool(name, raw_args, result, is_error) feed a UI (optional).
        self.llm, self.ws, self.log, self.confirm, self.out = llm, ws, transcript, confirm, out
        self.on_status, self.on_tool = on_status, on_tool
        self.max_steps, self.max_retries, self.repeat_limit = max_steps, max_retries, repeat_limit
        self.ctx_size, self.max_tool_chars = ctx_size, max_tool_chars
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.tool_specs = T.specs()
        self._tok_per_char = 1 / 3.0
        self._warned = False

    # ---- logging helpers ----
    def _ev(self, kind: str, **kw) -> None:
        if self.log:
            self.log.event(kind, **kw)

    # ---- context budget ----
    def _chars(self) -> int:
        return len(json.dumps(self.messages, ensure_ascii=False)) + len(json.dumps(self.tool_specs))

    def estimate_tokens(self) -> int:
        return int(self._chars() * self._tok_per_char)

    def _shrink_old_tool_output(self, keep_last: int = 6, limit: int = 300) -> int:
        n = 0
        for m in self.messages[1:-keep_last]:
            if m["role"] == "tool" and len(m["content"]) > limit:
                m["content"] = m["content"][:200] + f"\n[old tool output dropped to save context; was {len(m['content'])} chars]"
                n += 1
        return n

    def _drop_oldest_turn(self) -> bool:
        users = [i for i, m in enumerate(self.messages) if m["role"] == "user"]
        if len(users) < 2:
            return False
        del self.messages[1:users[1]]
        return True

    def manage_context(self) -> bool:
        """Keep the conversation under ~85% of the context window. Returns False if it cannot fit."""
        ctx = self.ctx_size
        if self.estimate_tokens() < 0.75 * ctx:
            self._warned = False
            return True
        if not self._warned:
            self.out(f"  ! context ~{self.estimate_tokens()}/{ctx} tokens: dropping old tool output")
            self._warned = True
        self._ev("context_warning", estimate=self.estimate_tokens(), ctx=ctx)
        self._shrink_old_tool_output()
        while self.estimate_tokens() > 0.85 * ctx:
            if not self._drop_oldest_turn():
                self._shrink_old_tool_output(keep_last=0, limit=200)
                break
            self.out("  ! context nearly full: dropped the oldest exchange")
            self._ev("context_drop_turn", estimate=self.estimate_tokens())
        return self.estimate_tokens() < 0.95 * ctx

    # ---- one tool call ----
    def _parse_args(self, raw: str):
        raw = (raw or "").strip() or "{}"
        val = json.loads(raw)
        if isinstance(val, str):  # double-encoded JSON
            val = json.loads(val)
        return val

    def _truncate(self, text: str) -> str:
        if len(text) <= self.max_tool_chars:
            return text
        return text[:self.max_tool_chars] + f"\n[output truncated: {len(text)} chars total, showing the first {self.max_tool_chars}]"

    def _run_tool(self, name: str, raw_args: str, seen: dict, stats: PromptStats) -> tuple[str, bool, bool]:
        """Returns (text for the model, was_error, stop_prompt)."""
        tool = T.TOOLS.get(name)
        if tool is None:
            return f"ERROR: unknown tool '{name}'. Available tools: {', '.join(T.TOOLS)}", True, False
        try:
            args = self._parse_args(raw_args)
        except ValueError as e:
            return (f"ERROR: arguments for {name} are not valid JSON ({e}). Send a JSON object like "
                    f"{json.dumps({k: '...' for k in tool.parameters['properties']})}"), True, False
        problems = validate_args(tool.parameters, args)
        if problems:
            return f"ERROR: bad arguments for {name}: " + "; ".join(problems), True, False
        key = name + json.dumps(args, sort_keys=True)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] >= self.repeat_limit:
            return f"ERROR: identical call to {name} made {seen[key]} times", True, True
        stats.tool_calls += 1
        try:
            if tool.mutating and self.confirm is not None:
                ok = self.confirm(T.preview(self.ws, name, args))
                if ok is not True:
                    if isinstance(ok, str) and ok.strip():
                        return f"ERROR: the user declined this action and said: {ok.strip()}", False, False
                    return "ERROR: the user declined this action. Do not retry it; ask what they want instead.", False, False
            if self.on_status:
                self.on_status("tool", name, args)
            return self._truncate(tool.fn(self.ws, **args)), False, False
        except ToolError as e:
            return f"ERROR: {e}", True, False
        except OSError as e:
            return f"ERROR: {type(e).__name__}: {e}", True, False

    # ---- one user prompt ----
    def run_prompt(self, text: str) -> PromptStats:
        stats = PromptStats()
        t0 = time.monotonic()
        mark = len(self.messages)
        self.messages.append({"role": "user", "content": text})
        self._ev("prompt", text=text)
        seen: dict[str, int] = {}
        bad_streak = 0
        try:
            for step in range(self.max_steps):
                if not self.manage_context():
                    stats.stop_reason = "context_full"
                    self.out("  ! context is full even after trimming; stopping. Start a fresh session or ask for a smaller task.")
                    break
                stats.steps += 1
                chars = self._chars()
                if self.on_status:
                    self.on_status("model", "", {})
                reply: Reply = self.llm.chat(self.messages, self.tool_specs)
                if reply.prompt_tokens and chars:
                    self._tok_per_char = reply.prompt_tokens / chars
                stats.prompt_tokens += reply.prompt_tokens
                stats.completion_tokens += reply.completion_tokens
                stats.ttft_s.append(round(reply.ttft_s, 3))
                self._ev("llm", content=reply.content, tool_calls=[(c.name, c.arguments) for c in reply.tool_calls],
                         prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens,
                         ttft_s=round(reply.ttft_s, 3), total_s=round(reply.total_s, 3),
                         finish=reply.finish_reason, timings=reply.timings, from_text=reply.from_text)
                if not reply.tool_calls and not reply.content.strip():
                    # empty reply (seen from the GenieX server on a repeated identical prompt): count it, nudge, retry
                    stats.retries += 1
                    bad_streak += 1
                    self.out("  ! empty reply from the model; retrying")
                    if bad_streak > self.max_retries:
                        stats.stop_reason = "too_many_bad_calls"
                        break
                    self.messages.append({"role": "user", "content": "Your last reply was empty. Continue the task: call a tool or give the final answer."})
                    continue
                if not reply.tool_calls:
                    stats.answer = reply.content
                    self.messages.append({"role": "assistant", "content": reply.content})
                    break
                self.messages.append({
                    "role": "assistant", "content": reply.content or "",
                    "tool_calls": [{"id": c.id, "type": "function",
                                    "function": {"name": c.name, "arguments": self._safe_args(c.arguments)}}
                                   for c in reply.tool_calls]})
                stop = False
                for idx, c in enumerate(reply.tool_calls):
                    result, is_err, stop_now = self._run_tool(c.name, c.arguments, seen, stats)
                    if is_err and reply.finish_reason == "length":
                        result += " (your output was cut off by the token limit; send smaller pieces)"
                    if is_err:
                        stats.retries += 1
                        bad_streak += 1
                    else:
                        bad_streak = 0
                    self.messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
                    first = result.splitlines()[0] if result else ""
                    if self.on_tool:
                        self.on_tool(c.name, c.arguments, result, is_err)
                    else:
                        self.out(f"  [{c.name}] {self._short(c.arguments)} -> {first[:100]}")
                    self._ev("tool_call", name=c.name, arguments=c.arguments, error=is_err, result=result)
                    if stop_now:
                        stats.stop_reason, stop = "repeated_call", True
                        self.out("  ! the model repeated the same call; stopping this prompt")
                        break
                    if bad_streak > self.max_retries:
                        stats.stop_reason, stop = "too_many_bad_calls", True
                        self.out(f"  ! {bad_streak} bad tool calls in a row; stopping this prompt")
                        break
                if stop:  # keep the history valid: every tool call needs an answer
                    for c in reply.tool_calls[idx + 1:]:
                        self.messages.append({"role": "tool", "tool_call_id": c.id, "content": "ERROR: not executed (prompt stopped)"})
                if stop:
                    break
            else:
                stats.stop_reason = "step_limit"
                self.out(f"  ! step limit ({self.max_steps}) reached; stopping this prompt")
        except KeyboardInterrupt:
            stats.stop_reason = "interrupted"
            del self.messages[mark:]
            self.out("  ! interrupted; this prompt's work is not kept in the conversation (files already written stay)")
        except LLMError as e:
            stats.stop_reason = "llm_error"
            del self.messages[mark:]
            self.out(f"  ! model server problem: {e}")
        stats.wall_s = round(time.monotonic() - t0, 2)
        self._ev("prompt_end", **{k: v for k, v in stats.__dict__.items() if k != "answer"})
        return stats

    @staticmethod
    def _safe_args(raw: str) -> str:
        try:
            json.loads(raw or "{}")
            return raw or "{}"
        except ValueError:
            return "{}"  # keep the history valid for the server's chat template

    @staticmethod
    def _short(raw: str) -> str:
        raw = " ".join((raw or "").split())
        return raw if len(raw) <= 80 else raw[:77] + "..."
