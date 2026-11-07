"""Fallback: recover tool calls that a model wrote as plain text instead of structured tool_calls.

Seen on this board: Qwen2.5-Coder 7B writes  <function name="x" arguments='{...}'/>  in a code block, the 14B writes
<tools>{"name": ..., "arguments": {...}}</tools>. Only objects naming a KNOWN tool are accepted, so ordinary code or
JSON in an answer is not mistaken for a call.
"""
from __future__ import annotations

import json
import re

_DEC = json.JSONDecoder()
_FUNC_RE = re.compile(r"""<function\s+name\s*=\s*["']([\w.-]+)["']\s+arguments\s*=\s*(['"])(.*?)\2\s*/?>""", re.S)
_WRAP_RE = re.compile(r"</?(?:tool_call|tools|tool|function_call)>|```[a-z]*", re.I)


def extract_text_calls(content: str, tool_names: set[str]) -> tuple[str, list[tuple[str, str]]]:
    """Return (content with the calls removed, [(name, arguments_json), ...])."""
    if not content:
        return content, []
    calls: list[tuple[str, str]] = []
    spans: list[tuple[int, int]] = []
    for m in _FUNC_RE.finditer(content):
        if m.group(1) in tool_names:
            calls.append((m.group(1), m.group(3)))
            spans.append(m.span())
    i = 0
    while True:
        i = content.find("{", i)
        if i < 0:
            break
        if any(a <= i < b for a, b in spans):
            i += 1
            continue
        try:
            obj, end = _DEC.raw_decode(content, i)
        except ValueError:
            i += 1
            continue
        if isinstance(obj, dict) and obj.get("name") in tool_names:
            args = obj.get("arguments", obj.get("parameters", {}))
            calls.append((obj["name"], args if isinstance(args, str) else json.dumps(args)))
            spans.append((i, end))
        i = end if isinstance(obj, dict) and obj.get("name") in tool_names else i + 1
    if not calls:
        return content, []
    rest, last = [], 0
    for a, b in sorted(spans):
        rest.append(content[last:a])
        last = b
    rest.append(content[last:])
    cleaned = _WRAP_RE.sub("", "".join(rest)).strip()
    return cleaned, calls
