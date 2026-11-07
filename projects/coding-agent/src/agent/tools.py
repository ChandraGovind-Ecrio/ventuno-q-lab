"""The six file tools. Each tool returns a string for the model or raises ToolError."""
from __future__ import annotations

import difflib
import os
import re
from dataclasses import dataclass
from typing import Callable

from .sandbox import TRASH_DIR, ToolError, Workspace

MAX_READ_CHARS = 20000
MAX_LIST = 200
MAX_MATCHES = 50
SKIP_DIRS = {TRASH_DIR, ".git", "node_modules", "__pycache__", ".venv"}


def _is_text(data: bytes) -> bool:
    return b"\0" not in data[:8192]


def _read_text(real) -> str:
    data = real.read_bytes()
    if not _is_text(data):
        raise ToolError("file looks binary; refusing to read it as text")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise ToolError("file is not valid UTF-8 text")


def _atomic_write(real, text: str) -> None:
    real.parent.mkdir(parents=True, exist_ok=True)
    tmp = real.with_name(real.name + ".agent-tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, real)


def _diff(old: str, new: str, name: str, limit: int = 40) -> str:
    lines = list(difflib.unified_diff(old.splitlines(), new.splitlines(), f"a/{name}", f"b/{name}", lineterm="", n=2))
    if len(lines) > limit:
        lines = lines[:limit] + [f"... ({len(lines) - limit} more diff lines)"]
    return "\n".join(lines) or "(no change)"


# ---- tools ---------------------------------------------------------------------------------

def list_dir(ws: Workspace, path: str = ".") -> str:
    real = ws.resolve(path)
    if not real.is_dir():
        raise ToolError(f"'{path}' is not a directory")
    entries = sorted(real.iterdir(), key=lambda e: (not e.is_dir(), e.name))
    out = []
    for e in entries:
        if e.name == TRASH_DIR and real == ws.root:
            continue
        if e.is_dir():
            out.append(f"{e.name}/")
        else:
            try:
                out.append(f"{e.name}  ({e.stat().st_size} bytes)")
            except OSError:
                out.append(f"{e.name}  (unreadable)")
    if not out:
        return "(empty directory)"
    if len(out) > MAX_LIST:
        out = out[:MAX_LIST] + [f"... truncated, {len(entries) - MAX_LIST} more entries"]
    return "\n".join(out)


def read_file(ws: Workspace, path: str, start_line: int = 1, end_line: int = 0) -> str:
    real = ws.resolve(path)
    if not real.is_file():
        raise ToolError(f"'{path}' is not a file (use list_dir to see what exists)")
    lines = _read_text(real).splitlines(keepends=True)
    total = len(lines)
    if start_line < 1:
        raise ToolError("start_line must be >= 1")
    end = total if end_line in (0, None) else min(end_line, total)
    if start_line > max(total, 1) or (end < start_line and total):
        raise ToolError(f"line range {start_line}-{end_line} is outside the file ({total} lines)")
    text = "".join(lines[start_line - 1:end])
    note = ""
    if len(text) > MAX_READ_CHARS:
        text = text[:MAX_READ_CHARS]
        shown = text.count("\n")
        note = (f"\n[truncated: showed {len(text)} chars (~{shown} lines) of lines {start_line}-{end}; "
                f"call read_file again with start_line={start_line + shown} to continue]")
    return f"[{path}: lines {start_line}-{end} of {total}]\n{text}{note}"


def write_file(ws: Workspace, path: str, content: str) -> str:
    real = ws.resolve(path)
    ws.guard_writable(real)
    if real.is_dir():
        raise ToolError(f"'{path}' is a directory")
    existed = real.exists()
    moved = ""
    if existed:
        moved = f"; old version saved to {ws.rel(ws.trash(real))}"
    _atomic_write(real, content)
    return f"{'overwrote' if existed else 'created'} {ws.rel(real)} ({len(content)} chars){moved}"


def _plan_edit(ws: Workspace, path: str, old_string: str, new_string: str):
    real = ws.resolve(path)
    ws.guard_writable(real)
    if not real.is_file():
        raise ToolError(f"'{path}' is not a file")
    if not old_string:
        raise ToolError("old_string must not be empty (use write_file to create or replace a whole file)")
    if old_string == new_string:
        raise ToolError("old_string and new_string are identical; nothing to change")
    text = _read_text(real)
    n = text.count(old_string)
    if n == 0:
        raise ToolError("old_string not found in the file; it must match exactly, including whitespace. "
                        "Use read_file to copy the exact text")
    if n > 1:
        raise ToolError(f"old_string matches {n} places; include more surrounding lines so it matches exactly once")
    return real, text, text.replace(old_string, new_string, 1)


def edit_file(ws: Workspace, path: str, old_string: str, new_string: str) -> str:
    real, _text, new_text = _plan_edit(ws, path, old_string, new_string)
    ws.backup(real)  # keep the previous version recoverable
    _atomic_write(real, new_text)
    return f"edited {ws.rel(real)} (1 replacement)"


def delete_file(ws: Workspace, path: str) -> str:
    real = ws.resolve(path, follow_final=False)
    ws.guard_writable(real)
    if real.is_dir() and not real.is_symlink():
        raise ToolError(f"'{path}' is a directory; delete_file only deletes files")
    if not real.exists() and not real.is_symlink():
        raise ToolError(f"'{path}' does not exist")
    dest = ws.trash(real)
    return f"deleted {ws.rel(real)} (moved to {ws.rel(dest)})"


def search_text(ws: Workspace, pattern: str, path: str = ".", regex: bool = False) -> str:
    if not pattern:
        raise ToolError("pattern must not be empty")
    try:
        rx = re.compile(pattern if regex else re.escape(pattern))
    except re.error as e:
        raise ToolError(f"invalid regex: {e}")
    base = ws.resolve(path)
    if base.is_file():
        files = [base]
    elif base.is_dir():
        files = []
        for dp, dns, fns in os.walk(base):
            dns[:] = sorted(d for d in dns if d not in SKIP_DIRS)
            files += [ws.root / os.path.relpath(os.path.join(dp, f), ws.root) for f in sorted(fns)]
    else:
        raise ToolError(f"'{path}' does not exist")
    hits, more = [], 0
    for f in files:
        try:
            real = ws.resolve(str(f))  # symlinks pointing outside are skipped
            text = _read_text(real)
        except (ToolError, OSError):
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if rx.search(line):
                if len(hits) < MAX_MATCHES:
                    hits.append(f"{ws.rel(real)}:{i}: {line.strip()[:200]}")
                else:
                    more += 1
    if not hits:
        return "no matches"
    if more:
        hits.append(f"... {more} more matches not shown; narrow the pattern or path")
    return "\n".join(hits)


# ---- registry ------------------------------------------------------------------------------

@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable
    mutating: bool = False

    def spec(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


def _obj(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


S = {"type": "string"}
TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("list_dir", "List files and folders in a directory of the workspace.",
         _obj({"path": {**S, "description": "directory, relative to workspace root (default '.')"}}, []), list_dir),
    Tool("read_file", "Read a text file (optionally a line range).",
         _obj({"path": S, "start_line": {"type": "integer"}, "end_line": {"type": "integer", "description": "0 = to the end"}},
              ["path"]), read_file),
    Tool("write_file", "Create a file, or fully replace an existing one (old version is kept in .agent-trash).",
         _obj({"path": S, "content": S}, ["path", "content"]), write_file, True),
    Tool("edit_file", "Replace one exact piece of text in a file. old_string must match exactly once.",
         _obj({"path": S, "old_string": S, "new_string": S}, ["path", "old_string", "new_string"]), edit_file, True),
    Tool("delete_file", "Delete a file (it is moved to .agent-trash, not destroyed).",
         _obj({"path": S}, ["path"]), delete_file, True),
    Tool("search_text", "Search files for text (or a regex) and list file:line matches.",
         _obj({"pattern": S, "path": {**S, "description": "file or folder (default '.')"},
               "regex": {"type": "boolean"}}, ["pattern"]), search_text),
]}


def specs() -> list[dict]:
    return [t.spec() for t in TOOLS.values()]


def preview(ws: Workspace, name: str, args: dict) -> str:
    """Short diff/summary shown before a mutating tool runs (does not change anything)."""
    path = args["path"]
    real = ws.resolve(path, follow_final=(name != "delete_file"))
    if name == "write_file":
        old = ""
        if real.is_file():
            try:
                old = _read_text(real)
            except ToolError:
                old = "(binary/unreadable)"
        head = f"write {ws.rel(real)} ({'overwrite' if real.exists() else 'new file'}, {len(args['content'])} chars)"
        return head + "\n" + _diff(old, args["content"], ws.rel(real))
    if name == "edit_file":
        real, old, new = _plan_edit(ws, path, args["old_string"], args["new_string"])
        return f"edit {ws.rel(real)}\n" + _diff(old, new, ws.rel(real))
    if name == "delete_file":
        return f"delete {ws.rel(real)} (goes to {TRASH_DIR}/)"
    return f"{name} {args}"
