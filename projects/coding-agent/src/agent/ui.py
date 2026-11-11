"""Interactive terminal UI in the style of the Claude Code CLI (standard library only, Python 3.9+).

  * input box with a status line under it; Shift+Tab cycles the permission mode:
      ask   -> show each change (diff) and ask before applying it
      auto  -> apply changes without asking
      plan  -> read-only: the agent may look at files but not change them, and answers with a plan
  * pasted multi-line text becomes one "[Pasted text #1 +N lines]" chip (bracketed paste)
  * a spinner with elapsed time and streamed-token count while the model works; Ctrl+C interrupts
  * tool calls shown as  ⏺ Write(index.html) / ⎿ result,  diffs coloured,  a 3-choice approval menu
  * slash commands: /help /mode /auto /ask /plan /clear /status /exit

Used only when stdin and stdout are a terminal; otherwise __main__ falls back to the plain line REPL.
"""
from __future__ import annotations

import os
import re
import select
import shutil
import sys
import threading
import time

try:
    import termios
except ImportError:  # pragma: no cover (Windows)
    termios = None

MODES = ("ask", "auto", "plan")
PLAN_PREFIX = ("[Plan mode is on: this session is read-only. Look at files with list_dir/read_file/search_text if "
               "useful, do NOT create, edit or delete anything, and reply with a short step-by-step plan.]\n\n")
PLAN_DECLINE = "plan mode is on (read-only). Do not change files; reply with your plan instead."
VERB = {"list_dir": "List", "read_file": "Read", "write_file": "Write", "edit_file": "Update",
        "delete_file": "Delete", "search_text": "Search"}
COMMANDS = {
    "/help": "keys and commands",
    "/mode": "show or set the mode: /mode ask|auto|plan  (or press Shift+Tab)",
    "/ask": "ask before every change",
    "/auto": "apply changes without asking",
    "/plan": "read-only: plan, don't change files",
    "/clear": "forget the conversation (files stay as they are)",
    "/status": "model, context use, workspace, mode",
    "/exit": "quit (also Ctrl+D, or Ctrl+C twice)",
}
LINEBREAK = " ⏎ "
SPIN = "·✢✳✶✻✽✻✶✳✢"

_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"


def sty(s: str, *codes: str) -> str:
    return f"\x1b[{';'.join(codes)}m{s}\x1b[0m" if _COLOR and codes else s


def dim(s): return sty(s, "2")
def bold(s): return sty(s, "1")


ACCENT = "38;5;209"   # orange, for the spinner and the banner
MODE_STYLE = {"ask": ("⏵ ask before changes", "36"),
              "auto": ("⏵⏵ auto-accept changes", "35"),
              "plan": ("⏸ plan mode (read-only)", "32")}


def fmt_secs(s: float) -> str:
    s = int(s)
    return f"{s // 60}m {s % 60:02d}s" if s >= 60 else f"{s}s"


def tilde(path: str) -> str:
    home = os.path.expanduser("~")
    return "~" + path[len(home):] if path == home or path.startswith(home + os.sep) else path


def fmt_k(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


def target_of(name: str, raw_args) -> str:
    """The interesting argument of a tool call, for display: the path or the search pattern."""
    import json
    args = raw_args
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args or "{}")
        except ValueError:
            return ""
    if not isinstance(args, dict):
        return ""
    if name == "search_text":
        return repr(args.get("pattern", "")) + (f" in {args['path']}" if args.get("path") else "")
    return str(args.get("path", ""))


def markdownish(text: str) -> str:
    """Light rendering of the model's markdown: headings and **bold** in bold, `code` in cyan."""
    out = []
    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            out.append(dim(line))
            continue
        if in_code:
            out.append(sty(line, "36"))
            continue
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            out.append(bold(m.group(2)))
            continue
        line = re.sub(r"\*\*(.+?)\*\*", lambda m: bold(m.group(1)), line)
        line = re.sub(r"`([^`]+)`", lambda m: sty(m.group(1), "36"), line)
        out.append(line)
    return "\n".join(out)


def color_diff(preview: str) -> list[str]:
    lines = []
    for ln in preview.splitlines():
        if ln.startswith("+++") or ln.startswith("---"):
            lines.append(dim(ln))
        elif ln.startswith("+"):
            lines.append(sty(ln, "32"))
        elif ln.startswith("-"):
            lines.append(sty(ln, "31"))
        elif ln.startswith("@@"):
            lines.append(sty(ln, "36"))
        else:
            lines.append(ln)
    return lines


# ---------------------------------------------------------------- terminal + keys
class Terminal:
    """Raw-ish terminal modes. Output processing stays on, so '\\n' still moves to the next line start."""

    def __init__(self, fd: int):
        self.fd = fd
        self.saved = termios.tcgetattr(fd)

    def mode(self, editing: bool) -> None:
        a = termios.tcgetattr(self.fd)
        a[3] &= ~(termios.ECHO | termios.ICANON | termios.IEXTEN)
        if editing:            # keys like Ctrl+C arrive as bytes, the editor handles them
            a[3] &= ~termios.ISIG
            a[0] &= ~(termios.IXON | termios.ICRNL)
        else:                  # while the agent works: no echo, but Ctrl+C still raises KeyboardInterrupt
            a[3] |= termios.ISIG
        a[6][termios.VMIN], a[6][termios.VTIME] = 1, 0
        termios.tcsetattr(self.fd, termios.TCSANOW, a)

    def restore(self) -> None:
        termios.tcsetattr(self.fd, termios.TCSANOW, self.saved)


CSI_KEYS = {"A": "up", "B": "down", "C": "right", "D": "left", "H": "home", "F": "end", "Z": "shift_tab",
            "1~": "home", "7~": "home", "4~": "end", "8~": "end", "3~": "delete", "200~": "paste_start"}
CTRL_KEYS = {"\r": "enter", "\n": "enter", "\x7f": "backspace", "\x08": "backspace", "\x03": "ctrl_c",
             "\x04": "ctrl_d", "\x01": "home", "\x05": "end", "\x15": "ctrl_u", "\x0b": "ctrl_k",
             "\x17": "ctrl_w", "\t": "tab", "\x0c": "ctrl_l"}


class Keys:
    """Turns raw terminal bytes into ('char', s) | ('key', name) | ('paste', text)."""

    def __init__(self, fd: int, read=os.read, wait=None):
        self.fd, self._read = fd, read
        self._wait = wait or (lambda t: bool(select.select([fd], [], [], t)[0]))
        self.buf = b""

    def _fill(self, timeout) -> bool:
        if not self._wait(timeout):
            return False
        data = self._read(self.fd, 65536)
        if not data:
            raise EOFError
        self.buf += data
        return True

    def pending(self, timeout: float = 0.0) -> bool:
        return bool(self.buf) or self._fill(timeout)

    def get(self):
        while not self.buf:
            self._fill(None)
        b0 = self.buf[:1]
        if b0 == b"\x1b":
            if len(self.buf) == 1 and not self._fill(0.05):
                self.buf = b""
                return ("key", "esc")
            if self.buf[1:2] in (b"[", b"O"):
                i = 2
                while True:
                    while i >= len(self.buf):
                        if not self._fill(0.1):
                            self.buf = b""
                            return ("key", "esc")
                    if 0x40 <= self.buf[i] <= 0x7E:
                        break
                    i += 1
                seq = self.buf[2:i + 1].decode("ascii", "replace")
                self.buf = self.buf[i + 1:]
                name = CSI_KEYS.get(seq) or CSI_KEYS.get(seq[-1:] if seq[-1:] in "ABCDHFZ" else "", "unknown")
                if name == "paste_start":
                    return ("paste", self._read_paste())
                return ("key", name)
            self.buf = self.buf[2:]          # Alt+key: ignore the modifier
            return ("key", "alt")
        ch = b0.decode("latin-1")
        if ch in CTRL_KEYS:
            self.buf = self.buf[1:]
            return ("key", CTRL_KEYS[ch])
        if b0 < b" ":
            self.buf = self.buf[1:]
            return ("key", "unknown")
        lead = self.buf[0]
        need = 1 if lead < 0x80 else 2 if lead >> 5 == 6 else 3 if lead >> 4 == 14 else 4
        while len(self.buf) < need:
            if not self._fill(0.1):
                break
        s, self.buf = self.buf[:need].decode("utf-8", "replace"), self.buf[need:]
        return ("char", s)

    def _read_paste(self) -> str:
        end = self.buf.find(b"\x1b[201~")
        while end < 0:
            self._fill(None)
            end = self.buf.find(b"\x1b[201~")
        text, self.buf = self.buf[:end], self.buf[end + 6:]
        return text.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")


# ---------------------------------------------------------------- line editor
class LineEditor:
    """One-line input with history, a status line under it, and multi-line pastes kept as chips."""

    def __init__(self, keys: Keys, write, width, status, on_shift_tab):
        self.keys, self.write, self.width = keys, write, width
        self.status, self.on_shift_tab = status, on_shift_tab
        self.history: list[str] = []
        self.pastes: dict = {}   # chip text -> pasted content (None = a typed line break)
        self.n_paste = 0
        self.hint = ""

    # -- text helpers
    def _insert(self, s: str) -> None:
        self.text = self.text[:self.cur] + s + self.text[self.cur:]
        self.cur += len(s)

    def _add_paste(self, content: str, chip_always: bool = False) -> None:
        content = content.strip("\n")
        if not content:
            return
        if "\n" not in content and not chip_always:
            self._insert(content)
            return
        self.n_paste += 1
        chip = f"[Pasted text #{self.n_paste} +{content.count(chr(10)) + 1} lines]"
        self.pastes[chip] = content
        self._insert(chip)

    def expand(self, text: str) -> str:
        for chip, content in self.pastes.items():
            text = text.replace(chip, "\n" if content is None else "\n" + content + "\n")
        return re.sub(r"\n{3,}", "\n\n", text).strip()

    def _backspace(self) -> None:
        if self.cur == 0:
            return
        before = self.text[:self.cur]
        for chip in self.pastes:
            if before.endswith(chip):
                self.text = before[:-len(chip)] + self.text[self.cur:]
                self.cur -= len(chip)
                return
        self.text = before[:-1] + self.text[self.cur:]
        self.cur -= 1

    # -- drawing
    def _status_line(self) -> str:
        if self.hint:
            return "  " + sty(self.hint, "33")
        if self.text.startswith("/") and " " not in self.text:
            hits = [c for c in COMMANDS if c.startswith(self.text)]
            if hits:
                return "  " + "   ".join(f"{sty(c, '36')} {dim(COMMANDS[c][:40])}" if len(hits) <= 2 else sty(c, "36")
                                         for c in hits)
        return self.status()

    def _draw_line(self) -> None:
        avail = max(10, self.width() - 4)
        t, c = self.text, self.cur
        start = 0
        if len(t) > avail:
            start = max(0, min(c - avail // 2, len(t) - avail))
        vis = t[start:start + avail]
        self.write("\r\x1b[2K" + bold("> ") + vis + f"\r\x1b[{2 + c - start}C")

    def _draw_status(self) -> None:
        line = self._status_line()
        self.write("\x1b7\x1b[2B\r\x1b[2K" + line + "\x1b8")

    def _redraw(self) -> None:
        self._draw_line()
        self._draw_status()

    def _open(self) -> None:
        w = self.width()
        rule = dim("─" * w)
        self.write("\n" + rule + "\n\n" + rule + "\n" + self._status_line() + "\r\x1b[2A")
        self._redraw()

    def _close(self) -> None:
        self.write("\r\x1b[1A\x1b[J")          # erase the box (rule, input, rule, status)

    # -- main
    def read(self) -> str:
        """Returns the submitted text (paste chips expanded). Raises EOFError on Ctrl+D / double Ctrl+C."""
        self.text, self.cur, self.pastes, self.n_paste = "", 0, {}, 0
        hist_i = len(self.history)
        last_ctrl_c = 0.0
        self._open()
        try:
            while True:
                kind, val = self.keys.get()
                if self.hint and not (kind == "key" and val == "ctrl_c"):
                    self.hint = ""
                if kind == "paste":
                    self._add_paste(val)
                elif kind == "char":
                    self._insert(val)
                elif val == "enter":
                    if self.text[:self.cur].rstrip().endswith("\\"):   # backslash + Enter: new line
                        before = self.text[:self.cur].rstrip()[:-1]
                        self.text, self.cur = before + self.text[self.cur:], len(before)
                        self.pastes[LINEBREAK] = None
                        self._insert(LINEBREAK)
                    elif self.keys.pending(0.03):    # terminal without bracketed paste: more lines are coming
                        rest = ["\n"]
                        while self.keys.pending(0.05):
                            k, v = self.keys.get()
                            rest.append("\n" if v == "enter" else v if k in ("char", "paste") else "")
                        self._add_paste("".join(rest), chip_always=True)
                    elif self.text.strip():
                        break
                elif val == "backspace":
                    self._backspace()
                elif val == "delete":
                    self.text = self.text[:self.cur] + self.text[self.cur + 1:]
                elif val == "left":
                    self.cur = max(0, self.cur - 1)
                elif val == "right":
                    self.cur = min(len(self.text), self.cur + 1)
                elif val == "home":
                    self.cur = 0
                elif val == "end":
                    self.cur = len(self.text)
                elif val == "ctrl_u":
                    self.text, self.cur = self.text[self.cur:], 0
                elif val == "ctrl_k":
                    self.text = self.text[:self.cur]
                elif val == "ctrl_w":
                    j = self.text[:self.cur].rstrip().rfind(" ") + 1
                    self.text, self.cur = self.text[:j] + self.text[self.cur:], j
                elif val in ("up", "down") and self.history:
                    hist_i = max(0, hist_i - 1) if val == "up" else min(len(self.history), hist_i + 1)
                    self.text = self.history[hist_i] if hist_i < len(self.history) else ""
                    self.cur = len(self.text)
                elif val == "tab" and self.text.startswith("/"):
                    hits = [c for c in COMMANDS if c.startswith(self.text)]
                    if len(hits) == 1:
                        self.text = hits[0] + " "
                        self.cur = len(self.text)
                elif val == "shift_tab":
                    self.on_shift_tab()
                elif val == "esc":
                    self.text, self.cur = "", 0
                elif val == "ctrl_c":
                    if self.text:
                        self.text, self.cur = "", 0
                    elif time.monotonic() - last_ctrl_c < 2.0:
                        raise EOFError
                    else:
                        last_ctrl_c = time.monotonic()
                        self.hint = "Press Ctrl+C again to exit"
                elif val == "ctrl_d" and not self.text:
                    raise EOFError
                elif val == "ctrl_l":
                    self.write("\x1b[2J\x1b[H")
                    self._open()
                    continue
                self._redraw()
        finally:
            self._close()
        raw = self.text.strip()
        if raw and (not self.history or self.history[-1] != raw):
            self.history.append(raw)
        return self.expand(raw)


# ---------------------------------------------------------------- spinner
class Spinner:
    def __init__(self, write, width):
        self.write, self.width = write, width
        self.lock = threading.RLock()
        self.running = self.paused = self.visible = False
        self.label, self.tokens, self.t0 = "", 0, 0.0
        self.th = None

    def start(self, label: str) -> None:
        self.label, self.tokens, self.t0 = label, 0, time.monotonic()
        self.running, self.paused = True, False
        self.write("\x1b[?25l")
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self) -> None:
        i = 0
        while self.running:
            with self.lock:
                if self.running and not self.paused:
                    self._draw(i)
            i += 1
            time.sleep(0.12)

    def _draw(self, i: int) -> None:
        parts = [fmt_secs(time.monotonic() - self.t0)]
        if self.tokens:
            parts.append(f"↓ {fmt_k(self.tokens)} tokens")
        parts.append("ctrl+c to interrupt")
        tail = " (" + " · ".join(parts) + ")"
        room = max(10, self.width() - len(tail) - 4)
        label = self.label if len(self.label) <= room else self.label[:room - 1] + "…"
        self.write("\r\x1b[2K" + sty(SPIN[i % len(SPIN)], ACCENT) + " " + sty(label + "…", ACCENT) + dim(tail))
        self.visible = True

    def _clear(self) -> None:
        if self.visible:
            self.write("\r\x1b[2K")
            self.visible = False

    def print(self, s: str) -> None:
        with self.lock:
            self._clear()
            self.write(s + "\n")

    def pause(self) -> None:
        with self.lock:
            self.paused = True
            self._clear()
        self.write("\x1b[?25h")

    def resume(self) -> None:
        self.write("\x1b[?25l")
        with self.lock:
            self.paused = False

    def stop(self) -> None:
        self.running = False
        if self.th:
            self.th.join(timeout=1)
        with self.lock:
            self._clear()
        self.write("\x1b[?25h")


# ---------------------------------------------------------------- the app
class App:
    def __init__(self, agent, llm, ws_root: str, ctx: int, log_path: str, mode: str = "ask"):
        self.agent, self.llm, self.ws_root, self.ctx, self.log_path = agent, llm, ws_root, ctx, log_path
        self.mode = mode
        self.fd = sys.stdin.fileno()
        self.term = Terminal(self.fd)
        self.keys = Keys(self.fd)
        self.spinner = Spinner(self.write, self.width)
        self.editor = LineEditor(self.keys, self.write, self.width, self.status_line, self.cycle_mode)
        self.model = llm.model_name() or "model"
        agent.confirm = self.confirm
        agent.out = lambda s: self.spinner.print(sty(s, "33") if s.lstrip().startswith("!") else s)
        agent.on_status = self.on_status
        agent.on_tool = self.on_tool
        llm.on_progress = self.on_progress

    # -- output helpers
    def write(self, s: str) -> None:
        sys.stdout.write(s)
        sys.stdout.flush()

    @staticmethod
    def width() -> int:
        return shutil.get_terminal_size((80, 24)).columns

    def status_line(self) -> str:
        label, color = MODE_STYLE[self.mode]
        left = sty(label, color) + dim(" (shift+tab to cycle)")
        used = min(99, int(100 * self.agent.estimate_tokens() / max(1, self.ctx)))
        right = dim(f"context {used}% · /help")
        pad = self.width() - len(label) - len(" (shift+tab to cycle)") - len(f"context {used}% · /help") - 4
        return "  " + left + " " * max(2, pad) + right

    def cycle_mode(self) -> None:
        self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]

    def banner(self) -> None:
        w = min(self.width(), 78)
        rows = [sty("✻ ", ACCENT) + bold("Board coding agent") + dim("  (local model, files stay here)"),
                "",
                dim("  model     ") + self.model + dim(f"  ·  context {self.ctx} tokens"),
                dim("  folder    ") + tilde(self.ws_root),
                dim("  log       ") + tilde(self.log_path)]
        plain = [re.sub(r"\x1b\[[0-9;]*m", "", r) for r in rows]
        inner = max(len(p) for p in plain) + 2
        inner = min(max(inner, 40), w - 2)
        out = [sty("╭" + "─" * inner + "╮", ACCENT)]
        for r, p in zip(rows, plain):
            if len(p) > inner - 2:      # keep the label and the END of a long path
                r = p[:12] + "…" + p[len(p) - (inner - 2 - 13):]
                p = r
            out.append(sty("│", ACCENT) + " " + r + " " * (inner - 1 - len(p)) + sty("│", ACCENT))
        out.append(sty("╰" + "─" * inner + "╯", ACCENT))
        self.write("\n".join(out) + "\n")
        self.write(dim("  Type a request.  Shift+Tab: switch ask / auto / plan.  /help for more.") + "\n")

    # -- agent callbacks
    def on_status(self, kind: str, name: str, args) -> None:
        if kind == "model":
            self.spinner.label, self.spinner.tokens = "Thinking", 0
        else:
            self.spinner.label = f"{VERB.get(name, name)} {target_of(name, args)}".strip()

    def on_progress(self, n: int, tool_name: str) -> None:
        self.spinner.tokens = n
        if tool_name:
            self.spinner.label = f"Preparing {VERB.get(tool_name, tool_name)}"
        elif self.spinner.label == "Thinking" and n > 1:
            self.spinner.label = "Writing"

    def on_tool(self, name: str, raw_args: str, result: str, is_err: bool) -> None:
        head = sty("⏺ ", "31" if is_err else "32") + bold(VERB.get(name, name)) + f"({target_of(name, raw_args)})"
        lines = (result or "").splitlines() or [""]
        if name == "read_file" and not is_err:
            first = lines[0].strip("[]")
            body = [first]
        elif name in ("list_dir", "search_text") and not is_err:
            body = [f"{len(lines)} line{'s' if len(lines) != 1 else ''}"]
        else:
            body = lines[:2]
        text = head + "\n" + "\n".join(dim("  ⎿  " if i == 0 else "     ") + (sty(b, "31") if is_err else dim(b[:200]))
                                       for i, b in enumerate(body))
        self.spinner.print(text)

    def confirm(self, preview: str):
        if self.mode == "auto":
            return True
        if self.mode == "plan":
            return PLAN_DECLINE
        self.spinner.pause()
        try:
            return self._approval_menu(preview)
        finally:
            self.term.mode(editing=False)
            self.spinner.resume()

    def _approval_menu(self, preview: str):
        lines = preview.splitlines() or [""]
        head, diff = lines[0], color_diff("\n".join(lines[1:]))
        if len(diff) > 40:
            diff = diff[:40] + [dim(f"… {len(diff) - 40} more lines")]
        box = [sty("╭─ ", "33") + bold(head)] + [sty("│ ", "33") + d for d in diff] + [sty("╰─", "33")]
        self.write("\n".join(box) + "\n")
        opts = ["Yes", "Yes, and don't ask again (switch to auto mode)", "No, and tell the agent what to do instead"]
        sel = 0
        self.term.mode(editing=True)

        def draw(first: bool) -> None:
            if not first:
                self.write(f"\x1b[{len(opts) + 1}A")
            self.write("\r\x1b[2K" + " Apply this change?\n")
            for i, o in enumerate(opts):
                mark = sty("❯ ", "36") if i == sel else "  "
                self.write("\r\x1b[2K" + mark + (sty(f"{i + 1}. {o}", "36") if i == sel else f"{i + 1}. {o}") + "\n")
        draw(True)
        while True:
            kind, val = self.keys.get()
            if kind == "char" and val in "123":
                sel = int(val) - 1
                break
            if kind == "char" and val.lower() in ("y", "n"):
                sel = 0 if val.lower() == "y" else 2
                break
            if val == "up":
                sel = (sel - 1) % len(opts)
            elif val == "down" or val == "tab":
                sel = (sel + 1) % len(opts)
            elif val == "enter":
                break
            elif val == "esc":
                sel = 2
                break
            elif val == "ctrl_c":
                raise KeyboardInterrupt
            draw(False)
        self.write(f"\x1b[{len(opts) + 1}A\x1b[J")
        if sel == 0:
            self.write(dim("  ✓ applied") + "\n")
            return True
        if sel == 1:
            self.mode = "auto"
            self.write(dim("  ✓ applied · auto mode on (Shift+Tab to change)") + "\n")
            return True
        self.write(" What should the agent do instead? " + dim("(Enter to just decline)") + "\n")
        self.term.mode(editing=False)
        a = termios.tcgetattr(self.fd)
        a[3] |= termios.ECHO | termios.ICANON
        termios.tcsetattr(self.fd, termios.TCSANOW, a)
        try:
            self.write(sty("  > ", "36"))
            fb = sys.stdin.readline().strip()
        finally:
            self.term.mode(editing=False)
        self.write(dim("  ✗ declined") + "\n")
        return fb or False

    # -- commands
    def command(self, text: str) -> bool:
        """Runs a slash command. Returns False when the session should end."""
        cmd, _, arg = text.strip().partition(" ")
        if cmd in ("/exit", "/quit"):
            return False
        if cmd in ("/auto", "/ask", "/plan"):
            self.mode = cmd[1:]
        elif cmd == "/mode":
            if arg.strip() in MODES:
                self.mode = arg.strip()
            self.write(f"  mode: {sty(MODE_STYLE[self.mode][0], MODE_STYLE[self.mode][1])}\n")
        elif cmd == "/clear":
            del self.agent.messages[1:]
            self.write(dim("  conversation cleared (files are unchanged)") + "\n")
        elif cmd == "/status":
            self.write(f"  model    {self.model}\n  context  ~{self.agent.estimate_tokens()} of {self.ctx} tokens\n"
                       f"  folder   {self.ws_root}\n  mode     {MODE_STYLE[self.mode][0]}\n  log      {self.log_path}\n")
        elif cmd == "/help":
            self.write("\n".join(f"  {sty(c, '36'):<20} {d}" for c, d in COMMANDS.items()) + "\n")
            self.write(dim("  keys: Shift+Tab mode · ↑/↓ history · Esc clear · \\ then Enter for a new line · "
                           "paste multi-line text freely · Ctrl+C interrupt/quit") + "\n")
        else:
            self.write(sty(f"  unknown command {cmd}; /help lists them", "33") + "\n")
        return True

    # -- one request
    def run_request(self, text: str) -> None:
        shown = text if len(text) < 600 else text[:600] + f" … (+{len(text) - 600} chars)"
        self.write("\n".join(dim("> " if i == 0 else "  ") + ln for i, ln in enumerate(shown.splitlines())) + "\n")
        prompt = PLAN_PREFIX + text if self.mode == "plan" else text
        self.term.mode(editing=False)
        self.spinner.start("Thinking")
        try:
            st = self.agent.run_prompt(prompt)
        finally:
            self.spinner.stop()
        if st.answer:
            body = markdownish(st.answer.strip()).splitlines()
            self.write("\n" + sty("⏺ ", "37") + ("\n  ".join(body)) + "\n")
        bits = [fmt_secs(st.wall_s), f"{st.tool_calls} tool call{'s' if st.tool_calls != 1 else ''}"]
        if st.retries:
            bits.append(f"{st.retries} retr{'ies' if st.retries != 1 else 'y'}")
        bits.append(f"{fmt_k(st.completion_tokens)} tokens out")
        end = dim("  ✻ " + " · ".join(bits))
        if st.stop_reason != "done":
            end += "  " + sty(st.stop_reason.replace("_", " "), "33")
        self.write(end + "\n")

    def loop(self) -> int:
        self.banner()
        self.write("\x1b[?2004h")             # bracketed paste on
        try:
            while True:
                self.term.mode(editing=True)
                try:
                    text = self.editor.read()
                except EOFError:
                    break
                if not text:
                    continue
                if text.startswith("/") and "\n" not in text:
                    self.write(dim("> " + text) + "\n")
                    if not self.command(text):
                        break
                    continue
                try:
                    self.run_request(text)
                except KeyboardInterrupt:
                    self.write(sty("  ! interrupted", "33") + "\n")
        finally:
            self.write("\x1b[?2004l\x1b[?25h")
            self.term.restore()
        self.write(dim("bye") + "\n")
        return 0


def usable() -> bool:
    return termios is not None and sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
