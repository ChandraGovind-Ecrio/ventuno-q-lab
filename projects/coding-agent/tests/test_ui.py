import unittest

from agent import ui
from tests.test_loop import AgentCase
from tests.helpers import call, reply


def keys_from(data: bytes) -> ui.Keys:
    chunks = [data]

    def read(fd, n):
        return chunks.pop(0) if chunks else b""

    # a real terminal blocks when timeout is None; here that means "end of input" (read returns b"" -> EOFError)
    return ui.Keys(0, read=read, wait=lambda t: True if t is None else bool(chunks))


class KeyParsing(unittest.TestCase):
    def all_keys(self, data: bytes):
        k = keys_from(data)
        out = []
        while True:
            try:
                out.append(k.get())
            except EOFError:
                return out

    def test_text_arrows_shift_tab_and_utf8(self):
        got = self.all_keys(b"ab\x1b[D\x1b[Z\xc3\xa9\r")
        self.assertEqual(got, [("char", "a"), ("char", "b"), ("key", "left"), ("key", "shift_tab"),
                               ("char", "é"), ("key", "enter")])

    def test_bracketed_paste_is_one_event(self):
        got = self.all_keys(b"\x1b[200~line 1\r\nline 2\x1b[201~x")
        self.assertEqual(got, [("paste", "line 1\nline 2"), ("char", "x")])

    def test_lone_escape(self):
        self.assertEqual(self.all_keys(b"\x1b"), [("key", "esc")])


class Editor(unittest.TestCase):
    def make(self, data: bytes):
        written = []
        ed = ui.LineEditor(keys_from(data), written.append, lambda: 80, lambda: "status", lambda: None)
        return ed, written

    def test_typed_line(self):
        ed, _ = self.make(b"hello\x7fo world\r")
        self.assertEqual(ed.read(), "hello world")

    def test_paste_becomes_a_chip_and_expands(self):
        ed, written = self.make(b"Build this:\x1b[200~a\nb\nc\x1b[201~\r")
        self.assertEqual(ed.read(), "Build this:\na\nb\nc")
        self.assertIn("[Pasted text #1 +3 lines]", "".join(written))

    def test_backspace_removes_a_whole_chip(self):
        ed, _ = self.make(b"x\x1b[200~a\nb\x1b[201~\x7f\r")
        self.assertEqual(ed.read(), "x")

    def test_backslash_enter_adds_a_line(self):
        ed, _ = self.make(b"one\\\rtwo\r")
        self.assertEqual(ed.read(), "one\ntwo")

    def test_shift_tab_calls_the_mode_switch(self):
        hits = []
        ed = ui.LineEditor(keys_from(b"\x1b[Zhi\r"), lambda s: None, lambda: 80, lambda: "", lambda: hits.append(1))
        self.assertEqual(ed.read(), "hi")
        self.assertEqual(hits, [1])

    def test_ctrl_d_on_empty_line_ends(self):
        ed, _ = self.make(b"\x04")
        with self.assertRaises(EOFError):
            ed.read()

    def test_history_up(self):
        ed, _ = self.make(b"first\r")
        ed.read()
        ed.keys = keys_from(b"\x1b[A\r")
        self.assertEqual(ed.read(), "first")


class LoopHooks(AgentCase):
    def test_decline_with_feedback_reaches_the_model(self):
        a = self.make([reply(call("write_file", {"path": "x.txt", "content": "hi"})), reply(content="ok")],
                      confirm=lambda p: "call it y.txt")
        a.run_prompt("write")
        self.assertFalse((self.ws.root / "x.txt").exists())
        self.assertIn("said: call it y.txt", self.tool_msgs(a)[0])

    def test_status_and_tool_callbacks(self):
        events, tools = [], []
        a = self.make([reply(call("write_file", {"path": "x.txt", "content": "hi"})), reply(content="ok")],
                      confirm=lambda p: True, on_status=lambda k, n, args: events.append((k, n)),
                      on_tool=lambda n, raw, res, err: tools.append((n, err)))
        a.run_prompt("write")
        self.assertEqual(events, [("model", ""), ("tool", "write_file"), ("model", "")])
        self.assertEqual(tools, [("write_file", False)])
        self.assertEqual(self.lines, [])   # the UI prints tool lines itself


class Helpers(unittest.TestCase):
    def test_target_of(self):
        self.assertEqual(ui.target_of("write_file", '{"path": "a/b.html", "content": "x"}'), "a/b.html")
        self.assertEqual(ui.target_of("search_text", {"pattern": "foo"}), "'foo'")
        self.assertEqual(ui.target_of("read_file", "not json"), "")

    def test_fmt(self):
        self.assertEqual(ui.fmt_secs(125), "2m 05s")
        self.assertEqual(ui.fmt_k(1530), "1.5k")


if __name__ == "__main__":
    unittest.main()
