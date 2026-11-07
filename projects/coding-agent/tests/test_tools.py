import unittest

from agent import tools as T
from agent.sandbox import ToolError
from tests.helpers import WsCase


class ListDir(WsCase):
    def test_lists_dirs_first_and_hides_trash(self):
        self.put("b.txt", "12345")
        self.put("sub/x.txt", "")
        self.put("gone.txt", "x")
        T.delete_file(self.ws, "gone.txt")
        out = T.list_dir(self.ws)
        self.assertEqual(out.splitlines(), ["sub/", "b.txt  (5 bytes)"])

    def test_empty_and_errors(self):
        self.assertEqual(T.list_dir(self.ws), "(empty directory)")
        self.put("f", "x")
        with self.assertRaises(ToolError):
            T.list_dir(self.ws, "f")
        with self.assertRaises(ToolError):
            T.list_dir(self.ws, "nope")


class ReadFile(WsCase):
    def test_read_all_and_range(self):
        self.put("f.txt", "l1\nl2\nl3\n")
        self.assertIn("l1\nl2\nl3\n", T.read_file(self.ws, "f.txt"))
        out = T.read_file(self.ws, "f.txt", start_line=2, end_line=2)
        self.assertTrue(out.endswith("l2\n"))
        self.assertNotIn("l1", out)

    def test_bad_range_missing_binary(self):
        self.put("f.txt", "a\n")
        with self.assertRaises(ToolError):
            T.read_file(self.ws, "f.txt", start_line=9)
        with self.assertRaises(ToolError):
            T.read_file(self.ws, "missing.txt")
        (self.ws.root / "b.bin").write_bytes(b"\x00\x01\x02")
        with self.assertRaises(ToolError):
            T.read_file(self.ws, "b.bin")

    def test_large_file_is_truncated_with_notice(self):
        self.put("big.txt", "x" * 100 + "\n" * 1 + ("y" * 99 + "\n") * 500)
        out = T.read_file(self.ws, "big.txt")
        self.assertIn("[truncated", out)
        self.assertIn("start_line=", out)

    def test_empty_file(self):
        self.put("e.txt", "")
        self.assertIn("0", T.read_file(self.ws, "e.txt"))


class WriteFile(WsCase):
    def test_create_with_parent_dirs(self):
        self.assertIn("created", T.write_file(self.ws, "site/css/a.css", "body{}"))
        self.assertEqual((self.ws.root / "site/css/a.css").read_text(), "body{}")

    def test_overwrite_saves_old_version(self):
        self.put("a.txt", "old")
        self.assertIn("overwrote", T.write_file(self.ws, "a.txt", "new"))
        self.assertEqual((self.ws.root / "a.txt").read_text(), "new")
        self.assertEqual([p.read_text() for p in self.trashed()], ["old"])

    def test_directory_rejected_and_no_temp_left(self):
        (self.ws.root / "d").mkdir()
        with self.assertRaises(ToolError):
            T.write_file(self.ws, "d", "x")
        T.write_file(self.ws, "ok.txt", "x")
        self.assertEqual(sorted(p.name for p in self.ws.root.iterdir()), ["d", "ok.txt"])


class EditFile(WsCase):
    def test_unique_match_replaced(self):
        self.put("a.js", "let a = 1;\nlet b = 2;\n")
        T.edit_file(self.ws, "a.js", "let b = 2;", "let b = 3;")
        self.assertEqual((self.ws.root / "a.js").read_text(), "let a = 1;\nlet b = 3;\n")

    def test_not_unique_fails_and_file_unchanged(self):
        self.put("a.txt", "x\nx\n")
        with self.assertRaisesRegex(ToolError, "matches 2 places"):
            T.edit_file(self.ws, "a.txt", "x", "y")
        self.assertEqual((self.ws.root / "a.txt").read_text(), "x\nx\n")
        self.assertEqual(self.trashed(), [])

    def test_no_match_fails(self):
        self.put("a.txt", "hello")
        with self.assertRaisesRegex(ToolError, "not found"):
            T.edit_file(self.ws, "a.txt", "bye", "x")

    def test_whitespace_must_match_exactly(self):
        self.put("a.py", "def f():\n    return 1\n")
        with self.assertRaises(ToolError):
            T.edit_file(self.ws, "a.py", "def f():\n  return 1", "x")

    def test_empty_identical_and_missing(self):
        self.put("a.txt", "hello")
        for old, new in (("", "x"), ("hello", "hello")):
            with self.assertRaises(ToolError):
                T.edit_file(self.ws, "a.txt", old, new)
        with self.assertRaises(ToolError):
            T.edit_file(self.ws, "nope.txt", "a", "b")

    def test_edit_keeps_backup(self):
        self.put("a.txt", "one two")
        T.edit_file(self.ws, "a.txt", "two", "three")
        self.assertEqual([p.read_text() for p in self.trashed()], ["one two"])

    def test_delete_text_with_empty_new_string(self):
        self.put("a.txt", "keep drop")
        T.edit_file(self.ws, "a.txt", " drop", "")
        self.assertEqual((self.ws.root / "a.txt").read_text(), "keep")


class DeleteFile(WsCase):
    def test_moves_to_timestamped_trash(self):
        self.put("sub/old.bak", "data")
        out = T.delete_file(self.ws, "sub/old.bak")
        self.assertIn(".agent-trash", out)
        self.assertFalse((self.ws.root / "sub/old.bak").exists())
        (t,) = self.trashed()
        self.assertEqual(t.read_text(), "data")
        self.assertTrue(str(t).endswith("sub/old.bak"))
        stamp = t.relative_to(self.ws.root / ".agent-trash").parts[0]
        self.assertRegex(stamp, r"^\d{8}-\d{6}(-\d+)?$")

    def test_same_name_twice_does_not_clobber(self):
        for text in ("v1", "v2"):
            self.put("a.txt", text)
            T.delete_file(self.ws, "a.txt")
        self.assertEqual(sorted(p.read_text() for p in self.trashed()), ["v1", "v2"])

    def test_missing_dir_and_root(self):
        (self.ws.root / "d").mkdir()
        for p in ("nope.txt", "d", "."):
            with self.assertRaises(ToolError, msg=p):
                T.delete_file(self.ws, p)


class SearchText(WsCase):
    def test_literal_and_regex(self):
        self.put("a.txt", "foo(bar)\nbaz\n")
        self.put("sub/b.txt", "foo(1)\n")
        out = T.search_text(self.ws, "foo(")
        self.assertIn("a.txt:1: foo(bar)", out)
        self.assertIn("sub/b.txt:1: foo(1)", out)
        self.assertEqual(T.search_text(self.ws, r"foo\(\d\)", regex=True), "sub/b.txt:1: foo(1)")

    def test_no_match_bad_regex_empty_pattern(self):
        self.put("a.txt", "x")
        self.assertEqual(T.search_text(self.ws, "zzz"), "no matches")
        with self.assertRaises(ToolError):
            T.search_text(self.ws, "(", regex=True)
        with self.assertRaises(ToolError):
            T.search_text(self.ws, "")

    def test_skips_trash_binary_and_caps_results(self):
        self.put("gone.txt", "needle")
        T.delete_file(self.ws, "gone.txt")
        (self.ws.root / "b.bin").write_bytes(b"needle\x00")
        self.assertEqual(T.search_text(self.ws, "needle"), "no matches")
        self.put("many.txt", "hit\n" * 80)
        out = T.search_text(self.ws, "hit")
        self.assertEqual(len(out.splitlines()), T.MAX_MATCHES + 1)
        self.assertIn("30 more matches", out)


class Preview(WsCase):
    def test_previews_do_not_change_anything(self):
        self.put("a.txt", "one\n")
        self.assertIn("+two", T.preview(self.ws, "write_file", {"path": "a.txt", "content": "two\n"}))
        self.assertIn("-one", T.preview(self.ws, "edit_file", {"path": "a.txt", "old_string": "one", "new_string": "uno"}))
        self.assertIn("delete a.txt", T.preview(self.ws, "delete_file", {"path": "a.txt"}))
        self.assertEqual((self.ws.root / "a.txt").read_text(), "one\n")
        self.assertEqual(self.trashed(), [])

    def test_edit_preview_raises_when_not_unique(self):
        self.put("a.txt", "x x")
        with self.assertRaises(ToolError):
            T.preview(self.ws, "edit_file", {"path": "a.txt", "old_string": "x", "new_string": "y"})


if __name__ == "__main__":
    unittest.main()
