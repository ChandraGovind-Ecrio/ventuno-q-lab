import os
import unittest

from agent.sandbox import ToolError, Workspace
from agent import tools as T
from tests.helpers import WsCase


class Confinement(WsCase):
    def test_relative_inside_ok(self):
        self.put("a/b.txt", "x")
        self.assertEqual(self.ws.resolve("a/b.txt"), self.ws.root / "a" / "b.txt")

    def test_dotdot_escape_rejected(self):
        for p in ("../outside/x", "a/../../outside/x", "../../etc/passwd"):
            with self.assertRaises(ToolError, msg=p):
                self.ws.resolve(p)

    def test_dotdot_that_stays_inside_ok(self):
        self.put("a/b.txt", "x")
        self.assertEqual(self.ws.resolve("a/../a/b.txt"), self.ws.root / "a" / "b.txt")

    def test_absolute_outside_rejected(self):
        with self.assertRaises(ToolError):
            self.ws.resolve("/etc/passwd")
        with self.assertRaises(ToolError):
            self.ws.resolve(str(self.outside / "x"))

    def test_absolute_inside_ok(self):
        self.put("f.txt", "x")
        self.assertEqual(self.ws.resolve(str(self.ws.root / "f.txt")), self.ws.root / "f.txt")

    def test_sibling_prefix_not_confused(self):  # /ws-evil must not count as inside /ws
        evil = self.base / "ws-evil"
        evil.mkdir()
        with self.assertRaises(ToolError):
            self.ws.resolve(str(evil / "x"))

    def test_symlink_file_escape_rejected(self):
        (self.outside / "secret.txt").write_text("secret")
        os.symlink(self.outside / "secret.txt", self.ws.root / "link.txt")
        with self.assertRaises(ToolError):
            self.ws.resolve("link.txt")
        with self.assertRaises(ToolError):
            T.read_file(self.ws, "link.txt")

    def test_symlink_dir_escape_rejected(self):
        os.symlink(self.outside, self.ws.root / "linkdir")
        with self.assertRaises(ToolError):
            self.ws.resolve("linkdir/new.txt")
        with self.assertRaises(ToolError):
            T.write_file(self.ws, "linkdir/new.txt", "x")
        self.assertFalse((self.outside / "new.txt").exists())

    def test_symlink_inside_ok(self):
        self.put("real.txt", "hi")
        os.symlink(self.ws.root / "real.txt", self.ws.root / "alias.txt")
        self.assertIn("hi", T.read_file(self.ws, "alias.txt"))

    def test_bad_inputs(self):
        for p in ("", "   ", "a\0b", None, 5):
            with self.assertRaises(ToolError, msg=repr(p)):
                self.ws.resolve(p)

    def test_delete_symlink_removes_link_not_target(self):
        (self.outside / "keep.txt").write_text("keep")
        os.symlink(self.outside / "keep.txt", self.ws.root / "l.txt")
        T.delete_file(self.ws, "l.txt")
        self.assertTrue((self.outside / "keep.txt").exists())
        self.assertFalse(os.path.lexists(self.ws.root / "l.txt"))

    def test_search_skips_symlinks_out(self):
        (self.outside / "s.txt").write_text("needle")
        os.symlink(self.outside / "s.txt", self.ws.root / "l.txt")
        self.assertEqual(T.search_text(self.ws, "needle"), "no matches")

    def test_trash_dir_is_protected(self):
        self.put("f.txt", "x")
        T.delete_file(self.ws, "f.txt")
        victim = self.trashed()[0]
        rel = os.path.relpath(victim, self.ws.root)
        for fn, args in ((T.write_file, (rel, "z")), (T.delete_file, (rel,)), (T.edit_file, (rel, "x", "y"))):
            with self.assertRaises(ToolError):
                fn(self.ws, *args)
        self.assertEqual(victim.read_text(), "x")


if __name__ == "__main__":
    unittest.main()
