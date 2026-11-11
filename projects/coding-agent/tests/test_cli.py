import unittest

from agent.__main__ import read_prompt


class ReadPrompt(unittest.TestCase):
    def test_single_line_unchanged(self):
        self.assertEqual(read_prompt("create a file", ready=lambda: False), ("create a file", 1))

    def test_pasted_lines_are_joined_into_one_request(self):
        chunks = iter(["Style: modern\n", "Sections:\n1. Hero\n"])
        ready = iter([True, True, False])
        text, n = read_prompt("Build a site.", ready=lambda: next(ready), read_raw=lambda: next(chunks))
        self.assertEqual(text, "Build a site.\nStyle: modern\nSections:\n1. Hero")
        self.assertEqual(n, 4)

    def test_blank_lines_and_eof_are_handled(self):
        ready = iter([True, True])
        chunks = iter(["\n\n", ""])
        text, n = read_prompt("hi", ready=lambda: next(ready), read_raw=lambda: next(chunks))
        self.assertEqual((text, n), ("hi", 1))


if __name__ == "__main__":
    unittest.main()
