import unittest

from agent.tools import TOOLS
from agent.validate import validate_args


class Validate(unittest.TestCase):
    schema = TOOLS["edit_file"].parameters

    def test_valid(self):
        self.assertEqual(validate_args(self.schema, {"path": "a", "old_string": "b", "new_string": ""}), [])

    def test_missing_unknown_wrong_type(self):
        p = validate_args(self.schema, {"file": "a", "old_string": 1})
        text = " | ".join(p)
        self.assertIn("missing required argument 'path'", text)
        self.assertIn("unknown argument 'file'", text)
        self.assertIn("'old_string' must be string", text)

    def test_not_an_object(self):
        self.assertTrue(validate_args(self.schema, ["a"]))
        self.assertTrue(validate_args(self.schema, "x"))

    def test_bool_is_not_integer(self):
        self.assertTrue(validate_args(TOOLS["read_file"].parameters, {"path": "a", "start_line": True}))

    def test_every_tool_has_valid_openai_spec(self):
        for t in TOOLS.values():
            s = t.spec()["function"]
            self.assertEqual(s["parameters"]["type"], "object")
            self.assertTrue(s["description"])


if __name__ == "__main__":
    unittest.main()
