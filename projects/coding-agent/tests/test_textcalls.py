import unittest

from agent.textcalls import extract_text_calls

NAMES = {"write_file", "read_file"}


class TextCalls(unittest.TestCase):
    def test_qwen7b_function_tag_in_code_block(self):
        c = "```xml\n<function name=\"write_file\" arguments='{\"path\": \"hello.txt\", \"content\": \"Hello World\"}'/>\n```"
        rest, calls = extract_text_calls(c, NAMES)
        self.assertEqual(calls, [("write_file", '{"path": "hello.txt", "content": "Hello World"}')])
        self.assertEqual(rest, "")

    def test_qwen14b_tools_tag(self):
        c = '<tools>\n{\n  "name": "write_file",\n  "arguments": {"path": "a", "content": "x}y"}\n}\n</tools>'
        rest, calls = extract_text_calls(c, NAMES)
        self.assertEqual(calls[0][0], "write_file")
        self.assertIn('"x}y"', calls[0][1])  # braces inside strings survive
        self.assertEqual(rest, "")

    def test_hermes_tool_call_and_parameters_key(self):
        c = 'Sure.\n<tool_call>\n{"name": "read_file", "parameters": {"path": "a.txt"}}\n</tool_call>'
        rest, calls = extract_text_calls(c, NAMES)
        self.assertEqual(calls, [("read_file", '{"path": "a.txt"}')])
        self.assertEqual(rest, "Sure.")

    def test_two_calls(self):
        c = '<tool_call>{"name":"read_file","arguments":{"path":"a"}}</tool_call>\n<tool_call>{"name":"read_file","arguments":{"path":"b"}}</tool_call>'
        self.assertEqual(len(extract_text_calls(c, NAMES)[1]), 2)

    def test_ordinary_answers_and_unknown_tools_are_not_calls(self):
        for c in ('Here is JSON: {"name": "Bob", "arguments": {}}', '{"name": "rm_rf", "arguments": {}}',
                  "plain text", "", "if (x) { return 1; }"):
            self.assertEqual(extract_text_calls(c, NAMES), (c, []))

    def test_broken_json_is_left_alone(self):
        c = '<tool_call>{"name": "write_file", "arguments": {"path": "a", </tool_call>'
        self.assertEqual(extract_text_calls(c, NAMES)[1], [])


if __name__ == "__main__":
    unittest.main()
