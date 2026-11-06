"""Voice/typed command parsing.  python -m unittest discover -s tests"""
import unittest

from object_finder.commands import parse_find, parse_voice


class TestVoice(unittest.TestCase):
    def test_commands(self):
        self.assertEqual(parse_voice("Find the chair."), ["chair"])
        self.assertEqual(parse_voice("find the whiteboard"), ["whiteboard"])
        self.assertEqual(parse_voice("Hey, please find a mug and my keyboard!"), ["mug", "keyboard"])
        self.assertEqual(parse_voice("OK look for the laptop"), ["laptop"])
        self.assertEqual(parse_voice("where is the coffee mug"), ["coffee mug"])
        self.assertEqual(parse_voice("could you search for the remote"), ["remote"])

    def test_not_a_command(self):
        for t in ["", "you", "Thank you.", "the chair", "chair", "uh", "I can find it", "finding nemo",
                  "unfindable chair"]:
            self.assertIsNone(parse_voice(t), t)
        self.assertIsNone(parse_voice("find"))               # trigger with nothing to find
        self.assertIsNone(parse_voice("find the"))

    def test_typed_parser_unchanged(self):
        self.assertEqual(parse_find("find the mug"), ["mug"])
        self.assertEqual(parse_find("chair, laptop and keyboard"), ["chair", "laptop", "keyboard"])


if __name__ == "__main__":
    unittest.main()
