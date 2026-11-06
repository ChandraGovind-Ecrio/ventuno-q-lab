"""Query parsing and target-offset maths.  python -m unittest discover -s tests"""
import unittest

import numpy as np

from object_finder.detectors.base import Detections
from object_finder.web import MAX_QUERIES, parse_find, pick_target


class TestParse(unittest.TestCase):
    def test_phrases(self):
        self.assertEqual(parse_find("find the mug"), ["mug"])
        self.assertEqual(parse_find("Please find a chair, the laptop and my keyboard!"),
                         ["chair", "laptop", "keyboard"])
        self.assertEqual(parse_find("where is the coffee mug"), ["coffee mug"])
        self.assertEqual(parse_find("mug"), ["mug"])

    def test_limits_and_junk(self):
        self.assertEqual(parse_find("  <script>  "), ["script"])
        self.assertEqual(parse_find("find the "), [])
        self.assertEqual(len(parse_find(",".join(f"thing{i}" for i in range(40)))), MAX_QUERIES)
        self.assertEqual(parse_find("find " + "x" * 100), [])
        self.assertEqual(parse_find("mug, mug and mug"), ["mug"])


class TestTarget(unittest.TestCase):
    def test_offset(self):
        d = Detections(np.array([[0, 0, 100, 100], [1500, 400, 1700, 600]], np.float32),
                       ["a", "b"], np.array([0.3, 0.9], np.float32))
        t = pick_target(d, 1920, 1080)
        self.assertEqual(t.label, "b")
        self.assertAlmostEqual(t.dx, (1600 - 960) / 960, places=2)
        self.assertAlmostEqual(t.dy, (500 - 540) / 540, places=2)
        self.assertFalse(t.centered)

    def test_centered_and_empty(self):
        d = Detections(np.array([[900, 500, 1020, 580]], np.float32), ["a"], np.array([0.5], np.float32))
        self.assertTrue(pick_target(d, 1920, 1080).centered)
        self.assertIsNone(pick_target(Detections.empty(), 1920, 1080))


if __name__ == "__main__":
    unittest.main()
