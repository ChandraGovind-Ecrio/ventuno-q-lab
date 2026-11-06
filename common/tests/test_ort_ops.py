"""Op counting from ORT profile events.  python -m unittest common.tests.test_ort_ops"""
import json
import tempfile
import unittest
from pathlib import Path

from common import ort_ops


def ev(op, ins, outs):
    return {"cat": "Node", "name": f"n_{op}_kernel_time",
            "args": {"op_name": op, "input_type_shape": [{"float": s} for s in ins],
                     "output_type_shape": [{"float": s} for s in outs]}}


class TestOps(unittest.TestCase):
    def test_node_macs(self):
        # Conv 3x3, 16 -> 32 channels, 8x8 output: 32*8*8 outputs * (16*3*3) MACs each
        self.assertEqual(ort_ops.node_macs("Conv", [[1, 16, 10, 10], [32, 16, 3, 3]], [[1, 32, 8, 8]]),
                         32 * 64 * 144)
        # depthwise (groups): weight [C, 1, k, k]
        self.assertEqual(ort_ops.node_macs("Conv", [[1, 8, 6, 6], [8, 1, 3, 3]], [[1, 8, 4, 4]]), 8 * 16 * 9)
        # MatMul with a hidden (pre-packed) weight: only A is listed, K from A's last dim
        self.assertEqual(ort_ops.node_macs("MatMul", [[1, 5, 288]], [[1, 5, 1152]]), 5 * 1152 * 288)
        # attention-style MatMul of two activations: [h, M, K] x [h, K, N]
        self.assertEqual(ort_ops.node_macs("MatMul", [[8, 4, 36], [8, 36, 6]], [[8, 4, 6]]), 8 * 4 * 6 * 36)
        self.assertIsNone(ort_ops.node_macs("Add", [[1, 2]], [[1, 2]]))

    def test_count_profile_and_uncounted(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "p.json"
            p.write_text(json.dumps([ev("MatMul", [[2, 3]], [[2, 4]]), ev("Add", [[2, 4]], [[2, 4]]),
                                     ev("Einsum", [[2, 3], [3, 4]], [[2, 4]]),
                                     {"cat": "Session", "name": "model_run"}]))
            oc = ort_ops.count_profile(p)
            self.assertEqual(oc.macs, 2 * 4 * 3)
            self.assertAlmostEqual(oc.gops, 2 * 24 / 1e9)
            self.assertEqual(oc.uncounted["Einsum"], 1)


if __name__ == "__main__":
    unittest.main()
