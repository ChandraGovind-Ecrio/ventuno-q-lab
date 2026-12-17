"""The exported numpy network must give the same answers as the PyTorch network it was exported from.
    .venv/bin/python -m unittest discover -s training -p test_equivalence.py
"""
import os
import tempfile
import unittest

import numpy as np
import torch

import common  # noqa: F401
from mini_fsd import bev
from mini_fsd.learned import PolicyNet as NumpyNet
from model import PolicyNet, export


class Equivalence(unittest.TestCase):
    def test_numpy_runtime_matches_torch(self):
        torch.manual_seed(3)
        net = PolicyNet().eval()
        with torch.no_grad():                                   # non-trivial biases and larger weights
            for p in net.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'm.npz')
            export(net, path)
            np_net = NumpyNet.load(path)
        rng = np.random.default_rng(5)
        for _ in range(8):
            img = (rng.random((bev.C, bev.N, bev.N)) < 0.15).astype(np.uint8) * 255
            sc = rng.normal(0, 0.5, bev.S).astype(np.float32)
            with torch.no_grad():
                o = net(torch.from_numpy(img)[None], torch.from_numpy(sc)[None])[0].numpy()
            v_t, kappa = np_net.forward(img, sc)
            self.assertAlmostEqual(v_t, float(np.clip(o[0] * 9.0, 0, 9.0)), places=3)
            self.assertAlmostEqual(kappa, float(np.clip(o[1] * 0.35, -0.35, 0.35)), places=4)


if __name__ == '__main__':
    unittest.main()
