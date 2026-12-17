"""The policy network (PyTorch, training side) and its export to the numpy runtime in mini_fsd/learned.py."""
import json

import numpy as np
import torch
from torch import nn

from common import PKG  # noqa: F401  (puts mini_fsd on sys.path)
from mini_fsd import bev


class PolicyNet(nn.Module):
    """Bird's-eye image + a few scalars -> (target speed / 9 m/s, steering curvature / 0.35 1/m)."""

    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(bev.C, 16, 3, 2, 1)
        self.c2 = nn.Conv2d(16, 32, 3, 2, 1)
        self.c3 = nn.Conv2d(32, 64, 3, 2, 1)
        self.c4 = nn.Conv2d(64, 64, 3, 2, 1)
        self.f1 = nn.Linear(64 * 4 * 4 + bev.S, 256)
        self.f2 = nn.Linear(256, 2)

    def forward(self, img, sc):
        x = img.float() / 255.0
        for c in (self.c1, self.c2, self.c3, self.c4):
            x = torch.relu(c(x))
        x = torch.cat([x.flatten(1), sc], dim=1)
        return self.f2(torch.relu(self.f1(x)))


def export(net, path):
    """Write the weights + the observation spec the model was trained for, for mini_fsd.learned.PolicyNet."""
    sd = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    out = {}
    for name in ('c1', 'c2', 'c3', 'c4', 'f1', 'f2'):
        key = {'c1': 'c1', 'c2': 'c2', 'c3': 'c3', 'c4': 'c4', 'f1': 'f1', 'f2': 'f2'}[name]
        out[key + 'w'], out[key + 'b'] = sd[name + '.weight'], sd[name + '.bias']
    np.savez(path, spec=np.array(json.dumps(bev.SPEC)), **out)
