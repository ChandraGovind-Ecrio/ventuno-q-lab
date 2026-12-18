"""The learned driver: a small CNN that maps the bird's-eye observation to (target speed, steering curvature).

Inference is plain numpy (no ML framework in the ROS image). Training lives in the project's training/ folder.
`LearnedDriver` has the same interface as `behavior.Driver`, so fsd_node can use either.
"""
import json
import math
import os

import numpy as np

from mini_fsd import bev
from mini_fsd.behavior import Driver

V_MAX, KAPPA_MAX = 9.0, 0.35
DEFAULT_WEIGHTS = os.path.join(os.path.dirname(__file__), '..', 'weights', 'fsd_policy.npz')
LAYERS = (('c1', 2, 1), ('c2', 2, 1), ('c3', 2, 1), ('c4', 2, 1))      # (name, stride, padding); all kernels are 3x3


def conv2d(x, w, b, stride, pad):
    k = w.shape[2]
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (k, k), axis=(1, 2))[:, ::stride, ::stride]
    return np.tensordot(w, win, axes=([1, 2, 3], [0, 3, 4])) + b[:, None, None]


class PolicyNet:
    def __init__(self, params, spec):
        self.p = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
        self.spec = spec
        if spec != bev.SPEC:
            raise ValueError('model was trained for a different observation spec: %s' % json.dumps(spec))

    @classmethod
    def load(cls, path=DEFAULT_WEIGHTS):
        z = np.load(path, allow_pickle=False)
        spec = json.loads(str(z['spec']))
        return cls({k: z[k] for k in z.files if k != 'spec'}, spec)

    def forward(self, img, sc):
        x = img.astype(np.float32) / 255.0
        for name, stride, pad in LAYERS:
            x = np.maximum(conv2d(x, self.p[name + 'w'], self.p[name + 'b'], stride, pad), 0.0)
        x = np.concatenate([x.reshape(-1), sc.astype(np.float32)])
        x = np.maximum(self.p['f1w'] @ x + self.p['f1b'], 0.0)
        o = self.p['f2w'] @ x + self.p['f2b']
        return float(np.clip(o[0] * V_MAX, 0.0, V_MAX)), float(np.clip(o[1] * KAPPA_MAX, -KAPPA_MAX, KAPPA_MAX))


class LearnedDriver:
    """Drives from the policy. Routing still uses the lane graph; everything else comes from the network."""

    POLICY_DT = 0.1                                      # the network runs at 10 Hz, its command is held in between

    def __init__(self, world, net=None, noise=None, latency_comp=0.0):
        self.world = world
        self.latency_comp = latency_comp                 # seconds: show the policy the pose it will have when its command lands
        self.net = net or PolicyNet.load()
        self.planner = Driver(world)
        self.obs = bev.ObsBuilder(world, noise)
        self.reset_state()

    def reset_state(self):
        self.obs.reset()
        self.acc, self.cmd = self.POLICY_DT, (0.0, 0.0)

    @property
    def route(self):
        return self.planner.route

    @route.setter
    def route(self, value):
        self.planner.route = value

    def set_closed(self, closed):
        self.planner.set_closed(closed)

    def reroute(self, x, y, yaw):
        """New route after a closure; the observation memory (stops made, lights and people seen) is kept."""
        return self.planner.reroute(x, y, yaw)

    def plan(self, x, y, yaw, goal):
        ok, msg = self.planner.plan(x, y, yaw, goal)
        self.reset_state()
        return ok, msg

    def update(self, t, dt, x, y, yaw, v, perception, obstacles, w_meas=0.0):
        r = self.planner.route
        if r is None:
            return self._out(0.0, 0.0, 'BLOCKED', 'no route')
        k, off = self.planner._progress(x, y)
        if off > 5.0:
            return self._out(0.0, 0.0, 'BLOCKED', 'off the planned route')
        end_gap = r.length - float(r.s[k])
        if end_gap < 1.0 and abs(v) < 0.3:
            return self._out(0.0, 0.0, 'ARRIVED', 'arrived')
        self.acc += dt
        if self.acc >= self.POLICY_DT:
            ox, oy, oyaw = x, y, yaw
            tau = self.latency_comp
            if tau > 0.0:                                # dead-reckon the pose forward over the command latency
                ox = x + v * math.cos(yaw + w_meas * tau / 2) * tau
                oy = y + v * math.sin(yaw + w_meas * tau / 2) * tau
                oyaw = yaw + w_meas * tau
            img, sc = self.obs.build(r, k, ox, oy, oyaw, v, w_meas, t, self.acc, perception, obstacles)
            self.acc = 0.0
            v_t, kappa = self.net.forward(img, sc)
            self.cmd = (v_t, kappa)
        v_t, kappa = self.cmd
        v_ref = max(abs(v), min(v_t, 1.0))
        out = self._out(v_t, v_ref * kappa, 'ACTIVE', 'learned policy: target %.1f m/s' % v_t)
        out['curv'] = kappa
        out['info'] = {'s': round(float(r.s[k]), 1), 'end': round(end_gap, 1), 'v_target': round(v_t, 2),
                       'curv': round(kappa, 4), 'limit': float(r.limit[k]), 'next': []}
        return out

    @staticmethod
    def _out(v, w, status, text):
        return {'cmd_v': v, 'cmd_w': w, 'status': status, 'text': text, 'info': {}, 'curv': 0.0}
