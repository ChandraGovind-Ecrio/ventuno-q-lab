"""Shared setup for the training scripts: paths, the mini_fsd package on sys.path, job generation."""
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PKG = os.path.join(ROOT, 'bricks', 'ros-sim', 'ros_ws', 'src', 'mini_fsd')
DATA = os.path.join(ROOT, 'data')                 # datasets (gitignored, large)
MODELS = os.path.join(ROOT, 'models')             # training checkpoints (gitignored)
WEIGHTS = os.path.join(PKG, 'weights', 'fsd_policy.npz')   # the exported model the ROS image ships (small, committed)
sys.path.insert(0, PKG)

_world = None


def world():
    global _world
    if _world is None:
        from mini_fsd.world import World
        _world = World()
    return _world


def training_job(idx):
    """A reproducible random trip for training: random start lane point, random destination."""
    w = world()
    rnd = random.Random(10_000 + idx)
    e = rnd.choice(w.edges)
    k = rnd.randrange(len(e.pts) - 1)
    d = e.pts[k + 1] - e.pts[k]
    start = (float(e.pts[k][0]), float(e.pts[k][1]), math.atan2(d[1], d[0]))
    e2 = rnd.choice(w.edges)
    goal = tuple(float(c) for c in e2.pts[rnd.randrange(len(e2.pts))])
    return start, goal


def eval_goal(gi):
    """Evaluation destinations: the same ones scripts/stress.py uses, so results compare with the rules driver."""
    w = world()
    rnd = random.Random(100 + gi)
    e = rnd.choice(w.edges)
    return tuple(float(c) for c in e.pts[rnd.randrange(len(e.pts))])
