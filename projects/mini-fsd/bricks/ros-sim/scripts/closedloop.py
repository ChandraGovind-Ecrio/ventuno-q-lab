#!/usr/bin/env python3
"""Drive the FSD Driver through the sim core offline, faster than real time (no ROS).
   python3 closedloop.py            runs a few routes and prints a report
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'ros_ws', 'src', 'mini_fsd'))

from mini_fsd.closedloop import drive         # noqa: E402
from mini_fsd.sim_core import SimCore         # noqa: E402
from mini_fsd.world import World, lane_pt     # noqa: E402


if __name__ == '__main__':
    w = World()
    goals = {
        'east along the top road': lane_pt(3, 0, 'E', -12),
        'across town (signals + stops)': lane_pt(3, 2, 'W', 12),
        'around the block': lane_pt(1, 2, 'N', -12),
    }
    for name, g in goals.items():
        sim = SimCore(w)
        t = time.time()
        r = drive(sim, g, verbose='-v' in sys.argv)
        print(f"{name}: {r['result']} sim {r.get('time', 0):.0f}s route {r.get('route_m', 0):.0f} m "
              f"(real {time.time() - t:.1f}s) violations {sim.rules.counts} {r.get('msg', '')}")
