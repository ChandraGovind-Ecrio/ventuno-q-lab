#!/usr/bin/env python3
"""Real-time check of the LEARNED driver through ROS: several trips in a row, count rule violations.
   docker exec <ctr> /entrypoint.sh python3 /scripts/learned_trips.py [--driver rules|learned]
"""
import argparse
import json
import math
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String

import os
import random
import sys as _sys
if os.environ.get('MINI_FSD_LAYOUT', 'grid') == 'grid':
    GOALS = [(86.0, 10.25), (20.0, 58.0), (70.0, 30.0), (30.0, 40.0), (94.0, 58.0), (40.0, 14.0)]
else:                                         # other layouts: six reproducible random lane points
    from mini_fsd.world import World
    _w = World()
    _r = random.Random(100)
    GOALS = []
    for _ in range(6):
        _e = _r.choice(_w.edges)
        GOALS.append(tuple(float(c) for c in _e.pts[_r.randrange(len(_e.pts))]))


class T(Node):
    def __init__(self):
        super().__init__('learned_trips')
        self.pose, self.mode, self.rules, self.behavior, self.reason, self.yaw = None, None, None, {}, '', 0.0
        self.create_subscription(Odometry, '/odom', lambda m: setattr(self, 'pose', (m.pose.pose.position.x, m.pose.pose.position.y)), 10)
        self.create_subscription(String, '/mode', self.on_mode, 10)
        self.create_subscription(String, '/rules', lambda m: setattr(self, 'rules', json.loads(m.data)), 10)
        self.create_subscription(String, '/fsd/behavior', lambda m: setattr(self, 'behavior', json.loads(m.data)), 10)
        self.goal = self.create_publisher(PoseStamped, '/fsd/goal', 10)
        self.req = self.create_publisher(String, '/mode_request', 10)
        self.drv = self.create_publisher(String, '/fsd/driver', 10)

    def on_mode(self, m):
        p = m.data.split('|')
        self.mode, self.reason = p[0], p[1] if len(p) > 1 else ''

    def spin(self, secs, until=None):
        end = time.time() + secs
        while time.time() < end and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            if until and until():
                return True
        return bool(until()) if until else True


ap = argparse.ArgumentParser()
ap.add_argument('--driver', default='learned')
ap.add_argument('--trips', type=int, default=len(GOALS))
a = ap.parse_args()
rclpy.init()
n = T()
n.spin(15, lambda: n.pose and n.mode and n.rules)
n.drv.publish(String(data=a.driver)); n.spin(1.0)
bad = 0
for i, (gx, gy) in enumerate(GOALS[:a.trips]):
    before = dict(n.rules['counts'])
    g = PoseStamped(); g.pose.position.x, g.pose.position.y = gx, gy
    n.goal.publish(g); n.spin(0.5)
    n.req.publish(String(data='FSD')); n.spin(1.0)
    t0 = time.time()
    n.spin(200, lambda: n.mode in ('ARRIVED', 'BLOCKED', 'MANUAL', 'STOPPED'))
    d = math.hypot(n.pose[0] - gx, n.pose[1] - gy)
    new = {k: v - before.get(k, 0) for k, v in n.rules['counts'].items() if v != before.get(k, 0)}
    ok = n.mode == 'ARRIVED' and d < 3.0 and not new
    bad += not ok
    print('%s trip %d to (%.0f, %.0f): %s dist %.1f m, %.0f s, driver=%s, violations %s%s' % (
        'PASS' if ok else 'FAIL', i + 1, gx, gy, n.mode, d, time.time() - t0, n.behavior.get('driver'), new or 'none',
        '' if n.mode == 'ARRIVED' else '  reason=%r text=%r pos=(%.1f, %.1f)' % (n.reason, n.behavior.get('text'), n.pose[0], n.pose[1])), flush=True)
    n.spin(3.0)
print('%d/%d trips clean (arrived, no violations) with the %s driver' % (a.trips - bad, a.trips, a.driver))
sys.exit(1 if bad else 0)
