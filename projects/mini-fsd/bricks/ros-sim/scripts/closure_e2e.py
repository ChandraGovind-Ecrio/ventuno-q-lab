#!/usr/bin/env python3
"""Road closures through ROS in real time: before a trip, during it, refused requests, unreachable destinations.
   docker exec <ctr> /entrypoint.sh python3 /scripts/closure_e2e.py [--driver rules|learned]
"""
import argparse
import json
import math
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

GOAL = (86.0, 10.25)


class T(Node):
    def __init__(self):
        super().__init__('closure_e2e')
        self.pose = self.mode = self.world = self.rules = self.closures = None
        self.path, self.behavior, self.reason = [], {}, ''
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        sub = self.create_subscription
        sub(Odometry, '/odom', lambda m: setattr(self, 'pose', (m.pose.pose.position.x, m.pose.pose.position.y)), 10)
        sub(String, '/mode', self.on_mode, 10)
        sub(String, '/world', lambda m: setattr(self, 'world', json.loads(m.data)), latched)
        sub(String, '/rules', lambda m: setattr(self, 'rules', json.loads(m.data)), 10)
        sub(String, '/closures', lambda m: setattr(self, 'closures', json.loads(m.data)), latched)
        sub(String, '/fsd/behavior', lambda m: setattr(self, 'behavior', json.loads(m.data)), 10)
        sub(Path, '/fsd/path', lambda m: setattr(self, 'path', [(p.pose.position.x, p.pose.position.y) for p in m.poses]), latched)
        self.goal = self.create_publisher(PoseStamped, '/fsd/goal', 10)
        self.req = self.create_publisher(String, '/mode_request', 10)
        self.drv = self.create_publisher(String, '/fsd/driver', 10)
        self.close = self.create_publisher(String, '/closures/set', 10)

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

    def set_closure(self, lid, closed):
        seq = self.closures['seq']
        self.close.publish(String(data=json.dumps({'id': lid, 'closed': closed})))
        self.spin(3, lambda: self.closures['seq'] != seq)
        return self.closures['note']

    def set_goal(self, x, y):
        g = PoseStamped()
        g.pose.position.x, g.pose.position.y = float(x), float(y)
        self.goal.publish(g)
        self.spin(0.5)

    def links_of(self, pts):
        out = []
        for x, y in pts:
            for lid, (x0, y0, x1, y1) in zip(self.world['link_ids'], self.world['links']):
                if x0 < x < x1 and y0 < y < y1 and lid not in out:
                    out.append(lid)
        return out


results = []
def check(name, ok, extra=''):
    results.append(bool(ok))
    print(('PASS' if ok else 'FAIL'), name, extra, flush=True)


ap = argparse.ArgumentParser()
ap.add_argument('--driver', default='rules')
a = ap.parse_args()
rclpy.init()
n = T()
check('world, closures and rules arrive', n.spin(20, lambda: all(v is not None for v in (n.pose, n.mode, n.world, n.rules, n.closures))))
n.drv.publish(String(data=a.driver))
n.spin(1.0)

here = n.links_of([n.pose])
check('closing the street the car is on is refused', here and 'cannot close' in n.set_closure(here[0], True) and not n.closures['closed'], n.closures['note'])

n.set_goal(*GOAL)
n.req.publish(String(data='FSD'))
check('FSD engages and publishes a route', n.spin(5, lambda: n.mode == 'FSD' and len(n.path) > 10), 'mode=%s' % n.mode)
goal_link = n.links_of([GOAL])
ahead = [l for l in n.links_of(n.path) if l not in here + goal_link]
base = dict(n.rules['counts'])
n.spin(1.0)
for target in ahead:                      # a street right at the next junction is refused (too late to avoid): take the next one
    note = n.set_closure(target, True)
    if target in n.closures['closed']:
        break
    print('INFO  refused %s: %s' % (target, note), flush=True)
check('a street on the route can be closed during the trip', target in n.closures['closed'], '%s: %s' % (target, note))
check('the route is replanned around it', n.spin(5, lambda: target not in n.links_of(n.path) and len(n.path) > 10))
check('the car says it rerouted', n.spin(3, lambda: 'rerouted' in n.behavior.get('text', '')), n.behavior.get('text'))
entered = []
x0, y0, x1, y1 = n.world['links'][n.world['link_ids'].index(target)]
def done():
    x, y = n.pose
    if x0 + 1.0 < x < x1 - 1.0 and y0 + 0.2 < y < y1 - 0.2:
        entered.append((x, y))
    return n.mode in ('ARRIVED', 'BLOCKED')
t0 = time.time()
n.spin(220, done)
d = math.hypot(n.pose[0] - GOAL[0], n.pose[1] - GOAL[1])
new = {k: v - base.get(k, 0) for k, v in n.rules['counts'].items() if v != base.get(k, 0)}
check('arrives by the new route', n.mode == 'ARRIVED' and d < 3.0, 'mode=%s dist=%.1f time=%.0fs %s' % (n.mode, d, time.time() - t0, n.reason))
check('never entered the closed street', not entered)
check('no traffic-rule violations', not new, str(new or ''))

n.close.publish(String(data=json.dumps({'reopen_all': True})))
check('reopen all', n.spin(3, lambda: n.closures['closed'] == []))

# closed BEFORE a trip: the destination itself
n.set_closure(goal_link[0], True) if goal_link and goal_link[0] not in n.links_of([n.pose]) else None
if goal_link and goal_link[0] in n.closures['closed']:
    n.set_goal(*GOAL)
    n.req.publish(String(data='FSD'))
    check('a destination on a closed street is reported, not driven to', n.spin(5, lambda: n.mode == 'BLOCKED' and 'closed' in n.reason), '%s %s' % (n.mode, n.reason))
    n.close.publish(String(data=json.dumps({'reopen_all': True})))
    n.spin(2)

print('%d/%d passed (%s driver)' % (sum(results), len(results), a.driver))
sys.exit(0 if all(results) else 1)
