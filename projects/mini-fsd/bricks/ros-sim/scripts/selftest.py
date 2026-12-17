#!/usr/bin/env python3
"""End-to-end check against a running ros-sim container, in real time (run it inside the container).
   docker exec <ctr> /entrypoint.sh python3 /scripts/selftest.py
"""
import json
import math
import os
import subprocess
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String


class T(Node):
    def __init__(self):
        super().__init__('selftest')
        self.pose, self.v, self.mode, self.reason = None, 0.0, None, ''
        self.world = self.perception = self.rules = self.behavior = self.dyn = None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Odometry, '/odom', self.odom, 10)
        self.create_subscription(String, '/mode', self.on_mode, 10)
        self.create_subscription(String, '/world', lambda m: setattr(self, 'world', json.loads(m.data)), latched)
        self.create_subscription(String, '/perception', lambda m: setattr(self, 'perception', json.loads(m.data)), 10)
        self.create_subscription(String, '/rules', lambda m: setattr(self, 'rules', json.loads(m.data)), 10)
        self.create_subscription(String, '/fsd/behavior', lambda m: setattr(self, 'behavior', json.loads(m.data)), 10)
        self.create_subscription(String, '/sim/dynamic', lambda m: setattr(self, 'dyn', json.loads(m.data)), 10)
        self.tele = self.create_publisher(Twist, '/teleop/cmd_vel', 10)
        self.goal = self.create_publisher(PoseStamped, '/fsd/goal', 10)
        self.req = self.create_publisher(String, '/mode_request', 10)
        self.drv = self.create_publisher(String, '/fsd/driver', 10)

    def odom(self, m):
        q = m.pose.pose.orientation
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, math.atan2(2 * q.w * q.z, 1 - 2 * q.z * q.z))
        self.v = m.twist.twist.linear.x

    def on_mode(self, m):
        p = m.data.split('|')
        self.mode, self.reason = p[0], p[1] if len(p) > 1 else ''

    def spin(self, secs, until=None):
        end = time.time() + secs
        while time.time() < end and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            if until and until():
                return True
        return until() if until else True

    def drive(self, v, w, secs):
        end = time.time() + secs
        while time.time() < end:
            t = Twist(); t.linear.x, t.angular.z = float(v), float(w)
            self.tele.publish(t)
            self.spin(0.1)

    def set_goal(self, x, y):
        g = PoseStamped(); g.header.frame_id = 'map'
        g.pose.position.x, g.pose.position.y = float(x), float(y)
        self.goal.publish(g); self.spin(0.4)

    def request(self, r):
        self.req.publish(String(data=r)); self.spin(0.4)

    def set_driver(self, name):
        self.drv.publish(String(data=name)); self.spin(0.6)

    def counts(self):
        return dict(self.rules['counts']) if self.rules else {}


results = []
def check(name, ok, extra=''):
    results.append(bool(ok))
    print(('PASS' if ok else 'FAIL'), name, extra, flush=True)


rclpy.init()
n = T()
ready = n.spin(20, lambda: all(x is not None for x in (n.pose, n.mode, n.world, n.perception, n.rules, n.dyn)))
check('odom, mode, world, perception, rules and dynamics all arrive', ready)
check('world description has roads, crosswalks and signals', n.world and len(n.world['crosswalks']) == 34
      and sum(s['kind'] == 'signal' for s in n.world['stop_lines']) == 13, '' if not n.world else f"{len(n.world['buildings'])} buildings")
check('signals report a colour', n.dyn and set(n.dyn['signals'].values()) <= {'RED', 'YELLOW', 'GREEN'} and n.dyn['signals'])

# 1. driving manually through the first stop sign without stopping is counted as a violation
before = n.counts()
x0 = n.pose[0]
n.drive(8.0, 0.0, 3.5)
n.drive(0.0, 0.0, 0.1)
check('manual drive moves the car', n.pose[0] > x0 + 8, 'x %.1f -> %.1f' % (x0, n.pose[0]))
check('rolling through a stop sign is counted', n.counts().get('stop_sign', 0) > before.get('stop_sign', 0), str(n.counts()))
n.spin(5, lambda: abs(n.v) < 0.05)
check('releasing the keys brakes the car to a stop', abs(n.v) < 0.1, 'v=%.2f' % n.v)

# 2. FSD refused without a goal
n.request('FSD'); n.spin(0.6)
check('FSD refused without a goal', n.mode == 'MANUAL', 'mode=%s' % n.mode)

# 3. FSD drives a full route legally (signals, stop signs, crosswalks); the dataset recorder watches from topics only
rec_dir = '/tmp/rec'
rec = subprocess.Popen(['ros2', 'run', 'mini_fsd', 'dataset_recorder', '--ros-args', '-p', 'out_dir:=' + rec_dir],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
n.spin(4)
base = n.counts()
n.set_goal(86.0, 10.25)
n.request('FSD')
check('FSD engages with a goal', n.spin(3, lambda: n.mode == 'FSD'), 'mode=%s' % n.mode)
t0 = time.time()
texts = set()
def arrived():
    if n.behavior:
        texts.add(n.behavior.get('text', '').split(' (')[0])
    return n.mode in ('ARRIVED', 'BLOCKED')
n.spin(150, arrived)
d = math.hypot(n.pose[0] - 86.0, n.pose[1] - 10.25)
now = n.counts()
new = {k: now.get(k, 0) - base.get(k, 0) for k in now if now.get(k, 0) != base.get(k, 0)}
check('FSD arrives at the destination', n.mode == 'ARRIVED' and d < 3.0, 'mode=%s dist=%.1f time=%.0fs' % (n.mode, d, time.time() - t0))
check('FSD broke no traffic rules on the way', not new, 'new violations: %s' % new)
check('FSD explained what it was doing', len(texts - {''}) >= 3, str(sorted(texts)))

# 3b. the recorder rebuilt observations + expert labels from topics alone
n.spin(3)
import numpy as np
y_file = os.path.join(rec_dir, 'ros_0_y.npy')
ok = os.path.exists(y_file)
if ok:
    y = np.load(y_file); im = np.load(os.path.join(rec_dir, 'ros_0_imgs.npy'), mmap_mode='r'); sc = np.load(os.path.join(rec_dir, 'ros_0_sc.npy'))
    check('dataset recorder wrote training samples from topics only', len(y) >= 40 and im.shape[1:] == (10, 64, 64) and sc.shape[1] == 5
          and 0.0 <= y[:, 0].min() and y[:, 0].max() <= 1.0 and float(np.asarray(im[:, 1]).max()) > 0, '%d samples, speed label %.1f..%.1f m/s' % (len(y), y[:, 0].min() * 9, y[:, 0].max() * 9))
else:
    check('dataset recorder wrote training samples from topics only', False, 'no file in ' + rec_dir)
rec.terminate()

# 3c. the learned driver, switched on at runtime, drives the same kind of trip
n.drive(0.0, 0.0, 0.2)
n.request('STOP'); n.spin(5, lambda: abs(n.v) < 0.05); n.drive(0.5, 0.0, 0.3); n.drive(0.0, 0.0, 3.0)
n.set_driver('learned')
base_l = n.counts()
n.set_goal(86.0, 10.25) if math.hypot(n.pose[0] - 86.0, n.pose[1] - 10.25) > 20 else n.set_goal(20.0, 10.25)
goal_l = (86.0, 10.25) if math.hypot(n.pose[0] - 86.0, n.pose[1] - 10.25) > 20 else (20.0, 10.25)
n.request('FSD')
moved = n.spin(20, lambda: n.v > 1.0)
check('learned driver engages and drives the car', n.mode == 'FSD' and moved and n.behavior and n.behavior.get('driver') == 'learned',
      'mode=%s v=%.1f driver=%s text=%s' % (n.mode, n.v, (n.behavior or {}).get('driver'), (n.behavior or {}).get('text')))
t1 = time.time()
n.spin(150, lambda: n.mode in ('ARRIVED', 'BLOCKED', 'MANUAL', 'STOPPED'))
dl = math.hypot(n.pose[0] - goal_l[0], n.pose[1] - goal_l[1])
nowl = n.counts()
newl = {k: nowl.get(k, 0) - base_l.get(k, 0) for k in nowl if nowl.get(k, 0) != base_l.get(k, 0)}
check('learned driver reaches the destination', n.mode == 'ARRIVED' and dl < 3.0, 'mode=%s dist=%.1f time=%.0fs' % (n.mode, dl, time.time() - t1))
print('INFO  learned driver rule violations on this trip: %s' % (newl or 'none'), flush=True)
n.set_driver('rules')

# 4. takeover: engage towards a far goal, then touch the controls
n.drive(0.0, 0.0, 0.2)
n.set_goal(20.0, 58.0)
n.request('FSD')
n.spin(6, lambda: n.v > 2.0)
was = n.mode
n.drive(4.0, 0.0, 0.5)
check('driver takeover returns to MANUAL', was == 'FSD' and n.mode == 'MANUAL', 'before=%s after=%s' % (was, n.mode))

# 5. STOP in FSD
n.set_goal(86.0, 10.25); n.request('FSD'); n.spin(4, lambda: n.v > 2.0)
n.request('STOP'); n.spin(6, lambda: abs(n.v) < 0.05)
check('STOP halts the car', n.mode == 'STOPPED' and abs(n.v) < 0.1, 'mode=%s v=%.2f' % (n.mode, n.v))

# 6. a destination nowhere near a road is rejected, not driven to
n.drive(0.0, 0.0, 0.3)
n.set_goal(2.0, 2.0); n.request('FSD'); n.spin(3, lambda: n.mode == 'BLOCKED')
check('destination off the road ends in BLOCKED', n.mode == 'BLOCKED', 'mode=%s reason=%s' % (n.mode, n.reason))

print('%d/%d passed' % (sum(results), len(results)))
sys.exit(0 if all(results) else 1)
