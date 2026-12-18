"""ROS wrapper around the drivers: the rules-based Driver (lane routing, speed planning, traffic behaviours) and the
learned policy (LearnedDriver). Pick one at any time with /fsd/driver ("rules" | "learned").

Idle until /fsd/enable is true and a /fsd/goal exists. Publishes /fsd/cmd_vel, /fsd/path (the route),
/fsd/status ("ACTIVE|<text>", "ARRIVED|", "BLOCKED|<why>") and /fsd/behavior (JSON for the UI).
"""
import json
import math
import os

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String

from mini_fsd.behavior import Driver
from mini_fsd.learned import LearnedDriver, PolicyNet
from mini_fsd.vehicle import HALF_LEN, LIDAR_ANGLES, scan_points
from mini_fsd.world import World


class FsdNode(Node):
    def __init__(self):
        super().__init__('fsd_node')
        self.declare_parameter('latency_comp', 0.1)   # s: the learned policy sees the pose this far ahead (command + sensing delay)
        self.world = World()
        self.drivers = {'rules': Driver(self.world)}
        self.driver_name = 'rules'
        self.driver = self.drivers['rules']
        self.pose = None            # x, y, yaw, v
        self.yaw_rate = 0.0
        self.points = np.zeros((0, 2))
        self.perception = {'signals': {}, 'peds': []}
        self.goal = None
        self.enabled = False
        self.closed = frozenset()   # closed street links, from the sim
        self.notice, self.notice_until = '', 0.0
        self.last = self.get_clock().now()

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, 10)
        self.create_subscription(String, '/perception', self.on_perception, 10)
        self.create_subscription(PoseStamped, '/fsd/goal', self.on_goal, 10)
        self.create_subscription(Bool, '/fsd/enable', self.on_enable, 10)
        self.create_subscription(String, '/fsd/driver', self.on_driver, 10)
        self.create_subscription(String, '/closures', self.on_closures, latched)
        self.cmd_pub = self.create_publisher(Twist, '/fsd/cmd_vel', 10)
        self.path_pub = self.create_publisher(Path, '/fsd/path', latched)
        self.status_pub = self.create_publisher(String, '/fsd/status', 10)
        self.beh_pub = self.create_publisher(String, '/fsd/behavior', 10)
        self.route_pub = self.create_publisher(String, '/fsd/route', latched)     # full route + limits, for recorders
        self.create_timer(0.05, self.tick)

    # ---- inputs ----------------------------------------------------------
    def on_odom(self, msg):
        q = msg.pose.pose.orientation
        self.pose = (msg.pose.pose.position.x, msg.pose.pose.position.y,
                     math.atan2(2.0 * q.w * q.z, 1.0 - 2.0 * q.z * q.z), msg.twist.twist.linear.x)
        self.yaw_rate = msg.twist.twist.angular.z

    def on_scan(self, msg):
        if self.pose is None:
            return
        x, y, yaw, _ = self.pose
        r = np.array(msg.ranges)
        if len(r) != len(LIDAR_ANGLES):
            return
        ox, oy = x + (HALF_LEN - 0.1) * math.cos(yaw), y + (HALF_LEN - 0.1) * math.sin(yaw)
        self.points = scan_points(r, ox, oy, yaw)

    def on_perception(self, msg):
        self.perception = json.loads(msg.data)

    def on_goal(self, msg):
        self.goal = (msg.pose.position.x, msg.pose.position.y)
        if self.enabled:
            self.plan()

    def on_enable(self, msg):
        if msg.data and not self.enabled:
            self.enabled = True
            self.plan()
        elif not msg.data:
            self.enabled = False
            self.driver.route = None
            self.publish_path(None)
            self.publish_route_json()
            self.cmd_pub.publish(Twist())

    def on_driver(self, msg):
        name = msg.data.strip().lower()
        if name == self.driver_name or name not in ('rules', 'learned'):
            return
        if name not in self.drivers:
            path = os.path.join(get_package_share_directory('mini_fsd'), 'weights', 'fsd_policy.npz')
            try:
                self.drivers['learned'] = LearnedDriver(self.world, PolicyNet.load(path),
                                                        latency_comp=self.get_parameter('latency_comp').value)
            except Exception as e:          # no trained model shipped, or one for a different observation spec
                self.get_logger().error('cannot load the learned policy: %s' % e)
                if self.enabled:
                    self.status('BLOCKED', 'learned model unavailable')
                return
        self.driver_name, self.driver = name, self.drivers[name]
        self.driver.set_closed(self.closed)
        self.get_logger().info('driver: %s' % name)
        if self.enabled:
            self.plan()

    def on_closures(self, msg):
        closed = frozenset(json.loads(msg.data)['closed'])
        if closed == self.closed:
            return
        self.closed = closed
        for d in self.drivers.values():
            d.set_closed(closed)
        if not self.enabled or self.pose is None or self.driver.route is None:
            return
        x, y, yaw, _ = self.pose
        state, why = self.driver.reroute(x, y, yaw)
        if state == 'unchanged':
            return
        self.get_logger().info('%s: %s' % (state, why))
        if state == 'blocked':
            self.publish_path(None)
            self.publish_route_json()
            self.status('BLOCKED', why)
            return
        self.notice = why
        self.notice_until = self.get_clock().now().nanoseconds * 1e-9 + 4.0
        self.publish_path(self.driver.route.pts)
        self.publish_route_json()

    # ---- planning ---------------------------------------------------------
    def plan(self):
        if self.pose is None or self.goal is None:
            self.status('BLOCKED', 'no pose or goal yet')
            return
        x, y, yaw, _ = self.pose
        ok, msg = self.driver.plan(x, y, yaw, self.goal)
        if not ok:
            self.publish_path(None)
            self.publish_route_json()
            self.status('BLOCKED', msg)
            return
        self.get_logger().info('planned: ' + msg)
        self.publish_path(self.driver.route.pts)
        self.publish_route_json()

    def publish_route_json(self):
        r = self.driver.route
        data = {'pts': [[round(float(x), 2), round(float(y), 2)] for x, y in r.pts],
                'limit': [round(float(v), 1) for v in r.limit]} if r is not None else {'pts': [], 'limit': []}
        self.route_pub.publish(String(data=json.dumps(data, separators=(',', ':'))))

    def publish_path(self, pts):
        m = Path()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        if pts is not None:
            for x, y in pts[::3]:
                p = PoseStamped()
                p.header = m.header
                p.pose.position.x, p.pose.position.y = float(x), float(y)
                p.pose.orientation.w = 1.0
                m.poses.append(p)
        self.path_pub.publish(m)

    def status(self, state, why=''):
        self.status_pub.publish(String(data='%s|%s' % (state, why)))
        self.beh_pub.publish(String(data=json.dumps({'status': state, 'text': why, 'info': {}, 'driver': self.driver_name})))

    # ---- control loop -------------------------------------------------------
    def tick(self):
        now = self.get_clock().now()
        dt = min(0.2, max(0.005, (now - self.last).nanoseconds * 1e-9))
        self.last = now
        if not self.enabled or self.pose is None:
            return
        if self.driver.route is None:
            self.cmd_pub.publish(Twist())
            return
        x, y, yaw, v = self.pose
        t = self.perception.get('t', now.nanoseconds * 1e-9)
        out = self.driver.update(t, dt, x, y, yaw, v, self.perception, self.points, self.yaw_rate)
        if out['status'] == 'ACTIVE' and now.nanoseconds * 1e-9 < self.notice_until:
            out['text'] = self.notice
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = float(out['cmd_v']), float(out['cmd_w'])
        self.cmd_pub.publish(cmd)
        self.status_pub.publish(String(data='%s|%s' % (out['status'], out['text'] if out['status'] != 'ACTIVE' else '')))
        self.beh_pub.publish(String(data=json.dumps({'status': out['status'], 'text': out['text'], 'info': out['info'], 'driver': self.driver_name})))


def main():
    rclpy.init()
    node = FsdNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
