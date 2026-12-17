"""Records (observation, expert action) training samples from ROS topics only.

Works with any simulator or robot that publishes the standard topics, e.g. a future Gazebo 3D world:
    /odom, /scan, /perception, /fsd/route, /fsd/behavior, /mode
It rebuilds exactly the observation the learned driver sees (mini_fsd.bev) and takes the label from the rules-based
driver's decision (v_target, curv in /fsd/behavior). Records while the mode is FSD and the rules driver is in control;
writes training/collect.py-compatible arrays (ros_<n>_imgs/sc/y/ep.npy) when the drive ends.

    ros2 run mini_fsd dataset_recorder --ros-args -p out_dir:=/data
"""
import json
import math
import os

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from mini_fsd import bev
from mini_fsd.vehicle import HALF_LEN, LIDAR_ANGLES, scan_points
from mini_fsd.world import World


class RouteView:
    """The few route fields the observation builder needs, rebuilt from the /fsd/route message."""

    def __init__(self, data):
        self.pts = np.array(data['pts'], dtype=float)
        self.limit = np.array(data['limit'], dtype=float)
        d = np.hypot(*np.diff(self.pts, axis=0).T) if len(self.pts) > 1 else np.zeros(0)
        self.s = np.concatenate([[0.0], np.cumsum(d)])
        self.length = float(self.s[-1])


class RecorderNode(Node):
    def __init__(self):
        super().__init__('dataset_recorder')
        self.declare_parameter('out_dir', '/data')
        self.declare_parameter('noise', True)
        self.out_dir = self.get_parameter('out_dir').value
        os.makedirs(self.out_dir, exist_ok=True)
        self.obs = bev.ObsBuilder(World(), bev.Noise(seed=1) if self.get_parameter('noise').value else None)
        self.pose, self.w, self.points = None, 0.0, np.zeros((0, 2))
        self.perception = {'signals': {}, 'peds': [], 't': 0.0}
        self.route, self.k = None, 0
        self.behavior, self.mode = {}, 'MANUAL'
        self.imgs, self.scs, self.ys = [], [], []
        self.step = 0
        self.n_written = len([f for f in os.listdir(self.out_dir) if f.startswith('ros_') and f.endswith('_y.npy')])
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, 10)
        self.create_subscription(String, '/perception', lambda m: setattr(self, 'perception', json.loads(m.data)), 10)
        self.create_subscription(String, '/fsd/route', self.on_route, 10)
        self.create_subscription(String, '/fsd/behavior', lambda m: setattr(self, 'behavior', json.loads(m.data)), 10)
        self.create_subscription(String, '/mode', self.on_mode, 10)
        self.create_timer(0.1, self.tick)
        self.get_logger().info('recording to %s' % self.out_dir)

    def on_odom(self, m):
        q = m.pose.pose.orientation
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, math.atan2(2 * q.w * q.z, 1 - 2 * q.z * q.z),
                     m.twist.twist.linear.x)
        self.w = m.twist.twist.angular.z

    def on_scan(self, m):
        if self.pose is None or len(m.ranges) != len(LIDAR_ANGLES):
            return
        x, y, yaw, _ = self.pose
        self.points = scan_points(np.array(m.ranges), x + (HALF_LEN - 0.1) * math.cos(yaw),
                                  y + (HALF_LEN - 0.1) * math.sin(yaw), yaw)

    def on_route(self, m):
        data = json.loads(m.data)
        self.route = RouteView(data) if len(data['pts']) > 2 else None
        self.k = 0
        self.obs.reset()

    def on_mode(self, m):
        mode = m.data.split('|')[0]
        if self.mode == 'FSD' and mode != 'FSD':
            self.flush()
        self.mode = mode

    def tick(self):
        if self.mode != 'FSD' or self.route is None or self.pose is None or self.behavior.get('driver') != 'rules':
            return
        info = self.behavior.get('info') or {}
        if 'v_target' not in info or 'curv' not in info:
            return
        x, y, yaw, v = self.pose
        hi = min(len(self.route.pts), self.k + 40)
        d = np.hypot(self.route.pts[self.k:hi, 0] - x, self.route.pts[self.k:hi, 1] - y)
        self.k += int(np.argmin(d))
        t = float(self.perception.get('t', 0.0))
        img, sc = self.obs.build(self.route, self.k, x, y, yaw, v, self.w, t, 0.1, self.perception, self.points)
        if self.step % 2 == 0:                                                   # 5 Hz, like training/collect.py
            self.imgs.append(img); self.scs.append(sc)
            self.ys.append((info['v_target'] / 9.0, max(-1.0, min(1.0, info['curv'] / 0.35))))
        self.step += 1

    def flush(self):
        if len(self.ys) >= 20:
            base = os.path.join(self.out_dir, 'ros_%d' % self.n_written)
            np.save(base + '_imgs.npy', np.stack(self.imgs))
            np.save(base + '_sc.npy', np.stack(self.scs))
            np.save(base + '_y.npy', np.array(self.ys, dtype=np.float32))
            np.save(base + '_ep.npy', np.full(len(self.ys), 100000 + self.n_written))
            self.get_logger().info('wrote %d samples to %s_*.npy' % (len(self.ys), base))
            self.n_written += 1
        self.imgs, self.scs, self.ys, self.step = [], [], [], 0


def main():
    rclpy.init()
    node = RecorderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.flush()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
