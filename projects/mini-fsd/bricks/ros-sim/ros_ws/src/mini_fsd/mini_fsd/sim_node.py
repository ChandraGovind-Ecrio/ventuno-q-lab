"""ROS wrapper around SimCore: a car in a small city with signals, stop signs and pedestrians.

Subscribes /cmd_vel. Publishes /odom /scan /tf, latched /world (JSON), /sim/dynamic (signal colours + pedestrians, JSON)
and /rules (violation counts + latest events, JSON).
"""
import json
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Quaternion, TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster

from mini_fsd.sim_core import SimCore
from mini_fsd.vehicle import LIDAR_ANGLES, LIDAR_RANGE


def yaw_to_quat(yaw):
    return Quaternion(x=0.0, y=0.0, z=math.sin(yaw / 2.0), w=math.cos(yaw / 2.0))


class SimNode(Node):
    def __init__(self):
        super().__init__('sim_node')
        self.declare_parameter('n_peds', 14)
        self.declare_parameter('ped_seed', 3)
        self.sim = SimCore(n_peds=self.get_parameter('n_peds').value, seed=self.get_parameter('ped_seed').value)
        self.world_json = json.dumps(self.sim.world.to_json(), separators=(',', ':'))
        self.cmd = (0.0, 0.0)
        self.cmd_time = self.get_clock().now()
        self.last = self.get_clock().now()

        self.create_subscription(Twist, '/cmd_vel', self.on_cmd, 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.scan_pub = self.create_publisher(LaserScan, '/scan', 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.world_pub = self.create_publisher(String, '/world', latched)
        self.dyn_pub = self.create_publisher(String, '/sim/dynamic', 10)
        self.rules_pub = self.create_publisher(String, '/rules', 10)
        self.tf = TransformBroadcaster(self)
        self.closures_pub = self.create_publisher(String, '/closures', latched)
        self.create_subscription(String, '/closures/set', self.on_closure, 10)
        self.note, self.seq = '', 0

        self.create_timer(0.05, self.step)            # 20 Hz physics
        self.create_timer(0.1, self.publish_sensors)  # 10 Hz lidar + ground-truth dynamics
        self.create_timer(0.5, self.publish_rules)
        self.create_timer(5.0, self.publish_world)    # re-latch for late joiners
        self.publish_world()
        self.publish_closures()
        self.create_timer(2.0, self.publish_closures)
        v = self.sim.veh
        self.get_logger().info('city sim ready: %.0f x %.0f m, start (%.1f, %.1f)' % (
            self.sim.world.W, self.sim.world.H, v.x, v.y))

    def on_cmd(self, msg):
        self.cmd = (msg.linear.x, msg.angular.z)
        self.cmd_time = self.get_clock().now()

    def on_closure(self, msg):
        """{"id": "L00E", "closed": true|false} or {"reopen_all": true}."""
        try:
            req = json.loads(msg.data)
            if req.get('reopen_all'):
                for lid in list(self.sim.closed):
                    self.sim.set_closure(lid, False)
                note = 'all roads reopened'
            else:
                note = self.sim.set_closure(str(req['id']), bool(req['closed']))[1]
        except (ValueError, KeyError, TypeError, AttributeError):
            self.get_logger().warn('bad closure request: %s' % msg.data)
            return
        self.note, self.seq = note, self.seq + 1
        self.get_logger().info('closures %s (%s)' % (sorted(self.sim.closed), note))
        self.publish_closures()

    def publish_closures(self):
        data = {'closed': sorted(self.sim.closed), 'note': self.note, 'seq': self.seq}
        self.closures_pub.publish(String(data=json.dumps(data, separators=(',', ':'))))

    def step(self):
        now = self.get_clock().now()
        dt = min(0.1, max(0.005, (now - self.last).nanoseconds * 1e-9))
        self.last = now
        age = (now - self.cmd_time).nanoseconds * 1e-9
        v, w = self.cmd if age < 0.5 else (0.0, 0.0)
        self.sim.step(v, w, dt)
        for ev in self.sim.pop_events():
            self.get_logger().warn('RULE: %s' % ev['text'])
            self.publish_rules()
        self.publish_odom(now.to_msg())

    def publish_odom(self, stamp):
        car = self.sim.veh
        o = Odometry()
        o.header.stamp = stamp
        o.header.frame_id = 'odom'
        o.child_frame_id = 'base_link'
        o.pose.pose.position.x, o.pose.pose.position.y = car.x, car.y
        o.pose.pose.orientation = yaw_to_quat(car.yaw)
        o.twist.twist.linear.x = car.v
        o.twist.twist.angular.z = car.w
        self.odom_pub.publish(o)
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, 'odom', 'base_link'
        t.transform.translation.x, t.transform.translation.y = car.x, car.y
        t.transform.rotation = yaw_to_quat(car.yaw)
        m = TransformStamped()
        m.header.stamp, m.header.frame_id, m.child_frame_id = stamp, 'map', 'odom'
        m.transform.rotation.w = 1.0
        self.tf.sendTransform([t, m])

    def publish_sensors(self):
        sn = self.sim.sense()
        s = LaserScan()
        s.header.stamp = self.get_clock().now().to_msg()
        s.header.frame_id = 'base_link'
        s.angle_min, s.angle_max = float(LIDAR_ANGLES[0]), float(LIDAR_ANGLES[-1])
        s.angle_increment = float(LIDAR_ANGLES[1] - LIDAR_ANGLES[0])
        s.range_min, s.range_max = 0.05, float(LIDAR_RANGE)
        s.ranges = sn['ranges'].astype(float).tolist()
        self.scan_pub.publish(s)
        dyn = {'t': round(self.sim.t, 2), 'signals': self.sim.signals,
               'peds': [{k: (round(p[k], 2) if isinstance(p[k], float) else p[k]) for k in
                         ('id', 'x', 'y', 'vx', 'vy', 'state')} for p in self.sim.ped_snap]}
        self.dyn_pub.publish(String(data=json.dumps(dyn, separators=(',', ':'))))

    def publish_rules(self):
        r, car = self.sim.rules, self.sim.veh
        payload = {'counts': r.counts, 'events': r.events, 'limit': self.sim.world.limit_at(car.x, car.y)}
        self.rules_pub.publish(String(data=json.dumps(payload, separators=(',', ':'))))

    def publish_world(self):
        self.world_pub.publish(String(data=self.world_json))


def main():
    rclpy.init()
    node = SimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
