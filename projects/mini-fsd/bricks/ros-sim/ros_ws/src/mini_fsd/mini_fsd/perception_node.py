"""Turns the sim's ground truth into what the car can 'see': signal colours and pedestrians in front of it.

Subscribes /odom and /sim/dynamic, publishes /perception (JSON). A camera + detector node would replace this one.
"""
import json
import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String

from mini_fsd.peds import perceive
from mini_fsd.world import World


class PerceptionNode(Node):
    def __init__(self):
        super().__init__('perception_node')
        self.world = World()
        self.pose = None
        self.dyn = None
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(String, '/sim/dynamic', self.on_dyn, 10)
        self.pub = self.create_publisher(String, '/perception', 10)
        self.create_timer(0.1, self.tick)

    def on_odom(self, msg):
        q = msg.pose.pose.orientation
        self.pose = (msg.pose.pose.position.x, msg.pose.pose.position.y,
                     math.atan2(2.0 * q.w * q.z, 1.0 - 2.0 * q.z * q.z))

    def on_dyn(self, msg):
        self.dyn = json.loads(msg.data)

    def tick(self):
        if self.pose is None or self.dyn is None:
            return
        out = perceive(self.world, *self.pose, self.dyn['signals'], self.dyn['peds'], self.dyn['t'])
        self.pub.publish(String(data=json.dumps(out, separators=(',', ':'))))


def main():
    rclpy.init()
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
