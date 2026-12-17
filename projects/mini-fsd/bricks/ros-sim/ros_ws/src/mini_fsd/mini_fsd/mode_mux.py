"""Single owner of the driving mode and of /cmd_vel.

MANUAL  : forwards /teleop/cmd_vel (zero after a 300 ms deadman timeout)
FSD     : forwards /fsd/cmd_vel; any non-zero teleop command takes over -> MANUAL
ARRIVED / BLOCKED : set by fsd_node; robot stopped until the driver acts
STOPPED : set by a STOP request; robot stopped until the driver acts
"""
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from rclpy.node import Node
from std_msgs.msg import Bool, String

DEADMAN_S = 0.3
EPS = 1e-3


class ModeMux(Node):
    def __init__(self):
        super().__init__('mode_mux')
        self.mode = 'MANUAL'
        self.has_goal = False
        self.teleop = (0.0, 0.0)
        self.teleop_time = None
        self.fsd = (0.0, 0.0)
        self.reason = ''

        self.create_subscription(Twist, '/teleop/cmd_vel', self.on_teleop, 10)
        self.create_subscription(Twist, '/fsd/cmd_vel', self.on_fsd_cmd, 10)
        self.create_subscription(PoseStamped, '/fsd/goal', self.on_goal, 10)
        self.create_subscription(String, '/mode_request', self.on_request, 10)
        self.create_subscription(String, '/fsd/status', self.on_fsd_status, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.mode_pub = self.create_publisher(String, '/mode', 10)
        self.enable_pub = self.create_publisher(Bool, '/fsd/enable', 10)
        self.create_timer(0.05, self.tick)
        self.create_timer(0.5, self.publish_mode)  # heartbeat so late joiners learn the mode
        self.publish_mode()

    # ---- state ---------------------------------------------------------
    def set_mode(self, mode, reason=''):
        if mode == self.mode and reason == self.reason:
            return
        self.get_logger().info('mode %s -> %s %s' % (self.mode, mode, reason))
        left_fsd = self.mode == 'FSD' and mode != 'FSD'
        self.mode, self.reason = mode, reason
        if left_fsd:
            self.has_goal = False  # a goal is consumed when FSD ends
            self.enable_pub.publish(Bool(data=False))
        elif mode == 'FSD':
            self.enable_pub.publish(Bool(data=True))
        self.publish_mode()

    def publish_mode(self):
        self.mode_pub.publish(String(data='%s|%s|%d' % (self.mode, self.reason, int(self.has_goal))))

    # ---- inputs --------------------------------------------------------
    def on_teleop(self, msg):
        self.teleop = (msg.linear.x, msg.angular.z)
        self.teleop_time = self.get_clock().now()
        if abs(msg.linear.x) > EPS or abs(msg.angular.z) > EPS:
            if self.mode != 'MANUAL':
                self.set_mode('MANUAL', 'driver takeover' if self.mode == 'FSD' else '')

    def on_fsd_cmd(self, msg):
        self.fsd = (msg.linear.x, msg.angular.z)

    def on_goal(self, msg):
        self.has_goal = True
        self.publish_mode()

    def on_request(self, msg):
        req = msg.data.strip().upper()
        if req == 'FSD':
            if self.has_goal:
                self.set_mode('FSD')
            else:
                self.reason = 'set a goal first'
                self.publish_mode()
                self.reason = ''
        elif req == 'MANUAL':
            self.set_mode('MANUAL')
        elif req == 'STOP':
            self.set_mode('STOPPED')

    def on_fsd_status(self, msg):
        if self.mode != 'FSD':
            return
        status = msg.data.split('|')[0]
        if status in ('ARRIVED', 'BLOCKED'):
            self.set_mode(status, msg.data.partition('|')[2])

    # ---- output --------------------------------------------------------
    def tick(self):
        out = Twist()
        if self.mode == 'MANUAL':
            fresh = self.teleop_time is not None and \
                (self.get_clock().now() - self.teleop_time).nanoseconds * 1e-9 < DEADMAN_S
            if fresh:
                out.linear.x, out.angular.z = self.teleop
        elif self.mode == 'FSD':
            out.linear.x, out.angular.z = self.fsd
        self.cmd_pub.publish(out)


def main():
    rclpy.init()
    node = ModeMux()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.cmd_pub.publish(Twist())
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
