"""Car model and sensors for the sim. Pure python/numpy."""
import math

import numpy as np

WHEELBASE = 2.5
HALF_LEN = 2.1          # reference point is the body centre; the car is 4.2 m long, 1.8 m wide
HALF_W = 0.9
BODY_R = 0.95           # three circles (front, centre, rear) approximate the body for collisions
BODY_OFFSETS = (-1.3, 0.0, 1.3)
A_ACC, A_BRAKE = 2.5, 5.0   # m/s^2
DELTA_MAX = 0.65            # rad (37 deg), max steering angle -> 3.3 m minimum turning radius
V_MAX, V_REV = 10.0, -3.0

LIDAR_RAYS = 180
LIDAR_RANGE = 30.0
LIDAR_ANGLES = np.linspace(-math.pi / 2, math.pi / 2, LIDAR_RAYS)   # front half-plane, 1 degree apart
PED_R = 0.35


class Vehicle:
    def __init__(self, x, y, yaw):
        self.x, self.y, self.yaw, self.v, self.w = x, y, yaw, 0.0, 0.0

    def step(self, cmd_v, cmd_w, dt):
        """Acceleration-limited speed, steering-limited yaw rate (a car cannot turn on the spot)."""
        dv = max(-A_BRAKE * dt, min(A_ACC * dt, cmd_v - self.v))
        self.v = max(V_REV, min(V_MAX, self.v + dv))
        max_w = abs(self.v) * math.tan(DELTA_MAX) / WHEELBASE
        w = max(-max_w, min(max_w, cmd_w))
        self.x += self.v * math.cos(self.yaw + w * dt / 2) * dt
        self.y += self.v * math.sin(self.yaw + w * dt / 2) * dt
        self.yaw = math.atan2(math.sin(self.yaw + w * dt), math.cos(self.yaw + w * dt))
        self.w = w

    def body_circles(self, x=None, y=None, yaw=None):
        x, y, yaw = self.x if x is None else x, self.y if y is None else y, self.yaw if yaw is None else yaw
        return [(x + o * math.cos(yaw), y + o * math.sin(yaw)) for o in BODY_OFFSETS]

    def collides(self, grid, x, y, yaw):
        return any(grid.circle_collides(cx, cy, BODY_R) for cx, cy in self.body_circles(x, y, yaw))


def lidar_scan(grid, x, y, yaw, ped_circles):
    """180-degree forward lidar mounted on the front bumper. Returns (ranges, origin_x, origin_y)."""
    from mini_fsd.gridmap import raycast_circles
    ox, oy = x + (HALF_LEN - 0.1) * math.cos(yaw), y + (HALF_LEN - 0.1) * math.sin(yaw)
    r = grid.raycast(ox, oy, yaw, LIDAR_ANGLES, LIDAR_RANGE)
    r = np.minimum(r, raycast_circles(ox, oy, yaw, LIDAR_ANGLES, ped_circles, LIDAR_RANGE))
    return r, ox, oy


def scan_points(ranges, ox, oy, yaw):
    """World coordinates of the lidar returns that actually hit something."""
    m = ranges < LIDAR_RANGE - 0.05
    a = yaw + LIDAR_ANGLES[m]
    return np.stack([ox + ranges[m] * np.cos(a), oy + ranges[m] * np.sin(a)], axis=1)
