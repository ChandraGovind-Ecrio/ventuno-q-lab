"""Simulation core shared by the ROS sim node and the offline closed-loop tests. No ROS imports."""
import math

from mini_fsd.peds import PedSim, perceive
from mini_fsd.rules import RuleChecker
from mini_fsd.vehicle import BODY_R, PED_R, Vehicle, lidar_scan, scan_points
from mini_fsd.world import World


class SimCore:
    def __init__(self, world=None, n_peds=14, seed=3, start=None):
        self.world = world or World()
        self.veh = Vehicle(*(start or self.world.start_pose))
        self.peds = PedSim(self.world, n=n_peds, seed=seed)
        self.rules = RuleChecker(self.world)
        self.t = 0.0
        self.signals = self.world.signal_states(0.0)
        self.ped_snap = self.peds.snapshot()
        self.events = []             # events produced since the last `pop_events()`

    def step(self, cmd_v, cmd_w, dt):
        v = self.veh
        before = (v.x, v.y, v.yaw)
        v.step(cmd_v, cmd_w, dt)
        if v.collides(self.world.grid, v.x, v.y, v.yaw):
            v.x, v.y, v.yaw = before
            v.v = 0.0
            self._add(self.rules.report_collision(self.t, 'building'))
        self.t += dt
        self.peds.step(dt, (v.x, v.y))
        self.ped_snap = self.peds.snapshot()
        for p in self.ped_snap:
            if any(math.hypot(p['x'] - cx, p['y'] - cy) < BODY_R + PED_R for cx, cy in v.body_circles()):
                v.v = 0.0
                self._add(self.rules.report_collision(self.t, 'pedestrian ' + p['id']))
        self.signals = self.world.signal_states(self.t)
        for e in self.rules.update(self.t, dt, v.x, v.y, v.yaw, v.v, self.signals, self.ped_snap):
            self._add(e)

    def _add(self, ev):
        if ev:
            self.events.append(ev)

    def pop_events(self):
        ev, self.events = self.events, []
        return ev

    def sense(self):
        """Lidar + perception for the current state."""
        v = self.veh
        circles = [(p['x'], p['y'], PED_R) for p in self.ped_snap]
        ranges, ox, oy = lidar_scan(self.world.grid, v.x, v.y, v.yaw, circles)
        perc = perceive(self.world, v.x, v.y, v.yaw, self.signals, self.ped_snap, self.t)
        return {'ranges': ranges, 'origin': (ox, oy), 'points': scan_points(ranges, ox, oy, v.yaw), 'perception': perc}
