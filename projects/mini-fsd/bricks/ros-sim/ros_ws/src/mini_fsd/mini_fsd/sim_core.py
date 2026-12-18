"""Simulation core shared by the ROS sim node and the offline closed-loop tests. No ROS imports."""
import math

from mini_fsd.gridmap import GridMap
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
        self.closed = set()          # ids of closed street links
        # own copy of the occupancy grid: closures put barriers in it, the shared World is never changed
        self.grid = GridMap(self.world.grid.occ.copy(), self.world.grid.res)

    # ---- road closures ----------------------------------------------------------
    def set_closure(self, lid, closed):
        """Close or reopen a street link. Returns (changed, message)."""
        if lid not in self.world.links:
            return False, 'there is no street there'
        if closed == (lid in self.closed):
            return False, 'already closed' if closed else 'already open'
        if closed:
            v = self.veh
            problem = self.world.closure_problem(lid, v.x, v.y, v.yaw, abs(v.v))
            if problem:
                return False, 'cannot close: ' + problem
            self.closed.add(lid)
        else:
            self.closed.discard(lid)
        self._build_barriers()
        return True, 'road closed' if closed else 'road reopened'

    def _build_barriers(self):
        g, res = self.grid, self.grid.res
        g.occ[:, :] = self.world.grid.occ
        for lid in self.closed:
            for x0, y0, x1, y1 in self.world.barrier_rects(lid):
                g.occ[int(y0 / res):int(math.ceil(y1 / res)), int(x0 / res):int(math.ceil(x1 / res))] = True

    def _hit_name(self):
        """What the car has just driven into (for the rule log)."""
        v = self.veh
        for lid in self.closed:
            for x0, y0, x1, y1 in self.world.barrier_rects(lid):
                if x0 - 3.0 <= v.x <= x1 + 3.0 and y0 - 3.0 <= v.y <= y1 + 3.0:
                    return 'road barrier'
        return 'building'

    def step(self, cmd_v, cmd_w, dt):
        v = self.veh
        before = (v.x, v.y, v.yaw)
        v.step(cmd_v, cmd_w, dt)
        if v.collides(self.grid, v.x, v.y, v.yaw):
            v.x, v.y, v.yaw = before
            v.v = 0.0
            self._add(self.rules.report_collision(self.t, self._hit_name()))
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
        ranges, ox, oy = lidar_scan(self.grid, v.x, v.y, v.yaw, circles)
        perc = perceive(self.world, v.x, v.y, v.yaw, self.signals, self.ped_snap, self.t)
        return {'ranges': ranges, 'origin': (ox, oy), 'points': scan_points(ranges, ox, oy, v.yaw), 'perception': perc}
