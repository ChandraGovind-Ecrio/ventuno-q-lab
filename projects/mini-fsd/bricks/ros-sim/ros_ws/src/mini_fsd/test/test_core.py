"""Unit tests for the ROS-free core: world, vehicle, pedestrians, perception, rules, driver (closed loop)."""
import math
import random
import unittest

import numpy as np

from mini_fsd import peds as peds_mod
from mini_fsd import rules as rules_mod
from mini_fsd import vehicle as veh_mod
from mini_fsd import world as world_mod
from mini_fsd.behavior import Driver
from mini_fsd.closedloop import drive
from mini_fsd.sim_core import SimCore
from mini_fsd.world import DIRS, World, lane_pt

W = World()


class WorldTests(unittest.TestCase):
    def test_layout_counts(self):
        self.assertEqual(len(world_mod.XS) * len(world_mod.YS), 12)
        self.assertEqual(sum(c == 'signal' for c in W.control.values()), 4)
        self.assertEqual(len(W.crosswalks), 34)                   # one per road leg
        self.assertEqual(len(W.stop_lines), 34)                   # one per arriving lane
        # 4 signalised intersections: one 4-way (4 arriving lanes) and three T-junctions (3 each)
        self.assertEqual(sum(s['kind'] == 'signal' for s in W.stop_lines), 13)

    def test_lanes_are_free_and_buildings_solid(self):
        for e in W.edges:
            for x, y in e.pts[::4]:
                self.assertFalse(W.grid.is_occupied(x, y), (e.key, x, y))
        for x0, y0, x1, y1, _ in W.buildings:
            self.assertTrue(W.grid.is_occupied((x0 + x1) / 2, (y0 + y1) / 2))
        self.assertTrue(W.grid.is_occupied(-1.0, 5.0))

    def test_turn_radius_is_drivable(self):
        r = veh_mod.WHEELBASE / math.tan(veh_mod.DELTA_MAX)
        for e in W.edges:
            if e.kind in ('left', 'right'):
                d = np.diff(e.pts, axis=0)
                yaw = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
                k = np.abs(np.diff(yaw)) / np.hypot(d[:-1, 0], d[:-1, 1])
                self.assertLess(k.max(), 0.9 / r, (e.key, 1 / k.max()))   # >= 10% margin over the car's limit

    def test_every_lane_is_reachable_from_start(self):
        sx, sy, syaw = W.start_pose
        start = W.locate(sx, sy, syaw)[:2]
        for e in W.edges:
            self.assertIsNotNone(W.route(start, (e.idx, len(e.pts) // 2)), e.key)

    def test_locate_prefers_the_lane_we_face(self):
        x, y = lane_pt(1, 1, 'E', -12.0)
        e_fwd, _, d = W.locate(x, y, 0.0)
        e_back, _, _ = W.locate(x, y, math.pi)
        self.assertLess(d, 0.1)
        self.assertNotEqual(e_fwd, e_back)

    def test_signals_never_green_both_ways(self):
        for (i, j) in world_mod.SIGNAL_INTERSECTIONS:
            seen_all_red = False
            for k in range(0, 600):
                t = k * 0.1
                ew, ns = W.signal_state(i, j, 'E', t), W.signal_state(i, j, 'N', t)
                self.assertFalse(ew != 'RED' and ns != 'RED', (i, j, t, ew, ns))
                self.assertEqual(ew, W.signal_state(i, j, 'W', t))
                seen_all_red |= ew == 'RED' and ns == 'RED'
            self.assertTrue(seen_all_red)

    def test_json_is_serialisable(self):
        import json
        self.assertGreater(len(json.dumps(W.to_json())), 1000)


class VehicleTests(unittest.TestCase):
    def test_acceleration_and_braking_limits(self):
        v = veh_mod.Vehicle(0, 0, 0)
        v.step(9.0, 0.0, 1.0)
        self.assertAlmostEqual(v.v, veh_mod.A_ACC, places=3)
        for _ in range(40):
            v.step(9.0, 0.0, 0.1)
        self.assertAlmostEqual(v.v, 9.0, places=3)
        v.step(0.0, 0.0, 0.1)
        self.assertAlmostEqual(v.v, 9.0 - veh_mod.A_BRAKE * 0.1, places=3)

    def test_cannot_turn_on_the_spot_and_steering_is_limited(self):
        v = veh_mod.Vehicle(0, 0, 0)
        v.step(0.0, 2.0, 0.1)
        self.assertEqual(v.yaw, 0.0)
        v.v = 5.0
        v.step(5.0, 5.0, 0.1)
        self.assertLessEqual(abs(v.w), 5.0 * math.tan(veh_mod.DELTA_MAX) / veh_mod.WHEELBASE + 1e-9)

    def test_lidar_sees_building_and_pedestrian(self):
        x, y = lane_pt(0, 0, 'E', 15.0)                      # open road, bumper at x + 2
        r, ox, _ = veh_mod.lidar_scan(W.grid, x, y, 0.0, [])
        self.assertEqual(r.max(), veh_mod.LIDAR_RANGE)         # nothing within 30 m dead ahead
        mid = len(r) // 2
        self.assertEqual(r[mid], veh_mod.LIDAR_RANGE)
        r2, _, _ = veh_mod.lidar_scan(W.grid, x, y, 0.0, [(x + 8.0, y, veh_mod.PED_R)])
        self.assertAlmostEqual(r2[mid], (x + 8.0 - ox) - veh_mod.PED_R, delta=0.15)
        r3, _, oy = veh_mod.lidar_scan(W.grid, x, y, math.pi / 2, [])      # facing the first block's building
        self.assertAlmostEqual(r3[mid], (12.0 + world_mod.HALF + world_mod.SIDEWALK) - oy, delta=0.4)


class PedTests(unittest.TestCase):
    def test_pedestrians_arrive_cross_and_leave_within_bounds(self):
        ps = peds_mod.PedSim(W, n=6, seed=1)
        crossed, absent, waited = set(), 0, 0
        for _ in range(int(120 / 0.05)):
            ps.step(0.05)
            for p in ps.peds:
                self.assertLessEqual(abs(p['u']), world_mod.CW_PED_HALF + 1e-6)
                crossed |= {p['id']} if p['state'] == 'cross' else set()
                absent += p['state'] == 'absent'
                waited += p['state'] == 'wait'
        self.assertGreaterEqual(len(crossed), 4)
        self.assertGreater(absent, 0)                       # they leave after crossing...
        self.assertGreater(waited, 0)                       # ...and others arrive and wait at the kerb
        self.assertTrue(all(p['id'] not in [q['id'] for q in ps.snapshot()] for p in ps.peds if p['state'] == 'absent'))

    def test_pedestrians_do_not_appear_next_to_the_car(self):
        ps = peds_mod.PedSim(W, n=14, seed=2)
        car = next(c for c in W.crosswalks)                 # car parked on a crosswalk
        for _ in range(int(60 / 0.05)):
            ps.step(0.05, (car['cx'], car['cy']))
        for p in ps.peds:
            if p['cw'] is car:
                self.assertEqual(p['state'], 'absent')

    def test_signal_visible_only_for_my_approach(self):
        x, y = lane_pt(1, 1, 'E', -15.0)
        sig = W.signal_states(0.0)
        p = peds_mod.perceive(W, x, y, 0.0, sig, [], 0.0)
        self.assertIn('I11E', p['signals'])
        self.assertNotIn('I11N', p['signals'])     # cross-street head faces the other way
        self.assertNotIn('I11W', p['signals'])

    def test_pedestrians_out_of_view_are_not_reported(self):
        x, y = lane_pt(1, 1, 'E', -15.0)
        ped = [{'id': 'a', 'x': x + 10, 'y': y, 'vx': 0, 'vy': 0}, {'id': 'b', 'x': x - 10, 'y': y, 'vx': 0, 'vy': 0}]
        ids = [q['id'] for q in peds_mod.perceive(W, x, y, 0.0, W.signal_states(0.0), ped, 0.0)['peds']]
        self.assertEqual(ids, ['a'])


def _drive_over(line, speed, signals, rc, yaw_axis='E', start=-8.0, stop=2.0, peds=()):
    """Move a car along the approach lane through a stop line at constant `speed`, feeding the rule checker."""
    d = DIRS[line['d']]
    yaw = line['yaw']
    t, s = 0.0, start
    while s < stop:
        # front bumper at s metres from the line -> centre 2.1 m behind
        cx, cy = line['x'] + d[0] * (s - veh_mod.HALF_LEN), line['y'] + d[1] * (s - veh_mod.HALF_LEN)
        rc.update(t, 0.05, cx, cy, yaw, speed, signals, list(peds))
        s += speed * 0.05
        t += 0.05
    return rc.counts


class RuleTests(unittest.TestCase):
    def line(self, kind):
        return next(s for s in W.stop_lines if s['kind'] == kind and s['d'] == 'E')

    def test_red_light_counts_once_and_green_does_not(self):
        sl = self.line('signal')
        red = _drive_over(sl, 5.0, {sl['id']: 'RED'}, rules_mod.RuleChecker(W))
        self.assertEqual(red['red_light'], 1)
        green = _drive_over(sl, 5.0, {sl['id']: 'GREEN'}, rules_mod.RuleChecker(W))
        self.assertEqual(green['red_light'], 0)
        yellow = _drive_over(sl, 5.0, {sl['id']: 'YELLOW'}, rules_mod.RuleChecker(W))
        self.assertEqual(yellow['red_light'], 0)

    def test_rolling_a_stop_sign_counts_but_stopping_does_not(self):
        sl = self.line('stop')
        self.assertEqual(_drive_over(sl, 3.0, {}, rules_mod.RuleChecker(W))['stop_sign'], 1)
        rc = rules_mod.RuleChecker(W)
        d, yaw, t = DIRS['E'], sl['yaw'], 0.0
        for s in list(np.arange(-8, -0.4, 0.2)) + [-0.4] * 40 + list(np.arange(-0.4, 2, 0.05)):
            v = 0.0 if abs(s + 0.4) < 1e-9 else 1.5
            rc.update(t, 0.05, sl['x'] + (s - veh_mod.HALF_LEN), sl['y'], yaw, v, {}, [])
            t += 0.05
        self.assertEqual(rc.counts['stop_sign'], 0)

    def test_a_car_placed_past_the_line_has_not_crossed_it(self):
        sl = self.line('signal')
        rc = rules_mod.RuleChecker(W)
        d = DIRS[sl['d']]
        rc.update(0.0, 0.05, sl['x'] + d[0] * 1.0, sl['y'] + d[1] * 1.0, sl['yaw'], 5.0, {sl['id']: 'RED'}, [])
        self.assertEqual(rc.counts['red_light'], 0)

    def test_failing_to_yield_in_a_crosswalk(self):
        cw = W.crosswalks[0]
        ped = {'id': 'p', 'x': cw['cx'], 'y': cw['cy'], 'vx': 0, 'vy': 0}
        rc = rules_mod.RuleChecker(W)
        fx, fy = cw['cx'] - cw['wx'] * veh_mod.HALF_LEN, cw['cy'] - cw['wy'] * veh_mod.HALF_LEN
        # car whose front bumper is inside the crosswalk, lane-aligned with the pedestrian, moving
        rc.update(0.0, 0.05, fx + 0.0, fy + 0.0, math.atan2(cw['wy'], cw['wx']), 3.0, {}, [ped])
        self.assertEqual(rc.counts['yield'], 1)
        rc2 = rules_mod.RuleChecker(W)
        far = dict(ped, x=cw['cx'] + cw['ax'] * 3.4, y=cw['cy'] + cw['ay'] * 3.4)   # far side of the road
        rc2.update(0.0, 0.05, fx, fy, math.atan2(cw['wy'], cw['wx']), 3.0, {}, [far])
        self.assertEqual(rc2.counts['yield'], 0)

    def test_speeding_and_leaving_the_road(self):
        rc = rules_mod.RuleChecker(W)
        x, y = lane_pt(0, 0, 'E', 15.0)
        for k in range(60):
            rc.update(k * 0.05, 0.05, x, y, 0.0, 12.0, {}, [])
        self.assertEqual(rc.counts['speeding'], 1)
        rc = rules_mod.RuleChecker(W)
        for k in range(60):
            rc.update(k * 0.05, 0.05, 20.0, 22.0, 0.0, 0.0, {}, [])   # inside a building block
        self.assertEqual(rc.counts['off_road'], 1)


class DriverTests(unittest.TestCase):
    def test_routes_arrive_with_no_violations(self):
        for goal in (lane_pt(3, 0, 'E', -12), lane_pt(1, 2, 'N', -12)):
            sim = SimCore(W)
            r = drive(sim, goal, max_t=200)
            self.assertEqual(r['result'], 'ARRIVED', r)
            self.assertEqual(sum(sim.rules.counts.values()), 0, (sim.rules.counts, sim.rules.events))

    def test_stops_at_stop_signs_and_waits_the_dwell_time(self):
        sim = SimCore(W, n_peds=0)
        r = drive(sim, lane_pt(2, 1, 'E', 10), max_t=200)
        self.assertEqual(r['result'], 'ARRIVED')
        stops = [f for f in r['driver'].route.features if f['type'] == 'stop']
        self.assertTrue(stops)
        self.assertTrue(all(f['released'] for f in stops if f['passed']))
        self.assertTrue(all(f['dwell'] >= 2.0 for f in stops if f['passed']))

    def test_holds_at_red_then_goes_on_green(self):
        w = World()
        state = {'colour': 'RED'}
        w.signal_state = lambda i, j, d, t: state['colour'] if (i, j) == (1, 1) else 'GREEN'
        sim = SimCore(w, n_peds=0, start=(*lane_pt(0, 1, 'E', world_mod.NODE_R + 6.0), 0.0))
        goal = lane_pt(1, 1, 'E', 12)
        d = Driver(w)
        v = sim.veh
        self.assertTrue(d.plan(v.x, v.y, v.yaw, goal)[0])
        line_s = next(f['s'] for f in d.route.features if f['id'] == 'I11E')
        for _ in range(int(60 / 0.05)):         # red for a minute: it must stop before the line and stay there
            sn = sim.sense()
            out = d.update(sim.t, 0.05, v.x, v.y, v.yaw, v.v, sn['perception'], sn['points'])
            sim.step(out['cmd_v'], out['cmd_w'], 0.05)
        s_now = d.route.s[d._progress(v.x, v.y)[0]]
        self.assertEqual(sim.rules.counts['red_light'], 0)
        self.assertLess(s_now + veh_mod.HALF_LEN, line_s)
        self.assertLess(abs(v.v), 0.1)
        state['colour'] = 'GREEN'
        for _ in range(int(40 / 0.05)):
            sn = sim.sense()
            out = d.update(sim.t, 0.05, v.x, v.y, v.yaw, v.v, sn['perception'], sn['points'])
            if out['status'] == 'ARRIVED':
                break
            sim.step(out['cmd_v'], out['cmd_w'], 0.05)
        self.assertEqual(out['status'], 'ARRIVED')

    def test_plan_rejects_unreachable_requests(self):
        d = Driver(W)
        self.assertFalse(d.plan(28.0, 24.0, 0.0, (50.0, 12.0))[0])                    # start inside a building
        sx, sy, syaw = W.start_pose
        self.assertFalse(d.plan(sx, sy, syaw, (1.0, 1.0))[0])                          # goal far from any road


if __name__ == '__main__':
    unittest.main()
