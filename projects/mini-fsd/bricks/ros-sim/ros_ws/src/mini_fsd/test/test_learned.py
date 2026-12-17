"""Tests for the learned-driver plumbing: observation builder, numpy conv/policy, LearnedDriver. No ML framework needed."""
import math
import unittest

import numpy as np

from mini_fsd import bev
from mini_fsd.behavior import Driver
from mini_fsd.learned import LearnedDriver, PolicyNet, conv2d
from mini_fsd.sim_core import SimCore
from mini_fsd.world import World, lane_pt

W = World()


def random_net(seed=0, scale=0.05):
    r = np.random.default_rng(seed)
    shapes = {'c1w': (16, bev.C, 3, 3), 'c1b': (16,), 'c2w': (32, 16, 3, 3), 'c2b': (32,), 'c3w': (64, 32, 3, 3), 'c3b': (64,),
              'c4w': (64, 64, 3, 3), 'c4b': (64,), 'f1w': (256, 64 * 16 + bev.S), 'f1b': (256,), 'f2w': (2, 256), 'f2b': (2,)}
    return PolicyNet({k: r.normal(0, scale, s) for k, s in shapes.items()}, bev.SPEC)


def plan(start_pose, goal):
    d = Driver(W)
    assert d.plan(*start_pose, goal)[0]
    return d


class ConvTests(unittest.TestCase):
    def test_conv2d_matches_a_naive_implementation(self):
        r = np.random.default_rng(1)
        x, w, b = r.normal(size=(3, 9, 9)), r.normal(size=(4, 3, 3, 3)), r.normal(size=4)
        for stride, pad in ((1, 1), (2, 1), (2, 2)):
            out = conv2d(x, w, b, stride, pad)
            xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
            ho = (9 + 2 * pad - 3) // stride + 1
            self.assertEqual(out.shape, (4, ho, ho))
            ref = np.zeros_like(out)
            for o in range(4):
                for i in range(ho):
                    for j in range(ho):
                        ref[o, i, j] = (xp[:, i * stride:i * stride + 3, j * stride:j * stride + 3] * w[o]).sum() + b[o]
            np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-6)

    def test_policy_output_shapes_and_limits(self):
        net = random_net()
        img = np.random.default_rng(2).integers(0, 255, (bev.C, bev.N, bev.N), dtype=np.uint8)
        v_t, kappa = net.forward(img, np.zeros(bev.S, dtype=np.float32))
        self.assertTrue(0.0 <= v_t <= 9.0)
        self.assertTrue(-0.35 <= kappa <= 0.35)

    def test_model_for_a_different_spec_is_rejected(self):
        bad = dict(bev.SPEC, version=99)
        with self.assertRaises(ValueError):
            PolicyNet({}, bad)


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.start = (*lane_pt(0, 1, 'E', 13.5), 0.0)          # on the road west of intersection (1,1), facing east
        self.drv = plan(self.start, lane_pt(2, 1, 'E', -10))
        self.b = bev.ObsBuilder(W)

    def build(self, perception=None, points=None, v=0.0, t=0.0, dt=0.1):
        x, y, yaw = self.start
        return self.b.build(self.drv.route, 0, x, y, yaw, v, 0.0, t, dt, perception or {'signals': {}, 'peds': []}, points)

    def test_shapes_and_dtypes(self):
        img, sc = self.build()
        self.assertEqual(img.shape, (bev.C, bev.N, bev.N))
        self.assertEqual(img.dtype, np.uint8)
        self.assertEqual(sc.shape, (bev.S,))

    def test_car_sits_on_road_and_route_runs_ahead_through_the_centre(self):
        img, _ = self.build()
        car_row, car_col = int(bev.FWD / bev.RES), bev.N // 2          # the car is FWD metres below the top edge
        self.assertEqual(img[bev.CH['road'], car_row, car_col - 4], 255)   # the car's own lane, a little to its right
        route = img[bev.CH['route']]
        rows, cols = np.nonzero(route)
        self.assertGreater(len(rows), 30)
        self.assertLess(rows.min(), car_row)                                # route extends ahead (towards the top)
        self.assertGreater(rows.max(), car_row - 8)
        self.assertTrue(all(abs(c - bev.N // 2) < 12 for c in cols[rows > car_row - 20]))
        self.assertAlmostEqual(route.max() / 255.0 * 10.0, 8.0, delta=0.2)  # valued by the 8 m/s limit

    def test_pedestrian_lands_in_the_expected_cell(self):
        x, y, yaw = self.start
        ped = {'id': 'p', 'x': x + 10.0, 'y': y + 4.0, 'vx': 0.0, 'vy': 0.0}   # 10 m ahead, 4 m to the left
        img, _ = self.build({'signals': {}, 'peds': [ped]})
        rows, cols = np.nonzero(img[bev.CH['ped']])
        self.assertEqual(len(rows), 9)                                           # a 3 x 3 blob
        self.assertAlmostEqual(rows.mean(), (bev.FWD - 10.0) / bev.RES - 0.5, delta=1.0)
        self.assertAlmostEqual(cols.mean(), (bev.LAT - 4.0) / bev.RES - 0.5, delta=1.0)   # left = smaller column

    def test_pedestrian_memory_and_extrapolation(self):
        x, y, yaw = self.start
        ped = {'id': 'p', 'x': x + 10.0, 'y': y + 4.0, 'vx': 0.0, 'vy': -2.0}
        self.build({'signals': {}, 'peds': [ped]}, t=0.0)
        img, _ = self.build({'signals': {}, 'peds': []}, t=1.0)                  # out of view for 1 s: still remembered
        self.assertGreater(img[bev.CH['ped']].sum(), 0)
        img, _ = self.build({'signals': {}, 'peds': []}, t=2.0)                  # ...but not forever
        self.assertEqual(img[bev.CH['ped']].sum(), 0)

    def test_signal_colour_channels_and_unknown(self):
        drv = plan((*lane_pt(0, 1, 'E', 13.5), 0.0), lane_pt(2, 1, 'E', -10))
        x, y, yaw = self.start
        x, y = lane_pt(1, 1, 'E', -14.0)                                            # approaching the signalised intersection (1,1)
        img, _ = self.b.build(drv.route, 0, x, y, 0.0, 0.0, 0.0, 0.0, 0.1, {'signals': {'I11E': 'RED'}, 'peds': []}, None)
        self.assertGreater(img[bev.CH['sig_red']].sum(), 0)
        self.assertEqual(img[bev.CH['sig_green']].sum(), 0)
        img, _ = self.b.build(drv.route, 0, x, y, 0.0, 0.0, 0.0, 5.0, 0.1, {'signals': {}, 'peds': []}, None)   # not seen any more
        self.assertEqual(img[bev.CH['sig_red']].sum(), 0)
        self.assertGreater(img[bev.CH['sig_unknown']].sum(), 0)

    def test_stop_sign_line_and_crosswalk_are_drawn_when_near(self):
        x, y = lane_pt(1, 0, 'E', -14.0)                                            # approaching a stop-sign intersection
        d = plan((x, y, 0.0), lane_pt(2, 0, 'E', 12))
        img, _ = self.b.build(d.route, 0, x, y, 0.0, 0.0, 0.0, 0.0, 0.1, {'signals': {}, 'peds': []}, None)
        self.assertGreater(img[bev.CH['stop_sign']].sum(), 0)
        self.assertGreater(img[bev.CH['crosswalk']].sum(), 0)

    def test_lidar_points_are_drawn_and_noise_drops_some(self):
        x, y, yaw = self.start
        pts = np.stack([x + np.linspace(3, 14, 14), np.full(14, y)], axis=1)           # about one point per cell
        clean, _ = self.build(points=pts)
        noisy, _ = bev.ObsBuilder(W, bev.Noise(seed=1, lidar_dropout=0.6)).build(
            self.drv.route, 0, x, y, yaw, 0.0, 0.0, 0.0, 0.1, {'signals': {}, 'peds': []}, pts)
        self.assertGreater(clean[bev.CH['lidar']].sum(), 0)
        self.assertLess(noisy[bev.CH['lidar']].sum(), clean[bev.CH['lidar']].sum())

    def test_rest_timer_and_distance_since_dwell(self):
        sc = None
        for i in range(30):                                                          # 3 s at rest
            _, sc = self.build(v=0.0, t=i * 0.1)
        self.assertAlmostEqual(sc[1], 1.0, places=3)                                 # rest time saturates at 3 s
        self.assertAlmostEqual(sc[2], 0.0, places=3)                                 # a full dwell just happened
        for i in range(20):                                                          # then drive 4 m/s for 2 s = 8 m
            _, sc = self.build(v=4.0, t=3.0 + i * 0.1)
        self.assertAlmostEqual(sc[2], 8.0 / 20.0, delta=0.05)
        self.assertEqual(sc[1], 0.0)


class LearnedDriverTests(unittest.TestCase):
    def test_runs_in_closed_loop_and_obeys_the_driver_interface(self):
        sim = SimCore(W, n_peds=0)
        ld = LearnedDriver(W, random_net())
        v = sim.veh
        self.assertTrue(ld.plan(v.x, v.y, v.yaw, lane_pt(1, 0, 'E', -5))[0])
        for _ in range(60):
            sn = sim.sense()
            out = ld.update(sim.t, 0.05, v.x, v.y, v.yaw, v.v, sn['perception'], sn['points'], v.w)
            self.assertTrue({'cmd_v', 'cmd_w', 'status', 'text', 'info', 'curv'} <= set(out))
            self.assertEqual(out['status'], 'ACTIVE')
            sim.step(out['cmd_v'], out['cmd_w'], 0.05)

    def test_no_route_is_blocked_and_arrival_is_detected(self):
        ld = LearnedDriver(W, random_net())
        self.assertEqual(ld.update(0, 0.05, 0, 0, 0, 0, {}, None)['status'], 'BLOCKED')
        v = SimCore(W, n_peds=0).veh
        ld.plan(v.x, v.y, v.yaw, lane_pt(1, 0, 'E', -12))        # 2.5 m ahead of the start
        end = ld.route.pts[-1]
        out = ld.update(0, 0.05, end[0], end[1], 0.0, 0.0, {'signals': {}, 'peds': []}, None)
        self.assertEqual(out['status'], 'ARRIVED')

    def test_policy_runs_at_10_hz_and_holds_its_command(self):
        calls = []
        net = random_net()
        orig = net.forward
        net.forward = lambda img, sc: calls.append(1) or orig(img, sc)
        ld = LearnedDriver(W, net)
        v = SimCore(W, n_peds=0).veh
        ld.plan(v.x, v.y, v.yaw, lane_pt(1, 0, 'E', -5))
        for i in range(20):                                           # 1 s of 20 Hz ticks
            ld.update(i * 0.05, 0.05, v.x, v.y, v.yaw, 0.0, {'signals': {}, 'peds': []}, None)
        self.assertAlmostEqual(len(calls), 10, delta=1)

    def test_latency_compensation_shows_the_policy_the_pose_ahead(self):
        seen = []
        ld = LearnedDriver(W, random_net(), latency_comp=0.2)
        orig = ld.obs.build
        ld.obs.build = lambda route, k, x, y, yaw, *a: (seen.append((x, y, yaw)), orig(route, k, x, y, yaw, *a))[1]
        v = SimCore(W, n_peds=0).veh
        ld.plan(v.x, v.y, v.yaw, lane_pt(1, 0, 'E', 12))
        ld.update(0.0, 0.1, v.x, v.y, 0.0, 5.0, {'signals': {}, 'peds': []}, None, 0.0)       # 5 m/s, driving straight
        self.assertAlmostEqual(seen[-1][0], v.x + 1.0, places=3)                                # 0.2 s * 5 m/s ahead
        self.assertAlmostEqual(seen[-1][1], v.y, places=3)
        ld2 = LearnedDriver(W, random_net())                                                    # default: no compensation
        orig2 = ld2.obs.build
        ld2.obs.build = lambda route, k, x, y, yaw, *a: (seen.append((x, y, yaw)), orig2(route, k, x, y, yaw, *a))[1]
        ld2.plan(v.x, v.y, v.yaw, lane_pt(1, 0, 'E', 12))
        ld2.update(0.0, 0.1, v.x, v.y, 0.0, 5.0, {'signals': {}, 'peds': []}, None, 0.0)
        self.assertAlmostEqual(seen[-1][0], v.x, places=6)


if __name__ == '__main__':
    unittest.main()
