"""Road closures: barriers, refusals, routing, mid-trip rerouting (grid layout)."""
import math
import unittest

from mini_fsd import world as wm
from mini_fsd.behavior import Driver
from mini_fsd.closedloop import drive
from mini_fsd.sim_core import SimCore
from mini_fsd.world import World, lane_pt

W = World()
GOAL = lane_pt(3, 0, 'E', -12)          # far end of the bottom road; the straight way uses L10E


def planned(goal=GOAL, closed=()):
    d = Driver(W)
    d.set_closed(closed)
    ok, msg = d.plan(*W.start_pose, goal)
    return d, ok, msg


def links_on(route):
    return [l for l in dict.fromkeys(W.edge_link(int(e)) for e in route.eids) if l]


class ClosureWorldTests(unittest.TestCase):
    def test_every_street_has_an_id_and_two_barriers(self):
        self.assertEqual(len(W.links), 17)
        self.assertEqual({W.edge_link(e.idx) for e in W.edges if e.kind == 'road'}, set(W.links))
        for lid in W.links:
            self.assertEqual(len(W.barrier_rects(lid)), 2)

    def test_barriers_are_solid_only_in_this_sim_and_reopen(self):
        sim = SimCore(W, n_peds=0)
        x0, y0, x1, y1 = W.barrier_rects('L10E')[0]
        cx, cy = (x0 + x1) / 2, y0 + 1.0
        before = sim.sense()['ranges'].min()
        self.assertTrue(sim.set_closure('L10E', True)[0])
        self.assertTrue(sim.grid.is_occupied(cx, cy))
        self.assertFalse(W.grid.is_occupied(cx, cy))                       # the shared world is untouched
        ahead = sim.sense()['ranges'][len(sim.sense()['ranges']) // 2]
        self.assertAlmostEqual(ahead, x0 - (sim.veh.x + 2.0), delta=0.6)   # the lidar sees the barrier dead ahead
        self.assertTrue(sim.set_closure('L10E', False)[0])
        self.assertFalse(sim.grid.is_occupied(cx, cy))
        self.assertGreaterEqual(sim.sense()['ranges'].min(), before - 0.01)

    def test_refused_when_the_car_is_on_or_about_to_enter_the_street(self):
        sim = SimCore(W, n_peds=0)
        self.assertFalse(sim.set_closure('L00E', True)[0])                 # the car starts on it
        self.assertFalse(sim.set_closure('nope', True)[0])
        self.assertTrue(sim.set_closure('L10E', True)[0])                  # 14 m short of the junction, standing
        sim.set_closure('L10E', False)
        sim.veh.v = 8.0                                                     # same place at speed: too late to react
        ok, why = sim.set_closure('L10E', True)
        self.assertFalse(ok)
        self.assertIn('too close', why)

    def test_driving_into_a_barrier_is_a_collision(self):
        sim = SimCore(W, n_peds=0)
        sim.set_closure('L10E', True)
        for _ in range(int(12 / 0.05)):
            sim.step(5.0, 0.0, 0.05)
        self.assertLess(sim.veh.x, W.barrier_rects('L10E')[0][0])
        self.assertTrue(any('road barrier' in e['text'] for e in sim.rules.events), sim.rules.events)


class ClosureRoutingTests(unittest.TestCase):
    def test_routes_planned_with_closures_avoid_them(self):
        d, ok, _ = planned()
        self.assertIn('L10E', links_on(d.route))
        d2, ok2, _ = planned(closed={'L10E'})
        self.assertTrue(ok2)
        self.assertNotIn('L10E', links_on(d2.route))
        self.assertGreater(d2.route.length, d.route.length)

    def test_destination_on_a_closed_street_is_refused(self):
        _, ok, msg = planned(closed={'L20E'})
        self.assertFalse(ok)
        self.assertIn('closed road', msg)

    def test_destination_inside_a_junction_is_reached_from_an_open_side(self):
        goal = lane_pt(2, 0, 'E', 2.0)                   # in the junction, on the straight-through lane fed by L10E
        _, ok, msg = planned(goal, closed={'L10E'})
        self.assertTrue(ok, msg)

    def test_closing_the_street_just_left_does_not_block_the_turn(self):
        d, _, _ = planned(lane_pt(3, 1, 'E', -12))
        turn = next(int(e) for e in d.route.eids if W.edges[int(e)].kind != 'road')
        prev = W.edge_link(next(e.idx for e in W.edges if e.kind == 'road' and e.b == W.edges[turn].a))
        pts = W.edges[turn].pts
        x, y = pts[-3]
        d.k = int(next(i for i, e in enumerate(d.route.eids) if int(e) == turn))
        d.set_closed({prev})
        state, why = d.reroute(float(x), float(y), 0.0)
        self.assertNotEqual(state, 'blocked', why)

    def test_reroute_only_when_it_matters_and_back_again(self):
        d, _, _ = planned()
        sx, sy, syaw = W.start_pose
        unused = next(l for l in W.links if l not in links_on(d.route))
        d.set_closed({unused})
        self.assertEqual(d.reroute(sx, sy, syaw)[0], 'unchanged')
        d.set_closed({'L10E'})
        self.assertEqual(d.reroute(sx, sy, syaw)[0], 'rerouted')
        self.assertNotIn('L10E', links_on(d.route))
        d.set_closed(set())
        state, why = d.reroute(sx, sy, syaw)
        self.assertEqual(state, 'rerouted')
        self.assertIn('shorter', why)
        self.assertIn('L10E', links_on(d.route))

    def test_stops_already_made_survive_a_reroute(self):
        d, _, _ = planned()
        first = next(f for f in d.route.features if f['type'] == 'stop')
        first.update(released=True, dwell=2.0)
        d.set_closed({'L20E' if 'L20E' != W.edge_link(W.locate(*GOAL)[0]) else 'L10E'})
        d.goal = lane_pt(3, 2, 'W', 12)
        d.reroute(*W.start_pose)
        same = [f for f in d.route.features if f['id'] == first['id']]
        self.assertTrue(all(f['released'] for f in same))

    def test_no_way_through_is_reported(self):
        d, _, _ = planned()
        d.set_closed({'L10E', 'L00N', 'L10N'})          # both ways onward from the first junction, and straight on
        state, why = d.reroute(*W.start_pose)
        self.assertEqual(state, 'blocked')
        self.assertIn('no way', why)
        self.assertIsNone(d.route)

    def test_closed_mid_trip_the_car_still_arrives_cleanly(self):
        sim = SimCore(W)
        done = {}

        def on_tick(s, d):
            if not done and s.t > 1.0 and s.set_closure('L10E', True)[0]:
                d.set_closed(s.closed)
                done['state'] = d.reroute(s.veh.x, s.veh.y, s.veh.yaw)[0]

        r = drive(sim, GOAL, max_t=300, on_tick=on_tick)
        self.assertEqual(done.get('state'), 'rerouted')
        self.assertEqual(r['result'], 'ARRIVED', r.get('msg'))
        self.assertEqual(sum(sim.rules.counts.values()), 0, sim.rules.events)


if __name__ == '__main__':
    unittest.main()
