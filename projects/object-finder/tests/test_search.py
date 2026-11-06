"""SearchController against a simulated camera (fast: simulated time).
python -m unittest discover -s tests"""
import unittest

from object_finder.search import SearchController


class Sim:
    """Pan-only camera: range 0..2.75 frame-widths, ~0.17 fw/s at pan >= 0.2, hard end-stops,
    a 1.2 s dead-man like PTZService, and a fake detector that sees `obj` within +-half."""
    RANGE, FAST, SLOW = 2.75, 0.17, 0.04

    def __init__(self, pos=0.3, obj=None, half=0.35, ghost_only_moving=False, blind_moving=False,
                 score=0.8, flicker=1, stop_fails=0, deadman=True):
        self.t, self.pos, self.vel, self.obj, self.half = 0.0, pos, 0.0, obj, half
        self.ghost = ghost_only_moving
        self.blind = blind_moving            # detector sees nothing while the camera moves (blur)
        self.score, self.flicker = score, flicker      # flicker=2: object visible only on every 2nd detection
        self.stop_fails = stop_fails         # the first N Stop commands are lost (Wi-Fi) and do nothing
        self.deadman = deadman               # camera stops itself ~1.2 s after the last move (honours Timeout)
        self.stop_positions = []
        self.last_move, self.deadman_trips, self.stops = -1e9, 0, 0
        self.log = []
        self.visited = {pos}
        self._dx = 0.0
        self.seq, self.det_t, self.dets = 0, 0.0, []
        self._next_det = 0.0
        self.on_sleep = None
        self.alive = True

    # ptz
    def move(self, pan, tilt=0, zoom=0):
        self.vel = (self.FAST if abs(pan) >= 0.2 else self.SLOW) * (1 if pan > 0 else -1)
        self.last_move = self.t
        self.log.append("move")

    def stop(self):
        if self.stop_fails > 0:
            self.stop_fails -= 1
            self.log.append("stop(lost)")
            return
        if self.vel:
            self.stop_positions.append(round(self.pos, 2))
        self.vel = 0.0
        self.stops += 1
        self.log.append("stop")

    # clock
    def clock(self):
        return self.t

    def sleep(self, dt):
        if self.deadman and self.vel and self.t - self.last_move > 1.2:     # dead-man would have stopped it
            self.vel = 0.0
            self.deadman_trips += 1
        new = min(max(self.pos + self.vel * dt, 0.0), self.RANGE)
        self._dx += new - self.pos
        self.pos = new
        self.visited.add(round(new, 2))
        self.t += dt
        if self.t >= self._next_det:
            self._next_det = self.t + 0.22
            self.seq += 1
            self.det_t = self.t
            seen = self.obj is not None and abs(self.pos - self.obj) < self.half
            if self.blind and self.vel != 0.0:
                seen = False
            if self.ghost:
                seen = self.vel != 0.0                      # only "sees" something while moving
            if self.flicker > 1 and self.seq % self.flicker:
                seen = False
            self.dets = [{"label": "mug", "score": self.score, "box": [0, 0, 1, 1]}] if seen else []
        if self.on_sleep:
            self.on_sleep(self)

    # inputs for the controller
    def get_det(self):
        return {"det_seq": self.seq, "det_queries": ["mug"], "det_t": self.det_t, "detections": self.dets}

    def motion(self):
        dx, self._dx = -self._dx, 0.0
        return dx, 0.9

    def controller(self, **kw):
        return SearchController(self, self.get_det, self.motion, viewer_alive=lambda: self.alive,
                                clock=self.clock, sleep=self.sleep, **kw)


def run(sim, rotations=2, **kw):
    c = sim.controller(**kw)
    c._queries = ["mug"]
    c._cancel.clear()
    c._set(state="checking", legs=1 + rotations, queries=["mug"], found=None, false_alarms=0)
    c._t0 = sim.clock()
    c._run(rotations)
    return c, c.status()


class TestSearch(unittest.TestCase):
    def test_finds_object_and_stops(self):
        sim = Sim(pos=0.3, obj=1.8)
        c, s = run(sim)
        self.assertEqual(s["state"], "found", s)
        self.assertEqual(sim.vel, 0.0)
        self.assertLess(abs(sim.pos - 1.8), sim.half + 0.15)
        self.assertEqual(sim.deadman_trips, 0)

    def test_finds_object_that_is_invisible_while_moving(self):
        """The real-camera problem: moving frames are blurry, so objects were swept past.
        With step-and-look the camera stops inside the object's field of view."""
        for obj in (0.9, 1.45, 1.8, 2.4, 2.7):
            for start in (0.05, 1.3, 2.7):
                sim = Sim(pos=start, obj=obj, blind_moving=True)
                c, s = run(sim, rotations=2)
                self.assertEqual(s["state"], "found", (obj, start, s))
                self.assertEqual(sim.vel, 0.0)
                self.assertLess(abs(sim.pos - obj), sim.half, (obj, start, sim.pos))

    def test_moves_in_short_steps_with_pauses(self):
        sim = Sim(pos=0.0, obj=None, blind_moving=True)
        c, s = run(sim, rotations=1)
        self.assertEqual(s["state"], "not_found")
        steps = [b - a for a, b in zip([0.0] + sim.stop_positions, sim.stop_positions)]
        mid = [abs(x) for x in steps if abs(x) > 0.3]               # ignore the short end-stop remnants
        self.assertGreaterEqual(len(sim.stop_positions), 8, sim.stop_positions)   # many stops, not one long run
        self.assertTrue(all(0.35 < x < 0.65 for x in mid), mid)      # each step ~0.5 frame-widths
        self.assertIn(0.0, sim.visited)
        self.assertIn(Sim.RANGE, sim.visited)

    def test_pauses_are_short(self):
        """It must not sit waiting: total time stays within ~1.6x of a non-stopping sweep."""
        sim = Sim(pos=0.0, obj=None)
        run(sim, rotations=1)
        self.assertLess(sim.t, 2 * (Sim.RANGE / Sim.FAST + 3.0) * 1.6 + 5, sim.t)

    def test_lost_stop_is_resent_before_found_is_announced(self):
        """A Stop lost on Wi-Fi leaves the camera turning. 'Found' must wait until the picture is
        still, re-sending Stop - the reported 'said found but kept looking' failure."""
        sim = Sim(pos=0.5, obj=1.2, half=0.6, stop_fails=1, deadman=False)   # a camera that ignores the move timeout
        seen_found_moving = []
        c = sim.controller()

        def hook(sm):
            if c.status()["state"] == "found" and sm.vel != 0.0:
                seen_found_moving.append(sm.t)
        sim.on_sleep = hook
        c._queries = ["mug"]
        c._set(state="checking", legs=3, queries=["mug"])
        c._run(2)
        self.assertEqual(c.status()["state"], "found", c.status())
        self.assertEqual(sim.vel, 0.0)
        self.assertEqual(seen_found_moving, [], "announced 'found' while the camera was still moving")
        self.assertIn("stop(lost)", sim.log)
        self.assertGreaterEqual(sim.log.count("stop"), 1)

    def test_borderline_sighting_that_persists_is_found_at_a_stop(self):
        """A steady 0.27 (below the 0.30 bar but a clear box on screen) is accepted after a longer look."""
        sim = Sim(pos=0.3, obj=1.6, blind_moving=True, score=0.27)
        c, s = run(sim, rotations=2)
        self.assertEqual(s["state"], "found", s)
        self.assertEqual(sim.vel, 0.0)
        self.assertAlmostEqual(s["found"]["score"], 0.27, places=2)

    def test_flickering_borderline_sighting_is_not_accepted_but_is_reported(self):
        sim = Sim(pos=0.3, obj=1.6, blind_moving=True, score=0.27, flicker=2)
        c, s = run(sim, rotations=1)
        self.assertEqual(s["state"], "not_found", s)
        self.assertEqual(s["best_seen"]["score"], 0.27)
        self.assertIn("Closest sighting: mug 0.27", s["message"])

    def test_a_clear_sighting_needs_no_extra_look(self):
        a, b = Sim(pos=0.3, obj=1.6, blind_moving=True, score=0.8), Sim(pos=0.3, obj=1.6, blind_moving=True, score=0.27)
        run(a, rotations=2)
        run(b, rotations=2)
        self.assertLess(a.t, b.t)                                   # borderline costs a longer look

    def test_two_simultaneous_starts_run_one_search(self):
        """Two overlapping start() calls must leave exactly ONE search thread driving the camera.
        cancel() is slowed down so the two starts reliably interleave (without the start lock both
        pass the 'cancel old' step, then each spawns a thread)."""
        import threading
        import time as _t

        class Ptz:
            def __init__(self):
                self.movers = set()

            def move(self, *a):
                self.movers.add(threading.current_thread().ident)

            def stop(self):
                pass
        ptz = Ptz()
        import itertools
        seq = itertools.count(1)                                     # every poll = a fresh, empty detection
        c = SearchController(ptz, lambda: {"det_seq": next(seq), "det_queries": ["mug"], "det_t": 1e12,
                                           "detections": []},
                             lambda: (-0.01, 0.9))
        real_cancel = c.cancel

        def slow_cancel(reason="cancelled"):
            r = real_cancel(reason)
            _t.sleep(0.25)
            return r
        c.cancel = slow_cancel
        go = threading.Event()
        ts = [threading.Thread(target=lambda: (go.wait(), c.start(["mug"], 1))) for _ in range(2)]
        [t.start() for t in ts]
        go.set()
        [t.join() for t in ts]
        _t.sleep(0.5)
        ptz.movers.clear()
        _t.sleep(1.2)                                                # sample who is driving the camera now
        drivers = len(ptz.movers)
        c.cancel = real_cancel
        c.cancel("test over")
        c.wait(5)
        self.assertEqual(drivers, 1, f"{drivers} search threads were driving the camera at once")

    def test_already_in_view(self):
        sim = Sim(pos=1.0, obj=1.1)
        c, s = run(sim)
        self.assertEqual(s["state"], "found")
        self.assertIn("already in view", s["message"])
        self.assertEqual(sim.pos, 1.0)                      # never moved

    def test_not_found_covers_whole_range_and_stops(self):
        for rot in (1, 2):
            sim = Sim(pos=1.0, obj=None)
            c, s = run(sim, rotations=rot)
            self.assertEqual(s["state"], "not_found", s)
            self.assertEqual(sim.vel, 0.0)
            self.assertIn(0.0, sim.visited)
            self.assertIn(Sim.RANGE, sim.visited)
            self.assertLess(sim.t, 40 + 20 * rot * 2)       # bounded time
            self.assertEqual(sim.deadman_trips, 0)

    def test_two_rotations_take_longer_than_one(self):
        a, b = Sim(pos=1.0), Sim(pos=1.0)
        run(a, rotations=1)
        run(b, rotations=2)
        self.assertGreater(b.t, a.t + 10)

    def test_blur_ghost_is_rejected_when_stationary(self):
        sim = Sim(pos=0.5, ghost_only_moving=True)
        c, s = run(sim, rotations=1)
        self.assertEqual(s["state"], "not_found", s)
        self.assertGreaterEqual(s["false_alarms"], 1)

    def test_lookalike_does_not_prevent_full_coverage(self):
        sim = Sim(pos=0.5, ghost_only_moving=True)
        c, s = run(sim, rotations=1)
        self.assertEqual(s["state"], "not_found", s)
        self.assertIn(0.0, sim.visited)
        self.assertIn(Sim.RANGE, sim.visited)

    def test_manual_cancel_stops_camera(self):
        sim = Sim(pos=0.3, obj=None)
        c = sim.controller()

        def hook(sm):
            if sm.t > 5.0 and c.status()["state"] == "scanning":
                c.cancel("manual camera control")
        sim.on_sleep = hook
        c._queries = ["mug"]
        c._set(state="checking", legs=3)
        c._run(2)
        s = c.status()
        self.assertEqual(s["state"], "cancelled")
        self.assertEqual(sim.vel, 0.0)
        self.assertLess(sim.t, 12)

    def test_cancel_between_legs_sticks_and_sends_nothing_after(self):
        """Regression: cancel during the pause at an end-stop must stay 'cancelled' and the
        search thread must not send any camera command after it (it would replace a manual move)."""
        sim = Sim(pos=0.3, obj=None)
        c = sim.controller()
        fired = []

        def hook(sm):
            st = c.status()
            if not fired and st["state"] == "scanning" and st["leg"] == 1 and sm.vel == 0.0 and sm.t > 3:
                fired.append(sm.t)                      # camera just stopped at the first end-stop
                sm.log.append("CANCEL")
                c.cancel("manual camera control")
        sim.on_sleep = hook
        c._queries = ["mug"]
        c._set(state="checking", legs=3)
        c._run(2)
        self.assertTrue(fired, "hook never fired")
        self.assertEqual(c.status()["state"], "cancelled")
        self.assertEqual(sim.log[sim.log.index("CANCEL") + 1:], ["stop"])   # only cancel()'s own stop

    def test_page_closed_cancels(self):
        sim = Sim(pos=0.3, obj=None)
        sim.on_sleep = lambda sm: setattr(sm, "alive", sm.t < 6)
        c, s = run(sim)
        self.assertEqual(s["state"], "cancelled")
        self.assertIn("page was closed", s["message"])
        self.assertEqual(sim.vel, 0.0)

    def test_stalled_video_aborts(self):
        sim = Sim(pos=0.3)
        c = SearchController(sim, sim.get_det, sim.motion, frame_ok=lambda: sim.t < 4,
                             clock=sim.clock, sleep=sim.sleep)
        c._queries = ["mug"]
        c._set(state="checking", legs=3)
        c._run(2)
        self.assertEqual(c.status()["state"], "error")
        self.assertEqual(sim.vel, 0.0)


if __name__ == "__main__":
    unittest.main()
