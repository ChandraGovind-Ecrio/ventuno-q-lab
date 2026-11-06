"""PTZService logic with a fake controller (no camera).  python -m unittest discover -s tests"""
import time
import unittest

from object_finder.ptz import PTZService


class Fake:
    def __init__(self):
        self.calls = []

    def move(self, pan, tilt, zoom=0.0):
        self.calls.append(("move", pan, tilt, zoom))

    def stop(self):
        self.calls.append(("stop",))

    def home(self):
        self.calls.append(("home",))


def wait(cond, t=2.0):
    end = time.time() + t
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


class TestPTZ(unittest.TestCase):
    def make(self, **kw):
        self.f = Fake()
        s = PTZService(lambda: self.f, **kw)
        self.addCleanup(s.close)
        return s

    def test_move_clamp_and_zero_is_stop(self):
        s = self.make()
        s.move(5, -9, 0.5)
        self.assertTrue(wait(lambda: self.f.calls))
        self.assertEqual(self.f.calls[0], ("move", 1.0, -1.0, 0.5))
        s.move(0, 0, 0)
        self.assertTrue(wait(lambda: self.f.calls[-1] == ("stop",)))
        with self.assertRaises(ValueError):
            s.move(float("nan"), 0)

    def test_repeats_are_deduplicated(self):
        s = self.make(hold_s=5, resend_s=5)
        for _ in range(10):
            s.move(0.5, 0)
            time.sleep(0.05)
        self.assertEqual([c for c in self.f.calls if c[0] == "move"].__len__(), 1)

    def test_deadman_stops_when_commands_cease(self):
        s = self.make(hold_s=0.3)
        s.move(0.5, 0)
        self.assertTrue(wait(lambda: ("stop",) in self.f.calls, 3))
        self.assertFalse(s.moving)

    def test_keepalive_prevents_deadman(self):
        s = self.make(hold_s=0.4, resend_s=0.3)
        end = time.time() + 1.2
        while time.time() < end:
            s.move(0.5, 0)
            time.sleep(0.1)
        self.assertNotIn(("stop",), self.f.calls)

    def test_stop_on_connect_halts_a_camera_left_moving(self):
        self.f = Fake()
        s = PTZService(lambda: self.f, stop_on_connect=True)
        self.addCleanup(s.close)
        self.assertTrue(wait(lambda: self.f.calls), "no initial stop")
        self.assertEqual(self.f.calls[0], ("stop",))
        s.move(0.5, 0)
        wait(lambda: len(self.f.calls) >= 2)
        self.assertEqual(self.f.calls[1][0], "move")

    def test_stop_is_repeated_and_cancelled_by_a_new_move(self):
        s = self.make(hold_s=5)
        s.move(0.5, 0)
        wait(lambda: self.f.calls)
        s.stop()
        self.assertTrue(wait(lambda: self.f.calls.count(("stop",)) >= 3, 3.0), self.f.calls)   # stop + 2 repeats
        n = self.f.calls.count(("stop",))
        s.move(0.5, 0)
        time.sleep(1.5)
        self.assertEqual(self.f.calls.count(("stop",)), n, "repeats must not undo a new move")

    def test_failed_stop_is_retried(self):
        class Flaky(Fake):
            fails = 1

            def stop(self):
                if self.fails:
                    self.fails -= 1
                    raise OSError("wifi hiccup")
                super().stop()
        self.f = Flaky()
        s = PTZService(lambda: self.f, hold_s=5)
        self.addCleanup(s.close)
        s.move(0.5, 0)
        wait(lambda: self.f.calls)
        s.stop()
        self.assertTrue(wait(lambda: ("stop",) in self.f.calls, 5.0), "stop was never retried")

    def test_unavailable_camera_reports_error(self):
        def bad():
            raise OSError("unreachable")
        s = PTZService(bad)
        self.addCleanup(s.close)
        s.move(0.5, 0)
        self.assertTrue(wait(lambda: s.error))
        self.assertFalse(s.connected)


if __name__ == "__main__":
    unittest.main()
