"""Host-side test of python/ros_link.py against a running ros-sim container.
Run via `./run.sh link` (starts a throwaway container and sets MFSD_ROS_HOST). Skipped without it."""
import os
import time
import unittest

HOST = os.environ.get('MFSD_ROS_HOST')


def wait_for(pred, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.05)
    return pred()


@unittest.skipUnless(HOST, 'set MFSD_ROS_HOST (use ./run.sh link)')
class RosLinkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):  # the twisted reactor behind roslibpy can only start once per process
        from ros_link import RosLink
        cls.modes = []
        cls.link = RosLink(host=HOST, port=9090)
        cls.link.on_mode_change = cls.modes.append
        cls.link.start()
        assert wait_for(lambda: cls.link.connected(), 15), 'no rosbridge connection'
        assert wait_for(lambda: cls.link.pose and cls.link.scan and cls.link.world_snapshot()
                        and cls.link.dyn.get('signals') and cls.link.rules.get('counts'), 20)

    @classmethod
    def tearDownClass(cls):
        cls.link.drive(0, 0)
        cls.link.ros.terminate()

    def hold(self, v, w, secs):
        end = time.time() + secs
        while time.time() < end:
            self.link.drive(v, w)
            time.sleep(0.1)

    def test_1_state_arrives(self):
        s = self.link.state()
        self.assertTrue(s['connected'])
        self.assertEqual(s['mode'], 'MANUAL')
        self.assertAlmostEqual(s['pose']['x'], 27.5, delta=1.0)
        self.assertAlmostEqual(s['pose']['y'], 10.25, delta=1.0)
        self.assertEqual(set(s['rules']['counts']), {'red_light', 'stop_sign', 'yield', 'speeding', 'off_road', 'collision'})
        self.assertTrue(set(s['signals'].values()) <= {'RED', 'YELLOW', 'GREEN'})

    def test_2_world_scan_and_dynamics(self):
        w = self.link.world_snapshot()
        self.assertEqual(len(w['crosswalks']), 34)
        self.assertEqual((w['W'], w['H']), (112.0, 72.0))
        scan = self.link.scan_snapshot()
        self.assertEqual(len(scan['ranges']), 180)
        self.assertTrue(all(isinstance(r, float) for r in scan['ranges']))
        self.assertTrue(wait_for(lambda: len(self.link.state()['peds']) > 0, 30), 'pedestrians should arrive at kerbs')
        self.assertTrue(all({'id', 'x', 'y', 'state'} <= set(p) for p in self.link.state()['peds']))

    def test_3_drive_moves_car_and_it_brakes(self):
        x0 = self.link.pose['x']
        self.hold(4.0, 0.0, 1.5)
        self.assertGreater(self.link.pose['x'], x0 + 2.0)
        self.assertGreater(self.link.speed(), 1.0)
        self.assertTrue(wait_for(lambda: abs(self.link.speed()) < 0.1, 6), 'deadman should brake the car to a stop')

    def test_4_goal_fsd_and_takeover(self):
        self.link.request_mode('FSD')                       # no goal: refused
        time.sleep(0.8)
        self.assertEqual(self.link.state()['mode'], 'MANUAL')
        self.link.set_goal(86.0, 10.25)
        self.assertTrue(wait_for(lambda: self.link.state()['has_goal'], 5))
        self.link.request_mode('FSD')
        self.assertTrue(wait_for(lambda: self.link.state()['mode'] == 'FSD', 5))
        self.assertTrue(wait_for(lambda: len(self.link.state()['path']) > 20, 5), 'no route published')
        self.assertTrue(wait_for(lambda: self.link.state()['behavior'].get('text'), 5), 'no behaviour text')
        self.assertTrue(wait_for(lambda: self.link.speed() > 1.0, 15), 'FSD should start driving')
        self.hold(4.0, 0.0, 0.6)                             # driver touches the controls
        self.assertEqual(self.link.state()['mode'], 'MANUAL')
        self.assertIn('FSD', self.modes)
        self.assertEqual(self.modes[-1], 'MANUAL')

    def test_5_stop(self):
        self.link.request_mode('STOP')
        self.assertTrue(wait_for(lambda: self.link.state()['mode'] == 'STOPPED', 5))


if __name__ == '__main__':
    unittest.main()
