"""Layout checks. The layout is chosen at import time (MINI_FSD_LAYOUT), so each layout is checked in its own process."""
import json
import os
import subprocess
import sys
import unittest

PKG = os.path.join(os.path.dirname(__file__), '..')

PROBE = r'''
import json, math
import numpy as np
from mini_fsd import world as wm, vehicle as vm
from mini_fsd.behavior import Driver
from mini_fsd.bev import ObsBuilder
w = wm.World()
out = {'layout': wm.LAYOUT}
# every lane is reachable from the start, and every junction entry has somewhere to go (no dead ends)
sx, sy, syaw = w.start_pose
start = w.locate(sx, sy, syaw)[:2]
out['unreachable'] = [list(e.key) for e in w.edges if w.route(start, (e.idx, len(e.pts) // 2)) is None]
out['dead_ends'] = [k for k, n in w.nodes.items() if k[3] == 'in' and not w.out_edges[n]]
# lanes are free of buildings, and sit on road surface
bad = 0
for e in w.edges:
    for x, y in e.pts[::4]:
        bad += w.grid.is_occupied(x, y) or not w.on_road(x, y)
out['lane_points_blocked_or_off_road'] = int(bad)
# turns the car can actually drive (>= 10% margin over its minimum turning radius)
r = vm.WHEELBASE / math.tan(vm.DELTA_MAX)
worst = 0.0
for e in w.edges:
    if e.kind in ('left', 'right'):
        d = np.diff(e.pts, axis=0); yaw = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        worst = max(worst, float((np.abs(np.diff(yaw)) / np.hypot(d[:-1, 0], d[:-1, 1])).max()))
out['tightest_turn_curvature_over_limit'] = worst * r / 0.9
# removed links: no road, no crosswalk, no stop line pointing into them
mid = []
for link in wm.REMOVED_LINKS:
    (i, j), (i2, j2) = sorted(link)
    mid.append([(wm.XS[i] + wm.XS[i2]) / 2, (wm.YS[j] + wm.YS[j2]) / 2])
out['removed_links'] = len(mid)
out['removed_link_has_road'] = sum(w.on_road(x, y) for x, y in mid)
out['removed_link_is_solid'] = sum(w.grid.is_occupied(x, y) for x, y in mid)
# counts consistent with the number of streets
links = len(w._links())
out['links'] = links
out['crosswalks'] = len(w.crosswalks)
out['stop_lines'] = len(w.stop_lines)
# signals never green both ways
conflict = 0
for (i, j) in wm.SIGNAL_INTERSECTIONS:
    for k in range(0, 600):
        t = k * 0.1
        ew, ns = w.signal_state(i, j, 'E', t), w.signal_state(i, j, 'N', t)
        conflict += (ew != 'RED' and ns != 'RED')
out['signal_conflicts'] = conflict
# the bird's-eye road channel agrees with the world
b = ObsBuilder(w)
out['bev_road_cells'] = int(b.road.sum())
# the rules driver can plan to a spread of points
d = Driver(w); ok = 0; n = 0
import random
rnd = random.Random(5)
for _ in range(12):
    e = rnd.choice(w.edges); g = tuple(e.pts[rnd.randrange(len(e.pts))]); n += 1
    ok += d.plan(sx, sy, syaw, g)[0]
out['plans_ok'] = ok; out['plans_tried'] = n
out['json_ok'] = len(json.dumps(w.to_json())) > 1000 and len(w.to_json()['links']) == links
print(json.dumps(out))
'''


def probe(layout):
    env = dict(os.environ, MINI_FSD_LAYOUT=layout, PYTHONPATH=PKG, PYTHONDONTWRITEBYTECODE='1')
    r = subprocess.run([sys.executable, '-c', PROBE], env=env, capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise AssertionError(r.stderr[-2000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


class LayoutTests(unittest.TestCase):
    def check_common(self, o):
        self.assertEqual(o['unreachable'], [], 'every lane must be reachable')
        self.assertEqual(o['dead_ends'], [], 'no junction entry may be a dead end')
        self.assertEqual(o['lane_points_blocked_or_off_road'], 0)
        self.assertLessEqual(o['tightest_turn_curvature_over_limit'], 1.0)
        self.assertEqual(o['removed_link_has_road'], 0)
        self.assertEqual(o['removed_link_is_solid'], o['removed_links'])
        self.assertEqual(o['crosswalks'], 2 * o['links'])            # one crosswalk at each end of every street link
        self.assertEqual(o['stop_lines'], 2 * o['links'])            # one arriving lane per direction of every link
        self.assertEqual(o['signal_conflicts'], 0)
        self.assertEqual(o['plans_ok'], o['plans_tried'])
        self.assertTrue(o['json_ok'])
        self.assertGreater(o['bev_road_cells'], 1000)

    def test_grid_layout_is_unchanged(self):
        o = probe('grid')
        self.check_common(o)
        self.assertEqual((o['links'], o['removed_links']), (17, 0))

    def test_district_layout(self):
        o = probe('district')
        self.check_common(o)
        self.assertEqual(o['layout'], 'district')
        self.assertEqual(o['removed_links'], 3)
        self.assertEqual(o['links'], 28)                                   # a 5 x 4 grid has 31 links; three are removed

    def test_unknown_layout_is_rejected(self):
        env = dict(os.environ, MINI_FSD_LAYOUT='nope', PYTHONPATH=PKG)
        r = subprocess.run([sys.executable, '-c', 'import mini_fsd.world'], env=env, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('unknown MINI_FSD_LAYOUT', r.stderr)


if __name__ == '__main__':
    unittest.main()
