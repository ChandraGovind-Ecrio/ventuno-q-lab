"""Writes a realistic world + UI state (from the real sim) for tests/ui_smoke.js. Run inside the ROS image:
   docker run --rm -v bricks/ros-sim:/b:ro -v tests:/t:ro -v OUT:/out --entrypoint python3 fsd-ros-sim:local /t/ui_fixture.py
"""
import json
import sys

sys.path.insert(0, '/b/ros_ws/src/mini_fsd')
from mini_fsd.behavior import Driver
from mini_fsd.sim_core import SimCore
from mini_fsd.vehicle import LIDAR_ANGLES
from mini_fsd.world import World, lane_pt

w = World()
sim = SimCore(w)
d = Driver(w)
v = sim.veh
d.plan(v.x, v.y, v.yaw, lane_pt(3, 0, 'E', -12))
out = None
for _ in range(int(25 / 0.05)):
    sn = sim.sense()
    out = d.update(sim.t, 0.05, v.x, v.y, v.yaw, v.v, sn['perception'], sn['points'], v.w)
    sim.step(out['cmd_v'], out['cmd_w'], 0.05)
sn = sim.sense()
sim.rules.report_collision(sim.t, 'test event')
link = sim.world.links and list(sim.world.links)[-1]
sim.set_closure(link, True)
state = {'closures': {'closed': sorted(sim.closed), 'note': 'road closed', 'seq': 1}, 'connected': True, 'pose': {'x': v.x, 'y': v.y, 'yaw': v.yaw, 'v': v.v, 'w': v.w}, 'mode': 'FSD', 'reason': '', 'has_goal': True,
         'path': [[round(float(a), 1), round(float(b), 1)] for a, b in d.route.pts[::6]], 'signals': sim.signals,
         'peds': sim.ped_snap, 'behavior': {'status': 'ACTIVE', 'text': out['text'], 'info': out['info'], 'driver': 'rules'},
         'rules': {'counts': sim.rules.counts, 'events': sim.rules.events, 'limit': 8.0},
         'scan': {'min': float(LIDAR_ANGLES[0]), 'inc': float(LIDAR_ANGLES[1] - LIDAR_ANGLES[0]), 'max': 30.0,
                  'ranges': [round(float(r), 1) for r in sn['ranges']]}}
json.dump({'world': w.to_json(), 'state': state}, open('/out/fixture.json', 'w'))
print('fixture written; behaviour:', out['text'])
