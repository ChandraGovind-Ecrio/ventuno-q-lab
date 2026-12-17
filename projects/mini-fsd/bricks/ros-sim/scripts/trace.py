#!/usr/bin/env python3
"""Replay one stress job and print the driver's decisions around a time window.
   python3 trace.py GOAL_INDEX SEED T_FROM T_TO"""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'ros_ws', 'src', 'mini_fsd'))
from mini_fsd.behavior import Driver
from mini_fsd.sim_core import SimCore
from mini_fsd.world import World

gi, seed, t0, t1 = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
W = World()
rnd = random.Random(100 + gi)
e = rnd.choice(W.edges)
goal = tuple(e.pts[rnd.randrange(len(e.pts))])
sim = SimCore(W, seed=seed)
d = Driver(W); v = sim.veh
d.plan(v.x, v.y, v.yaw, goal)
dt = 0.05
while sim.t < t1:
    sn = sim.sense()
    out = d.update(sim.t, dt, v.x, v.y, v.yaw, v.v, sn['perception'], sn['points'])
    if sim.t >= t0 and int(round(sim.t / dt)) % 2 == 0:
        near = sorted(sim.ped_snap, key=lambda p: (p['x'] - v.x) ** 2 + (p['y'] - v.y) ** 2)[:2]
        peds = [(p['id'], round(p['x'], 1), round(p['y'], 1), p['state']) for p in near]
        seen = [p['id'] for p in sn['perception']['peds']]
        print(f"t={sim.t:5.1f} pos=({v.x:5.1f},{v.y:5.1f}) yaw={v.yaw:5.2f} v={v.v:4.1f} cmd={out['cmd_v']:4.1f} {out['text'][:28]:28s} nearest={peds} seen={seen} nxt={out['info'].get('next')}")
    if out['status'] != 'ACTIVE':
        break
    sim.step(out['cmd_v'], out['cmd_w'], dt)
    for ev in sim.pop_events():
        print('   EVENT', ev)
