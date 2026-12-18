#!/usr/bin/env python3
"""Close streets on the car's own route while it is driving, many times, and check it copes. No ROS.
   python3 closure_stress.py [--driver rules|learned] [--goals 12] [--seeds 2]
A trip is OK when it arrives with zero rule violations and never enters a closed street, or ends BLOCKED when there really is no way.
"""
import argparse
import os
import random
import sys
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):      # one maths thread per worker process
    os.environ.setdefault(_v, '1')

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ros_ws', 'src', 'mini_fsd'))
from mini_fsd.behavior import Driver                       # noqa: E402
from mini_fsd.closedloop import drive                      # noqa: E402
from mini_fsd.learned import LearnedDriver, PolicyNet      # noqa: E402
from mini_fsd.sim_core import SimCore                      # noqa: E402
from mini_fsd.world import World                           # noqa: E402

_cache = {}


def job(args):
    gi, seed, kind, lag = args
    world = _cache.setdefault('world', World())
    rnd = random.Random(500 + gi * 10 + seed)
    e = rnd.choice(world.edges)                          # destinations on streets and inside junctions
    goal = tuple(float(c) for c in e.pts[rnd.randrange(len(e.pts))])
    sim = SimCore(world, seed=seed)
    if kind == 'learned':
        net = _cache.setdefault('net', PolicyNet.load())
        factory = lambda w: LearnedDriver(w, net, latency_comp=0.1 if lag else 0.0)          # noqa: E731
    else:
        factory = Driver
    info = {'closed': [], 'rerouted': 0, 'refused': 0, 'entered': 0, 'next': rnd.uniform(1.0, 10.0)}
    wanted = 1 + gi % 2                                     # one or two closures per trip

    def on_tick(sim, d):
        v = sim.veh
        for lid in info['closed']:                          # did the car get onto a closed street?
            x0, y0, x1, y1 = world.links[lid]['rect']
            info['entered'] += x0 + 1.0 < v.x < x1 - 1.0 and y0 + 0.2 < v.y < y1 - 0.2
        if len(info['closed']) >= wanted or sim.t < info['next'] or d.route is None:
            return
        route = d.route
        k = (d.planner if hasattr(d, 'planner') else d).k
        goal_link = world.edge_link(world.locate(*goal)[0])
        ahead = [world.edge_link(int(x)) for x in route.eids[k:]]
        ahead = [lid for lid in dict.fromkeys(ahead) if lid and lid != goal_link and lid not in info['closed']]
        if not ahead:
            info['next'] = sim.t + 1.0
            return
        lid = rnd.choice(ahead[:3])
        ok, _ = sim.set_closure(lid, True)
        if not ok:
            info['refused'] += 1
            info['next'] = sim.t + 1.0
            return
        info['closed'].append(lid)
        info['next'] = sim.t + rnd.uniform(3.0, 12.0)
        d.set_closed(sim.closed)
        state, _ = d.reroute(v.x, v.y, v.yaw)
        info['rerouted'] += state == 'rerouted'

    r = drive(sim, goal, max_t=400, driver_factory=factory, lag=lag, sense_every=2 if lag else 1, on_tick=on_tick)
    counts = {k: n for k, n in sim.rules.counts.items() if n}
    if r['result'] == 'BLOCKED' and 'no way' in r.get('msg', ''):
        verdict = 'NOWAY'
    elif r['result'] == 'ARRIVED' and not counts and not info['entered']:
        verdict = 'OK'
    else:
        verdict = 'BAD'
    return gi, seed, verdict, r['result'], r.get('msg', ''), counts, info, [ev['text'] for ev in sim.rules.events]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--driver', choices=['rules', 'learned'], default='rules')
    ap.add_argument('--goals', type=int, default=12)
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--lag', type=int, default=0)
    ap.add_argument('--procs', type=int, default=7)
    a = ap.parse_args()
    jobs = [(g, s, a.driver, a.lag) for g in range(a.goals) for s in range(1, a.seeds + 1)]
    with Pool(a.procs) as pool:
        rows = sorted(pool.map(job, jobs))
    for gi, seed, verdict, result, msg, counts, info, events in rows:
        if verdict == 'BAD':
            print(f"BAD goal#{gi} seed{seed} {result} {msg} {counts} closed={info['closed']} entered={info['entered']} {events[:2]}")
    n = {v: sum(r[2] == v for r in rows) for v in ('OK', 'NOWAY', 'BAD')}
    print(f"{a.driver}: {n['OK']} ok, {n['NOWAY']} correctly blocked (no way through), {n['BAD']} bad, of {len(rows)} trips; "
          f"{sum(len(r[6]['closed']) for r in rows)} streets closed mid-trip, {sum(r[6]['rerouted'] for r in rows)} reroutes")
    sys.exit(1 if n['BAD'] else 0)
