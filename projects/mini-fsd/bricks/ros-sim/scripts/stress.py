#!/usr/bin/env python3
"""Random-goal stress test of the offline closed loop. python3 stress.py [N_goals] [N_seeds]"""
import os
import random
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'ros_ws', 'src', 'mini_fsd'))
from mini_fsd.closedloop import drive            # noqa: E402
from mini_fsd.sim_core import SimCore            # noqa: E402
from mini_fsd.world import World                 # noqa: E402

W = World()


def job(args):
    goal_i, seed = args
    rnd = random.Random(100 + goal_i)
    e = rnd.choice(W.edges)
    goal = tuple(e.pts[rnd.randrange(len(e.pts))])
    sim = SimCore(W, seed=seed)
    r = drive(sim, goal, max_t=400)
    return goal_i, seed, goal, r, dict(sim.rules.counts), list(sim.rules.events)


if __name__ == '__main__':
    n_goals = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    jobs = [(g, s) for g in range(n_goals) for s in range(1, n_seeds + 1)]
    only = [a for a in sys.argv[3:] if ':' in a]          # e.g. 3:2 7:3 re-runs just those goal:seed jobs
    if only:
        jobs = [tuple(map(int, a.split(':'))) for a in only]
    bad = 0
    with Pool(7) as p:
        for gi, seed, goal, r, counts, events in p.imap_unordered(job, jobs):
            nviol = sum(counts.values())
            flag = 'OK ' if r['result'] == 'ARRIVED' and nviol == 0 else 'BAD'
            bad += flag == 'BAD'
            print(f"{flag} goal#{gi} seed{seed} ({goal[0]:.0f},{goal[1]:.0f}) {r['result']} {r.get('time', 0):.0f}s "
                  f"{r.get('route_m', 0):.0f}m {r.get('msg', '')} {({k: v for k, v in counts.items() if v})}")
            for e in events:
                print('     ', e['t'], e['text'])
    print(f'{len(jobs) - bad}/{len(jobs)} clean')
    sys.exit(1 if bad else 0)
